//! Shared disk cache for AI tool limits, so copies of vitals running side by
//! side share live readings instead of each copy asking every API and CLI on
//! its own.
//!
//! Each tool has its own JSON file (`claude.json`, `codex.json`,
//! `antigravity.json`) and atomic lockfile (`<tool>.lock`) inside the cache
//! directory (`$XDG_CACHE_HOME/vitals`, `%LOCALAPPDATA%\vitals`, or
//! `~/.cache/vitals`).

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use super::{Tool, Usage, files, newest};

/// Seconds after which a lockfile is considered abandoned by a crashed process.
const LOCK_STALE_SECS: i64 = 45;
/// Upper bound on a shared backoff adopted from disk, guarding against clock skew.
const MAX_BACKOFF_SECS: i64 = 900;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub usage: Option<Usage>,
    pub ask_after: i64,
}

pub struct FetchOutcome {
    pub usage: Option<Usage>,
    pub ask_after: i64,
}

#[derive(Clone, Debug, Default)]
pub struct Cache {
    dir: Option<PathBuf>,
}

impl Cache {
    pub fn default_disk() -> Self {
        Self { dir: default_dir() }
    }

    #[cfg(test)]
    pub fn at(dir: PathBuf) -> Self {
        Self { dir: Some(dir) }
    }

    #[cfg(test)]
    pub fn disabled() -> Self {
        Self { dir: None }
    }

    /// Reads the last cached usage for `tool` into `live` and `ask_after`.
    pub fn adopt(&self, tool: Tool, now: i64, live: &mut Option<Usage>, ask_after: &mut i64) {
        let Some(entry) = self.load(tool) else {
            return;
        };
        if let Some(usage) = entry.usage.filter(|usage| usage.tool == tool) {
            *live = newest(live.take(), Some(usage));
        }
        let capped = entry.ask_after.min(now.saturating_add(MAX_BACKOFF_SECS));
        *ask_after = (*ask_after).max(capped);
    }

    /// Coordinates a live refresh across copies of vitals.
    ///
    /// Returns `true` when another copy is currently fetching this tool and
    /// no fresh reading is available yet, signalling the caller to check the
    /// cache again soon.
    pub fn refresh<F>(
        &self,
        tool: Tool,
        now: i64,
        live: &mut Option<Usage>,
        ask_after: &mut i64,
        fetch: F,
    ) -> bool
    where
        F: FnOnce(Option<&Usage>) -> FetchOutcome,
    {
        self.adopt(tool, now, live, ask_after);
        if now < *ask_after {
            return false;
        }
        let _guard = match self.try_lock(tool, now) {
            LockState::Acquired(guard) => guard,
            LockState::Busy => {
                // Re-check once in case the holder just finished writing.
                self.adopt(tool, now, live, ask_after);
                return now >= *ask_after;
            }
        };
        // Re-check after acquiring the lock: another copy may have just refreshed.
        self.adopt(tool, now, live, ask_after);
        if now < *ask_after {
            return false;
        }
        let outcome = fetch(live.as_ref());
        if let Some(usage) = outcome.usage {
            *live = newest(live.take(), Some(usage));
        }
        *ask_after = outcome.ask_after;
        self.save(
            tool,
            &Entry {
                usage: live.clone(),
                ask_after: *ask_after,
            },
        );
        false
    }

    fn load(&self, tool: Tool) -> Option<Entry> {
        let path = self.entry_path(tool)?;
        let text = fs::read_to_string(path).ok()?;
        serde_json::from_str(&text).ok()
    }

    fn save(&self, tool: Tool, entry: &Entry) {
        let Some(path) = self.entry_path(tool) else {
            return;
        };
        let Some(dir) = path.parent() else {
            return;
        };
        if fs::create_dir_all(dir).is_err() {
            return;
        }
        let Ok(bytes) = serde_json::to_vec(entry) else {
            return;
        };
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(
            ".{}.{}.{}.tmp",
            tool.cache_key(),
            std::process::id(),
            seq
        ));
        if write_atomic(&tmp, &path, &bytes).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    }

    fn entry_path(&self, tool: Tool) -> Option<PathBuf> {
        Some(
            self.dir
                .as_ref()?
                .join(format!("{}.json", tool.cache_key())),
        )
    }

    fn lock_path(&self, tool: Tool) -> Option<PathBuf> {
        Some(
            self.dir
                .as_ref()?
                .join(format!("{}.lock", tool.cache_key())),
        )
    }

    fn try_lock(&self, tool: Tool, now: i64) -> LockState {
        let Some(path) = self.lock_path(tool) else {
            return LockState::Acquired(None);
        };
        let Some(dir) = path.parent() else {
            return LockState::Acquired(None);
        };
        if fs::create_dir_all(dir).is_err() {
            return LockState::Acquired(None);
        }
        for attempt in 0..2 {
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut file) => {
                    let _ = writeln!(file, "{}\n{now}", std::process::id());
                    return LockState::Acquired(Some(LockGuard { path }));
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    if attempt == 0 && lock_is_stale(&path, now) {
                        let _ = fs::remove_file(&path);
                        continue;
                    }
                    return LockState::Busy;
                }
                Err(_) => return LockState::Acquired(None),
            }
        }
        LockState::Busy
    }
}

enum LockState {
    Acquired(Option<LockGuard>),
    Busy,
}

struct LockGuard {
    path: PathBuf,
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn lock_is_stale(path: &Path, now: i64) -> bool {
    let created = fs::read_to_string(path)
        .ok()
        .and_then(|text| text.lines().nth(1)?.trim().parse::<i64>().ok())
        .or_else(|| {
            path.metadata()
                .ok()?
                .modified()
                .ok()?
                .duration_since(UNIX_EPOCH)
                .ok()
                .map(|since| since.as_secs() as i64)
        });
    match created {
        Some(at) => now.saturating_sub(at) >= LOCK_STALE_SECS,
        // Empty or unreadable lock file just created by another process: assume active
        // unless its mtime is unavailable too.
        None => false,
    }
}

fn write_atomic(tmp: &Path, target: &Path, bytes: &[u8]) -> std::io::Result<()> {
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(tmp)?;
        file.write_all(bytes)?;
    }
    match fs::rename(tmp, target) {
        Ok(()) => Ok(()),
        Err(_) if cfg!(windows) => {
            let _ = fs::remove_file(target);
            fs::rename(tmp, target)
        }
        Err(err) => Err(err),
    }
}

/// `$XDG_CACHE_HOME/vitals`, `%LOCALAPPDATA%\vitals`, or `~/.cache/vitals`.
fn default_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
    {
        return Some(dir.join("vitals"));
    }
    #[cfg(windows)]
    if let Some(dir) = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
    {
        return Some(dir.join("vitals"));
    }
    Some(files::home()?.join(".cache").join("vitals"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limits::{Period, Source, Window};

    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "vitals-cache-{}-{name}-{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn sample_usage(tool: Tool, as_of: i64, used: f64) -> Usage {
        Usage {
            tool,
            plan: None,
            windows: vec![Window {
                period: Period::Session,
                used,
                resets_at: Some(as_of + 3600),
                model: None,
            }],
            source: Source::Live,
            as_of,
        }
    }

    #[test]
    fn shares_fresh_readings_between_copies_without_refetching() {
        let dir = scratch_dir("share");
        let cache = Cache::at(dir.clone());

        let (mut first_live, mut first_ask) = (None, 0);
        let mut first_calls = 0;
        let busy = cache.refresh(
            Tool::Antigravity,
            1000,
            &mut first_live,
            &mut first_ask,
            |_| {
                first_calls += 1;
                FetchOutcome {
                    usage: Some(sample_usage(Tool::Antigravity, 1000, 0.2)),
                    ask_after: 1180,
                }
            },
        );
        assert!(!busy);
        assert_eq!(first_calls, 1);
        assert_eq!(first_live.as_ref().unwrap().as_of, 1000);

        // A second vitals process adopts the cached reading without calling fetch.
        let (mut second_live, mut second_ask) = (None, 0);
        let mut second_calls = 0;
        let busy = cache.refresh(
            Tool::Antigravity,
            1050,
            &mut second_live,
            &mut second_ask,
            |_| {
                second_calls += 1;
                FetchOutcome {
                    usage: None,
                    ask_after: 1350,
                }
            },
        );
        assert!(!busy);
        assert_eq!(second_calls, 0);
        assert_eq!(second_live, first_live);
        assert_eq!(second_ask, 1180);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn preserves_cached_usage_and_shares_backoff_on_failure() {
        let dir = scratch_dir("backoff");
        let cache = Cache::at(dir.clone());

        let (mut first_live, mut first_ask) = (None, 0);
        cache.refresh(Tool::Claude, 1000, &mut first_live, &mut first_ask, |_| {
            FetchOutcome {
                usage: Some(sample_usage(Tool::Claude, 1000, 0.9)),
                ask_after: 1180,
            }
        });

        // A later refresh fails (e.g. HTTP 429): previous usage stays cached and backoff is shared.
        cache.refresh(Tool::Claude, 1200, &mut first_live, &mut first_ask, |_| {
            FetchOutcome {
                usage: None,
                ask_after: 2100,
            }
        });
        assert_eq!(first_live.as_ref().unwrap().as_of, 1000);

        let (mut second_live, mut second_ask) = (None, 0);
        let mut second_calls = 0;
        cache.refresh(
            Tool::Claude,
            1500,
            &mut second_live,
            &mut second_ask,
            |_| {
                second_calls += 1;
                FetchOutcome {
                    usage: None,
                    ask_after: 1800,
                }
            },
        );
        assert_eq!(second_calls, 0, "second copy honors shared 429 backoff");
        assert_eq!(
            second_live, first_live,
            "second copy keeps last known Claude reading"
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn skips_when_another_copy_holds_a_fresh_lock_and_reclaims_stale_locks() {
        let dir = scratch_dir("lock");
        let cache = Cache::at(dir.clone());
        fs::create_dir_all(&dir).unwrap();
        let lock = dir.join("antigravity.lock");

        // Active lock created 5 seconds ago: second copy reports busy and does not fetch.
        fs::write(&lock, "99999\n1000\n").unwrap();
        let (mut live, mut ask_after) = (None, 0);
        let mut calls = 0;
        let busy = cache.refresh(Tool::Antigravity, 1005, &mut live, &mut ask_after, |_| {
            calls += 1;
            FetchOutcome {
                usage: Some(sample_usage(Tool::Antigravity, 1005, 0.1)),
                ask_after: 1185,
            }
        });
        assert!(busy);
        assert_eq!(calls, 0);

        // Once the lock ages past LOCK_STALE_SECS, it is reclaimed and fetch proceeds.
        let busy = cache.refresh(Tool::Antigravity, 1060, &mut live, &mut ask_after, |_| {
            calls += 1;
            FetchOutcome {
                usage: Some(sample_usage(Tool::Antigravity, 1060, 0.25)),
                ask_after: 1240,
            }
        });
        assert!(!busy);
        assert_eq!(calls, 1);
        assert_eq!(live.as_ref().unwrap().as_of, 1060);
        assert!(!lock.exists(), "lock is cleaned up after fetch");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn works_in_memory_when_disk_cache_is_disabled() {
        let cache = Cache::disabled();
        let (mut live, mut ask_after) = (None, 0);
        let mut calls = 0;
        let busy = cache.refresh(Tool::Antigravity, 1000, &mut live, &mut ask_after, |_| {
            calls += 1;
            FetchOutcome {
                usage: Some(sample_usage(Tool::Antigravity, 1000, 0.3)),
                ask_after: 1180,
            }
        });
        assert!(!busy);
        assert_eq!(calls, 1);
        assert_eq!(live.as_ref().unwrap().as_of, 1000);
    }
}
