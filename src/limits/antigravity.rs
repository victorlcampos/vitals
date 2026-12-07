//! Antigravity's limits: live from `agy usage --json`, with a timeout so a
//! slow CLI never stalls the rest.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

use super::cache::{Cache, FetchOutcome};
use super::{Period, Source, Tool, Usage, Window, files, parse_time, retry_after, unix_now};

/// Seconds `agy usage --json` is given before it is killed.
const TIMEOUT: Duration = Duration::from_secs(30);
const POLL: Duration = Duration::from_millis(50);
/// Cap on stdout so a misbehaving program cannot eat memory.
const MAX_OUTPUT: u64 = 1024 * 1024;
/// Seconds before retrying after a transient CLI failure when no reading exists yet.
const RETRY_INITIAL_SECS: i64 = 30;
/// Seconds before retrying after a transient CLI failure when a cached reading exists.
const RETRY_REFRESH_SECS: i64 = 60;

#[derive(Default)]
pub struct Reader {
    live: Option<Usage>,
    /// Unix seconds from which `agy` may be asked again.
    ask_after: i64,
}

impl Reader {
    pub fn cached(&mut self, cache: &Cache, now: i64) -> Option<Usage> {
        find_binary()?;
        cache.adopt(Tool::Antigravity, now, &mut self.live, &mut self.ask_after);
        self.live.clone()
    }

    pub fn read(&mut self, cache: &Cache, now: i64) -> (Option<Usage>, bool) {
        let Some(program) = find_binary() else {
            return (None, false);
        };
        let busy = cache.refresh(
            Tool::Antigravity,
            now,
            &mut self.live,
            &mut self.ask_after,
            |prior| ask_program(&program, now, prior.is_some()),
        );
        (self.live.clone(), busy)
    }

    #[cfg(test)]
    fn read_with(
        &mut self,
        now: i64,
        fetch: impl FnOnce(i64) -> (Option<Usage>, i64),
    ) -> Option<Usage> {
        if now >= self.ask_after {
            let (usage, wait) = fetch(now);
            let fetched_at = usage.as_ref().map_or(now, |usage| usage.as_of);
            if usage.is_some() {
                self.live = usage;
            }
            self.ask_after = fetched_at.max(now) + wait;
        }
        self.live.clone()
    }
}

/// The live figures from `agy usage --json`, and when it may be asked again.
fn ask_program(program: &Path, now: i64, has_prior: bool) -> FetchOutcome {
    let usage = run_command(program, &["usage", "--json"], TIMEOUT)
        .and_then(|output| parse_json(&output))
        .and_then(|body| parse(&body, unix_now().max(now)));
    let fetched_at = usage.as_ref().map_or(now, |usage| usage.as_of);
    let wait = if usage.is_some() {
        retry_after(200)
    } else if has_prior {
        RETRY_REFRESH_SECS
    } else {
        RETRY_INITIAL_SECS
    };
    FetchOutcome {
        usage,
        ask_after: fetched_at.max(now) + wait,
    }
}

/// Parses JSON from `agy usage --json`, tolerating leading or trailing noise lines.
fn parse_json(output: &str) -> Option<Value> {
    let trimmed = output.trim();
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        return Some(value);
    }
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    (start < end)
        .then(|| serde_json::from_str::<Value>(&trimmed[start..=end]).ok())
        .flatten()
}

/// Where the `agy` binary lives: on `$PATH`, or common install locations.
fn find_binary() -> Option<PathBuf> {
    let names: &[&str] = if cfg!(windows) {
        &["agy.exe", "agy.cmd", "agy"]
    } else {
        &["agy"]
    };
    let path_var = std::env::var_os("PATH");
    let path_dirs = path_var
        .as_deref()
        .into_iter()
        .flat_map(std::env::split_paths);
    let mut fallbacks = Vec::new();
    if let Some(home) = files::home() {
        fallbacks.push(home.join(".local").join("bin"));
        fallbacks.push(home.join(".antigravity").join("antigravity").join("bin"));
    }
    #[cfg(unix)]
    {
        fallbacks.push(PathBuf::from("/opt/homebrew/bin"));
        fallbacks.push(PathBuf::from("/usr/local/bin"));
    }
    find_in_dirs(path_dirs.chain(fallbacks), names)
}

fn find_in_dirs(dirs: impl IntoIterator<Item = PathBuf>, names: &[&str]) -> Option<PathBuf> {
    for dir in dirs {
        for name in names {
            let candidate = dir.join(name);
            if is_executable(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.metadata()
        .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

/// Runs `program` with `args`, draining stdout in the background and killing
/// the process if it runs past `timeout`.
fn run_command(program: &Path, args: &[&str], timeout: Duration) -> Option<String> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    let reader = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout.by_ref().take(MAX_OUTPUT).read_to_end(&mut buf);
        buf
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            Ok(None) => thread::sleep(POLL),
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    if !status?.success() {
        return None;
    }
    let output = reader.join().ok()?;
    String::from_utf8(output).ok()
}

/// The `agy usage --json` answer: the primary Gemini group's 5-hour session
/// and week, plus any other model group's windows once they count.
fn parse(body: &Value, as_of: i64) -> Option<Usage> {
    if body["status"]
        .as_str()
        .is_some_and(|status| status != "SUCCESS")
    {
        return None;
    }
    let groups = body["command"]["data"]["groups"].as_array()?;
    if groups.is_empty() {
        return None;
    }
    let primary = groups.iter().position(is_primary_group).unwrap_or(0);
    let mut windows = parse_group(&groups[primary], None);
    for (index, group) in groups.iter().enumerate() {
        if index == primary {
            continue;
        }
        let label = group["name"].as_str().and_then(short_group_name);
        windows.extend(
            parse_group(group, label.as_deref())
                .into_iter()
                .filter(|window| window.used >= 0.01),
        );
    }
    // If the primary group had no usable buckets, fall back to any other group.
    if windows.is_empty() {
        let parsed: Vec<(&Value, Vec<Window>)> = groups
            .iter()
            .filter_map(|group| {
                let list = parse_group(group, None);
                (!list.is_empty()).then_some((group, list))
            })
            .collect();
        let label_groups = parsed.len() > 1;
        for (group, list) in parsed {
            let label = label_groups
                .then(|| group["name"].as_str().and_then(short_group_name))
                .flatten();
            windows.extend(list.into_iter().map(|mut window| {
                window.model = label.clone();
                window
            }));
        }
    }
    (!windows.is_empty()).then_some(Usage {
        tool: Tool::Antigravity,
        plan: None,
        windows,
        source: Source::Live,
        as_of,
    })
}

fn is_primary_group(group: &Value) -> bool {
    let by_name = group["name"]
        .as_str()
        .is_some_and(|name| name.to_ascii_lowercase().contains("gemini"));
    let by_bucket = group["buckets"].as_array().is_some_and(|buckets| {
        buckets.iter().any(|bucket| {
            bucket["id"]
                .as_str()
                .is_some_and(|id| id.to_ascii_lowercase().starts_with("gemini-"))
        })
    });
    by_name || by_bucket
}

fn parse_group(group: &Value, model: Option<&str>) -> Vec<Window> {
    let mut windows: Vec<Window> = group["buckets"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|bucket| {
            let remaining = bucket["remaining_fraction"].as_f64()?;
            let period = parse_period(bucket["window"].as_str(), bucket["id"].as_str())?;
            // Epoch (1970-01-01T00:00:00Z) means the window has not started yet.
            let resets_at = bucket["reset_time"]
                .as_str()
                .and_then(parse_time)
                .filter(|&at| at > 0);
            Some(Window {
                period,
                used: (1.0 - remaining).clamp(0.0, 1.0),
                resets_at,
                model: model.map(str::to_owned),
            })
        })
        .collect();
    windows.sort_by_key(|window| period_order(window.period));
    windows
}

fn parse_period(window: Option<&str>, id: Option<&str>) -> Option<Period> {
    let raw = window.or_else(|| id.and_then(|id| id.rsplit('-').next()))?;
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "5h" | "five_hour" | "session" => Some(Period::Session),
        "weekly" | "week" | "7d" => Some(Period::Week),
        "monthly" | "month" | "30d" => Some(Period::Month),
        other => {
            if let Some(hours) = other.strip_suffix('h').and_then(|n| n.parse::<u64>().ok()) {
                (hours > 0).then(|| Period::from_minutes(hours.saturating_mul(60)))
            } else if let Some(days) = other.strip_suffix('d').and_then(|n| n.parse::<u64>().ok()) {
                (days > 0).then(|| Period::from_minutes(days.saturating_mul(1440)))
            } else if let Some(mins) = other.strip_suffix('m').and_then(|n| n.parse::<u64>().ok()) {
                (mins > 0).then(|| Period::from_minutes(mins))
            } else {
                None
            }
        }
    }
}

fn period_order(period: Period) -> u64 {
    match period {
        Period::Session => 300,
        Period::Week => 10_080,
        Period::Month => 43_200,
        Period::Minutes(minutes) => minutes,
    }
}

/// Short label for a secondary model group: "Claude and GPT models" -> "Claude/GPT".
fn short_group_name(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let base = if lower.ends_with(" models") {
        &trimmed[..trimmed.len() - " models".len()]
    } else if lower.ends_with(" model") {
        &trimmed[..trimmed.len() - " model".len()]
    } else {
        trimmed
    };
    let compact = base.trim().replace(" and ", "/").replace(" AND ", "/");
    (!compact.is_empty()).then_some(compact)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANSWER: &str = r#"{
        "conversation_id": "",
        "status": "SUCCESS",
        "command": {
            "name": "usage",
            "data": {
                "groups": [
                    {
                        "name": "Gemini Models",
                        "buckets": [
                            {"id": "gemini-weekly", "name": "Weekly Limit Remaining", "window": "weekly", "remaining_fraction": 0.9998729825019836, "reset_time": "2026-12-14T11:31:43Z"},
                            {"id": "gemini-5h", "name": "Five Hour Limit Remaining", "window": "5h", "remaining_fraction": 0.9994919300079346, "reset_time": "2026-12-07T16:31:43Z"}
                        ]
                    },
                    {
                        "name": "Claude and GPT models",
                        "buckets": [
                            {"id": "3p-weekly", "name": "Weekly Limit Remaining", "window": "weekly", "remaining_fraction": 1, "reset_time": "1970-01-01T00:00:00Z"},
                            {"id": "3p-5h", "name": "Five Hour Limit Remaining", "window": "5h", "remaining_fraction": 1, "reset_time": "1970-01-01T00:00:00Z"}
                        ]
                    }
                ]
            }
        }
    }"#;

    #[test]
    fn reads_the_session_and_week_and_skips_unused_groups() {
        let body: Value = serde_json::from_str(ANSWER).unwrap();
        let usage = parse(&body, 1_796_643_103).unwrap();
        assert_eq!(usage.tool, Tool::Antigravity);
        assert_eq!(usage.source, Source::Live);
        assert_eq!(usage.plan, None);
        assert_eq!(usage.as_of, 1_796_643_103);
        assert_eq!(
            usage.windows.len(),
            2,
            "unused Claude/GPT group is left out"
        );
        let session = &usage.windows[0];
        assert_eq!(session.period, Period::Session, "5h comes before week");
        assert!((session.used - (1.0 - 0.9994919300079346)).abs() < 1e-9);
        assert_eq!(session.resets_at, parse_time("2026-12-07T16:31:43Z"));
        assert_eq!(session.model, None);
        let week = &usage.windows[1];
        assert_eq!(week.period, Period::Week);
        assert!((week.used - (1.0 - 0.9998729825019836)).abs() < 1e-9);
        assert_eq!(week.resets_at, parse_time("2026-12-14T11:31:43Z"));
        assert_eq!(week.model, None);
    }

    #[test]
    fn converts_remaining_fraction_and_clamps_bounds() {
        let body = serde_json::json!({
            "status": "SUCCESS",
            "command": {
                "data": {
                    "groups": [{
                        "name": "Gemini Models",
                        "buckets": [
                            {"id": "gemini-5h", "window": "5h", "remaining_fraction": 0.43, "reset_time": "2026-12-07T16:31:43Z"},
                            {"id": "gemini-weekly", "window": "weekly", "remaining_fraction": -0.2, "reset_time": "2026-12-14T11:31:43Z"},
                            {"id": "gemini-monthly", "window": "monthly", "remaining_fraction": 1.4, "reset_time": "1970-01-01T00:00:00Z"}
                        ]
                    }]
                }
            }
        });
        let usage = parse(&body, 100).unwrap();
        assert_eq!(usage.windows.len(), 3);
        assert!((usage.windows[0].used - 0.57).abs() < 1e-9);
        assert!((usage.windows[1].used - 1.0).abs() < 1e-9);
        assert!((usage.windows[2].used - 0.0).abs() < 1e-9);
        assert_eq!(usage.windows[2].period, Period::Month);
        assert_eq!(usage.windows[2].resets_at, None);
    }

    #[test]
    fn treats_epoch_reset_times_as_unstarted() {
        let body = serde_json::json!({
            "status": "SUCCESS",
            "command": {
                "data": {
                    "groups": [{
                        "name": "Gemini Models",
                        "buckets": [
                            {"id": "gemini-5h", "window": "5h", "remaining_fraction": 1, "reset_time": "1970-01-01T00:00:00Z"},
                            {"id": "gemini-weekly", "window": "weekly", "remaining_fraction": 1, "reset_time": "1969-12-31T23:59:59Z"}
                        ]
                    }]
                }
            }
        });
        let usage = parse(&body, 100).unwrap();
        assert_eq!(usage.windows[0].resets_at, None);
        assert_eq!(usage.windows[1].resets_at, None);
    }

    #[test]
    fn shows_other_model_groups_once_they_count() {
        let body = serde_json::json!({
            "status": "SUCCESS",
            "command": {
                "data": {
                    "groups": [
                        {
                            "name": "Claude and GPT models",
                            "buckets": [
                                {"id": "3p-weekly", "window": "weekly", "remaining_fraction": 0.995, "reset_time": "2026-12-14T11:31:43Z"},
                                {"id": "3p-5h", "window": "5h", "remaining_fraction": 0.65, "reset_time": "2026-12-07T16:31:43Z"}
                            ]
                        },
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {"id": "gemini-weekly", "window": "weekly", "remaining_fraction": 0.8, "reset_time": "2026-12-14T11:31:43Z"},
                                {"id": "gemini-5h", "window": "5h", "remaining_fraction": 0.5, "reset_time": "2026-12-07T16:31:43Z"}
                            ]
                        }
                    ]
                }
            }
        });
        let usage = parse(&body, 100).unwrap();
        assert_eq!(
            usage.windows.len(),
            3,
            "Gemini is still primary; 3P weekly at 0.5% is left out while 3P 5h at 35% shows"
        );
        assert_eq!(usage.windows[0].model, None);
        assert_eq!(usage.windows[0].period, Period::Session);
        assert_eq!(usage.windows[1].model, None);
        assert_eq!(usage.windows[1].period, Period::Week);
        assert_eq!(usage.windows[2].model.as_deref(), Some("Claude/GPT"));
        assert_eq!(usage.windows[2].period, Period::Session);
        assert!((usage.windows[2].used - 0.35).abs() < 1e-9);
    }

    #[test]
    fn rejects_errors_and_empty_answers() {
        assert_eq!(
            parse(
                &serde_json::json!({"status": "ERROR", "command": {"data": {"groups": []}}}),
                10
            ),
            None
        );
        assert_eq!(parse(&serde_json::json!({}), 10), None);
        assert_eq!(
            parse(
                &serde_json::json!({"status": "SUCCESS", "command": {"data": {"groups": []}}}),
                10
            ),
            None
        );
        assert_eq!(
            parse(
                &serde_json::json!({
                    "status": "SUCCESS",
                    "command": {"data": {"groups": [{"name": "Gemini Models", "buckets": [{"id": "bad"}]}]}}
                }),
                10
            ),
            None
        );
    }

    #[test]
    fn shortens_group_names_and_parses_periods() {
        assert_eq!(
            short_group_name("Claude and GPT models").as_deref(),
            Some("Claude/GPT")
        );
        assert_eq!(short_group_name("Gemini Models").as_deref(), Some("Gemini"));
        assert_eq!(short_group_name("   "), None);

        assert_eq!(parse_period(Some("5h"), None), Some(Period::Session));
        assert_eq!(parse_period(Some("weekly"), None), Some(Period::Week));
        assert_eq!(parse_period(Some("monthly"), None), Some(Period::Month));
        assert_eq!(parse_period(Some("24h"), None), Some(Period::Minutes(1440)));
        assert_eq!(parse_period(None, Some("gemini-5h")), Some(Period::Session));
        assert_eq!(parse_period(Some("0h"), None), None);
        assert_eq!(parse_period(Some("unknown"), None), None);
    }

    #[test]
    fn caches_readings_and_keeps_the_last_one_when_a_refresh_fails() {
        let body: Value = serde_json::from_str(ANSWER).unwrap();
        let mut reader = Reader::default();
        let mut calls = 0;

        let first = reader.read_with(1000, |now| {
            calls += 1;
            (parse(&body, now), 180)
        });
        assert_eq!(calls, 1);
        assert_eq!(first.as_ref().unwrap().as_of, 1000);

        // Within the refresh window, the cached reading stands without asking again.
        let cached = reader.read_with(1100, |_| {
            calls += 1;
            (None, 300)
        });
        assert_eq!(calls, 1);
        assert_eq!(cached, first);

        // A failing refresh keeps the older reading in place and backs off.
        let stale = reader.read_with(1200, |_| {
            calls += 1;
            (None, 300)
        });
        assert_eq!(calls, 2);
        assert_eq!(stale, first);

        let still_waiting = reader.read_with(1400, |_| {
            calls += 1;
            (None, 300)
        });
        assert_eq!(calls, 2);
        assert_eq!(still_waiting, first);
    }

    #[test]
    fn finds_an_executable_in_the_search_dirs() {
        let dir = std::env::temp_dir().join(format!("vitals-agy-find-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("agy");
        std::fs::write(&bin, "#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                find_in_dirs([dir.clone()], &["agy"]),
                None,
                "not executable yet"
            );
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        assert_eq!(find_in_dirs([dir.clone()], &["agy"]), Some(bin));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn reads_command_output_and_kills_slow_commands() {
        let ok = run_command(
            Path::new("/bin/sh"),
            &["-c", "printf ok"],
            Duration::from_secs(2),
        );
        assert_eq!(ok.as_deref(), Some("ok"));

        let fail = run_command(
            Path::new("/bin/sh"),
            &["-c", "exit 1"],
            Duration::from_secs(2),
        );
        assert_eq!(fail, None);

        let start = Instant::now();
        let slow = run_command(
            Path::new("/bin/sh"),
            &["-c", "exec sleep 5"],
            Duration::from_millis(120),
        );
        assert_eq!(slow, None);
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn parses_json_even_with_leading_or_trailing_noise() {
        let noisy = format!("notice: checking quota\n{ANSWER}\ndone\n");
        let body = parse_json(&noisy).unwrap();
        let usage = parse(&body, 1_796_643_103).unwrap();
        assert_eq!(usage.windows.len(), 2);
        assert!(parse_json("no json here").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn retries_quickly_after_a_startup_failure_when_binary_fails() {
        let outcome = ask_program(Path::new("/usr/bin/false"), 1000, false);
        assert_eq!(outcome.usage, None);
        assert_eq!(outcome.ask_after, 1000 + RETRY_INITIAL_SECS);

        let refresh = ask_program(Path::new("/usr/bin/false"), 1000, true);
        assert_eq!(refresh.usage, None);
        assert_eq!(refresh.ask_after, 1000 + RETRY_REFRESH_SECS);
    }
}
