//! What DigUp is doing, in the words the tray, the window and the panel use: the index helper's events and the model's
//! download turned into one line, a progress and a caveat for results (the Mac app's AppModel and EngineStatus).

use serde_json::{json, Value};

#[derive(Clone, Debug, Default, PartialEq)]
pub enum Activity {
    /// The index helper hasn't reported yet.
    #[default]
    Starting,
    /// The helper is walking the chosen folders (the `scanning` events, every 250 ms); a sync ends it.
    Scanning,
    Idle,
    /// A pass over new or changed files: `done` of `total`.
    Indexing { done: u64, total: u64 },
    /// The rest of long PDFs and documents: `done` of the `total` pages and chunks this pass reads, `files` unfinished.
    Finishing { done: u64, total: u64, files: u64 },
    Failed(String),
}

#[derive(Clone, Debug, Default)]
pub struct Status {
    pub activity: Activity,
    /// Files in the index, in any state.
    pub files: u64,
    /// Done or partly read: what search finds by what's in it.
    pub searchable: u64,
    /// Waiting to be read.
    pub pending: u64,
    /// Long files with pages or chunks still to read.
    pub unfinished: u64,
    /// Chosen folders that aren't there now (an unplugged drive), and ones DigUp can't read: skipped, files kept.
    pub missing: Vec<String>,
    /// What the last sync left out under each chosen folder, by reason (the helper's `left_out`), for Settings.
    pub left_out: Value,
    pub unreadable: Vec<String>,
    /// The speed check before the first index is running.
    pub measuring: bool,
    /// Indexing is paused (Pause Indexing): nothing is read until it's resumed; search goes on.
    pub paused: bool,
    /// Outside the set hours (Settings → Folders): when they begin ("01:00").
    pub held_until: Option<String>,
    /// The index's persistent pause (`digup queue pause`), from the helper's `queue` events: it reads nothing until
    /// resumed, whoever started it.
    pub paused_by_cli: bool,
    /// The last `queue` event (the queue overall and per chosen folder; code folders left out), for Settings.
    pub queue: Value,
    /// The last recheck's report (the helper's `recheck` event: a `RecheckReport`).
    pub last_recheck: Value,
    /// A Recheck was asked for and its report hasn't come yet.
    pub rechecking: bool,
    /// The file the helper said it read last, while a pass is under way.
    pub current: Option<String>,
    /// The helper refused to start: another DigUp indexer holds the index (`digup index`, or another app). Starting
    /// it again on its exit would only be refused again.
    pub other_indexer: bool,
}

/// What the index helper says, and exits 0, when another indexer holds the index's writer lock (index_service.rs).
pub const OTHER_INDEXER: &str = "another DigUp indexer is running";

impl Status {
    /// An index-service event (`Sources/digup/IndexService.swift`); events about the code index don't count here.
    pub fn apply(&mut self, event: &Value) {
        if event["code"] == true {
            return;
        }
        let name = event["event"].as_str().unwrap_or_default();
        match name {
            "recheck" => {
                self.last_recheck = event["report"].clone();
                self.rechecking = false;
            }
            "queue" => {
                self.paused_by_cli = event["paused"] == true;
                let mut queue = event.clone();
                if let Some(roots) = queue["roots"].as_array_mut() {
                    roots.retain(|root| root["code"] != true);
                }
                if let Some(fields) = queue.as_object_mut() {
                    fields.remove("event");
                }
                self.queue = queue;
            }
            "file" => self.current = event["path"].as_str().map(String::from),
            "idle" | "waiting" | "exit" | "ended" => {
                self.current = None;
                self.rechecking = false;
            }
            // A sync that failed answers the recheck too (its report won't come).
            "error" if event["message"].as_str().is_some_and(|m| m.starts_with("sync failed")) => self.rechecking = false,
            "error" if event["fatal"] == true => {
                self.current = None;
                self.rechecking = false;
                self.other_indexer = event["message"] == OTHER_INDEXER;
            }
            // A helper that got the index works again.
            "scanning" | "sync" if self.other_indexer => {
                self.other_indexer = false;
                self.activity = Activity::Idle;
            }
            _ => {}
        }
        let count = |key: &str| event[key].as_u64().unwrap_or(0);
        if event["files"].is_u64() {
            self.files = count("files");
            self.searchable = count("searchable");
            self.pending = count("pending");
            self.unfinished = count("unfinished");
        }
        match name {
            "scanning" if !matches!(self.activity, Activity::Failed(_)) => self.activity = Activity::Scanning,
            "sync" if count("new") > 0 => self.activity = Activity::Indexing { done: 0, total: count("new") },
            "sync" if event["left_out"].is_object() => {
                self.left_out = event["left_out"].clone();
                if matches!(self.activity, Activity::Scanning) { self.activity = Activity::Idle; }
            }
            // A sync after a failure, or after a scan: the helper works again, or has found nothing new.
            "sync" if matches!(self.activity, Activity::Failed(_) | Activity::Scanning) => self.activity = Activity::Idle,
            "file" => {
                self.activity = Activity::Indexing { done: count("done"), total: count("total") };
                // The counts come with a sync; each file read since leaves "waiting".
                self.pending = self.pending.saturating_sub(1);
                if matches!(event["state"].as_str(), Some("done" | "partial")) {
                    self.searchable += 1;
                }
            }
            "rest" => {
                self.activity = Activity::Finishing { done: count("done"), total: count("total"), files: count("files") }
            }
            "idle" | "waiting" => self.activity = Activity::Idle,
            "missing" => {
                let paths = |key: &str| -> Vec<String> {
                    event[key].as_array().into_iter().flatten().filter_map(Value::as_str).map(String::from).collect()
                };
                self.missing = paths("folders");
                self.unreadable = paths("unreadable");
            }
            "error" if event["fatal"] == true => {
                self.activity = Activity::Failed(if self.other_indexer {
                    "Another DigUp indexer is running".into()
                } else {
                    "Indexing stopped".into()
                })
            }
            // The helper is gone: whatever it was doing is over.
            "exit" | "ended" => {
                if matches!(self.activity, Activity::Starting | Activity::Scanning | Activity::Indexing { .. } | Activity::Finishing { .. }) {
                    self.activity = Activity::Idle;
                }
            }
            _ => {}
        }
    }

    /// Recheck was asked of the helper: its report is on the way.
    pub fn begin_recheck(&mut self) {
        self.rechecking = true;
    }

    /// The last recheck in a line: "12 moved · 3 copied · 1 modified · 0 removed — 1 queued". New and modified files
    /// are what it queued; moves, copies and touches reuse what's indexed.
    pub fn recheck_line(&self) -> Option<String> {
        let report = self.last_recheck.as_object()?;
        let count = |key: &str| report.get(key).and_then(Value::as_u64).unwrap_or(0);
        let mut parts = vec![format!("{} moved", number(count("moved"))), format!("{} copied", number(count("copied")))];
        if count("added") > 0 {
            parts.push(format!("{} new", number(count("added"))));
        }
        parts.push(format!("{} modified", number(count("modified"))));
        parts.push(format!("{} removed", number(count("removed"))));
        if count("deferred") > 0 {
            parts.push(format!("{} changing, checked again later", number(count("deferred"))));
        }
        Some(format!("{} — {} queued", parts.join(" · "), number(count("added") + count("modified"))))
    }

    /// Paused either way: here (Pause Indexing) or in the index itself (`digup queue pause`).
    pub fn paused_any(&self) -> bool {
        self.paused || self.paused_by_cli
    }

    /// One line for the tray and the window: "Indexing 42% · 120 of 306", "306 files indexed".
    pub fn line(&self, has_folders: bool, model: &Value) -> String {
        if !has_folders {
            return "No folders chosen yet".into();
        }
        if let Activity::Failed(problem) = &self.activity {
            return format!("⚠︎ {problem}");
        }
        // Nothing is read before the model is in (file names are searchable once indexing starts).
        if let Some(line) = download_line(model) {
            return line;
        }
        if self.measuring {
            return "Checking this computer's speed…".into();
        }
        match self.activity {
            // Held or paused, no index helper runs to say it has started: what's indexed stands.
            Activity::Starting if !self.paused && self.held_until.is_none() => "Starting…".into(),
            Activity::Scanning => "Checking folders…".into(),
            // Paused in the index, a pass the helper set up reads nothing.
            Activity::Indexing { done, total } if !self.paused_by_cli => format!("Indexing {}% · {} of {}", percent(done, total), number(done), number(total)),
            Activity::Finishing { done, total, files } if !self.paused_by_cli => {
                let which = if files > 0 { format!("{} long {}", number(files), plural(files, "file", "files")) } else { "long files".into() };
                format!("Reading the rest of {which} · {}%", percent(done, total))
            }
            _ if self.pending > 0 => {
                let waiting = format!("{} {} waiting", number(self.pending), plural(self.pending, "file", "files"));
                match &self.held_until {
                    _ if self.paused => format!("Paused · {waiting}"),
                    _ if self.paused_by_cli => format!("Paused (from the command line) · {waiting}"),
                    Some(start) => format!("{waiting} · indexing from {start}"),
                    None => format!("{waiting} to be indexed"),
                }
            }
            _ => {
                let indexed = format!("{} {} indexed", number(self.searchable), plural(self.searchable, "file", "files"));
                match &self.held_until {
                    _ if self.paused => format!("{indexed} · paused"),
                    _ if self.paused_by_cli => format!("{indexed} · paused (from the command line)"),
                    Some(start) => format!("{indexed} · indexing from {start}"),
                    None => indexed,
                }
            }
        }
    }

    /// A few words beside the panel's field while results may be incomplete: "Indexing 42%", "Downloading model · 42%".
    pub fn badge(&self, model: &Value) -> Option<String> {
        if model["state"] == "downloading" {
            return Some(format!("Downloading model · {}%", (fraction(model) * 100.0) as u64));
        }
        if self.paused_any() && self.pending > 0 {
            return Some("Indexing paused".into());
        }
        match self.activity {
            Activity::Indexing { done, total } if total > 0 => Some(format!("Indexing {}%", percent(done, total))),
            _ => None,
        }
    }

    /// Something is under way or can't start: Index Now has nothing to add.
    pub fn busy(&self, model: &Value) -> bool {
        model["state"] != "ready" || self.measuring || self.paused_any() || self.held_until.is_some()
            || matches!(self.activity, Activity::Indexing { .. } | Activity::Finishing { .. })
    }

    /// 0…1 while something is under way (the download, then an indexing pass or the rest of long files).
    pub fn progress(&self, model: &Value) -> Option<f64> {
        if model["state"] == "downloading" {
            return Some(fraction(model));
        }
        match self.activity {
            Activity::Indexing { done, total } | Activity::Finishing { done, total, .. } if total > 0 && !self.paused_by_cli => {
                Some(done as f64 / total as f64)
            }
            _ => None,
        }
    }

    /// Why results may be incomplete right now: the model isn't in yet, or files aren't read yet.
    pub fn caveat(&self, model: &Value) -> Option<String> {
        match model["state"].as_str() {
            Some("downloading") => {
                return Some(format!("Matching words only until the model has downloaded ({}%)", (fraction(model) * 100.0) as u64))
            }
            Some("waiting" | "failed") => return Some("Matching words only: the model isn't downloaded".into()),
            _ => {}
        }
        if let Activity::Indexing { done, total } = self.activity {
            if total > 0 {
                return Some(format!("Still indexing ({}%): some files aren't in yet", percent(done, total)));
            }
        }
        (self.pending > 0).then(|| {
            format!("{} {} indexed yet", number(self.pending), plural(self.pending, "file isn't", "files aren't"))
        })
    }

    /// What the pages show: the line, the progress, the caveat, and the counts.
    pub fn snapshot(&self, has_folders: bool, model: &Value) -> Value {
        let indexing = match self.activity {
            Activity::Indexing { done, total } => json!({"done": done, "total": total}),
            _ => Value::Null,
        };
        json!({
            "line": self.line(has_folders, model),
            "progress": self.progress(model),
            "caveat": self.caveat(model),
            "indexing": indexing,
            "files": self.files,
            "searchable": self.searchable,
            "pending": self.pending,
            "unfinished": self.unfinished,
            "measuring": self.measuring,
            "paused": self.paused,
            "heldUntil": self.held_until,
            "leftOut": self.left_out,
            "badge": self.badge(model),
            "busy": self.busy(model),
            "activity": match self.activity {
                Activity::Starting => "starting",
                Activity::Scanning => "syncing",
                Activity::Idle => "idle",
                Activity::Indexing { .. } => "indexing",
                Activity::Finishing { .. } => "finishing",
                Activity::Failed(_) => "failed",
            },
            "model": model,
            // Recheck and the queue (plan §2.7): the report and its line, the persistent pause, the queue per folder.
            "last_recheck": match self.recheck_line() {
                Some(line) => json!({"line": line, "report": self.last_recheck}),
                None => Value::Null,
            },
            "rechecking": self.rechecking,
            "paused_by_cli": self.paused_by_cli,
            "queue": self.queue,
            "current": match self.activity {
                Activity::Indexing { .. } | Activity::Finishing { .. } if !self.paused_by_cli => json!(self.current),
                _ => Value::Null,
            },
            "otherIndexer": self.other_indexer,
        })
    }
}

/// While the model isn't there, how its download goes.
fn download_line(model: &Value) -> Option<String> {
    match model["state"].as_str()? {
        "downloading" => Some(format!("Downloading the model · {}%", (fraction(model) * 100.0) as u64)),
        "checking" => Some("Checking the model download…".into()),
        "waiting" => Some("Model download: waiting for the network".into()),
        "failed" => Some("⚠︎ The model download stopped".into()),
        _ => None,
    }
}

fn fraction(model: &Value) -> f64 {
    let (bytes, total) = (model["bytes"].as_f64().unwrap_or(0.0), model["total"].as_f64().unwrap_or(0.0));
    if total > 0.0 { (bytes / total).clamp(0.0, 1.0) } else { 0.0 }
}

/// Rounded down, so 100% means done.
fn percent(done: u64, total: u64) -> u64 {
    if total == 0 { 0 } else { done * 100 / total }
}

fn plural(count: u64, one: &'static str, many: &'static str) -> &'static str {
    if count == 1 { one } else { many }
}

/// "1,204"
pub fn number(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines() {
        let ready = json!({"state": "ready"});
        let mut status = Status::default();
        assert_eq!(status.line(false, &ready), "No folders chosen yet");
        assert_eq!(status.line(true, &ready), "Starting…");
        assert_eq!(status.line(true, &json!({"state": "downloading", "bytes": 432.0, "total": 865.0})),
                   "Downloading the model · 49%");
        status.apply(&json!({"event": "sync", "new": 306, "files": 306, "searchable": 0, "pending": 306}));
        assert_eq!(status.line(true, &ready), "Indexing 0% · 0 of 306");
        status.apply(&json!({"event": "file", "done": 129, "total": 306}));
        assert_eq!(status.line(true, &ready), "Indexing 42% · 129 of 306");
        assert_eq!(status.progress(&ready), Some(129.0 / 306.0));
        assert_eq!(status.caveat(&ready).as_deref(), Some("Still indexing (42%): some files aren't in yet"));
        status.apply(&json!({"event": "file", "done": 1, "total": 1, "code": true}));
        assert_eq!(status.line(true, &ready), "Indexing 42% · 129 of 306");
        status.apply(&json!({"event": "rest", "done": 40, "total": 100, "files": 3}));
        assert_eq!(status.line(true, &ready), "Reading the rest of 3 long files · 40%");
        status.apply(&json!({"event": "idle", "files": 1306, "searchable": 1306, "pending": 0, "unfinished": 0}));
        assert_eq!(status.line(true, &ready), "1,306 files indexed");
        assert_eq!(status.progress(&ready), None);
        assert_eq!(status.caveat(&ready), None);
        status.apply(&json!({"event": "error", "message": "worker died", "fatal": true}));
        assert_eq!(status.line(true, &ready), "⚠︎ Indexing stopped");

        let mut held = Status { held_until: Some("01:00".into()), ..Status::default() };
        held.apply(&json!({"event": "counts", "files": 70, "searchable": 66, "pending": 4, "unfinished": 0}));
        assert_eq!(held.line(true, &ready), "4 files waiting · indexing from 01:00");
        assert!(held.busy(&ready));
        held.held_until = None;
        held.paused = true;
        assert_eq!(held.line(true, &ready), "Paused · 4 files waiting");
    }

    #[test]
    fn recheck_reports() {
        let ready = json!({"state": "ready"});
        let mut status = Status::default();
        assert_eq!(status.snapshot(true, &ready)["last_recheck"], Value::Null);
        status.begin_recheck();
        assert_eq!(status.snapshot(true, &ready)["rechecking"], true);
        status.apply(&json!({"event": "recheck", "code": false,
                             "report": {"moved": 12, "copied": 3, "modified": 1, "removed": 0, "added": 0}}));
        let snapshot = status.snapshot(true, &ready);
        assert_eq!(snapshot["last_recheck"]["line"], "12 moved · 3 copied · 1 modified · 0 removed — 1 queued");
        assert_eq!(snapshot["last_recheck"]["report"]["moved"], 12);
        assert_eq!(snapshot["rechecking"], false);
        status.apply(&json!({"event": "recheck", "code": false, "report": {"moved": 1204, "copied": 3, "added": 12}}));
        assert_eq!(status.recheck_line().as_deref(),
                   Some("1,204 moved · 3 copied · 12 new · 0 modified · 0 removed — 12 queued"));
        // The code index's recheck isn't the folders'.
        status.apply(&json!({"event": "recheck", "code": true, "report": {"moved": 1}}));
        assert_eq!(status.recheck_line().as_deref(),
                   Some("1,204 moved · 3 copied · 12 new · 0 modified · 0 removed — 12 queued"));
        // A helper that ends before its report: no longer rechecking.
        status.begin_recheck();
        status.apply(&json!({"event": "ended", "status": 0}));
        assert_eq!(status.snapshot(true, &ready)["rechecking"], false);
    }

    #[test]
    fn the_queue_and_its_pause() {
        let ready = json!({"state": "ready"});
        let mut status = Status::default();
        status.apply(&json!({"event": "idle", "files": 70, "searchable": 66, "pending": 4, "unfinished": 0}));
        status.apply(&json!({"event": "queue", "paused": true, "total": 80, "queued": 4, "running": 0, "done": 66,
                             "failed": 1, "held": 0, "roots": [
                                 {"path": "/a", "code": false, "total": 70, "done": 66, "queued": 4, "failed": 1, "held": 0},
                                 {"path": "/c", "code": true, "total": 10, "done": 10, "queued": 0, "failed": 0, "held": 0}]}));
        let snapshot = status.snapshot(true, &ready);
        assert_eq!(snapshot["paused_by_cli"], true);
        assert_eq!(snapshot["queue"]["roots"].as_array().map(Vec::len), Some(1), "code folders left out");
        assert_eq!(snapshot["queue"]["roots"][0]["path"], "/a");
        assert_eq!(snapshot["queue"]["failed"], 1);
        assert_eq!(status.line(true, &ready), "Paused (from the command line) · 4 files waiting");
        assert!(status.busy(&ready));
        // Paused, a pass the helper set up reads nothing: the line says paused, not indexing.
        status.apply(&json!({"event": "sync", "new": 4, "files": 70, "searchable": 66, "pending": 4}));
        assert_eq!(status.line(true, &ready), "Paused (from the command line) · 4 files waiting");
        assert_eq!(status.progress(&ready), None);
        status.apply(&json!({"event": "queue", "paused": false, "total": 80, "queued": 4, "running": 1, "done": 66,
                             "failed": 1, "held": 0, "roots": []}));
        assert_eq!(status.snapshot(true, &ready)["paused_by_cli"], false);
        assert_eq!(status.line(true, &ready), "Indexing 0% · 0 of 4");
        // The file being read, while a pass is under way.
        status.apply(&json!({"event": "file", "done": 1, "total": 4, "path": "/a/report.pdf", "state": "done"}));
        assert_eq!(status.snapshot(true, &ready)["current"], "/a/report.pdf");
        status.apply(&json!({"event": "idle", "files": 70, "searchable": 70, "pending": 0, "unfinished": 0}));
        assert_eq!(status.snapshot(true, &ready)["current"], Value::Null);
        let mut cli = Status::default();
        cli.apply(&json!({"event": "queue", "paused": true, "roots": []}));
        cli.apply(&json!({"event": "idle", "files": 306, "searchable": 306, "pending": 0, "unfinished": 0}));
        assert_eq!(cli.line(true, &ready), "306 files indexed · paused (from the command line)");
    }

    #[test]
    fn another_indexer_is_said_and_not_restarted() {
        let ready = json!({"state": "ready"});
        let mut status = Status::default();
        status.apply(&json!({"event": "error", "message": OTHER_INDEXER, "fatal": true}));
        assert_eq!(status.line(true, &ready), "⚠︎ Another DigUp indexer is running");
        assert!(status.other_indexer);
        status.apply(&json!({"event": "ended", "status": 0, "owed": true}));
        assert_eq!(status.line(true, &ready), "⚠︎ Another DigUp indexer is running");
        assert!(status.other_indexer, "its exit doesn't clear it: the app mustn't start it over and over");
        // A helper that got the index works again.
        status.apply(&json!({"event": "scanning", "checked": 0}));
        assert!(!status.other_indexer);
        assert_eq!(status.line(true, &ready), "Checking folders…");
    }

    #[test]
    fn numbers() {
        assert_eq!(number(0), "0");
        assert_eq!(number(999), "999");
        assert_eq!(number(1000), "1,000");
        assert_eq!(number(1234567), "1,234,567");
    }
}
