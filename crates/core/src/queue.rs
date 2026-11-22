//! The indexing queue as a store-level concept: per-file queue states, pause, cancel and retry,
//! per-root progress and the indexing helper's heartbeat (plan R10, §2.5). No Swift counterpart:
//! a DigUp-RS extension over the side tables in `ext.rs`.
//!
//! The queue itself stays `files.state` (pending | partial | done | skipped | failed), ordered as
//! `IndexStore::pending` orders it (`FileKind::INDEXING_ORDER_SQL`, then newest first). Nothing
//! here adds a state value or touches the counters:
//! - **Cancel** adds a `queue_holds` row. `pending`, `pending_kinds`, `unfinished` and their counts
//!   skip a held file, so it waits, in its state, until [`retry`] lifts the hold. A hold lasts
//!   across restarts and across a later change of the file on disk. A file the helper is reading
//!   when it is cancelled is finished first (holds only stop the next pick).
//! - **Pause** is `meta.paused = '1'`, persistent: a restarted helper is still paused (the shell's
//!   own "Pause Indexing", which stops the helper, is separate and unchanged).
//! - **Progress** is the `progress` row the helper heartbeats; one older than [`STALE_AFTER`]
//!   seconds means nothing is running (the helper died or stopped without clearing it).
//!
//! Every write is one short transaction (or one statement), allowed without the writer lock
//! (§2.5 "short control writes") under the connection's busy timeout. Every read works from a
//! second process with no lock: [`queue_status`] and [`queue_list`] read inside a deferred
//! transaction, a WAL snapshot that neither waits for nor blocks the writer.

use crate::db::{Result, Sql};
use crate::index_store::IndexStore;
use crate::model::{merged_ranges, path_ranges, FileKind};

/// Seconds after which a heartbeat no longer counts as a running helper (§2.5 heartbeats at most
/// once a second, so ten missed beats).
pub const STALE_AFTER: f64 = 10.0;

/// The `meta` key of the persistent pause flag (`'1'` | absent).
pub const PAUSED_KEY: &str = "paused";

/// Retry and cancel touch at most this many files per transaction, so a writer waiting on the
/// database never waits behind a long one.
const BATCH: usize = 500;

/// Where a file stands in the queue. `partial` (a long file with pages or chunks still to read) is
/// `Queued`: there is work left on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueueState {
    Queued,
    Running,
    Done,
    Failed,
    Skipped,
    Held,
}

impl QueueState {
    /// Every state, in the order [`queue_list`] lists them.
    pub const ALL: [QueueState; 6] = [
        QueueState::Running,
        QueueState::Queued,
        QueueState::Held,
        QueueState::Failed,
        QueueState::Skipped,
        QueueState::Done,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            QueueState::Queued => "queued",
            QueueState::Running => "running",
            QueueState::Done => "done",
            QueueState::Failed => "failed",
            QueueState::Skipped => "skipped",
            QueueState::Held => "held",
        }
    }

    pub fn parse(s: &str) -> Option<QueueState> {
        QueueState::ALL.into_iter().find(|q| q.as_str() == s)
    }

    /// From a `files.state` and whether a hold row exists (not yet knowing what is running).
    fn of(state: &str, held: bool) -> QueueState {
        match state {
            "pending" | "partial" if held => QueueState::Held,
            "pending" | "partial" => QueueState::Queued,
            "done" => QueueState::Done,
            "failed" => QueueState::Failed,
            "skipped" => QueueState::Skipped,
            // An unknown state never leaves the queue's eye unnoticed: shown as waiting.
            _ => QueueState::Queued,
        }
    }
}

/// What [`retry`] gives back to the queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Retry {
    /// Failed files: state back to `pending`, `detail` cleared (as a change on disk requeues).
    Failed,
    /// Cancelled files: their holds lifted.
    Held,
    /// Both.
    All,
}

/// One file as the queue sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct QueueItem {
    pub id: i64,
    pub path: String,
    pub kind: FileKind,
    pub size: i64,
    pub mtime: f64,
    pub state: QueueState,
    pub detail: Option<String>,
}

/// Files and bytes by queue state, over a root, a folder or the whole index.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tally {
    pub total: i64,
    pub queued: i64,
    pub running: i64,
    pub done: i64,
    pub failed: i64,
    pub skipped: i64,
    pub held: i64,
    pub bytes_total: i64,
    /// Bytes of the done, failed and skipped files.
    pub bytes_finished: i64,
    /// The file the helper is on, when it is inside this tally's folder.
    pub current: Option<String>,
}

impl Tally {
    /// Files the queue is through with (done, failed or skipped): progress is `finished()/total`.
    pub fn finished(&self) -> i64 {
        self.done + self.failed + self.skipped
    }

    fn add(&mut self, state: QueueState, files: i64, bytes: i64) {
        self.total += files;
        self.bytes_total += bytes;
        match state {
            QueueState::Queued => self.queued += files,
            QueueState::Running => self.running += files,
            QueueState::Held => self.held += files,
            QueueState::Done => self.done += files,
            QueueState::Failed => self.failed += files,
            QueueState::Skipped => self.skipped += files,
        }
        if matches!(
            state,
            QueueState::Done | QueueState::Failed | QueueState::Skipped
        ) {
            self.bytes_finished += bytes;
        }
    }
}

/// One root of the index (the `roots` table) and its progress.
#[derive(Debug, Clone, PartialEq)]
pub struct RootProgress {
    pub path: String,
    pub code: bool,
    pub tally: Tally,
}

/// The helper's `progress` row.
#[derive(Debug, Clone, PartialEq)]
pub struct Heartbeat {
    /// Who writes it (`index-service`, `digup index`, …): one row each.
    pub owner: String,
    pub pid: Option<i64>,
    pub phase: Option<String>,
    /// The file being read, as `files.path` spells it.
    pub current: Option<String>,
    pub done: Option<i64>,
    pub total: Option<i64>,
    /// When it was written (Unix seconds).
    pub at: f64,
}

/// The whole queue at a glance (what `digup queue` / `status` print).
#[derive(Debug, Clone, PartialEq)]
pub struct QueueStatus {
    pub paused: bool,
    /// Every file once (in the folder asked for, else the whole index).
    pub overall: Tally,
    /// Each root, a file under two nested roots counted in both.
    pub roots: Vec<RootProgress>,
    /// The freshest heartbeat that isn't stale.
    pub running: Option<Heartbeat>,
}

/// Unix seconds now, the clock heartbeats and holds are stamped with.
pub fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

// MARK: Pause

/// Pauses indexing for every helper on this index, now and after a restart.
pub fn pause(store: &IndexStore) -> Result<()> {
    store.set_meta(PAUSED_KEY, Some("1"))
}

pub fn resume(store: &IndexStore) -> Result<()> {
    store.set_meta(PAUSED_KEY, None)
}

pub fn is_paused(store: &IndexStore) -> Result<bool> {
    Ok(store.meta(PAUSED_KEY)?.as_deref() == Some("1"))
}

// MARK: Cancel and retry

/// The SQL filter and values for "under `dir`" (the engine's path form and its real-path alias,
/// as `files_under` reads them); empty for the whole index.
fn under(dir: Option<&str>) -> (String, Vec<Sql>) {
    let Some(dir) = dir else {
        return (String::new(), Vec::new());
    };
    let dir = crate::paths::standardize(&crate::paths::to_slashes(dir));
    let ranges = merged_ranges(path_ranges(&dir));
    if ranges.is_empty() {
        return (" AND 0".to_string(), Vec::new());
    }
    let sql = format!(
        " AND ({})",
        vec!["(files.path >= ? AND files.path < ?)"; ranges.len()].join(" OR ")
    );
    let values = ranges
        .into_iter()
        .flat_map(|(lo, hi)| [Sql::Text(lo), Sql::Text(hi)])
        .collect();
    (sql, values)
}

const HELD: &str = "EXISTS (SELECT 1 FROM queue_holds h WHERE h.file = files.id)";

fn ids_where(store: &IndexStore, filter: &str, values: Vec<Sql>) -> Result<Vec<i64>> {
    let mut out = Vec::new();
    store.db.query(
        &format!("SELECT id FROM files WHERE 1{filter} ORDER BY id"),
        values,
        |row| {
            out.push(row.int(0));
            Ok(())
        },
    )?;
    Ok(out)
}

/// Holds the queued (pending or partial) files among `ids`; returns how many were newly held.
pub fn cancel_files(store: &IndexStore, ids: &[i64]) -> Result<i64> {
    let at = now();
    let mut held = 0;
    for batch in ids.chunks(BATCH) {
        store.db.transaction(|| {
            for id in batch {
                store.db.run(
                    "INSERT INTO queue_holds(file, why, at) SELECT id, 'cancelled', ? FROM files
                     WHERE id = ? AND state IN ('pending', 'partial') ON CONFLICT(file) DO NOTHING",
                    vec![Sql::Double(at), Sql::Int(*id)],
                )?;
                held += store.db.conn().changes() as i64;
            }
            Ok(())
        })?;
    }
    Ok(held)
}

fn cancel_scope(store: &IndexStore, dir: Option<&str>) -> Result<i64> {
    let (filter, values) = under(dir);
    let ids = ids_where(
        store,
        &format!(" AND state IN ('pending', 'partial') AND NOT {HELD}{filter}"),
        values,
    )?;
    cancel_files(store, &ids)
}

/// Holds every queued file under `dir` (a root, or any folder).
pub fn cancel_under(store: &IndexStore, dir: &str) -> Result<i64> {
    cancel_scope(store, Some(dir))
}

/// Holds every queued file in the index.
pub fn cancel_all(store: &IndexStore) -> Result<i64> {
    cancel_scope(store, None)
}

/// Gives files back to the queue, under `scope` or everywhere; returns how many files were
/// requeued plus how many holds were lifted. A retried failed file is requeued as a change on disk
/// requeues it (`IndexStore::requeue`: state `pending`, detail/info cleared, its name row kept),
/// and loses any hold too.
pub fn retry(store: &IndexStore, scope: Option<&str>, which: Retry) -> Result<i64> {
    let mut changed = 0;
    if matches!(which, Retry::Failed | Retry::All) {
        let (filter, values) = under(scope);
        let failed = ids_where(store, &format!(" AND state = 'failed'{filter}"), values)?;
        for batch in failed.chunks(BATCH) {
            store.db.transaction(|| {
                for id in batch {
                    store.requeue(*id)?;
                    store.db.run(
                        "DELETE FROM queue_holds WHERE file = ?",
                        vec![Sql::Int(*id)],
                    )?;
                }
                Ok(())
            })?;
            changed += batch.len() as i64;
        }
    }
    if matches!(which, Retry::Held | Retry::All) {
        let (filter, values) = under(scope);
        let held = ids_where(store, &format!(" AND {HELD}{filter}"), values)?;
        for batch in held.chunks(BATCH) {
            store.db.transaction(|| {
                for id in batch {
                    store.db.run(
                        "DELETE FROM queue_holds WHERE file = ?",
                        vec![Sql::Int(*id)],
                    )?;
                }
                Ok(())
            })?;
            changed += batch.len() as i64;
        }
    }
    Ok(changed)
}

// MARK: Reads

/// Runs `body` in a deferred (read) transaction: one WAL snapshot for several queries, no lock
/// taken, so it never waits on the writer and the writer never waits on it. Inside a caller's
/// transaction it just runs.
fn snapshot<T>(store: &IndexStore, body: impl FnOnce() -> Result<T>) -> Result<T> {
    if store.db.transaction_depth() > 0 || !store.db.conn().is_autocommit() {
        return body();
    }
    store.db.execute("BEGIN DEFERRED")?;
    let result = body();
    // A read transaction has nothing to lose; never leave one open on a long-lived connection.
    if store.db.execute("COMMIT").is_err() {
        let _ = store.db.execute("ROLLBACK");
    }
    result
}

/// The freshest heartbeat newer than `now - STALE_AFTER`, if any.
pub fn heartbeat_read(store: &IndexStore, now: f64) -> Result<Option<Heartbeat>> {
    let mut out = None;
    store.db.query(
        "SELECT owner, pid, phase, current, done, total, heartbeat FROM progress
         WHERE heartbeat > ? ORDER BY heartbeat DESC LIMIT 1",
        vec![Sql::Double(now - STALE_AFTER)],
        |row| {
            out = Some(Heartbeat {
                owner: row.text(0).unwrap_or_default(),
                pid: (!row.is_null(1)).then(|| row.int(1)),
                phase: row.text(2),
                current: row.text(3),
                done: (!row.is_null(4)).then(|| row.int(4)),
                total: (!row.is_null(5)).then(|| row.int(5)),
                at: row.double(6),
            });
            Ok(())
        },
    )?;
    Ok(out)
}

/// Writes (replaces) `beat.owner`'s heartbeat. The caller stamps `at` (usually [`now`]).
pub fn heartbeat_write(store: &IndexStore, beat: &Heartbeat) -> Result<()> {
    store.db.run(
        "INSERT INTO progress(owner, pid, phase, current, done, total, heartbeat) VALUES(?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(owner) DO UPDATE SET pid = excluded.pid, phase = excluded.phase, current = excluded.current,
            done = excluded.done, total = excluded.total, heartbeat = excluded.heartbeat",
        vec![
            Sql::Text(beat.owner.clone()),
            beat.pid.map(Sql::Int).unwrap_or(Sql::Null),
            Sql::opt_text(beat.phase.as_deref()),
            Sql::opt_text(beat.current.as_deref()),
            beat.done.map(Sql::Int).unwrap_or(Sql::Null),
            beat.total.map(Sql::Int).unwrap_or(Sql::Null),
            Sql::Double(beat.at),
        ],
    )
}

/// Removes `owner`'s heartbeat (a helper stopping cleanly).
pub fn heartbeat_clear(store: &IndexStore, owner: &str) -> Result<()> {
    store.db.run(
        "DELETE FROM progress WHERE owner = ?",
        vec![Sql::Text(owner.to_string())],
    )
}

/// The path the helper is reading, when its heartbeat is fresh and that file is still queued.
fn running_path(store: &IndexStore, beat: Option<&Heartbeat>) -> Result<Option<String>> {
    let Some(current) = beat.and_then(|b| b.current.clone()) else {
        return Ok(None);
    };
    let mut queued = false;
    store.db.query(
        "SELECT 1 FROM files WHERE path = ? AND state IN ('pending', 'partial')",
        vec![Sql::Text(current.clone())],
        |_| {
            queued = true;
            Ok(())
        },
    )?;
    Ok(queued.then_some(current))
}

/// A file's queue state by path (`files.path` form); `None` when the index has no such file.
pub fn state_of(store: &IndexStore, path: &str) -> Result<Option<QueueState>> {
    snapshot(store, || {
        let mut found = state_of_row(store, path)?;
        if found.is_some() {
            let beat = heartbeat_read(store, now())?;
            if running_path(store, beat.as_ref())?.as_deref() == Some(path) {
                found = Some(QueueState::Running);
            }
        }
        Ok(found)
    })
}

/// The files under `scope` (or everywhere) whose queue state is one of `states`, in queue order:
/// the running file, then the queue as `IndexStore::pending` then `unfinished` take it, then the
/// held files in that same order, then failed, skipped and done. `limit` caps the list.
pub fn queue_list(
    store: &IndexStore,
    scope: Option<&str>,
    states: &[QueueState],
    limit: Option<i64>,
) -> Result<Vec<QueueItem>> {
    snapshot(store, || {
        let running = running_path(store, heartbeat_read(store, now())?.as_ref())?;
        let (filter, mut values) = under(scope);
        let mut wanted = Vec::new();
        // The running file is still `pending`/`partial` in the table, so it rides on that row.
        if states.contains(&QueueState::Queued) || states.contains(&QueueState::Running) {
            wanted.push(format!("(state IN ('pending', 'partial') AND NOT {HELD})"));
        }
        if states.contains(&QueueState::Held) || states.contains(&QueueState::Running) {
            wanted.push(format!("(state IN ('pending', 'partial') AND {HELD})"));
        }
        for (state, sql) in [
            (QueueState::Failed, "state = 'failed'"),
            (QueueState::Skipped, "state = 'skipped'"),
            (QueueState::Done, "state = 'done'"),
        ] {
            if states.contains(&state) {
                wanted.push(sql.to_string());
            }
        }
        if wanted.is_empty() {
            return Ok(Vec::new());
        }
        let sql = format!(
            "SELECT id, path, kind, size, mtime, state, detail, {HELD} FROM files
             WHERE ({}){filter}
             ORDER BY path = ? DESC,
                CASE WHEN state IN ('pending', 'partial') AND {HELD} THEN 2
                     WHEN state = 'pending' THEN 0 WHEN state = 'partial' THEN 1
                     WHEN state = 'failed' THEN 3 WHEN state = 'skipped' THEN 4 ELSE 5 END,
                {}, mtime DESC",
            wanted.join(" OR "),
            FileKind::INDEXING_ORDER_SQL,
        );
        // The running file first: `path = ?` in ORDER BY, after the filter's values.
        values.push(Sql::Text(running.clone().unwrap_or_default()));
        let cap = limit.unwrap_or(-1);
        let mut out = Vec::new();
        store.db.query(&sql, values, |row| {
            let path = row.text(1).unwrap_or_default();
            let mut state = QueueState::of(&row.text(5).unwrap_or_default(), row.int(7) != 0);
            if running.as_deref() == Some(path.as_str()) {
                state = QueueState::Running;
            }
            if states.contains(&state) && (cap < 0 || (out.len() as i64) < cap) {
                out.push(QueueItem {
                    id: row.int(0),
                    kind: FileKind::parse(&row.text(2).unwrap_or_default())
                        .unwrap_or(FileKind::Doc),
                    path,
                    size: row.int(3),
                    mtime: row.double(4),
                    state,
                    detail: row.text(6),
                });
            }
            Ok(())
        })?;
        Ok(out)
    })
}

fn tally(store: &IndexStore, dir: Option<&str>, running: Option<&str>) -> Result<Tally> {
    let (filter, values) = under(dir);
    let mut out = Tally::default();
    store.db.query(
        &format!(
            "SELECT state, {HELD}, COUNT(*), COALESCE(SUM(size), 0) FROM files WHERE 1{filter} GROUP BY 1, 2"
        ),
        values,
        |row| {
            out.add(
                QueueState::of(&row.text(0).unwrap_or_default(), row.int(1) != 0),
                row.int(2),
                row.int(3),
            );
            Ok(())
        },
    )?;
    if let Some(path) = running {
        let inside = match dir {
            None => true,
            Some(dir) => {
                let dir = crate::paths::standardize(&crate::paths::to_slashes(dir));
                merged_ranges(path_ranges(&dir))
                    .iter()
                    .any(|(lo, hi)| path >= lo.as_str() && path < hi.as_str())
            }
        };
        if inside {
            // Counted above as queued or held (its row is still pending/partial): move it over.
            let held = matches!(state_of_row(store, path)?, Some(QueueState::Held));
            if held {
                out.held -= 1;
            } else {
                out.queued -= 1;
            }
            out.running += 1;
            out.current = Some(path.to_string());
        }
    }
    Ok(out)
}

fn state_of_row(store: &IndexStore, path: &str) -> Result<Option<QueueState>> {
    let mut found = None;
    store.db.query(
        &format!("SELECT state, {HELD} FROM files WHERE path = ?"),
        vec![Sql::Text(path.to_string())],
        |row| {
            found = Some(QueueState::of(
                &row.text(0).unwrap_or_default(),
                row.int(1) != 0,
            ));
            Ok(())
        },
    )?;
    Ok(found)
}

/// Pause, progress overall and per root, and the running helper, from one snapshot. With `scope`
/// the overall tally is that folder's and only the roots at or inside it are listed. A root's
/// tally reads the files under it whether or not another root nests inside it.
pub fn queue_status(store: &IndexStore, scope: Option<&str>) -> Result<QueueStatus> {
    snapshot(store, || {
        let running = heartbeat_read(store, now())?;
        let current = running_path(store, running.as_ref())?;
        let overall = tally(store, scope, current.as_deref())?;
        let scope = scope.map(|s| crate::paths::standardize(&crate::paths::to_slashes(s)));
        let mut roots = Vec::new();
        for root in store.roots()? {
            if let Some(scope) = &scope {
                if root.path != *scope && !crate::paths::is_inside(&root.path, scope) {
                    continue;
                }
            }
            let tally = tally(store, Some(&root.path), current.as_deref())?;
            roots.push(RootProgress {
                path: root.path,
                code: root.code,
                tally,
            });
        }
        Ok(QueueStatus {
            paused: is_paused(store)?,
            overall,
            roots,
            running,
        })
    })
}
