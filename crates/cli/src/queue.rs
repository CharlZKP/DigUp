//! `digup queue` and the queue keys of `digup status` (plan R12, §2.5-2.6; goal 3). No Swift
//! counterpart: a DigUp-RS extension over `digup_core::queue`.
//!
//! - `digup queue [list] [--state S,S] [--in DIR]... [-n N] [--json]`: the files in queue order
//!   (running, queued, held, failed by default; `--state all` for every state).
//! - `digup queue pause | resume`: the persistent `meta.paused` every indexer on this index honours.
//! - `digup queue cancel --in DIR... | --all`: holds the queued files there (they wait, in their
//!   state, until retried).
//! - `digup queue retry [--failed | --cancelled] [--in DIR]...`: failed files back to the queue,
//!   held ones released (both by default).
//!
//! These are short control writes, made here without the writer lock (§2.5): an indexer re-reads
//! them between batches. When the app's helper is running (its heartbeat is fresh) a
//! `queue` request row is posted too, `arg` naming the change already made, as a nudge for it to
//! re-read now and report its queue — the change itself is never left to the request.

use std::path::Path;

use digup_core::queue::{self as q, QueueState, Retry};
use digup_core::{IndexStore, Sql};
use serde_json::{json, Map, Value};

use super::{folder_url, formats, json_text, Arguments};

/// What `queue list` shows with no `--state`.
const DEFAULT_STATES: [QueueState; 4] = [
    QueueState::Running,
    QueueState::Queued,
    QueueState::Held,
    QueueState::Failed,
];

const DEFAULT_LIMIT: i64 = 50;

pub(crate) fn queue(args: &Arguments) -> Result<(), String> {
    let verb = args.positional.get(1).map(String::as_str).unwrap_or("list");
    let index_folder = args.index_folder();
    let store = IndexStore::open(&index_folder, args.store_file()).map_err(|e| e.to_string())?;
    let dirs: Vec<String> = args
        .list("--in")
        .iter()
        .map(|d| folder_url(d).to_string_lossy().into_owned())
        .collect();
    let e = |e: digup_core::Error| e.to_string();
    match verb {
        "list" => list(args, &store, &dirs),
        "pause" => {
            q::pause(&store).map_err(e)?;
            let nudged = nudge(&index_folder, &store, "pause")?;
            control(
                args,
                json!({"paused": true, "notified": nudged}),
                "paused: indexing waits on every indexer of this index, after restarts too (digup queue resume)",
                nudged,
            )
        }
        "resume" => {
            q::resume(&store).map_err(e)?;
            // The helper pauses when either index says so (review L4): resume both.
            let other = if args.flag("--code") {
                digup_core::MAIN_FILE
            } else {
                digup_core::CODE_FILE
            };
            if index_folder.join(other).exists() {
                let other = IndexStore::open(&index_folder, other).map_err(e)?;
                q::resume(&other).map_err(e)?;
            }
            let nudged = nudge(&index_folder, &store, "resume")?;
            control(
                args,
                json!({"paused": false, "notified": nudged}),
                "resumed: indexing goes on",
                nudged,
            )
        }
        "cancel" => {
            let mut held = 0;
            if args.all() {
                held += q::cancel_all(&store).map_err(e)?;
            } else if dirs.is_empty() {
                return Err(
                    "cancel what? digup queue cancel --in DIR (or --all for the whole queue)"
                        .to_string(),
                );
            }
            for dir in &dirs {
                held += q::cancel_under(&store, dir).map_err(e)?;
            }
            let what = if dirs.is_empty() {
                "cancel".to_string()
            } else {
                format!("cancel {}", dirs.join(" "))
            };
            let nudged = nudge(&index_folder, &store, &what)?;
            control(
                args,
                json!({"held": held, "notified": nudged}),
                &format!(
                    "cancelled: {} queued files held (digup queue retry --cancelled gives them back)",
                    formats::number(held)
                ),
                nudged,
            )
        }
        "retry" => {
            let which = match (args.flag("--failed"), args.flag("--cancelled")) {
                (true, false) => Retry::Failed,
                (false, true) => Retry::Held,
                _ => Retry::All,
            };
            let mut changed = 0;
            if dirs.is_empty() {
                changed += q::retry(&store, None, which).map_err(e)?;
            }
            for dir in &dirs {
                changed += q::retry(&store, Some(dir), which).map_err(e)?;
            }
            let nudged = nudge(&index_folder, &store, "retry")?;
            control(
                args,
                json!({"requeued": changed, "notified": nudged}),
                &format!(
                    "retry: {} files back in the queue",
                    formats::number(changed)
                ),
                nudged,
            )
        }
        other => Err(format!(
            "unknown queue command: {other} (list, pause, resume, cancel, retry)"
        )),
    }
}

/// Posts the `queue` nudge when a helper that answers requests is running; its request id.
fn nudge(index_folder: &Path, store: &IndexStore, what: &str) -> Result<Option<i64>, String> {
    if !helper_answers(index_folder)? {
        return Ok(None);
    }
    super::recheck::post_request(store, "queue", Some(what))
        .map(Some)
        .map_err(|e| e.to_string())
}

fn control(args: &Arguments, row: Value, line: &str, nudged: Option<i64>) -> Result<(), String> {
    if args.flag("--json") {
        println!("{}", json_text(args, &row));
        return Ok(());
    }
    println!("{line}");
    if let Some(id) = nudged {
        println!("  the running indexer was told (request #{id})");
    }
    Ok(())
}

fn parse_states(text: &str) -> Result<Vec<QueueState>, String> {
    let mut out = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part {
            "all" => out.extend(QueueState::ALL),
            "pending" | "partial" => out.push(QueueState::Queued),
            "cancelled" => out.push(QueueState::Held),
            other => out.push(QueueState::parse(other).ok_or_else(|| {
                format!(
                    "unknown state: {other} (running, queued, held, failed, skipped, done, all)"
                )
            })?),
        }
    }
    Ok(out)
}

fn list(args: &Arguments, store: &IndexStore, dirs: &[String]) -> Result<(), String> {
    let states = match args.value("--state") {
        Some(text) => parse_states(text)?,
        None => DEFAULT_STATES.to_vec(),
    };
    let limit = args
        .value("-n")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(DEFAULT_LIMIT)
        .max(0);
    let e = |e: digup_core::Error| e.to_string();
    let scopes: Vec<Option<&str>> = if dirs.is_empty() {
        vec![None]
    } else {
        dirs.iter().map(|d| Some(d.as_str())).collect()
    };
    let mut items = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for scope in &scopes {
        // One more than shown, to know whether there are more.
        for item in q::queue_list(store, *scope, &states, Some(limit + 1)).map_err(e)? {
            if seen.insert(item.id) {
                items.push(item);
            }
        }
    }
    let more = items.len() as i64 > limit;
    items.truncate(limit as usize);
    let status =
        q::queue_status(store, if dirs.len() == 1 { scopes[0] } else { None }).map_err(e)?;
    let tally = &status.overall;
    if args.flag("--json") {
        let rows: Vec<Value> = items
            .iter()
            .map(|item| {
                json!({
                    "id": item.id,
                    "path": item.path,
                    "kind": item.kind.as_str(),
                    "size": item.size,
                    "mtime": item.mtime,
                    "state": item.state.as_str(),
                    "detail": item.detail,
                })
            })
            .collect();
        let row = json!({
            "paused": status.paused,
            "running": running_json(store)?,
            "tally": tally_json(tally),
            "items": rows,
            "more": more,
        });
        println!("{}", json_text(args, &row));
        return Ok(());
    }
    let home = std::env::var("HOME").unwrap_or_default();
    println!(
        "queue: {} queued · {} running · {} held · {} failed{}",
        formats::number(tally.queued),
        formats::number(tally.running),
        formats::number(tally.held),
        formats::number(tally.failed),
        if status.paused {
            " (paused: digup queue resume)"
        } else {
            ""
        }
    );
    for item in &items {
        let detail = item
            .detail
            .as_ref()
            .filter(|_| item.state == QueueState::Failed)
            .map(|d| format!("  ({d})"))
            .unwrap_or_default();
        println!(
            "  {} {} {}{}",
            formats::pad(item.state.as_str(), 8),
            formats::pad(item.kind.as_str(), 10),
            formats::tilde(&item.path, &home),
            detail
        );
    }
    if items.is_empty() {
        println!("  (nothing in these states)");
    }
    if more {
        println!("  … more (-n N)");
    }
    Ok(())
}

fn tally_json(tally: &q::Tally) -> Value {
    json!({
        "total": tally.total,
        "queued": tally.queued,
        "running": tally.running,
        "held": tally.held,
        "failed": tally.failed,
        "skipped": tally.skipped,
        "done": tally.done,
        "current": tally.current,
    })
}

/// Whether process `pid` is gone. Linux asks `/proc`; elsewhere the heartbeat's age alone decides
/// (`index_service::is_gone` is crate-private there).
#[cfg(target_os = "linux")]
fn pid_gone(pid: i64) -> bool {
    !Path::new(&format!("/proc/{pid}")).exists()
}

#[cfg(not(target_os = "linux"))]
fn pid_gone(_pid: i64) -> bool {
    false
}

/// The running indexer's heartbeat and its age in seconds; `None` when it is stale (older than
/// `queue::STALE_AFTER`) or its process is gone.
fn running(store: &IndexStore) -> Result<Option<(q::Heartbeat, f64)>, String> {
    let now = q::now();
    let beat = q::heartbeat_read(store, now).map_err(|e| e.to_string())?;
    Ok(beat.filter(|b| !b.pid.is_some_and(pid_gone)).map(|b| {
        let age = (now - b.at).max(0.0);
        (b, age)
    }))
}

/// Whether the app's helper (`index-service`, the one indexer that answers `requests`) is
/// running on this index: its heartbeat is fresh and its process alive. The holder hint
/// (`.digup.writer.owner`) is not proof: a crashed holder leaves it behind (review L6), and a
/// `digup index` run holds the lock but answers nothing (review L5).
pub(crate) fn helper_answers(index_folder: &Path) -> Result<bool, String> {
    if !index_folder.join(digup_core::MAIN_FILE).exists() {
        return Ok(false);
    }
    let main = IndexStore::open(index_folder, digup_core::MAIN_FILE).map_err(|e| e.to_string())?;
    Ok(running(&main)?
        .is_some_and(|(beat, _)| beat.owner == digup_services::index_service::HEARTBEAT_OWNER))
}

fn running_json(store: &IndexStore) -> Result<Value, String> {
    Ok(match running(store)? {
        None => Value::Null,
        Some((beat, age)) => json!({
            "owner": beat.owner,
            "pid": beat.pid,
            "phase": beat.phase,
            "current": beat.current,
            "done": beat.done,
            "total": beat.total,
            "heartbeat_age": (age * 10.0).round() / 10.0,
        }),
    })
}

/// Whether this store is the code index (`code.sqlite`): its roots are the `code = 1` ones.
fn is_code_store(store: &IndexStore) -> bool {
    store
        .file
        .file_name()
        .is_some_and(|name| name == digup_core::CODE_FILE)
}

/// pending, partial (not held), held, failed: the whole index, as the queue sees it.
fn queue_counts(store: &IndexStore) -> digup_core::db::Result<(i64, i64, i64, i64)> {
    let (mut pending, mut partial, mut held, mut failed) = (0, 0, 0, 0);
    store.db.query(
        "SELECT state, EXISTS (SELECT 1 FROM queue_holds h WHERE h.file = files.id), COUNT(*)
         FROM files WHERE state IN ('pending', 'partial', 'failed') GROUP BY 1, 2",
        Vec::<Sql>::new(),
        |row| {
            let n = row.int(2);
            match (row.text(0).as_deref(), row.int(1) != 0) {
                (Some("failed"), _) => failed += n,
                (_, true) => held += n,
                (Some("pending"), false) => pending += n,
                (_, false) => partial += n,
            }
            Ok(())
        },
    )?;
    Ok((pending, partial, held, failed))
}

/// Contents shared by more than one path, and the paths beyond the first of each.
fn copy_counts(store: &IndexStore) -> digup_core::db::Result<(i64, i64)> {
    let mut out = (0, 0);
    store.db.query(
        "SELECT COUNT(*), COALESCE(SUM(n - 1), 0) FROM
            (SELECT COUNT(*) AS n FROM file_contents GROUP BY content HAVING COUNT(*) > 1)",
        Vec::<Sql>::new(),
        |row| {
            out = (row.int(0), row.int(1));
            Ok(())
        },
    )?;
    Ok(out)
}

/// The additive `status --json` keys (§2.6): `paused`, `running`, `queue`, `roots`, `copies`.
/// They read the whole index (a `--in` scope narrows the counts above them, not these).
pub(crate) fn status_keys(store: &IndexStore, row: &mut Map<String, Value>) -> Result<(), String> {
    let e = |e: digup_core::Error| e.to_string();
    let status = q::queue_status(store, None).map_err(e)?;
    row.insert("paused".into(), json!(status.paused));
    row.insert("running".into(), running_json(store)?);
    let (pending, partial, held, failed) = queue_counts(store).map_err(e)?;
    row.insert(
        "queue".into(),
        json!({"pending": pending, "partial": partial, "held": held, "failed": failed}),
    );
    let code = is_code_store(store);
    let records = store.roots().map_err(e)?;
    let roots: Vec<Value> = status
        .roots
        .iter()
        .filter(|root| root.code == code)
        .map(|root| {
            let last_walk = records
                .iter()
                .find(|r| r.path == root.path)
                .and_then(|r| r.last_walk);
            json!({
                "path": root.path,
                "present": Path::new(&root.path).is_dir(),
                "files": root.tally.total,
                "done": root.tally.done,
                "pending": root.tally.queued + root.tally.running,
                "held": root.tally.held,
                "failed": root.tally.failed,
                "last_walk": last_walk,
            })
        })
        .collect();
    row.insert("roots".into(), Value::Array(roots));
    let (contents, extra) = copy_counts(store).map_err(e)?;
    row.insert(
        "copies".into(),
        json!({"contents_with_copies": contents, "extra_paths": extra}),
    );
    Ok(())
}

/// The human lines for the same keys, after `status`'s own block. A line only when it has
/// something to say.
pub(crate) fn print_status_lines(store: &IndexStore, home: &str) -> Result<(), String> {
    let e = |e: digup_core::Error| e.to_string();
    if q::is_paused(store).map_err(e)? {
        println!("paused: indexing waits (digup queue resume)");
    }
    if let Some((beat, age)) = running(store)? {
        let mut line = format!("running: {}", beat.owner);
        if let Some(pid) = beat.pid {
            line.push_str(&format!(" (pid {pid})"));
        }
        if let Some(phase) = &beat.phase {
            line.push_str(&format!(" {phase}"));
        }
        if let (Some(done), Some(total)) = (beat.done, beat.total) {
            line.push_str(&format!(
                " {}/{}",
                formats::number(done),
                formats::number(total)
            ));
        }
        if let Some(current) = &beat.current {
            line.push_str(&format!(", now {}", formats::tilde(current, home)));
        }
        line.push_str(&format!(" · heartbeat {} ago", formats::duration(age)));
        println!("{line}");
    }
    let (pending, partial, held, failed) = queue_counts(store).map_err(e)?;
    if pending + partial + held + failed > 0 {
        println!(
            "queue: {} pending · {} partial · {} held · {} failed",
            formats::number(pending),
            formats::number(partial),
            formats::number(held),
            formats::number(failed)
        );
    }
    let code = is_code_store(store);
    let status = q::queue_status(store, None).map_err(e)?;
    let records = store.roots().map_err(e)?;
    for root in status.roots.iter().filter(|root| root.code == code) {
        let t = &root.tally;
        let mut line = format!(
            "folder: {}  {}/{} done · {} pending · {} failed",
            formats::tilde(&root.path, home),
            formats::number(t.done),
            formats::number(t.total),
            formats::number(t.queued + t.running),
            formats::number(t.failed)
        );
        if t.held > 0 {
            line.push_str(&format!(" · {} held", formats::number(t.held)));
        }
        if let Some(walk) = records
            .iter()
            .find(|r| r.path == root.path)
            .and_then(|r| r.last_walk)
        {
            line.push_str(&format!(
                " · rechecked {} ago",
                formats::duration((q::now() - walk).max(0.0))
            ));
        }
        if !Path::new(&root.path).is_dir() {
            line.push_str(" (missing)");
        }
        println!("{line}");
    }
    let (contents, extra) = copy_counts(store).map_err(e)?;
    if extra > 0 {
        println!(
            "copies: {} paths share the bytes of another ({} contents, read once)",
            formats::number(extra),
            formats::number(contents)
        );
    }
    Ok(())
}
