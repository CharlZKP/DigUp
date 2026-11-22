//! The indexing queue's management layer (`queue.rs`, plan R10): holds (cancel) and retry over
//! `files.state`, the persistent pause flag, per-root progress and the helper's heartbeat — all
//! readable from a second connection (the CLI) with no writer lock, and all short transactions.

use std::collections::{HashMap, HashSet};

use digup_core::index_store::IndexStore;
use digup_core::queue::{self, Heartbeat, QueueState, Retry, STALE_AFTER};
use digup_core::{Candidate, FileKind};
use rusqlite::Connection;

fn cand(path: &str, kind: FileKind, size: i64, mtime: f64) -> Candidate {
    Candidate {
        path: path.to_string(),
        kind,
        size,
        mtime,
        inode: 0,
        device: 0,
    }
}

fn open(dir: &std::path::Path) -> IndexStore {
    IndexStore::open(dir, digup_core::MAIN_FILE).unwrap()
}

fn ids(records: &[digup_core::FileRecord]) -> Vec<i64> {
    records.iter().map(|r| r.id).collect()
}

fn partial_info() -> HashMap<String, String> {
    HashMap::from([
        ("read_to".to_string(), "2".to_string()),
        ("read_end".to_string(), "10".to_string()),
    ])
}

/// Counters and the full-scan oracle agree (the storage test's invariant, held files included).
fn assert_counts_agree(store: &IndexStore) {
    assert_eq!(
        store.pending_count().unwrap(),
        store.full_pending_count().unwrap()
    );
    assert_eq!(
        store.unfinished_count().unwrap(),
        store.full_unfinished_count().unwrap()
    );
}

/// The unfiltered queue SQL as it was before holds existed (index_store.rs `pending`).
fn raw_pending(conn: &Connection) -> Vec<i64> {
    conn.prepare(&format!(
        "SELECT id FROM files WHERE state = 'pending' ORDER BY {}, mtime DESC",
        FileKind::INDEXING_ORDER_SQL
    ))
    .unwrap()
    .query_map([], |r| r.get(0))
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap()
}

#[test]
fn pending_without_holds_is_exactly_the_unfiltered_queue() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path());
    let kinds = [
        FileKind::Video,
        FileKind::Doc,
        FileKind::Screenshot,
        FileKind::Pdf,
        FileKind::Audio,
        FileKind::Image,
        FileKind::Code,
    ];
    let mut all = Vec::new();
    for i in 0..60i64 {
        let kind = kinds[(i * 5 % 7) as usize];
        let id = store
            .insert(&cand(
                &format!("/r/f{i:02}"),
                kind,
                100 + i,
                ((i * 37) % 11) as f64,
            ))
            .unwrap();
        match i % 6 {
            1 => store.finish(id, "done", None, HashMap::new()).unwrap(),
            2 => store
                .finish(id, "failed", Some("x"), HashMap::new())
                .unwrap(),
            3 => store
                .finish(id, "skipped", Some("y"), HashMap::new())
                .unwrap(),
            _ => {}
        }
        all.push(id);
    }
    let conn = Connection::open(&store.file).unwrap();
    let raw = raw_pending(&conn);
    assert!(raw.len() > 20);
    assert_eq!(ids(&store.pending(None, None).unwrap()), raw);
    assert_eq!(
        ids(&store.pending(Some(7), None).unwrap()),
        raw[..7].to_vec()
    );
    let only: HashSet<i64> = all.iter().copied().step_by(2).collect();
    let narrowed: Vec<i64> = raw.iter().copied().filter(|i| only.contains(i)).collect();
    assert_eq!(ids(&store.pending(None, Some(&only)).unwrap()), narrowed);
    let kinds_raw: HashSet<String> = conn
        .prepare("SELECT DISTINCT kind FROM files WHERE state = 'pending'")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let kinds_now: HashSet<String> = store
        .pending_kinds(None)
        .unwrap()
        .iter()
        .map(|k| k.as_str().to_string())
        .collect();
    assert_eq!(kinds_now, kinds_raw);
    assert_eq!(store.pending_count().unwrap(), raw.len() as i64);
    assert_counts_agree(&store);
    // The queue list shows the same order for its queued files.
    let listed: Vec<i64> = queue::queue_list(&store, None, &[QueueState::Queued], None)
        .unwrap()
        .iter()
        .map(|i| i.id)
        .collect();
    assert_eq!(listed, raw);
}

#[test]
fn a_held_file_leaves_the_queue_and_returns_after_retry() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path());
    let a = store
        .insert(&cand("/r/a.png", FileKind::Image, 10, 3.0))
        .unwrap();
    let b = store
        .insert(&cand("/r/b.mp4", FileKind::Video, 20, 2.0))
        .unwrap();
    let c = store
        .insert(&cand("/r/c.pdf", FileKind::Pdf, 30, 1.0))
        .unwrap();
    let before = ids(&store.pending(None, None).unwrap());
    assert_eq!(before, vec![a, c, b]);

    assert_eq!(queue::cancel_files(&store, &[b]).unwrap(), 1);
    assert_eq!(
        queue::cancel_files(&store, &[b]).unwrap(),
        0,
        "already held"
    );
    assert_eq!(ids(&store.pending(None, None).unwrap()), vec![a, c]);
    assert!(!store
        .pending_kinds(None)
        .unwrap()
        .contains(&FileKind::Video));
    assert_eq!(store.pending_count().unwrap(), 2);
    assert_counts_agree(&store);
    assert_eq!(
        queue::state_of(&store, "/r/b.mp4").unwrap(),
        Some(QueueState::Held)
    );
    assert_eq!(
        queue::state_of(&store, "/r/a.png").unwrap(),
        Some(QueueState::Queued)
    );
    assert_eq!(queue::state_of(&store, "/r/none").unwrap(), None);

    // The hold is a row, not a state: the file's own state and the counters are untouched.
    let conn = Connection::open(&store.file).unwrap();
    let state: String = conn
        .query_row("SELECT state FROM files WHERE id = ?", [b], |r| r.get(0))
        .unwrap();
    assert_eq!(state, "pending");

    assert_eq!(queue::retry(&store, None, Retry::Held).unwrap(), 1);
    assert_eq!(ids(&store.pending(None, None).unwrap()), before);
    assert_eq!(store.pending_count().unwrap(), 3);
    assert_counts_agree(&store);
}

#[test]
fn cancel_under_a_root_and_all_hold_pending_and_partial_files() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path());
    let a = store
        .insert(&cand("/r1/a.txt", FileKind::Doc, 1, 1.0))
        .unwrap();
    let long = store
        .insert(&cand("/r1/long.pdf", FileKind::Pdf, 1, 1.0))
        .unwrap();
    store
        .finish(long, "partial", Some("read to page 2"), partial_info())
        .unwrap();
    let done = store
        .insert(&cand("/r1/done.txt", FileKind::Doc, 1, 1.0))
        .unwrap();
    store.finish(done, "done", None, HashMap::new()).unwrap();
    let other = store
        .insert(&cand("/r10/x.txt", FileKind::Doc, 1, 1.0))
        .unwrap();
    let elsewhere = store
        .insert(&cand("/r2/y.txt", FileKind::Doc, 1, 1.0))
        .unwrap();

    assert_eq!(store.unfinished_count().unwrap(), (1, 8));
    // `/r1` is a folder: `/r10` is not under it. Only queued files (pending, partial) are held.
    assert_eq!(queue::cancel_under(&store, "/r1/").unwrap(), 2);
    assert_eq!(
        ids(&store.pending(None, None).unwrap()),
        vec![other, elsewhere]
    );
    assert!(store.unfinished().unwrap().is_empty());
    assert_eq!(store.unfinished_count().unwrap(), (0, 0));
    assert_counts_agree(&store);
    assert_eq!(
        queue::state_of(&store, "/r1/done.txt").unwrap(),
        Some(QueueState::Done)
    );

    assert_eq!(queue::cancel_all(&store).unwrap(), 2);
    assert!(store.pending(None, None).unwrap().is_empty());
    assert_eq!(store.pending_count().unwrap(), 0);
    assert_counts_agree(&store);

    // Retry within one root lifts only that root's holds.
    assert_eq!(queue::retry(&store, Some("/r1"), Retry::Held).unwrap(), 2);
    assert_eq!(ids(&store.pending(None, None).unwrap()), vec![a]);
    assert_eq!(ids(&store.unfinished().unwrap()), vec![long]);
    assert_eq!(store.unfinished_count().unwrap(), (1, 8));
    assert_counts_agree(&store);
    assert_eq!(queue::retry(&store, None, Retry::All).unwrap(), 2);
    assert_eq!(store.pending_count().unwrap(), 3);
}

#[test]
fn retry_failed_requeues_with_detail_cleared() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path());
    let f1 = store
        .insert(&cand("/r1/bad.pdf", FileKind::Pdf, 5, 1.0))
        .unwrap();
    let f2 = store
        .insert(&cand("/r2/bad.pdf", FileKind::Pdf, 5, 1.0))
        .unwrap();
    let ok = store
        .insert(&cand("/r1/ok.pdf", FileKind::Pdf, 5, 1.0))
        .unwrap();
    for id in [f1, f2] {
        store
            .finish(id, "failed", Some("It couldn't be read"), HashMap::new())
            .unwrap();
    }
    store.finish(ok, "done", None, HashMap::new()).unwrap();
    assert_eq!(
        queue::state_of(&store, "/r1/bad.pdf").unwrap(),
        Some(QueueState::Failed)
    );

    assert_eq!(queue::retry(&store, Some("/r1"), Retry::Failed).unwrap(), 1);
    let conn = Connection::open(&store.file).unwrap();
    let row = |id: i64| -> (String, Option<String>) {
        conn.query_row("SELECT state, detail FROM files WHERE id = ?", [id], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap()
    };
    assert_eq!(row(f1), ("pending".to_string(), None));
    assert_eq!(row(f2).0, "failed", "another root's failure stays");
    assert_eq!(row(ok).0, "done", "retry never touches done files");
    assert_eq!(queue::retry(&store, None, Retry::Failed).unwrap(), 1);
    assert_eq!(row(f2), ("pending".to_string(), None));
    let queued: HashSet<i64> = ids(&store.pending(None, None).unwrap())
        .into_iter()
        .collect();
    assert_eq!(queued, HashSet::from([f1, f2]));
    assert_counts_agree(&store);
}

#[test]
fn pause_is_persistent_and_seen_by_another_connection() {
    let dir = tempfile::tempdir().unwrap();
    let a = open(dir.path());
    let b = open(dir.path());
    assert!(!queue::is_paused(&b).unwrap());
    queue::pause(&a).unwrap();
    assert!(queue::is_paused(&b).unwrap());
    drop(a);
    drop(b);
    // A restarted helper opens a fresh connection: still paused.
    let c = open(dir.path());
    assert!(queue::is_paused(&c).unwrap());
    assert!(queue::queue_status(&c, None).unwrap().paused);
    queue::resume(&c).unwrap();
    assert!(!queue::is_paused(&open(dir.path())).unwrap());
}

#[test]
fn a_stale_heartbeat_means_nothing_is_running() {
    let dir = tempfile::tempdir().unwrap();
    let helper = open(dir.path());
    let cli = open(dir.path());
    helper
        .insert(&cand("/r/a.png", FileKind::Image, 10, 1.0))
        .unwrap();
    helper
        .insert(&cand("/r/b.png", FileKind::Image, 30, 1.0))
        .unwrap();
    let mut beat = Heartbeat {
        owner: "index-service".to_string(),
        pid: Some(4242),
        phase: Some("indexing".to_string()),
        current: Some("/r/a.png".to_string()),
        done: Some(0),
        total: Some(2),
        at: queue::now() - (STALE_AFTER + 1.0),
    };
    queue::heartbeat_write(&helper, &beat).unwrap();
    let status = queue::queue_status(&cli, None).unwrap();
    assert_eq!(status.running, None, "11 s old");
    assert_eq!(status.overall.running, 0);
    assert_eq!(status.overall.queued, 2);
    assert_eq!(
        queue::state_of(&cli, "/r/a.png").unwrap(),
        Some(QueueState::Queued)
    );

    beat.at = queue::now();
    queue::heartbeat_write(&helper, &beat).unwrap();
    let status = queue::queue_status(&cli, None).unwrap();
    assert_eq!(status.running.as_ref().map(|h| h.pid), Some(Some(4242)));
    assert_eq!(status.overall.running, 1);
    assert_eq!(status.overall.queued, 1);
    assert_eq!(status.overall.current.as_deref(), Some("/r/a.png"));
    assert_eq!(
        queue::state_of(&cli, "/r/a.png").unwrap(),
        Some(QueueState::Running)
    );
    let list =
        queue::queue_list(&cli, None, &[QueueState::Running, QueueState::Queued], None).unwrap();
    assert_eq!(
        list.iter()
            .map(|i| (i.path.as_str(), i.state))
            .collect::<Vec<_>>(),
        vec![
            ("/r/a.png", QueueState::Running),
            ("/r/b.png", QueueState::Queued)
        ]
    );

    queue::heartbeat_clear(&helper, "index-service").unwrap();
    assert_eq!(queue::heartbeat_read(&cli, queue::now()).unwrap(), None);
}

#[test]
fn nested_roots_count_a_file_once_in_each_and_once_overall() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path());
    store
        .set_roots(&["/r".to_string(), "/r/sub".to_string()], false)
        .unwrap();
    store
        .insert(&cand("/r/a.txt", FileKind::Doc, 100, 1.0))
        .unwrap();
    let b = store
        .insert(&cand("/r/sub/b.txt", FileKind::Doc, 1000, 1.0))
        .unwrap();
    store.finish(b, "done", None, HashMap::new()).unwrap();
    let c = store
        .insert(&cand("/r/sub/c.txt", FileKind::Doc, 10, 1.0))
        .unwrap();
    store
        .finish(c, "failed", Some("z"), HashMap::new())
        .unwrap();
    let d = store
        .insert(&cand("/r/d.txt", FileKind::Doc, 1, 1.0))
        .unwrap();
    queue::cancel_files(&store, &[d]).unwrap();

    let status = queue::queue_status(&store, None).unwrap();
    let overall = &status.overall;
    assert_eq!(
        (
            overall.total,
            overall.queued,
            overall.done,
            overall.failed,
            overall.held
        ),
        (4, 1, 1, 1, 1)
    );
    assert_eq!(overall.finished(), 2);
    assert_eq!((overall.bytes_total, overall.bytes_finished), (1111, 1010));
    let roots: Vec<(&str, i64, i64, i64)> = status
        .roots
        .iter()
        .map(|r| {
            (
                r.path.as_str(),
                r.tally.total,
                r.tally.finished(),
                r.tally.bytes_total,
            )
        })
        .collect();
    assert_eq!(roots, vec![("/r", 4, 2, 1111), ("/r/sub", 2, 2, 1010)]);

    // Scoped to a folder: the overall answer is that folder's, and only roots inside it list.
    let sub = queue::queue_status(&store, Some("/r/sub")).unwrap();
    assert_eq!((sub.overall.total, sub.overall.finished()), (2, 2));
    assert_eq!(
        sub.roots
            .iter()
            .map(|r| r.path.as_str())
            .collect::<Vec<_>>(),
        vec!["/r/sub"]
    );
}

#[test]
fn queue_list_orders_queued_then_held_then_finished() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path());
    let v = store
        .insert(&cand("/r/v.mp4", FileKind::Video, 1, 1.0))
        .unwrap();
    let s = store
        .insert(&cand("/r/s.png", FileKind::Screenshot, 1, 1.0))
        .unwrap();
    let long = store
        .insert(&cand("/r/long.pdf", FileKind::Pdf, 1, 1.0))
        .unwrap();
    store.finish(long, "partial", None, partial_info()).unwrap();
    let h = store
        .insert(&cand("/r/h.doc", FileKind::Doc, 1, 1.0))
        .unwrap();
    let f = store
        .insert(&cand("/r/f.doc", FileKind::Doc, 1, 1.0))
        .unwrap();
    store
        .finish(f, "failed", Some("bad"), HashMap::new())
        .unwrap();
    let k = store
        .insert(&cand("/r/k.doc", FileKind::Doc, 1, 1.0))
        .unwrap();
    store
        .finish(k, "skipped", Some("empty"), HashMap::new())
        .unwrap();
    let d = store
        .insert(&cand("/r/d.doc", FileKind::Doc, 1, 1.0))
        .unwrap();
    store.finish(d, "done", None, HashMap::new()).unwrap();
    queue::cancel_files(&store, &[h]).unwrap();

    let all = queue::queue_list(&store, None, &QueueState::ALL, None).unwrap();
    assert_eq!(
        all.iter().map(|i| (i.id, i.state)).collect::<Vec<_>>(),
        vec![
            (s, QueueState::Queued),
            (v, QueueState::Queued),
            (long, QueueState::Queued),
            (h, QueueState::Held),
            (f, QueueState::Failed),
            (k, QueueState::Skipped),
            (d, QueueState::Done),
        ]
    );
    assert_eq!(all[4].detail.as_deref(), Some("bad"));
    let failed = queue::queue_list(&store, None, &[QueueState::Failed], None).unwrap();
    assert_eq!(failed.iter().map(|i| i.id).collect::<Vec<_>>(), vec![f]);
    let two = queue::queue_list(&store, Some("/r"), &QueueState::ALL, Some(2)).unwrap();
    assert_eq!(two.len(), 2);
    assert!(
        queue::queue_list(&store, Some("/elsewhere"), &QueueState::ALL, None)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn control_writes_and_status_reads_never_wait_on_each_other_under_wal() {
    let dir = tempfile::tempdir().unwrap();
    let helper = open(dir.path());
    for i in 0..5 {
        helper
            .insert(&cand(&format!("/r/{i}.txt"), FileKind::Doc, 1, 1.0))
            .unwrap();
    }
    helper.set_roots(&["/r".to_string()], false).unwrap();

    // A reader mid-snapshot (the CLI printing `queue list`) does not block control writes.
    let reader = Connection::open(&helper.file).unwrap();
    reader.busy_timeout(std::time::Duration::ZERO).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    let seen: i64 = reader
        .query_row("SELECT COUNT(*) FROM queue_holds", [], |r| r.get(0))
        .unwrap();
    assert_eq!(seen, 0);
    let control = open(dir.path());
    control.db.set_busy_timeout_ms(0).unwrap();
    queue::pause(&control).unwrap();
    assert_eq!(queue::cancel_under(&control, "/r").unwrap(), 5);
    queue::heartbeat_write(
        &control,
        &Heartbeat {
            owner: "index-service".to_string(),
            pid: None,
            phase: None,
            current: None,
            done: Some(1),
            total: Some(5),
            at: queue::now(),
        },
    )
    .unwrap();
    let still: i64 = reader
        .query_row("SELECT COUNT(*) FROM queue_holds", [], |r| r.get(0))
        .unwrap();
    assert_eq!(still, 0, "the reader keeps its snapshot");
    reader.execute_batch("COMMIT").unwrap();

    // A writer mid-transaction (the helper finishing a batch) does not block status reads,
    // even with no busy wait at all: readers take no lock.
    let cli = open(dir.path());
    cli.db.set_busy_timeout_ms(0).unwrap();
    let writer = Connection::open(&helper.file).unwrap();
    writer.execute_batch("BEGIN IMMEDIATE").unwrap();
    writer
        .execute(
            "UPDATE files SET state = 'done' WHERE path = '/r/0.txt'",
            [],
        )
        .unwrap();
    assert!(queue::is_paused(&cli).unwrap());
    let status = queue::queue_status(&cli, None).unwrap();
    assert_eq!(status.overall.held, 5);
    assert_eq!(status.roots.len(), 1);
    assert_eq!(status.running.as_ref().and_then(|h| h.total), Some(5));
    assert_eq!(
        queue::queue_list(&cli, None, &QueueState::ALL, None)
            .unwrap()
            .len(),
        5
    );
    writer.execute_batch("COMMIT").unwrap();
    assert_eq!(queue::queue_status(&cli, None).unwrap().overall.done, 1);
}
