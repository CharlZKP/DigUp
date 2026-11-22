//! `digup recheck`, `digup queue` and `status`'s queue keys, measured against the binary this
//! package builds (plan R12, goals 3 and 6). Model-free: `DIGUP_MODELS` points at an empty
//! folder, so any verb that tried to start the model would fail. "Indexed" is simulated through
//! `digup_core` (`IndexStore::finish` → `done`), the state a real `digup index` leaves.
//!
//! Unix-only: moves are recognised by inode identity, which the Windows build fills from the file
//! index (R1) but this suite cannot exercise there.

#![cfg(unix)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use digup_core::writer_lock::WriterLock;
use digup_core::{IndexStore, MAIN_FILE};
use serde_json::Value;

struct Fixture {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    index: PathBuf,
    models: PathBuf,
}

impl Fixture {
    /// A tree of 5 text files, 3 of them in a 3-level subtree `sub/`.
    fn new() -> Self {
        let tmp = tempfile::tempdir().expect("a work folder");
        let root = tmp.path().join("root");
        let index = tmp.path().join("index");
        let models = tmp.path().join("no-models");
        std::fs::create_dir_all(root.join("sub/deep/deeper")).unwrap();
        std::fs::create_dir_all(&models).unwrap();
        for (path, text) in [
            ("alpha.txt", "alpha notes about the garden"),
            ("beta.txt", "beta, a longer note about the kitchen sink"),
            ("sub/gamma.txt", "gamma: the subtree's first file"),
            (
                "sub/deep/delta.txt",
                "delta lives two levels down, a bit longer",
            ),
            (
                "sub/deep/deeper/epsilon.txt",
                "epsilon is three levels deep and longer than all the others",
            ),
        ] {
            std::fs::write(root.join(path), text).unwrap();
        }
        Fixture {
            _tmp: tmp,
            root,
            index,
            models,
        }
    }

    fn digup(&self, args: &[&str]) -> (i32, String, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_digup"))
            .args(args)
            .arg("--index")
            .arg(&self.index)
            .env("DIGUP_MODELS", &self.models)
            .env_remove("DIGUP_JSON_ASCII")
            .output()
            .expect("the digup binary runs (CARGO_BIN_EXE_digup)");
        (
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    }

    fn json(&self, args: &[&str]) -> Value {
        let (exit, out, err) = self.digup(args);
        assert_eq!(exit, 0, "digup {args:?}: {out}{err}");
        serde_json::from_str(&out).unwrap_or_else(|e| panic!("digup {args:?} JSON ({e}): {out}"))
    }

    fn recheck(&self) -> Value {
        let root = self.root.to_string_lossy().into_owned();
        self.json(&["recheck", &root, "--json"])
    }

    fn db(&self) -> rusqlite::Connection {
        rusqlite::Connection::open(self.index.join(MAIN_FILE)).expect("the index opens")
    }

    fn pending_paths(&self) -> Vec<String> {
        let db = self.db();
        let mut stmt = db
            .prepare("SELECT path FROM files WHERE state IN ('pending', 'partial') ORDER BY path")
            .unwrap();
        stmt.query_map([], |row| row.get::<_, String>(0))
            .unwrap()
            .map(Result::unwrap)
            .collect()
    }

    /// Every pending file marked done, as an index run would leave them.
    fn mark_indexed(&self) {
        let ids: Vec<i64> = {
            let db = self.db();
            let mut stmt = db
                .prepare("SELECT id FROM files WHERE state = 'pending'")
                .unwrap();
            stmt.query_map([], |row| row.get::<_, i64>(0))
                .unwrap()
                .map(Result::unwrap)
                .collect()
        };
        let store = IndexStore::open(&self.index, MAIN_FILE).unwrap();
        for id in ids {
            store.finish(id, "done", None, HashMap::new()).unwrap();
        }
    }

    /// A fresh heartbeat of the app's helper (`index-service`), as a running one writes it.
    fn helper_heartbeat(&self) {
        let store = IndexStore::open(&self.index, MAIN_FILE).unwrap();
        digup_core::queue::heartbeat_write(
            &store,
            &digup_core::queue::Heartbeat {
                owner: "index-service".to_string(),
                pid: Some(std::process::id() as i64),
                phase: Some("waiting".to_string()),
                current: None,
                done: None,
                total: None,
                at: digup_core::queue::now(),
            },
        )
        .unwrap();
    }

    fn requests(&self) -> i64 {
        self.db()
            .query_row("SELECT COUNT(*) FROM requests", [], |row| row.get(0))
            .unwrap()
    }

    /// The tree rechecked once and indexed.
    fn indexed() -> Self {
        let fixture = Fixture::new();
        let first = fixture.recheck();
        assert_eq!(first["added"], 5, "first recheck: {first}");
        assert_eq!(first["queued"], 5, "first recheck: {first}");
        fixture.mark_indexed();
        assert!(fixture.pending_paths().is_empty());
        fixture
    }
}

fn path_of(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

#[test]
fn recheck_adds_without_the_model() {
    let fixture = Fixture::new();
    let report = fixture.recheck();
    assert_eq!(report["added"], 5, "{report}");
    assert_eq!(report["queued"], 5, "{report}");
    assert_eq!(report["moved"], 0, "{report}");
    assert_eq!(report["ran"], "here", "{report}");
    assert_eq!(fixture.pending_paths().len(), 5);
    // The folder became a root: a bare `digup recheck` uses it.
    let again = fixture.json(&["recheck", "--json"]);
    assert_eq!(again["unchanged"], 5, "{again}");
    assert_eq!(again["added"], 0, "{again}");
}

#[test]
fn moving_a_subtree_is_moved_and_queues_nothing() {
    let fixture = Fixture::indexed();
    std::fs::rename(fixture.root.join("sub"), fixture.root.join("renamed")).unwrap();
    let report = fixture.recheck();
    assert_eq!(report["moved"], 3, "{report}");
    assert_eq!(report["queued"], 0, "{report}");
    assert_eq!(report["added"], 0, "{report}");
    assert_eq!(report["removed"], 0, "{report}");
    assert_eq!(report["unchanged"], 2, "{report}");
    assert!(
        fixture.pending_paths().is_empty(),
        "{:?}",
        fixture.pending_paths()
    );
}

#[test]
fn copying_a_file_is_copied_with_no_queue_entry() {
    let fixture = Fixture::indexed();
    std::fs::copy(
        fixture.root.join("beta.txt"),
        fixture.root.join("sub/beta copy.txt"),
    )
    .unwrap();
    let report = fixture.recheck();
    assert_eq!(report["copied"], 1, "{report}");
    assert_eq!(report["queued"], 0, "{report}");
    assert_eq!(report["added"], 0, "{report}");
    assert!(
        fixture.pending_paths().is_empty(),
        "{:?}",
        fixture.pending_paths()
    );
}

#[test]
fn editing_a_file_is_modified_and_queues_exactly_it() {
    let fixture = Fixture::indexed();
    let edited = fixture.root.join("sub/deep/delta.txt");
    std::fs::write(&edited, "delta was rewritten with quite different words").unwrap();
    let report = fixture.recheck();
    assert_eq!(report["modified"], 1, "{report}");
    assert_eq!(report["queued"], 1, "{report}");
    assert_eq!(report["unchanged"], 4, "{report}");
    assert_eq!(fixture.pending_paths(), vec![path_of(&edited)]);
    // The human form names it too.
    std::fs::write(&edited, "delta, rewritten a second time with other words").unwrap();
    let root = fixture.root.to_string_lossy().into_owned();
    let (exit, out, err) = fixture.digup(&["recheck", &root, "--list", "5"]);
    assert_eq!(exit, 0, "{out}{err}");
    assert!(out.contains("1 changed"), "{out}");
    assert!(out.contains("delta.txt"), "{out}");
}

#[test]
fn with_the_writer_lock_held_recheck_posts_a_request() {
    let fixture = Fixture::indexed();
    let lock = WriterLock::try_acquire(&fixture.index).expect("the test takes the writer lock");
    fixture.helper_heartbeat();
    std::fs::write(
        fixture.root.join("new.txt"),
        "a file added while the helper runs",
    )
    .unwrap();
    let root = fixture.root.to_string_lossy().into_owned();
    let (exit, out, err) = fixture.digup(&["recheck", &root]);
    assert_eq!(exit, 0, "{out}{err}");
    assert!(out.contains("queued for the running indexer"), "{out}{err}");
    let (op, state): (String, String) = fixture
        .db()
        .query_row(
            "SELECT op, state FROM requests ORDER BY id DESC LIMIT 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .expect("a requests row");
    assert_eq!((op.as_str(), state.as_str()), ("recheck", "new"));
    // Nothing ran here: the new file is not in the index.
    let rows: i64 = fixture
        .db()
        .query_row("SELECT COUNT(*) FROM files", [], |row| row.get(0))
        .unwrap();
    assert_eq!(rows, 5);
    // JSON says the same.
    let report = fixture.json(&["recheck", &root, "--json"]);
    assert_eq!(report["ran"], "queued", "{report}");
    assert!(report["request"].as_i64().is_some(), "{report}");
    // `digup index` refuses while another writer holds the index.
    let (exit, out, err) = fixture.digup(&["index", &root]);
    assert_eq!(exit, 1, "{out}{err}");
    assert!(err.contains("another DigUp indexer is running"), "{err}");
    drop(lock);
    // Free again: it runs here.
    let report = fixture.recheck();
    assert_eq!(report["ran"], "here", "{report}");
    assert_eq!(report["added"], 1, "{report}");
}

#[test]
fn queue_pause_shows_in_status_and_resume_clears_it() {
    let fixture = Fixture::indexed();
    let status = fixture.json(&["status", "--json"]);
    assert_eq!(status["paused"], false, "{status}");
    assert_eq!(status["running"], Value::Null, "{status}");
    assert_eq!(
        status["roots"][0]["path"],
        path_of(&fixture.root),
        "{status}"
    );
    assert_eq!(status["roots"][0]["files"], 5, "{status}");
    assert_eq!(status["roots"][0]["present"], true, "{status}");
    let (exit, out, err) = fixture.digup(&["queue", "pause"]);
    assert_eq!(exit, 0, "{out}{err}");
    let status = fixture.json(&["status", "--json"]);
    assert_eq!(status["paused"], true, "{status}");
    let (_, text, _) = fixture.digup(&["status"]);
    assert!(text.contains("paused"), "{text}");
    let (exit, out, err) = fixture.digup(&["queue", "resume"]);
    assert_eq!(exit, 0, "{out}{err}");
    assert_eq!(fixture.json(&["status", "--json"])["paused"], false);
}

#[test]
fn queue_cancel_holds_and_retry_gives_back() {
    let fixture = Fixture::new();
    fixture.recheck(); // 5 pending
    let sub = path_of(&fixture.root.join("sub"));
    let (exit, out, err) = fixture.digup(&["queue", "cancel", "--in", &sub]);
    assert_eq!(exit, 0, "{out}{err}");
    let list = fixture.json(&["queue", "list", "--json"]);
    let items = list["items"].as_array().expect("items");
    let held: Vec<&Value> = items.iter().filter(|i| i["state"] == "held").collect();
    let queued: Vec<&Value> = items.iter().filter(|i| i["state"] == "queued").collect();
    assert_eq!((held.len(), queued.len()), (3, 2), "{list}");
    assert!(held
        .iter()
        .all(|i| i["path"].as_str().unwrap().starts_with(&sub)));
    let status = fixture.json(&["status", "--json"]);
    assert_eq!(status["queue"]["held"], 3, "{status}");
    assert_eq!(status["queue"]["pending"], 2, "{status}");
    let (exit, out, err) = fixture.digup(&["queue", "retry", "--cancelled"]);
    assert_eq!(exit, 0, "{out}{err}");
    let list = fixture.json(&["queue", "--json", "--state", "held"]);
    assert_eq!(list["items"].as_array().unwrap().len(), 0, "{list}");
}

/// Review M1: `--dry-run` never holds a write transaction while it walks and hashes. A large copy
/// makes the dry run hash for a while; meanwhile another connection's `BEGIN IMMEDIATE` (no busy
/// wait) must always succeed.
#[test]
fn a_dry_run_holds_no_write_transaction_while_it_hashes() {
    let fixture = Fixture::new();
    let big = fixture.root.join("big.txt");
    {
        use std::io::Write;
        let mut file = std::fs::File::create(&big).unwrap();
        let block: Vec<u8> = (0..1 << 20)
            .map(|i| b"abcdefghij klmnop\n"[i % 18])
            .collect();
        for _ in 0..8 {
            file.write_all(&block).unwrap();
        }
    }
    let first = fixture.recheck();
    assert_eq!(first["added"], 6, "{first}");
    fixture.mark_indexed();
    std::fs::copy(&big, fixture.root.join("big copy.txt")).unwrap();
    let root = fixture.root.to_string_lossy().into_owned();
    let mut child = Command::new(env!("CARGO_BIN_EXE_digup"))
        .args(["recheck", &root, "--dry-run", "--json"])
        .arg("--index")
        .arg(&fixture.index)
        .env("DIGUP_MODELS", &fixture.models)
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("the digup binary runs");
    let db = fixture.db();
    db.busy_timeout(std::time::Duration::ZERO).unwrap();
    let mut probes = 0;
    let mut busy = 0;
    while child.try_wait().unwrap().is_none() {
        probes += 1;
        match db.execute_batch("BEGIN IMMEDIATE") {
            Ok(()) => db.execute_batch("ROLLBACK").unwrap(),
            Err(_) => busy += 1,
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["copied"], 1, "{report}");
    assert_eq!(report["dry_run"], true, "{report}");
    assert_eq!(busy, 0, "a writer was locked out {busy} of {probes} probes");
    // Nothing written: the copy is still unknown.
    let rows: i64 = fixture
        .db()
        .query_row("SELECT COUNT(*) FROM files", [], |row| row.get(0))
        .unwrap();
    assert_eq!(rows, 6);
}

/// Review M5: a recheck of one folder inside the index's roots still sees moves into it from
/// elsewhere in the roots — moved, not added and re-embedded.
#[test]
fn rechecking_a_subfolder_keeps_a_move_into_it() {
    let fixture = Fixture::indexed();
    std::fs::create_dir_all(fixture.root.join("archive")).unwrap();
    std::fs::rename(fixture.root.join("sub"), fixture.root.join("archive/sub")).unwrap();
    let archive = fixture.root.join("archive").to_string_lossy().into_owned();
    let report = fixture.json(&["recheck", &archive, "--json"]);
    assert_eq!(report["moved"], 3, "{report}");
    assert_eq!(report["added"], 0, "{report}");
    assert_eq!(report["removed"], 0, "{report}");
    assert_eq!(report["queued"], 0, "{report}");
    assert!(
        fixture.pending_paths().is_empty(),
        "{:?}",
        fixture.pending_paths()
    );
    let again = fixture.recheck();
    assert_eq!(again["unchanged"], 5, "{again}");
}

/// Review L4: the pause is global to the helper (either index's `meta.paused` pauses it), so a
/// plain `queue resume` clears it on the code index too.
#[test]
fn resume_clears_a_pause_made_on_the_code_index() {
    let fixture = Fixture::indexed();
    let (exit, out, err) = fixture.digup(&["queue", "pause", "--code"]);
    assert_eq!(exit, 0, "{out}{err}");
    let code = IndexStore::open(&fixture.index, digup_core::CODE_FILE).unwrap();
    assert!(digup_core::queue::is_paused(&code).unwrap());
    let (exit, out, err) = fixture.digup(&["queue", "resume"]);
    assert_eq!(exit, 0, "{out}{err}");
    assert!(
        !digup_core::queue::is_paused(&code).unwrap(),
        "the code index is still paused, so the helper is"
    );
}

/// Review L5: a lock held by something that answers no requests (a `digup index` run: no
/// helper heartbeat) gets no request row that nobody will take; recheck says so instead.
#[test]
fn a_lock_held_without_a_helper_heartbeat_is_refused_not_queued() {
    let fixture = Fixture::indexed();
    let lock = WriterLock::try_acquire(&fixture.index).expect("the test takes the writer lock");
    let root = fixture.root.to_string_lossy().into_owned();
    let (exit, out, err) = fixture.digup(&["recheck", &root]);
    assert_eq!(exit, 1, "{out}{err}");
    assert!(err.contains("try again"), "{err}");
    assert_eq!(fixture.requests(), 0, "no request left for nobody");
    drop(lock);
}

/// Review L6: a holder hint left by a crashed indexer is not a running one: `queue` posts no
/// nudge row then.
#[test]
fn a_stale_holder_hint_gets_no_nudge() {
    let fixture = Fixture::indexed();
    std::fs::write(
        fixture.index.join(digup_core::writer_lock::OWNER_NAME),
        "999999999\n",
    )
    .unwrap();
    let report = fixture.json(&["queue", "pause", "--json"]);
    assert_eq!(report["notified"], Value::Null, "{report}");
    assert_eq!(fixture.requests(), 0);
    fixture.helper_heartbeat();
    let report = fixture.json(&["queue", "resume", "--json"]);
    assert!(report["notified"].as_i64().is_some(), "{report}");
}
