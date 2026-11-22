//! `index-service`'s control plane (plan R11, §2.5), run in-process against a temp index with no
//! model: `DIGUP_MODELS` points at an empty folder, so the helper syncs, answers its requests,
//! says it is "waiting" for the model and exits — nothing here can start an embedder.
//!
//! - a second indexer is refused by the writer lock (exit 0, nothing touched);
//! - the roots are stored; the heartbeat is cleared and the lock released on exit;
//! - `requests` rows posted by another connection (the CLI's protocol, `crates/cli/src/recheck.rs`)
//!   are taken and answered: `recheck` with its `RecheckReport`, `queue` as a nudge, an unknown op
//!   as `failed`; a row a dead helper left `running` is taken again.
//!
//! Unix-only: the move is recognised by inode identity.

#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use digup_core::options::IndexOptions;
use digup_core::writer_lock::WriterLock;
use digup_core::{IndexStore, Sql, MAIN_FILE};
use digup_services::index_service::{index_service, IndexServiceConfig};
use serde_json::Value;

/// Every test's process-wide "no model here" (set once, the same value for all).
fn no_models() {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        let empty =
            std::env::temp_dir().join(format!("digup-svc-no-models-{}", std::process::id()));
        std::fs::create_dir_all(&empty).unwrap();
        std::env::set_var("DIGUP_MODELS", &empty);
    });
}

struct Fixture {
    base: PathBuf,
    root: PathBuf,
    index: PathBuf,
}

impl Fixture {
    fn new(name: &str) -> Self {
        no_models();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base =
            std::env::temp_dir().join(format!("digup-svc-{name}-{}-{nanos}", std::process::id()));
        let root = base.join("root");
        let index = base.join("index");
        std::fs::create_dir_all(root.join("sub/deep")).unwrap();
        std::fs::create_dir_all(&index).unwrap();
        for (path, text) in [
            ("alpha.txt", "alpha notes about the garden"),
            ("sub/gamma.txt", "gamma: the subtree's first file"),
            (
                "sub/deep/delta.txt",
                "delta lives two levels down, a bit longer",
            ),
        ] {
            std::fs::write(root.join(path), text).unwrap();
        }
        Fixture { base, root, index }
    }

    fn config(&self) -> IndexServiceConfig {
        let code_options = IndexOptions {
            code: true,
            ..IndexOptions::default()
        };
        IndexServiceConfig {
            index: self.index.clone(),
            roots: vec![self.root.clone()],
            code_roots: Vec::new(),
            options: IndexOptions::default(),
            code_options,
            prune: false,
            backfill: false,
            new_files_limit: 50,
            linger: 0.0,
        }
    }

    fn store(&self) -> IndexStore {
        IndexStore::open(&self.index, MAIN_FILE).expect("the index opens")
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.base);
    }
}

fn post(store: &IndexStore, op: &str, arg: Option<&str>, state: &str) -> i64 {
    store
        .db
        .run(
            "INSERT INTO requests(op, arg, state, created) VALUES(?, ?, ?, ?)",
            vec![
                Sql::Text(op.to_string()),
                Sql::opt_text(arg),
                Sql::Text(state.to_string()),
                Sql::Double(digup_core::queue::now()),
            ],
        )
        .unwrap();
    store.db.last_insert_rowid()
}

/// `(state, result, done)` of request `id`.
fn request(store: &IndexStore, id: i64) -> (String, Option<String>, bool) {
    let mut out = None;
    store
        .db
        .query(
            "SELECT state, result, done FROM requests WHERE id = ?",
            vec![Sql::Int(id)],
            |row| {
                out = Some((
                    row.text(0).unwrap_or_default(),
                    row.text(1),
                    !row.is_null(2),
                ));
                Ok(())
            },
        )
        .unwrap();
    out.expect("the request row")
}

fn count(store: &IndexStore, sql: &str) -> i64 {
    let mut n = -1;
    store
        .db
        .query(sql, [], |row| {
            n = row.int(0);
            Ok(())
        })
        .unwrap();
    n
}

fn standard(path: &Path) -> String {
    digup_core::paths::standardize(&digup_core::paths::to_slashes(&path.to_string_lossy()))
}

#[test]
fn a_second_indexer_is_refused_and_touches_nothing() {
    let fx = Fixture::new("busy");
    let store = fx.store();
    let id = post(&store, "recheck", None, "new");
    let held = WriterLock::try_acquire(&fx.index).expect("the test holds the lock");
    assert_eq!(index_service(fx.config()), 0, "a refused helper exits 0");
    assert_eq!(
        request(&store, id).0,
        "new",
        "the refused helper took no request"
    );
    assert!(store.roots().unwrap().is_empty(), "nor stored its roots");
    assert_eq!(count(&store, "SELECT COUNT(*) FROM files"), 0, "nor synced");
    drop(held);
}

#[test]
fn roots_are_stored_heartbeat_cleared_and_lock_released() {
    let fx = Fixture::new("roots");
    assert_eq!(index_service(fx.config()), 0);
    let store = fx.store();
    let roots: Vec<String> = store.roots().unwrap().into_iter().map(|r| r.path).collect();
    assert_eq!(
        roots,
        vec![standard(&fx.root)],
        "the helper's roots are in the index"
    );
    let walked = store.roots().unwrap()[0].last_walk;
    assert!(walked.is_some(), "the sync stamped the root's walk");
    assert_eq!(
        count(&store, "SELECT COUNT(*) FROM progress"),
        0,
        "heartbeat cleared on exit"
    );
    assert!(
        WriterLock::try_acquire(&fx.index).is_ok(),
        "the lock is released on exit"
    );
}

#[test]
fn requests_from_another_connection_are_answered() {
    let fx = Fixture::new("requests");
    assert_eq!(
        index_service(fx.config()),
        0,
        "first run: the files are known"
    );
    std::fs::rename(fx.root.join("sub"), fx.root.join("moved")).unwrap();

    let store = fx.store();
    let recheck = post(&store, "recheck", None, "new");
    let nudge = post(&store, "queue", Some("pause"), "new");
    let bogus = post(&store, "frobnicate", None, "new");
    let orphan = post(&store, "recheck", None, "running"); // a dead helper's
    assert_eq!(index_service(fx.config()), 0);

    let (state, result, done) = request(&store, recheck);
    assert_eq!(state, "done", "recheck answered");
    assert!(done, "with its done time");
    let report: Value = serde_json::from_str(&result.expect("a result")).unwrap();
    assert_eq!(
        report["moved"], 2,
        "the moved subtree, as the RecheckReport says: {report}"
    );
    assert_eq!(report["copied"], 0, "{report}");
    assert_eq!(report["added"], 0, "nothing was re-added: {report}");

    let (state, _, _) = request(&store, nudge);
    assert_eq!(state, "done", "the queue nudge is acknowledged");
    assert!(
        !digup_core::queue::is_paused(&store).unwrap(),
        "a nudge is never replayed as the action it names"
    );
    assert_eq!(request(&store, bogus).0, "failed", "an unknown op fails");
    assert_eq!(
        request(&store, orphan).0,
        "done",
        "a dead helper's request is taken again"
    );

    let report_kept = store.roots().unwrap()[0].last_report.clone();
    let kept: Value = serde_json::from_str(&report_kept.expect("last_report")).unwrap();
    assert!(
        kept.get("moved").is_some(),
        "the root keeps its last report: {kept}"
    );
}

#[test]
fn the_walk_options_are_stored_beside_the_roots() {
    use digup_services::index_service::stored_walk_options;
    let fx = Fixture::new("walk-options");
    let mut config = fx.config();
    config.options.include_datasets = true;
    config.options.excluded_folders = vec![fx.root.join("sub").to_string_lossy().into_owned()];
    config.options.excluded_extensions = IndexOptions::extensions("heic, txt");
    assert_eq!(index_service(config), 0);
    let stored = stored_walk_options(&fx.store())
        .unwrap()
        .expect("the helper stored how it walks");
    assert!(stored.include_datasets);
    assert!(!stored.include_code);
    assert_eq!(
        stored.excluded_folders,
        vec![fx.root.join("sub").to_string_lossy().into_owned()]
    );
    assert_eq!(stored.excluded_extensions, vec!["heic", "txt"]);
    let mut back = IndexOptions::default();
    stored.apply(&mut back);
    assert!(back.include_datasets && back.excluded_extensions.contains("txt"));
}

/// Review L5: a request left `running` by a helper that died is taken again once; left
/// `running` again (it killed a second helper), it fails instead of killing every next one.
#[test]
fn a_request_that_killed_two_helpers_is_failed_not_retried() {
    use digup_services::index_service::RETAKEN;
    let fx = Fixture::new("orphan-twice");
    let store = fx.store();
    let id = post(&store, "recheck", None, "running");
    store
        .db
        .run(
            "UPDATE requests SET result = ? WHERE id = ?",
            vec![Sql::Text(RETAKEN.to_string()), Sql::Int(id)],
        )
        .unwrap();
    assert_eq!(index_service(fx.config()), 0);
    let (state, result, done) = request(&store, id);
    assert_eq!(state, "failed", "{result:?}");
    assert!(done);
    assert!(result.unwrap_or_default().contains("stopped twice"));
}
