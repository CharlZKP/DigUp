//! Content hashes (plan-rust.md R9): an indexed file is linked to the SHA-256 of the bytes its
//! preparation read — not of a second read after the model is done with it — and an index made
//! before the content tables (rows with no `file_contents`) gets its hashes from
//! `Indexer::hash_backfill`, which reads files and never starts the model.
//!
//! Unix-only (temp folders, `set_modified`). Online-only placeholders can't be made on Linux;
//! the backfill takes the crawler's `dataless` flag and never opens such a file
//! (`content_hash::full` refuses it, `crates/core/tests/content_hash.rs`).

#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use digup_core::content_hash::{self, FullHash};
use digup_core::crawler::file_info;
use digup_core::index_store::{IndexStore, MAIN_FILE};
use digup_core::options::IndexOptions;
use digup_runtime::indexer::Indexer;
use digup_runtime::worker::{Embedder, Embedding, WorkerInfo};

const DIM: usize = 768;

fn info() -> WorkerInfo {
    WorkerInfo {
        model: "fake-embed".to_string(),
        revision: "port-test-0001".to_string(),
        runtime: "rust-port".to_string(),
        dtype: "f32".to_string(),
        dim: DIM,
        text_only: true,
        load_seconds: Some(0.0),
    }
}

/// Counts its calls; when `remove` names a file, deletes it the first time it embeds (the file
/// is gone by the time the model is done with it).
struct FakeEmbedder {
    info: WorkerInfo,
    calls: Arc<AtomicUsize>,
    remove: Arc<Mutex<Option<PathBuf>>>,
}

impl Embedder for FakeEmbedder {
    fn info(&self) -> &WorkerInfo {
        &self.info
    }

    fn embed_texts(&self, texts: &[String]) -> digup_runtime::Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(path) = self.remove.lock().unwrap().take() {
            std::fs::remove_file(path).unwrap();
        }
        let mut v = vec![0.0f32; DIM];
        v[0] = 0.6;
        v[1] = 0.8;
        Ok(texts.iter().map(|_| v.clone()).collect())
    }

    fn embed_images(
        &self,
        paths: &[String],
        _budget: i32,
    ) -> digup_runtime::Result<Vec<Embedding>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(paths
            .iter()
            .map(|_| Embedding::failed("no media"))
            .collect())
    }

    fn embed_audio(&self, paths: &[String]) -> digup_runtime::Result<Vec<Embedding>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(paths
            .iter()
            .map(|_| Embedding::failed("no media"))
            .collect())
    }

    fn close(&mut self) {}
}

struct Fixture {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    index: PathBuf,
    calls: Arc<AtomicUsize>,
    remove: Arc<Mutex<Option<PathBuf>>>,
}

impl Fixture {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("root");
        let index = tmp.path().join("index");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&index).unwrap();
        Self {
            _tmp: tmp,
            root,
            index,
            calls: Arc::new(AtomicUsize::new(0)),
            remove: Arc::new(Mutex::new(None)),
        }
    }

    fn write(&self, rel: &str, body: &str) -> PathBuf {
        let path = self.root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body).unwrap();
        path
    }

    /// An indexer whose model is the counting fake.
    fn indexer(&self) -> Indexer {
        let store = IndexStore::open(&self.index, MAIN_FILE).expect("open the main store");
        let (calls, remove) = (self.calls.clone(), self.remove.clone());
        let make = move || -> digup_runtime::Result<Box<dyn Embedder>> {
            Ok(Box::new(FakeEmbedder {
                info: info(),
                calls: calls.clone(),
                remove: remove.clone(),
            }))
        };
        Indexer::new(store, IndexOptions::default(), Box::new(make)).expect("the indexer")
    }

    /// One sync + run over the root, like `digup index`.
    fn pass(&self) {
        let mut indexer = self.indexer();
        indexer
            .sync(std::slice::from_ref(&self.root), &mut |_| {})
            .expect("sync");
        indexer
            .run(None, None, &|| false, &mut |_| {})
            .expect("run");
        indexer.finish();
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn db(&self) -> rusqlite::Connection {
        rusqlite::Connection::open(self.index.join(MAIN_FILE)).unwrap()
    }

    fn id_of(&self, path: &Path) -> i64 {
        self.db()
            .query_row(
                "SELECT id FROM files WHERE path = ?",
                [path.to_string_lossy().to_string()],
                |r| r.get(0),
            )
            .unwrap()
    }

    /// The full hash `file`'s row is linked to, if any.
    fn linked(&self, path: &Path) -> Option<String> {
        let store = IndexStore::open(&self.index, MAIN_FILE).unwrap();
        store
            .content_of(self.id_of(path))
            .unwrap()
            .and_then(|c| c.hash)
    }
}

fn full(path: &Path) -> String {
    let info = file_info(&path.to_string_lossy()).unwrap();
    match content_hash::full(&path.to_string_lossy(), &info).unwrap() {
        FullHash::Hash(hash) => hash,
        other => panic!("{other:?}"),
    }
}

const BODY: &str =
    "The quarterly maintenance schedule covers boilers, pumps and the cooling tower.\n\
Each item lists an owner, a due date and the spare parts kept on site.\n";

fn body(i: usize) -> String {
    format!("{BODY}item {i:05}\n")
}

/// An indexed file is linked to the full hash of its bytes.
#[test]
fn an_indexed_file_is_linked_to_its_full_hash() {
    let fx = Fixture::new();
    let a = fx.write("a.txt", &body(1));
    let expected = full(&a);
    fx.pass();
    assert_eq!(fx.linked(&a), Some(expected));
}

/// The hash comes from the read that prepared the file for the model, not from reading it again
/// once the model is done: a file removed while it is embedded still gets the hash of the bytes
/// that were embedded (a second read after embedding finds nothing).
#[test]
fn the_hash_is_taken_while_preparing_not_after_embedding() {
    let fx = Fixture::new();
    let a = fx.write("a.txt", &body(1));
    let expected = full(&a);
    *fx.remove.lock().unwrap() = Some(a.clone());
    fx.pass();
    assert!(
        !a.exists(),
        "the fake model removed the file while embedding"
    );
    assert!(fx.calls() > 0);
    assert_eq!(fx.linked(&a), Some(expected));
}

/// Drops every content link: what an index built before the content tables looks like.
fn forget_hashes(fx: &Fixture) {
    let db = fx.db();
    db.execute_batch("DELETE FROM file_contents; DELETE FROM contents;")
        .unwrap();
}

/// An indexer whose model must never start: the backfill reads files only.
fn no_model(fx: &Fixture) -> (Indexer, Arc<AtomicUsize>) {
    let store = IndexStore::open(&fx.index, MAIN_FILE).unwrap();
    let asked = Arc::new(AtomicUsize::new(0));
    let counter = asked.clone();
    let make = move || -> digup_runtime::Result<Box<dyn Embedder>> {
        counter.fetch_add(1, Ordering::SeqCst);
        Err(digup_runtime::Error::worker("no model here"))
    };
    (
        Indexer::new(store, IndexOptions::default(), Box::new(make)).unwrap(),
        asked,
    )
}

#[test]
fn backfill_hashes_rows_without_content_and_never_starts_the_model() {
    let fx = Fixture::new();
    let files: Vec<PathBuf> = (0..3)
        .map(|i| fx.write(&format!("d{i}/f{i}.txt"), &body(i)))
        .collect();
    fx.pass();
    forget_hashes(&fx);
    for file in &files {
        assert_eq!(fx.linked(file), None);
    }
    let (mut indexer, asked) = no_model(&fx);
    let done = indexer.hash_backfill(None, &|| false).expect("backfill");
    assert_eq!((done.hashed, done.skipped, done.finished), (3, 0, true));
    for file in &files {
        assert_eq!(fx.linked(file), Some(full(file)));
    }
    // Nothing left: a second pass reads nothing.
    let again = indexer.hash_backfill(None, &|| false).unwrap();
    assert_eq!((again.hashed, again.skipped, again.finished), (0, 0, true));
    indexer.finish();
    assert_eq!(asked.load(Ordering::SeqCst), 0, "the model was asked for");
}

/// Missing files and files whose stat no longer matches their row (the next sync re-queues
/// them) are skipped, not read; the rest are hashed.
#[test]
fn backfill_skips_missing_and_changed_files() {
    let fx = Fixture::new();
    let kept = fx.write("kept.txt", &body(1));
    let gone = fx.write("gone.txt", &body(2));
    let edited = fx.write("edited.txt", &body(3));
    fx.pass();
    forget_hashes(&fx);
    std::fs::remove_file(&gone).unwrap();
    std::fs::write(&edited, format!("{}more\n", body(3))).unwrap();
    let (mut indexer, asked) = no_model(&fx);
    let done = indexer.hash_backfill(None, &|| false).unwrap();
    assert_eq!((done.hashed, done.skipped, done.finished), (1, 2, true));
    assert_eq!(fx.linked(&kept), Some(full(&kept)));
    assert_eq!(fx.linked(&gone), None);
    assert_eq!(fx.linked(&edited), None);
    indexer.finish();
    assert_eq!(asked.load(Ordering::SeqCst), 0);
}

/// `limit` and `should_stop` bound a pass; the next pass goes on where it stopped.
#[test]
fn backfill_is_bounded_and_resumes() {
    let fx = Fixture::new();
    let files: Vec<PathBuf> = (0..5)
        .map(|i| fx.write(&format!("f{i}.txt"), &body(i)))
        .collect();
    fx.pass();
    forget_hashes(&fx);
    let (mut indexer, _) = no_model(&fx);
    let stopped = indexer.hash_backfill(None, &|| true).unwrap();
    assert_eq!((stopped.hashed, stopped.finished), (0, false));
    let first = indexer.hash_backfill(Some(2), &|| false).unwrap();
    assert_eq!((first.hashed, first.finished), (2, false));
    indexer.finish();
    // A new process (a new indexer) picks up the rows still without a hash.
    let (mut indexer, _) = no_model(&fx);
    let rest = indexer.hash_backfill(None, &|| false).unwrap();
    assert_eq!((rest.hashed, rest.finished), (3, true));
    indexer.finish();
    for file in &files {
        assert_eq!(fx.linked(file), Some(full(file)));
    }
}
