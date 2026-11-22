//! Characterization of what `Indexer::sync` + `run` do today when files move, are copied or are
//! touched, with a counting `FakeEmbedder` (shape of `cli_scope.rs`). The move test pins current
//! behaviour and is green. The copy / touch / cross-volume tests state the intended behaviour
//! (zero embeds) and are `#[ignore = "R8"]` until the reconcile rewrite lands: today they embed.
//!
//! Unix-only (inode-keyed move detection, `set_modified`, temp folders).

#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use digup_core::index_store::{IndexStore, MAIN_FILE};
use digup_core::options::IndexOptions;
use digup_runtime::indexer::Indexer;
use digup_runtime::worker::{Embedder, Embedding, WorkerInfo};

const DIM: usize = 768;

/// Counts every `embed_*` call (`calls`) and every text/path sent (`items`).
#[derive(Default)]
struct Counters {
    calls: AtomicUsize,
    items: AtomicUsize,
}

struct FakeEmbedder {
    info: WorkerInfo,
    counters: Arc<Counters>,
}

impl FakeEmbedder {
    fn new(counters: Arc<Counters>) -> Self {
        Self {
            info: WorkerInfo {
                model: "fake-embed".to_string(),
                revision: "port-test-0001".to_string(),
                runtime: "rust-port".to_string(),
                dtype: "f32".to_string(),
                dim: DIM,
                text_only: true,
                load_seconds: Some(0.0),
            },
            counters,
        }
    }

    fn note(&self, n: usize) {
        self.counters.calls.fetch_add(1, Ordering::SeqCst);
        self.counters.items.fetch_add(n, Ordering::SeqCst);
    }
}

impl Embedder for FakeEmbedder {
    fn info(&self) -> &WorkerInfo {
        &self.info
    }

    fn embed_texts(&self, texts: &[String]) -> digup_runtime::Result<Vec<Vec<f32>>> {
        self.note(texts.len());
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
        self.note(paths.len());
        Ok(paths
            .iter()
            .map(|_| Embedding::failed("fake embedder: no media"))
            .collect())
    }

    fn embed_audio(&self, paths: &[String]) -> digup_runtime::Result<Vec<Embedding>> {
        self.note(paths.len());
        Ok(paths
            .iter()
            .map(|_| Embedding::failed("fake embedder: no media"))
            .collect())
    }

    fn close(&mut self) {}
}

struct Fixture {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    index: PathBuf,
    counters: Arc<Counters>,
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
            counters: Arc::new(Counters::default()),
        }
    }

    fn write(&self, rel: &str, body: &str) -> PathBuf {
        let path = self.root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body).unwrap();
        path
    }

    /// One sync + run over the root, like `digup index`.
    fn pass(&self) {
        let store = IndexStore::open(&self.index, MAIN_FILE).expect("open the main store");
        let counters = self.counters.clone();
        let make = move || -> digup_runtime::Result<Box<dyn Embedder>> {
            Ok(Box::new(FakeEmbedder::new(counters.clone())))
        };
        let mut indexer =
            Indexer::new(store, IndexOptions::default(), Box::new(make)).expect("the indexer");
        indexer
            .sync(std::slice::from_ref(&self.root), &mut |_| {})
            .expect("sync");
        indexer
            .run(None, None, &|| false, &mut |_| {})
            .expect("run");
        indexer.finish();
    }

    fn embed_calls(&self) -> usize {
        self.counters.calls.load(Ordering::SeqCst)
    }

    /// path -> sorted segment ids of that file.
    fn segments(&self) -> BTreeMap<String, Vec<i64>> {
        let db = rusqlite::Connection::open(self.index.join(MAIN_FILE)).unwrap();
        let mut stmt = db
            .prepare("SELECT f.path, s.id FROM segments s JOIN files f ON f.id = s.file ORDER BY f.path, s.id")
            .unwrap();
        let mut out: BTreeMap<String, Vec<i64>> = BTreeMap::new();
        for row in stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))
            .unwrap()
        {
            let (path, id) = row.unwrap();
            out.entry(path).or_default().push(id);
        }
        out
    }
}

const BODY: &str =
    "The quarterly maintenance schedule covers boilers, pumps and the cooling tower.\n\
Each item lists an owner, a due date and the spare parts kept on site.\n";

fn only_ids(map: &BTreeMap<String, Vec<i64>>) -> Vec<i64> {
    let mut ids: Vec<i64> = map.values().flatten().copied().collect();
    ids.sort();
    ids
}

/// Pins today's rule (`indexer.rs` sync: same device:inode, old path unseen, same size+mtime):
/// a rename inside the root keeps the segment ids and sends nothing to the embedder.
#[test]
fn a_move_inside_a_root_keeps_segment_ids_and_embeds_nothing() {
    let fx = Fixture::new();
    let from = fx.write("a/plan.txt", BODY);
    fx.pass();
    let calls_after_first = fx.embed_calls();
    assert!(calls_after_first > 0, "the first pass must embed the file");
    let before = fx.segments();
    assert_eq!(before.len(), 1);
    let ids_before = only_ids(&before);
    assert!(!ids_before.is_empty());

    let to = fx.root.join("b/deeper/plan.txt");
    std::fs::create_dir_all(to.parent().unwrap()).unwrap();
    std::fs::rename(&from, &to).unwrap();
    fx.pass();

    assert_eq!(fx.embed_calls(), calls_after_first, "a move must not embed");
    let after = fx.segments();
    assert_eq!(after.len(), 1);
    assert!(
        after.keys().next().unwrap().ends_with("b/deeper/plan.txt"),
        "the row follows the file: {after:?}"
    );
    assert_eq!(only_ids(&after), ids_before, "segment ids survive a move");
}

/// A copy of an indexed file: the bytes are known, so nothing should be embedded again.
#[test]
#[ignore = "R8"]
fn a_copy_is_not_embedded_again() {
    let fx = Fixture::new();
    let src = fx.write("a/plan.txt", BODY);
    fx.pass();
    let first = fx.embed_calls();
    assert!(first > 0);

    std::fs::create_dir_all(fx.root.join("copy")).unwrap();
    std::fs::copy(&src, fx.root.join("copy/plan.txt")).unwrap();
    fx.pass();

    assert_eq!(fx.embed_calls() - first, 0, "a copy must reuse the vectors");
    assert_eq!(fx.segments().len(), 2, "both paths are searchable");
}

/// A touched file (mtime changed, bytes identical) should be recognised by content.
#[test]
#[ignore = "R8"]
fn a_touched_file_is_not_embedded_again() {
    let fx = Fixture::new();
    let path = fx.write("a/plan.txt", BODY);
    fx.pass();
    let first = fx.embed_calls();
    assert!(first > 0);

    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(3600))
        .unwrap();
    drop(file);
    fx.pass();

    assert_eq!(fx.embed_calls() - first, 0, "a touch must not embed");
}

/// A cross-volume move cannot keep its inode: it shows up as copy-then-delete. The content is
/// known, so the new row should reuse the old one's vectors.
#[test]
#[ignore = "R8"]
fn a_cross_volume_move_simulated_as_copy_then_delete_is_reused() {
    let fx = Fixture::new();
    let src = fx.write("a/plan.txt", BODY);
    fx.pass();
    let first = fx.embed_calls();
    assert!(first > 0);

    let dst: &Path = &fx.root.join("elsewhere/plan.txt");
    std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
    std::fs::copy(&src, dst).unwrap();
    std::fs::remove_file(&src).unwrap();
    fx.pass();

    assert_eq!(
        fx.embed_calls() - first,
        0,
        "a copy+delete must reuse the vectors"
    );
    assert_eq!(fx.segments().len(), 1);
}
