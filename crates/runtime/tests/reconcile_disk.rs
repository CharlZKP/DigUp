//! `Indexer::sync` applying the reconciler (`digup_core::reconcile`) on real files with a counting
//! `FakeEmbedder` (shape of `sync_characterization.rs`): moves of whole trees, copies, touches,
//! cross-volume moves and edits, and what each costs the model (nothing, unless bytes changed).
//!
//! Unix-only (inode identity, `set_modified`, hard links, temp folders). Online-only placeholders
//! (rule 15) can't be made on Linux; `crates/core/tests/reconcile.rs` covers that rule.

#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use digup_core::crawler::{file_info, CrawlReport};
use digup_core::index_store::{IndexStore, MAIN_FILE};
use digup_core::options::IndexOptions;
use digup_runtime::indexer::{Indexer, SyncSummary};
use digup_runtime::worker::{Embedder, Embedding, WorkerInfo};

const DIM: usize = 768;

#[derive(Default)]
struct Counters {
    calls: AtomicUsize,
}

struct FakeEmbedder {
    info: WorkerInfo,
    counters: Arc<Counters>,
}

impl Embedder for FakeEmbedder {
    fn info(&self) -> &WorkerInfo {
        &self.info
    }

    fn embed_texts(&self, texts: &[String]) -> digup_runtime::Result<Vec<Vec<f32>>> {
        self.counters.calls.fetch_add(1, Ordering::SeqCst);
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
        self.counters.calls.fetch_add(1, Ordering::SeqCst);
        Ok(paths
            .iter()
            .map(|_| Embedding::failed("no media"))
            .collect())
    }

    fn embed_audio(&self, paths: &[String]) -> digup_runtime::Result<Vec<Embedding>> {
        self.counters.calls.fetch_add(1, Ordering::SeqCst);
        Ok(paths
            .iter()
            .map(|_| Embedding::failed("no media"))
            .collect())
    }

    fn close(&mut self) {}
}

struct Fixture {
    tmp: tempfile::TempDir,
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
            tmp,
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

    /// One sync + run over the root, like `digup index`; the sync's summary.
    fn pass(&self) -> SyncSummary {
        let mut indexer = self.indexer();
        let summary = indexer
            .sync(std::slice::from_ref(&self.root), &mut |_| {})
            .expect("sync");
        indexer
            .run(None, None, &|| false, &mut |_| {})
            .expect("run");
        indexer.finish();
        summary
    }

    fn indexer(&self) -> Indexer {
        let store = IndexStore::open(&self.index, MAIN_FILE).expect("open the main store");
        let counters = self.counters.clone();
        let make = move || -> digup_runtime::Result<Box<dyn Embedder>> {
            Ok(Box::new(FakeEmbedder {
                info: WorkerInfo {
                    model: "fake-embed".to_string(),
                    revision: "port-test-0001".to_string(),
                    runtime: "rust-port".to_string(),
                    dtype: "f32".to_string(),
                    dim: DIM,
                    text_only: true,
                    load_seconds: Some(0.0),
                },
                counters: counters.clone(),
            }))
        };
        Indexer::new(store, IndexOptions::default(), Box::new(make)).expect("the indexer")
    }

    /// A crawl of the root that finds the files at `rels` as online-only placeholders (what a
    /// OneDrive "Free up space" leaves) and every other file as it is on disk.
    fn crawl_with_placeholders(&self, rels: &[&str]) -> CrawlReport {
        let mut crawl = digup_core::crawler::crawl(
            std::slice::from_ref(&self.root),
            &IndexOptions::default(),
            &mut |_| {},
        );
        let cloud: Vec<String> = rels
            .iter()
            .map(|rel| self.root.join(rel).to_string_lossy().to_string())
            .collect();
        crawl.candidates.retain(|c| !cloud.contains(&c.path));
        for path in cloud {
            let info = file_info(&path).expect("the placeholder's stat");
            crawl.dataless.push((path, info.size, info.mtime));
        }
        crawl
    }

    fn calls(&self) -> usize {
        self.counters.calls.load(Ordering::SeqCst)
    }

    fn db(&self) -> rusqlite::Connection {
        rusqlite::Connection::open(self.index.join(MAIN_FILE)).unwrap()
    }

    /// path (relative to the root) -> sorted segment ids of that file.
    fn segments(&self) -> BTreeMap<String, Vec<i64>> {
        let db = self.db();
        let mut stmt = db
            .prepare("SELECT f.path, s.id FROM segments s JOIN files f ON f.id = s.file ORDER BY f.path, s.id")
            .unwrap();
        let root = format!("{}/", self.root.to_string_lossy());
        let mut out: BTreeMap<String, Vec<i64>> = BTreeMap::new();
        for row in stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))
            .unwrap()
        {
            let (path, id) = row.unwrap();
            let rel = path.strip_prefix(&root).unwrap_or(&path).to_string();
            out.entry(rel).or_default().push(id);
        }
        out
    }

    /// Content segments (not the name row) of the file at `rel`: (kind, excerpt).
    fn content(&self, rel: &str) -> Vec<(String, String)> {
        let db = self.db();
        let path = self.root.join(rel).to_string_lossy().to_string();
        let mut stmt = db
            .prepare(
                "SELECT s.kind, coalesce(s.excerpt, '') FROM segments s JOIN files f ON f.id = s.file
                 WHERE f.path = ? AND s.kind != 'name' ORDER BY s.id",
            )
            .unwrap();
        stmt.query_map([path], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
    }

    fn states(&self) -> BTreeMap<String, i64> {
        let db = self.db();
        let mut stmt = db
            .prepare("SELECT state, COUNT(*) FROM files GROUP BY state")
            .unwrap();
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
    }
}

const BODY: &str =
    "The quarterly maintenance schedule covers boilers, pumps and the cooling tower.\n\
Each item lists an owner, a due date and the spare parts kept on site.\n";

/// Distinct bytes, all the same size (the hard case for content matching).
fn body(i: usize) -> String {
    format!("{BODY}item {i:05}\n")
}

fn tree_path(i: usize) -> String {
    format!("b{}/c{}/f{i:04}.txt", i % 5, i % 7)
}

const TREE: usize = 200;

fn build_tree(fx: &Fixture) {
    for i in 0..TREE {
        fx.write(&format!("old/{}", tree_path(i)), &body(i));
    }
}

fn assert_tree_moved(fx: &Fixture, before: &BTreeMap<String, Vec<i64>>, s: &SyncSummary) {
    assert_eq!(s.moved, TREE as i64, "every file is a move: {:?}", s.report);
    assert_eq!(
        (s.added, s.removed, s.changed, s.copied),
        (0, 0, 0, 0),
        "{:?}",
        s.report
    );
    assert!(s.queued.is_empty());
    let after = fx.segments();
    assert_eq!(after.len(), TREE);
    for i in 0..TREE {
        let rel = tree_path(i);
        assert_eq!(
            after.get(&format!("new/deeper/{rel}")),
            before.get(&format!("old/{rel}")),
            "segment ids follow {rel}"
        );
    }
}

#[test]
fn a_moved_subtree_of_200_files_keeps_every_row_by_identity() {
    let fx = Fixture::new();
    build_tree(&fx);
    fx.pass();
    let first = fx.calls();
    assert!(first >= TREE);
    let before = fx.segments();

    std::fs::create_dir_all(fx.root.join("new")).unwrap();
    std::fs::rename(fx.root.join("old"), fx.root.join("new/deeper")).unwrap();
    let s = fx.pass();

    assert_eq!(fx.calls(), first, "a move embeds nothing");
    assert_tree_moved(&fx, &before, &s);
    assert_eq!(s.report.hashed, 0, "identity decides: nothing read");
    assert_eq!(s.report.moved_by_hash, 0);
}

/// The index knows no identity (`(0, 0)`: a Windows build before the file index, a share, a
/// cross-volume move): the stored hashes carry the move.
#[test]
fn a_moved_subtree_of_200_files_keeps_every_row_by_hash_when_identity_is_unknown() {
    let fx = Fixture::new();
    build_tree(&fx);
    fx.pass();
    let first = fx.calls();
    let linked: i64 = fx
        .db()
        .query_row(
            "SELECT COUNT(*) FROM file_contents fc JOIN contents c ON c.id = fc.content WHERE c.hash IS NOT NULL",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(linked, TREE as i64, "indexed files carry their hash");
    fx.db()
        .execute("UPDATE files SET inode = 0, device = 0", [])
        .unwrap();
    let before = fx.segments();

    std::fs::create_dir_all(fx.root.join("new")).unwrap();
    std::fs::rename(fx.root.join("old"), fx.root.join("new/deeper")).unwrap();
    let s = fx.pass();

    assert_eq!(fx.calls(), first, "a move embeds nothing");
    assert_tree_moved(&fx, &before, &s);
    assert_eq!(s.report.moved_by_hash, TREE as i64);
    assert_eq!(
        s.report.hashed, TREE as i64,
        "each new file read once, no stored row read again"
    );

    // The moved rows took the files' identity: the next sync is all unchanged, reads nothing.
    let s = fx.pass();
    assert_eq!(s.unchanged, TREE as i64);
    assert_eq!(s.report.hashed, 0);
}

#[test]
fn a_case_only_rename_is_a_move() {
    let fx = Fixture::new();
    let from = fx.write("Plan.txt", BODY);
    fx.pass();
    let first = fx.calls();
    let before = fx.segments();
    std::fs::rename(&from, fx.root.join("plan.TXT")).unwrap();
    let s = fx.pass();
    assert_eq!((s.moved, s.added, s.removed), (1, 0, 0));
    assert_eq!(fx.calls(), first);
    assert_eq!(fx.segments().get("plan.TXT"), before.get("Plan.txt"));
}

#[test]
fn a_copy_is_cloned_and_both_paths_are_searchable() {
    let fx = Fixture::new();
    let src = fx.write("a/plan.txt", BODY);
    fx.pass();
    let first = fx.calls();
    std::fs::create_dir_all(fx.root.join("copy")).unwrap();
    std::fs::copy(&src, fx.root.join("copy/plan.txt")).unwrap();
    let s = fx.pass();

    assert_eq!(fx.calls(), first, "a copy reuses the vectors");
    assert_eq!(
        (s.copied, s.added, s.unchanged),
        (1, 0, 1),
        "{:?}",
        s.report
    );
    assert!(s.queued.is_empty());
    let original = fx.content("a/plan.txt");
    assert!(!original.is_empty());
    assert_eq!(fx.content("copy/plan.txt"), original);
    assert_eq!(fx.states().get("done"), Some(&2));
    let shared: i64 = fx
        .db()
        .query_row(
            "SELECT COUNT(DISTINCT content) FROM file_contents",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(shared, 1, "both paths share one content record");
}

#[test]
fn a_hard_link_is_a_copy_not_a_move() {
    let fx = Fixture::new();
    let src = fx.write("a/plan.txt", BODY);
    fx.pass();
    let first = fx.calls();
    std::fs::hard_link(&src, fx.root.join("link.txt")).unwrap();
    let s = fx.pass();
    assert_eq!((s.moved, s.copied, s.removed), (0, 1, 0), "{:?}", s.report);
    assert_eq!(fx.calls(), first);
    assert_eq!(fx.segments().len(), 2);
}

#[test]
fn copy_then_delete_with_a_new_inode_is_a_move_by_hash() {
    let fx = Fixture::new();
    let src = fx.write("a/plan.txt", BODY);
    fx.pass();
    let first = fx.calls();
    let before = fx.segments();
    let dst: &Path = &fx.root.join("elsewhere/plan.txt");
    std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
    std::fs::copy(&src, dst).unwrap();
    std::fs::remove_file(&src).unwrap();
    let s = fx.pass();
    assert_eq!((s.moved, s.added, s.removed), (1, 0, 0), "{:?}", s.report);
    assert_eq!(s.report.moved_by_hash, 1);
    assert_eq!(fx.calls(), first);
    assert_eq!(
        fx.segments().get("elsewhere/plan.txt"),
        before.get("a/plan.txt")
    );
    // The row took the copy's stat: nothing to do next time.
    let s = fx.pass();
    assert_eq!((s.unchanged, s.report.hashed), (1, 0));
}

#[test]
fn a_touch_updates_the_stat_and_embeds_nothing() {
    let fx = Fixture::new();
    let path = fx.write("a/plan.txt", BODY);
    fx.pass();
    let first = fx.calls();
    let before = fx.segments();
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(3600))
        .unwrap();
    drop(file);
    let s = fx.pass();
    assert_eq!(
        (s.touched, s.changed, s.unchanged),
        (1, 0, 0),
        "{:?}",
        s.report
    );
    assert!(s.queued.is_empty());
    assert_eq!(fx.calls(), first);
    assert_eq!(fx.segments(), before);
    let s = fx.pass();
    assert_eq!(
        (s.unchanged, s.report.hashed),
        (1, 0),
        "the new mtime is kept"
    );
}

#[test]
fn a_same_size_edit_is_changed_and_embedded_once() {
    let fx = Fixture::new();
    let path = fx.write("a/plan.txt", &body(1));
    fx.pass();
    let first = fx.calls();
    std::fs::write(&path, body(2)).unwrap();
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(60))
        .unwrap();
    drop(file);
    let s = fx.pass();
    assert_eq!((s.changed, s.touched), (1, 0), "{:?}", s.report);
    assert_eq!(s.report.hashed, 1);
    assert_eq!(fx.calls() - first, first, "embedded again, once");
}

#[test]
fn delete_a_then_create_b_is_not_a_move_even_on_a_reused_inode() {
    let fx = Fixture::new();
    let a = fx.write("a.txt", &body(1));
    fx.pass();
    let first = fx.calls();
    std::fs::remove_file(&a).unwrap();
    fx.write("b.txt", &body(2));
    let s = fx.pass();
    assert_eq!((s.moved, s.added, s.removed), (0, 1, 1), "{:?}", s.report);
    assert_eq!(fx.calls() - first, first, "B is new: embedded");
    assert!(fx.segments().contains_key("b.txt"));
}

#[test]
fn a_root_gone_at_sync_time_removes_nothing() {
    let fx = Fixture::new();
    fx.write("a/plan.txt", BODY);
    fx.pass();
    let before = fx.segments();
    std::fs::rename(&fx.root, fx.tmp.path().join("ejected")).unwrap();
    let s = fx.pass();
    assert_eq!(s.removed, 0);
    assert_eq!(fx.segments(), before);
}

/// The five engine counts keep their meaning on a fresh index: everything is added and queued.
#[test]
fn a_fresh_index_counts_only_adds() {
    let fx = Fixture::new();
    fx.write("a.txt", &body(1));
    fx.write("b.txt", &body(1)); // the same bytes twice in one fresh walk: both added
    let s = fx.pass();
    assert_eq!(
        (s.added, s.changed, s.moved, s.removed, s.unchanged),
        (2, 0, 0, 0, 0)
    );
    assert_eq!(
        (s.copied, s.touched, s.deferred, s.kept_dataless),
        (0, 0, 0, 0)
    );
    assert_eq!(s.queued.len(), 2);
    assert_eq!(s.report.hashed, 0);
}

/// H1: a queued file that became an online-only placeholder before it was read is held, not
/// read (opening it would make OneDrive download it), and goes back to the queue once it is
/// downloaded again.
#[test]
fn a_queued_file_that_went_online_only_is_held_until_it_is_back() {
    let fx = Fixture::new();
    fx.write("cloud/report.txt", BODY);
    let indexer = fx.indexer();
    let root = std::slice::from_ref(&fx.root);
    let s = indexer.sync(root, &mut |_| {}).expect("sync");
    assert_eq!(s.queued.len(), 1);
    assert_eq!(indexer.store.pending_count().unwrap(), 1);

    let s = indexer
        .apply_crawl(root, fx.crawl_with_placeholders(&["cloud/report.txt"]))
        .expect("sync over the placeholder");
    assert_eq!((s.kept_dataless, s.removed), (1, 0));
    assert_eq!(
        indexer.store.pending_count().unwrap(),
        0,
        "a placeholder is not left in the queue for the helper to open"
    );
    assert_eq!(fx.states().get("pending"), Some(&1), "its state is kept");

    let s = indexer
        .sync(root, &mut |_| {})
        .expect("sync after the download");
    assert_eq!(s.unchanged, 1);
    assert_eq!(
        indexer.store.pending_count().unwrap(),
        1,
        "downloaded again: queued again"
    );
}

/// M2: online-only files moved (a OneDrive folder reorganised, or moved on another device): the
/// rows and vectors follow to the new paths, nothing is read, removed or queued.
#[test]
fn a_moved_placeholder_keeps_its_row_and_vectors() {
    let fx = Fixture::new();
    fx.write("old/report.txt", BODY);
    fx.pass();
    let first = fx.calls();
    let before = fx.segments();
    std::fs::create_dir_all(fx.root.join("new")).unwrap();
    std::fs::rename(
        fx.root.join("old/report.txt"),
        fx.root.join("new/report.txt"),
    )
    .unwrap();

    let indexer = fx.indexer();
    let s = indexer
        .apply_crawl(
            std::slice::from_ref(&fx.root),
            fx.crawl_with_placeholders(&["new/report.txt"]),
        )
        .expect("sync over the moved placeholder");
    assert_eq!((s.moved, s.removed, s.added), (1, 0, 0), "{:?}", s.report);
    assert!(s.queued.is_empty());
    assert_eq!(s.report.hashed, 0, "a placeholder is never read");
    assert_eq!(
        fx.segments().get("new/report.txt"),
        before.get("old/report.txt")
    );
    assert_eq!(fx.calls(), first);
}

/// M2 follow-up: the dry-run plan (`Indexer::plan_crawl`, what `digup recheck --dry-run`
/// reports) counts a moved placeholder as a move, queues only the new file, and writes nothing.
#[test]
fn the_plan_alone_counts_a_moved_placeholder_and_writes_nothing() {
    let fx = Fixture::new();
    fx.write("old/report.txt", BODY);
    fx.pass();
    let before = fx.segments();
    let states = fx.states();
    std::fs::create_dir_all(fx.root.join("new")).unwrap();
    std::fs::rename(
        fx.root.join("old/report.txt"),
        fx.root.join("new/report.txt"),
    )
    .unwrap();
    let added = fx.write("added.txt", &body(1));

    let store = IndexStore::open(&fx.index, MAIN_FILE).expect("open the main store");
    let plan = Indexer::plan_crawl(
        &store,
        std::slice::from_ref(&fx.root),
        fx.crawl_with_placeholders(&["new/report.txt"]),
    )
    .expect("the plan");
    let r = &plan.report;
    assert_eq!((r.moved, r.removed, r.added), (1, 0, 1), "{r:?}");
    assert_eq!(r.hashed, 0, "a placeholder is never read");
    assert_eq!(plan.queued, vec![added.to_string_lossy().to_string()]);
    assert_eq!(fx.segments(), before, "nothing re-pathed");
    assert_eq!(fx.states(), states, "nothing queued or removed");
}

/// M3: an index an older build made has every identity `0:0`. The first sync gives unchanged
/// rows the files' identities, so a later move is found by identity: nothing read.
#[test]
fn an_unchanged_row_gains_its_identity_and_a_later_move_reads_nothing() {
    let fx = Fixture::new();
    build_tree(&fx);
    fx.pass();
    fx.db()
        .execute("UPDATE files SET inode = 0, device = 0", [])
        .unwrap();
    let s = fx.pass();
    assert_eq!(s.unchanged, TREE as i64);
    let unknown: i64 = fx
        .db()
        .query_row(
            "SELECT COUNT(*) FROM files WHERE inode = 0 AND device = 0",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(unknown, 0, "unchanged rows took the files' identities");

    let first = fx.calls();
    let before = fx.segments();
    std::fs::create_dir_all(fx.root.join("new")).unwrap();
    std::fs::rename(fx.root.join("old"), fx.root.join("new/deeper")).unwrap();
    let s = fx.pass();
    assert_eq!(fx.calls(), first);
    assert_tree_moved(&fx, &before, &s);
    assert_eq!(s.report.hashed, 0, "identity decides: nothing read");
}

/// L7 (the engine half): each file's event names the file the run reads next, in the run's own
/// order (batches included), so a heartbeat needn't load the whole queue to guess it.
#[test]
fn each_event_names_the_file_read_next() {
    let fx = Fixture::new();
    for i in 0..4 {
        fx.write(&format!("d{i}.txt"), &body(i));
    }
    let mut indexer = fx.indexer();
    indexer
        .sync(std::slice::from_ref(&fx.root), &mut |_| {})
        .expect("sync");
    let mut seen: Vec<(String, Option<String>)> = Vec::new();
    indexer
        .run(None, None, &|| false, &mut |event| {
            seen.push((event.path.clone(), event.next.clone()))
        })
        .expect("run");
    indexer.finish();
    assert_eq!(seen.len(), 4);
    for pair in seen.windows(2) {
        assert_eq!(pair[0].1.as_ref(), Some(&pair[1].0));
    }
    assert_eq!(seen[3].1, None, "nothing after the last");
}
