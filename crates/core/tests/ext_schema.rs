//! DigUp-RS extension tables (`ext.rs`, `meta.ext_version = 1`): additive under `user_version = 6`,
//! created on open, and safe on an existing index — nothing in files/segments/fts is rewritten
//! (no re-embedding), and the engine's own SQL keeps working on the file afterwards.

use digup_core::ext::{ContentKey, EXT_TABLES, EXT_VERSION};
use digup_core::index_store::IndexStore;
use digup_core::{Candidate, FileKind, Modality, SegmentKind};
use rusqlite::types::ValueRef;
use rusqlite::Connection;
use sha2::{Digest, Sha256};

fn cand(path: &str, kind: FileKind, size: i64) -> Candidate {
    Candidate {
        path: path.to_string(),
        kind,
        size,
        mtime: 1.5,
        inode: 7,
        device: 3,
    }
}

fn open(dir: &std::path::Path) -> IndexStore {
    IndexStore::open(dir, digup_core::MAIN_FILE).unwrap()
}

fn names(conn: &Connection, ty: &str) -> Vec<String> {
    conn.prepare("SELECT name FROM sqlite_master WHERE type = ? ORDER BY name")
        .unwrap()
        .query_map([ty], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

/// SHA-256 over every column of every row of `sql`, typed (so NULL, 0 and '' differ).
fn digest(conn: &Connection, sql: &str) -> String {
    let mut h = Sha256::new();
    let mut stmt = conn.prepare(sql).unwrap();
    let n = stmt.column_count();
    let mut rows = stmt.query([]).unwrap();
    while let Some(row) = rows.next().unwrap() {
        for i in 0..n {
            match row.get_ref(i).unwrap() {
                ValueRef::Null => h.update(b"N"),
                ValueRef::Integer(v) => {
                    h.update(b"I");
                    h.update(v.to_le_bytes())
                }
                ValueRef::Real(v) => {
                    h.update(b"R");
                    h.update(v.to_le_bytes())
                }
                ValueRef::Text(t) => {
                    h.update(b"T");
                    h.update((t.len() as u64).to_le_bytes());
                    h.update(t)
                }
                ValueRef::Blob(b) => {
                    h.update(b"B");
                    h.update((b.len() as u64).to_le_bytes());
                    h.update(b)
                }
            }
        }
        h.update(b"|");
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// A small index with vectors, keyword text and a partial file.
fn populate(store: &IndexStore) -> (i64, i64) {
    let a = store
        .insert(&cand("/data/pics/beach.jpg", FileKind::Image, 4096))
        .unwrap();
    store
        .add_segment(
            a,
            SegmentKind::Image,
            Modality::Image,
            None,
            None,
            Some("a dog"),
            Some("a dog on the beach"),
            Some(&[0.25f32; 768]),
        )
        .unwrap();
    store
        .add_segment(
            a,
            SegmentKind::Ocr,
            Modality::None,
            None,
            None,
            None,
            Some("receipt zanzibar total"),
            None,
        )
        .unwrap();
    store
        .finish(
            a,
            "done",
            None,
            [("pixels".to_string(), "640x480".to_string())]
                .into_iter()
                .collect(),
        )
        .unwrap();
    let b = store
        .insert(&cand("/data/doc/notes.pdf", FileKind::Pdf, 9000))
        .unwrap();
    let mut v = vec![0.0f32; 768];
    v[3] = 1.0;
    store
        .add_segment(
            b,
            SegmentKind::Page,
            Modality::Text,
            Some(1.0),
            None,
            Some("page one"),
            Some("quarterly figures"),
            Some(&v),
        )
        .unwrap();
    store
        .finish(
            b,
            "partial",
            Some("read to page 30"),
            [
                ("pages".to_string(), "45".to_string()),
                ("read_to".to_string(), "30".to_string()),
                ("read_end".to_string(), "45".to_string()),
            ]
            .into_iter()
            .collect(),
        )
        .unwrap();
    (a, b)
}

fn key(size: i64, hash: Option<&str>) -> ContentKey {
    ContentKey {
        size,
        mtime: 1.5,
        quick: Some("ab".repeat(32)),
        hash: hash.map(str::to_string),
    }
}

fn keyword_paths(conn: &Connection, word: &str) -> Vec<String> {
    conn.prepare(
        "SELECT DISTINCT f.path FROM fts JOIN segments s ON s.id = fts.rowid JOIN files f ON f.id = s.file
         WHERE fts MATCH ? ORDER BY f.path",
    )
    .unwrap()
    .query_map([word], |r| r.get(0))
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap()
}

/// A queue hold row (R10 owns the API; the table is ext's).
fn hold(store: &IndexStore, file: i64) {
    store
        .db
        .conn()
        .execute(
            "INSERT INTO queue_holds(file, why, at) VALUES(?, 'cancelled', 0)",
            [file],
        )
        .unwrap();
}

fn is_held(store: &IndexStore, file: i64) -> bool {
    store
        .db
        .conn()
        .query_row(
            "SELECT COUNT(*) FROM queue_holds WHERE file = ?",
            [file],
            |r| r.get::<_, i64>(0),
        )
        .unwrap()
        > 0
}

#[test]
fn fresh_open_keeps_v6_and_the_eight_triggers_and_adds_the_ext_tables() {
    let tmp = tempfile::tempdir().unwrap();
    let store = open(tmp.path());
    assert_eq!(store.db.user_version().unwrap(), 6);
    let conn = Connection::open(&store.file).unwrap();
    assert_eq!(
        names(&conn, "trigger"),
        vec![
            "files_ad",
            "files_ai",
            "files_au_path",
            "files_au_state",
            "files_bd",
            "seg_ad",
            "seg_ai",
            "seg_au_vec",
        ]
    );
    let tables = names(&conn, "table");
    for t in EXT_TABLES {
        assert!(tables.iter().any(|n| n == t), "missing ext table {t}");
    }
    let indexes = names(&conn, "index");
    for i in ["contents_hash", "contents_size", "file_contents_content"] {
        assert!(indexes.iter().any(|n| n == i), "missing ext index {i}");
    }
    assert_eq!(store.meta("ext_version").unwrap().as_deref(), Some("1"));
    assert_eq!(EXT_VERSION, 1);
    drop(store);
    // Idempotent: a second open changes nothing.
    let before = digest(
        &conn,
        "SELECT type, name, sql FROM sqlite_master ORDER BY name",
    );
    let store = open(tmp.path());
    assert_eq!(store.db.user_version().unwrap(), 6);
    assert_eq!(
        digest(
            &conn,
            "SELECT type, name, sql FROM sqlite_master ORDER BY name"
        ),
        before
    );
}

#[test]
fn an_existing_v6_index_gains_the_ext_without_any_row_rewritten() {
    let tmp = tempfile::tempdir().unwrap();
    let store = open(tmp.path());
    populate(&store);
    drop(store);
    // Make it a v6 index as the unmodified engine leaves it: no ext tables, no ext_version.
    let conn = Connection::open(tmp.path().join(digup_core::MAIN_FILE)).unwrap();
    for t in EXT_TABLES {
        conn.execute_batch(&format!("DROP TABLE {t}")).unwrap();
    }
    conn.execute("DELETE FROM meta WHERE key = 'ext_version'", [])
        .unwrap();
    let tables = names(&conn, "table");
    assert!(!tables.iter().any(|n| n == "contents"));
    let seg_sql = "SELECT id, file, kind, vec FROM segments ORDER BY id";
    let seg_all = "SELECT * FROM segments ORDER BY id";
    let files_sql = "SELECT * FROM files ORDER BY id";
    let fts_sql = "SELECT rowid, name, body, original FROM fts ORDER BY rowid";
    let counters_sql = "SELECT * FROM counters ORDER BY bucket, kind, state";
    let segc_sql = "SELECT * FROM segcounters ORDER BY bucket, hasvec";
    let meta_sql = "SELECT * FROM meta ORDER BY key";
    let before: Vec<String> = [
        seg_sql,
        seg_all,
        files_sql,
        fts_sql,
        counters_sql,
        segc_sql,
        meta_sql,
    ]
    .iter()
    .map(|q| digest(&conn, q))
    .collect();
    let vectors_before: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM segments WHERE vec IS NOT NULL",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(vectors_before, 2);

    let store = open(tmp.path());
    assert_eq!(store.db.user_version().unwrap(), 6);
    assert_eq!(store.meta("ext_version").unwrap().as_deref(), Some("1"));
    assert!(store.counters_are_consistent().unwrap());
    drop(store);
    let tables = names(&conn, "table");
    for t in EXT_TABLES {
        assert!(tables.iter().any(|n| n == t), "ext table {t} not added");
    }
    let after: Vec<String> = [seg_sql, seg_all, files_sql, fts_sql, counters_sql, segc_sql]
        .iter()
        .map(|q| digest(&conn, q))
        .collect();
    assert_eq!(
        after[..],
        before[..6],
        "segments/files/fts/counters must be untouched"
    );
    // meta differs only by the one ext_version row.
    let meta_without: String = digest(
        &conn,
        "SELECT * FROM meta WHERE key != 'ext_version' ORDER BY key",
    );
    assert_eq!(meta_without, before[6]);
}

#[test]
fn the_engine_sql_still_works_on_an_index_with_the_ext() {
    // What an unmodified Ocean572/Swift build does on open (Database.swift / db.rs pragmas) and
    // its own writes, on a plain connection that knows nothing of ext.rs.
    let tmp = tempfile::tempdir().unwrap();
    let store = open(tmp.path());
    let (a, _b) = populate(&store);
    store
        .link_content(a, &key(4096, Some(&"cd".repeat(32))))
        .unwrap();
    hold(&store, a);
    store.set_roots(&["/data".to_string()], false).unwrap();
    drop(store);

    let conn = Connection::open(tmp.path().join(digup_core::MAIN_FILE)).unwrap();
    conn.execute_batch(
        "PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA foreign_keys = ON;",
    )
    .unwrap();
    let v: i64 = conn
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .unwrap();
    assert_eq!(v, 6, "an old build's migrate() sees v6 and returns");
    // The engine's delete (index_store.rs delete): fts rows, then the files row.
    conn.execute(
        "DELETE FROM fts WHERE rowid IN (SELECT id FROM segments WHERE file = ?)",
        [a],
    )
    .unwrap();
    conn.execute("DELETE FROM files WHERE id = ?", [a]).unwrap();
    // The engine's insert.
    conn.execute(
        "INSERT INTO files(path, kind, size, mtime, inode, device, bucket) VALUES('/data/new.txt', 'doc', 5, 1.0, 1, 1, '/data')",
        [],
    )
    .unwrap();
    let fk: i64 = conn
        .query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(fk, 0, "no dangling ext rows after an engine delete");
    let ok: String = conn
        .query_row("PRAGMA integrity_check", [], |r| r.get(0))
        .unwrap();
    assert_eq!(ok, "ok");
    drop(conn);

    let store = open(tmp.path());
    assert!(
        store.content_of(a).unwrap().is_none(),
        "file_contents cascaded"
    );
    assert!(!is_held(&store, a), "queue_holds cascaded");
    assert_eq!(store.gc_unlinked_contents().unwrap(), 1);
    assert_eq!(store.roots().unwrap().len(), 1, "roots untouched");
}

/// kind, modality, vec, excerpt of one segment.
type SegmentRow = (String, String, Option<Vec<u8>>, Option<String>);

#[test]
fn clone_file_copies_vectors_and_keywords_without_embedding() {
    let tmp = tempfile::tempdir().unwrap();
    let store = open(tmp.path());
    let (a, _) = populate(&store);
    let hash = "11".repeat(32);
    store.link_content(a, &key(4096, Some(&hash))).unwrap();

    let copy = store
        .clone_file(a, &cand("/backup/beach copy.jpg", FileKind::Image, 4096))
        .unwrap();
    assert_ne!(copy, a);
    let conn = store.db.conn();
    let vecs = |id: i64| -> Vec<SegmentRow> {
        conn.prepare("SELECT kind, modality, vec, excerpt FROM segments WHERE file = ? AND kind != 'name' ORDER BY id")
            .unwrap()
            .query_map([id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    };
    let src = vecs(a);
    assert_eq!(src.len(), 2);
    assert_eq!(vecs(copy), src, "same non-name segments, byte-equal vec");
    let names: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM segments WHERE file = ? AND kind = 'name'",
            [copy],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(names, 1, "the copy has its own name row");
    let state: (String, Option<String>) = conn
        .query_row("SELECT state, info FROM files WHERE id = ?", [copy], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap();
    assert_eq!(state.0, "done", "nothing queued for the copy");
    assert!(state.1.unwrap().contains("640x480"));
    assert_eq!(
        keyword_paths(conn, "zanzibar"),
        vec![
            "/backup/beach copy.jpg".to_string(),
            "/data/pics/beach.jpg".to_string()
        ]
    );
    assert_eq!(
        keyword_paths(conn, "copy"),
        vec!["/backup/beach copy.jpg".to_string()]
    );
    assert!(store.counters_are_consistent().unwrap());
    let full = store.full_counts().unwrap();
    let counts = store.counts().unwrap();
    assert_eq!(
        (counts.segments, counts.vectors),
        (full.segments, full.vectors)
    );
    assert_eq!(full.vectors, 3);
    // Both paths share one content record.
    let ca = store.content_of(a).unwrap().unwrap();
    let cc = store.content_of(copy).unwrap().unwrap();
    assert_eq!(ca.content, cc.content);
    assert_eq!(cc.hash.as_deref(), Some(hash.as_str()));
    let same = store.same_size_candidates(4096).unwrap();
    let ids: Vec<i64> = same.iter().map(|c| c.file).collect();
    assert_eq!(ids, vec![a, copy]);
    assert!(store.same_size_candidates(1).unwrap().is_empty());
}

#[test]
fn link_content_shares_by_full_hash_and_gc_removes_unlinked() {
    let tmp = tempfile::tempdir().unwrap();
    let store = open(tmp.path());
    let a = store.insert(&cand("/x/a", FileKind::Doc, 10)).unwrap();
    let b = store.insert(&cand("/y/a", FileKind::Doc, 10)).unwrap();
    let c = store.insert(&cand("/z/c", FileKind::Doc, 10)).unwrap();
    let h = "22".repeat(32);
    let ka = store.link_content(a, &key(10, Some(&h))).unwrap();
    let kb = store.link_content(b, &key(10, Some(&h))).unwrap();
    assert_eq!(ka, kb, "equal full hash = one content row");
    // No full hash yet: a content of its own (an equal quick hash is never proof).
    let kc = store.link_content(c, &key(10, None)).unwrap();
    assert_ne!(kc, ka);
    let rc = store.content_of(c).unwrap().unwrap();
    assert_eq!(rc.hash, None);
    assert_eq!(rc.quick.as_deref(), Some("ab".repeat(32).as_str()));
    assert_eq!((rc.size, rc.file_size, rc.file_mtime), (10, 10, 1.5));
    // Later hashed: relinks; the old hash-less row is now unlinked.
    assert_eq!(store.link_content(c, &key(10, Some(&h))).unwrap(), ka);
    assert_eq!(store.gc_unlinked_contents().unwrap(), 1);
    // Bad hex is refused, not stored.
    assert!(store.link_content(c, &key(10, Some("zz"))).is_err());

    // Deleting files cascades file_contents and queue_holds; gc then drops the content.
    hold(&store, a);
    assert!(is_held(&store, a));
    store.delete(a).unwrap();
    store.delete(b).unwrap();
    assert!(!is_held(&store, a));
    assert_eq!(store.gc_unlinked_contents().unwrap(), 0, "c still links it");
    store.delete(c).unwrap();
    assert!(store.content_of(c).unwrap().is_none());
    assert_eq!(store.gc_unlinked_contents().unwrap(), 1);
    let left: i64 = store
        .db
        .conn()
        .query_row("SELECT COUNT(*) FROM contents", [], |r| r.get(0))
        .unwrap();
    assert_eq!(left, 0);
    assert!(store.counters_are_consistent().unwrap());
}

#[test]
fn roots_are_set_listed_and_record_their_walk() {
    let tmp = tempfile::tempdir().unwrap();
    let store = open(tmp.path());
    store
        .set_roots(&["/b".to_string(), "/a".to_string()], false)
        .unwrap();
    store.set_roots(&["/src".to_string()], true).unwrap();
    store.record_walk("/a", r#"{"added":1}"#).unwrap();
    let first_added = store.roots().unwrap()[0].added_at;
    // Re-setting keeps what a kept root knew; a dropped root goes; code roots are separate.
    store
        .set_roots(&["/a".to_string(), "/c".to_string()], false)
        .unwrap();
    let roots = store.roots().unwrap();
    let paths: Vec<(&str, bool)> = roots.iter().map(|r| (r.path.as_str(), r.code)).collect();
    assert_eq!(paths, vec![("/a", false), ("/c", false), ("/src", true)]);
    assert_eq!(roots[0].last_report.as_deref(), Some(r#"{"added":1}"#));
    assert!(roots[0].last_walk.is_some());
    assert_eq!(roots[0].added_at, first_added);
    assert!(roots[1].last_walk.is_none());
    assert!(store.record_walk("/nope", "{}").is_err(), "unknown root");
}
