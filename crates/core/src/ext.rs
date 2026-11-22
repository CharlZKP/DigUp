//! Additive side tables under the same `user_version = 6` schema (`meta.ext_version = 1`). No Swift
//! counterpart: a DigUp-RS extension.
//!
//! The engine's own tables, indexes and eight counter triggers (`schema.rs`) are never touched, so a
//! Swift-built index and one an unmodified Ocean572 build made stay interchangeable: an older build's
//! `migrate()` sees v6 and returns, and ignores these tables. Every child table points at `files`
//! with `ON DELETE CASCADE`, and both engines open with `foreign_keys = ON` (`db.rs`), so a row an
//! older build deletes takes its ext rows with it. No triggers are added (the storage test pins
//! eight); orphaned `contents` rows are cleared in code by [`IndexStore::gc_unlinked_contents`].
//!
//! Applying this to an existing index rewrites nothing in `files`, `segments` or `fts`: no vector
//! is re-made and no file is queued again. Hashes are filled later, by whoever reads the files.
//! (The dev cross-check `examples/counts.rs schema` lists these objects beside the engine's.)

use std::collections::HashSet;

use crate::db::{Database, Error, Result, Sql};
use crate::index_store::IndexStore;
use crate::model::Candidate;

/// The layout of these side tables; stamped in `meta.ext_version`.
pub const EXT_VERSION: i64 = 1;

/// The side tables, in creation order.
pub const EXT_TABLES: [&str; 6] = [
    "contents",
    "file_contents",
    "roots",
    "queue_holds",
    "progress",
    "requests",
];

const EXT_INDEXES: [&str; 3] = ["contents_hash", "contents_size", "file_contents_content"];

/// The DDL (plan §2.1). `IF NOT EXISTS` everywhere: running it again is a no-op.
pub const EXT_SQL: &str = "CREATE TABLE IF NOT EXISTS contents(
    id INTEGER PRIMARY KEY,
    size INTEGER NOT NULL,
    quick BLOB,              -- sha256(size_le64 || head 64 KiB || tail 64 KiB), or the whole file when small
    hash BLOB,               -- sha256(whole file); NULL = not yet
    hashed_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS contents_hash ON contents(hash) WHERE hash IS NOT NULL;
CREATE INDEX IF NOT EXISTS contents_size ON contents(size);
CREATE TABLE IF NOT EXISTS file_contents(
    file INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    content INTEGER NOT NULL REFERENCES contents(id),
    size INTEGER NOT NULL,   -- the stat the hash was taken at (stale if the file's differ)
    mtime REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS file_contents_content ON file_contents(content);
CREATE TABLE IF NOT EXISTS roots(
    path TEXT PRIMARY KEY,
    code INTEGER NOT NULL DEFAULT 0,  -- 1 = a root of the code index
    added_at REAL,
    last_walk REAL,
    last_report TEXT                  -- JSON RecheckReport
);
CREATE TABLE IF NOT EXISTS queue_holds(
    file INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    why TEXT NOT NULL,                -- 'cancelled'
    at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS progress(
    owner TEXT PRIMARY KEY,
    pid INTEGER,
    phase TEXT,
    current TEXT,
    done INTEGER,
    total INTEGER,
    heartbeat REAL
);
CREATE TABLE IF NOT EXISTS requests(
    id INTEGER PRIMARY KEY,
    op TEXT NOT NULL,
    arg TEXT,
    state TEXT NOT NULL DEFAULT 'new',
    result TEXT,
    created REAL,
    done REAL
);";

/// How long an open waits for the database to add missing side tables (`ensure_briefly`).
const OPEN_WAIT_MS: u64 = 250;

/// `IndexStore::open`'s attempt: true when the side tables are there (two reads, the usual
/// case) or could be added without waiting more than [`OPEN_WAIT_MS`] for a writer; false on a
/// busy or read-only index, which then opens without them (L8: a reader never waits its whole
/// busy timeout, nor fails, for tables it doesn't need).
pub fn ensure_briefly(db: &Database) -> bool {
    if matches!((stamped(db), objects_present(db)), (Ok(v), Ok(true)) if v >= EXT_VERSION) {
        return true;
    }
    if db.set_busy_timeout_ms(OPEN_WAIT_MS).is_err() {
        return false;
    }
    let made = ensure(db).is_ok();
    let _ = db.set_busy_timeout_ms(crate::db::BUSY_TIMEOUT_MS);
    made
}

/// Creates the side tables when missing and stamps `ext_version` (never lowering a newer stamp).
/// For writers (`IndexStore::ensure_ext`); an open uses [`ensure_briefly`]. Cheap when already
/// applied: two reads, no write transaction.
pub fn ensure(db: &Database) -> Result<()> {
    if stamped(db)? >= EXT_VERSION && objects_present(db)? {
        return Ok(());
    }
    db.transaction(|| {
        db.execute(EXT_SQL)?;
        db.run(
            "INSERT INTO meta(key, value) VALUES('ext_version', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value
                WHERE CAST(meta.value AS INTEGER) < CAST(excluded.value AS INTEGER)",
            vec![Sql::Text(EXT_VERSION.to_string())],
        )
    })
}

fn stamped(db: &Database) -> Result<i64> {
    let mut version = 0;
    db.query(
        "SELECT value FROM meta WHERE key = 'ext_version'",
        [],
        |row| {
            version = row.text(0).and_then(|v| v.parse().ok()).unwrap_or(0);
            Ok(())
        },
    )?;
    Ok(version)
}

fn objects_present(db: &Database) -> Result<bool> {
    let wanted: Vec<&str> = EXT_TABLES
        .iter()
        .chain(EXT_INDEXES.iter())
        .copied()
        .collect();
    let mut found = 0usize;
    db.query(
        &format!(
            "SELECT COUNT(*) FROM sqlite_master WHERE type IN ('table', 'index') AND name IN ({})",
            vec!["?"; wanted.len()].join(", ")
        ),
        wanted.iter().map(|n| Sql::Text(n.to_string())),
        |row| {
            found = row.int(0) as usize;
            Ok(())
        },
    )?;
    Ok(found == wanted.len())
}

/// What a file's content was measured as: `quick`/`hash` are lowercase hex as `content_hash`
/// returns them (stored as bytes); `size`/`mtime` are the stat the hashes were taken at.
#[derive(Debug, Clone, PartialEq)]
pub struct ContentKey {
    pub size: i64,
    pub mtime: f64,
    pub quick: Option<String>,
    pub hash: Option<String>,
}

/// A file's link to its content record.
#[derive(Debug, Clone, PartialEq)]
pub struct ContentRecord {
    /// `contents.id`: equal for every path holding the same bytes (by full hash).
    pub content: i64,
    pub size: i64,
    pub quick: Option<String>,
    pub hash: Option<String>,
    /// The stat the link was taken at; differs from the file's row when the link is stale.
    pub file_size: i64,
    pub file_mtime: f64,
}

/// A `files` row of a given size, with its content link if it has one.
#[derive(Debug, Clone, PartialEq)]
pub struct SizeCandidate {
    pub file: i64,
    pub path: String,
    pub state: String,
    pub content: Option<ContentRecord>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RootRecord {
    pub path: String,
    pub code: bool,
    pub added_at: Option<f64>,
    pub last_walk: Option<f64>,
    pub last_report: Option<String>,
}

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn from_hex(text: &str) -> Result<Vec<u8>> {
    let bytes = text.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(2) {
        return Err(Error::Failure(format!("not a hex hash: {text:?}")));
    }
    let digit = |c: u8| -> Result<u8> {
        (c as char)
            .to_digit(16)
            .map(|d| d as u8)
            .ok_or_else(|| Error::Failure(format!("not a hex hash: {text:?}")))
    };
    bytes
        .chunks(2)
        .map(|pair| Ok(digit(pair[0])? << 4 | digit(pair[1])?))
        .collect()
}

fn to_hex(bytes: Option<Vec<u8>>) -> Option<String> {
    bytes.map(|b| b.iter().map(|x| format!("{x:02x}")).collect())
}

fn blob(bytes: Option<Vec<u8>>) -> Sql {
    bytes.map(Sql::Blob).unwrap_or(Sql::Null)
}

fn standard(path: &str) -> String {
    crate::paths::standardize(&crate::paths::to_slashes(path))
}

const CONTENT_COLUMNS: &str = "fc.content, c.size, c.quick, c.hash, fc.size, fc.mtime";

/// Reads `CONTENT_COLUMNS` starting at column `at`; `None` when the LEFT JOIN found no link.
fn content_record(row: &crate::db::RowView, at: usize) -> Option<ContentRecord> {
    if row.is_null(at) {
        return None;
    }
    Some(ContentRecord {
        content: row.int(at),
        size: row.int(at + 1),
        quick: to_hex(row.blob(at + 2)),
        hash: to_hex(row.blob(at + 3)),
        file_size: row.int(at + 4),
        file_mtime: row.double(at + 5),
    })
}

impl IndexStore {
    /// Links `file` to the content `key` describes and returns the `contents.id`. An equal full hash
    /// reuses the existing record (that is what makes two paths copies); without a full hash the
    /// file gets a record of its own, since an equal quick hash never proves sameness. A record
    /// left unlinked by a relink is cleared by [`Self::gc_unlinked_contents`].
    pub fn link_content(&self, file: i64, key: &ContentKey) -> Result<i64> {
        let quick = key.quick.as_deref().map(from_hex).transpose()?;
        let hash = key.hash.as_deref().map(from_hex).transpose()?;
        self.db.transaction(|| {
            let content = match &hash {
                Some(hash) => {
                    let mut found = None;
                    self.db.query(
                        "SELECT id FROM contents WHERE hash = ?",
                        vec![Sql::Blob(hash.clone())],
                        |row| {
                            found = Some(row.int(0));
                            Ok(())
                        },
                    )?;
                    match found {
                        Some(id) => {
                            self.db.run(
                                "UPDATE contents SET quick = coalesce(quick, ?) WHERE id = ?",
                                vec![blob(quick.clone()), Sql::Int(id)],
                            )?;
                            id
                        }
                        None => {
                            self.db.run(
                                "INSERT INTO contents(size, quick, hash, hashed_at) VALUES(?, ?, ?, ?)",
                                vec![
                                    Sql::Int(key.size),
                                    blob(quick.clone()),
                                    Sql::Blob(hash.clone()),
                                    Sql::Double(now()),
                                ],
                            )?;
                            self.db.last_insert_rowid()
                        }
                    }
                }
                None => {
                    // Re-measuring an unhashed file updates its own record rather than leaving one
                    // behind each time — only when no other path shares it.
                    let mut own = None;
                    self.db.query(
                        "SELECT fc.content FROM file_contents fc JOIN contents c ON c.id = fc.content
                         WHERE fc.file = ? AND c.hash IS NULL
                           AND (SELECT COUNT(*) FROM file_contents o WHERE o.content = fc.content) = 1",
                        vec![Sql::Int(file)],
                        |row| {
                            own = Some(row.int(0));
                            Ok(())
                        },
                    )?;
                    match own {
                        Some(id) => {
                            self.db.run(
                                "UPDATE contents SET size = ?, quick = ? WHERE id = ?",
                                vec![Sql::Int(key.size), blob(quick.clone()), Sql::Int(id)],
                            )?;
                            id
                        }
                        None => {
                            self.db.run(
                                "INSERT INTO contents(size, quick) VALUES(?, ?)",
                                vec![Sql::Int(key.size), blob(quick.clone())],
                            )?;
                            self.db.last_insert_rowid()
                        }
                    }
                }
            };
            self.db.run(
                "INSERT INTO file_contents(file, content, size, mtime) VALUES(?, ?, ?, ?)
                 ON CONFLICT(file) DO UPDATE SET content = excluded.content, size = excluded.size, mtime = excluded.mtime",
                vec![
                    Sql::Int(file),
                    Sql::Int(content),
                    Sql::Int(key.size),
                    Sql::Double(key.mtime),
                ],
            )?;
            Ok(content)
        })
    }

    /// The content `file` is linked to, if any.
    pub fn content_of(&self, file: i64) -> Result<Option<ContentRecord>> {
        let mut out = None;
        self.db.query(
            &format!(
                "SELECT {CONTENT_COLUMNS} FROM file_contents fc JOIN contents c ON c.id = fc.content WHERE fc.file = ?"
            ),
            vec![Sql::Int(file)],
            |row| {
                out = content_record(row, 0);
                Ok(())
            },
        )?;
        Ok(out)
    }

    /// Every `files` row of `size` bytes (in id order) with its content link if it has one: the rows
    /// a new path could be a copy of. `files.size` has no index (the engine's layout is kept as is),
    /// so this is a scan; a caller with many lookups should group by size from its own rows.
    pub fn same_size_candidates(&self, size: i64) -> Result<Vec<SizeCandidate>> {
        let mut out = Vec::new();
        self.db.query(
            &format!(
                "SELECT f.id, f.path, f.state, {CONTENT_COLUMNS} FROM files f
                 LEFT JOIN file_contents fc ON fc.file = f.id LEFT JOIN contents c ON c.id = fc.content
                 WHERE f.size = ? ORDER BY f.id"
            ),
            vec![Sql::Int(size)],
            |row| {
                out.push(SizeCandidate {
                    file: row.int(0),
                    path: row.text(1).unwrap_or_default(),
                    state: row.text(2).unwrap_or_default(),
                    content: content_record(row, 3),
                });
                Ok(())
            },
        )?;
        Ok(out)
    }

    /// A copy of `src` found at `file.path`: a new `files` row (with its own name row, via
    /// `insert`) carrying the source's state/detail/info, a SQL copy of every non-name segment and
    /// its keyword row, and the source's content link. Vector blobs are copied inside SQLite; nothing
    /// is embedded or queued. The counter triggers see ordinary inserts and an update, so the
    /// counters stay exact.
    pub fn clone_file(&self, src: i64, file: &Candidate) -> Result<i64> {
        self.db.transaction(|| {
            let mut exists = false;
            self.db.query(
                "SELECT 1 FROM files WHERE id = ?",
                vec![Sql::Int(src)],
                |_| {
                    exists = true;
                    Ok(())
                },
            )?;
            if !exists {
                return Err(Error::Failure(format!("clone_file: no file row {src}")));
            }
            let id = self.insert(file)?;
            self.db.run(
                "UPDATE files SET (state, detail, info, indexed_at) =
                    (SELECT state, detail, info, indexed_at FROM files WHERE id = ?) WHERE id = ?",
                vec![Sql::Int(src), Sql::Int(id)],
            )?;
            let mut segments = Vec::new();
            self.db.query(
                "SELECT id FROM segments WHERE file = ? AND kind != 'name' ORDER BY id",
                vec![Sql::Int(src)],
                |row| {
                    segments.push(row.int(0));
                    Ok(())
                },
            )?;
            for segment in segments {
                self.db.run(
                    "INSERT INTO segments(file, kind, modality, loc, loc_end, excerpt, vec)
                     SELECT ?, kind, modality, loc, loc_end, excerpt, vec FROM segments WHERE id = ?",
                    vec![Sql::Int(id), Sql::Int(segment)],
                )?;
                let copy = self.db.last_insert_rowid();
                self.db.run(
                    "INSERT INTO fts(rowid, name, body, original) SELECT ?, name, body, original FROM fts WHERE rowid = ?",
                    vec![Sql::Int(copy), Sql::Int(segment)],
                )?;
            }
            self.db.run(
                "INSERT INTO file_contents(file, content, size, mtime) SELECT ?, content, ?, ? FROM file_contents WHERE file = ?",
                vec![
                    Sql::Int(id),
                    Sql::Int(file.size),
                    Sql::Double(file.mtime),
                    Sql::Int(src),
                ],
            )?;
            Ok(id)
        })
    }

    /// Makes `paths` the roots of the main index (`code = false`) or of the code index. A root
    /// already listed keeps its `added_at` and last walk; roots of the other kind are untouched.
    /// Paths are stored in the engine's one form (slashes + standardize), as `files.path` is.
    pub fn set_roots(&self, paths: &[String], code: bool) -> Result<()> {
        let wanted: Vec<String> = {
            let mut seen = HashSet::new();
            paths
                .iter()
                .map(|p| standard(p))
                .filter(|p| seen.insert(p.clone()))
                .collect()
        };
        self.db.transaction(|| {
            let mut listed = Vec::new();
            self.db.query(
                "SELECT path FROM roots WHERE code = ?",
                vec![Sql::Int(code as i64)],
                |row| {
                    listed.push(row.text(0).unwrap_or_default());
                    Ok(())
                },
            )?;
            for path in listed.iter().filter(|p| !wanted.contains(p)) {
                self.db
                    .run("DELETE FROM roots WHERE path = ?", vec![Sql::Text(path.clone())])?;
            }
            let at = now();
            for path in &wanted {
                self.db.run(
                    "INSERT INTO roots(path, code, added_at) VALUES(?, ?, ?) ON CONFLICT(path) DO UPDATE SET code = excluded.code",
                    vec![Sql::Text(path.clone()), Sql::Int(code as i64), Sql::Double(at)],
                )?;
            }
            Ok(())
        })
    }

    /// Every root, main-index roots first, each kind by path.
    pub fn roots(&self) -> Result<Vec<RootRecord>> {
        let mut out = Vec::new();
        self.db.query(
            "SELECT path, code, added_at, last_walk, last_report FROM roots ORDER BY code, path",
            [],
            |row| {
                out.push(RootRecord {
                    path: row.text(0).unwrap_or_default(),
                    code: row.int(1) != 0,
                    added_at: (!row.is_null(2)).then(|| row.double(2)),
                    last_walk: (!row.is_null(3)).then(|| row.double(3)),
                    last_report: row.text(4),
                });
                Ok(())
            },
        )?;
        Ok(out)
    }

    /// Stamps a finished walk of `root` with its report (JSON). An unlisted root is an error.
    pub fn record_walk(&self, root: &str, report: &str) -> Result<()> {
        self.db.run(
            "UPDATE roots SET last_walk = ?, last_report = ? WHERE path = ?",
            vec![
                Sql::Double(now()),
                Sql::Text(report.to_string()),
                Sql::Text(standard(root)),
            ],
        )?;
        if self.db.conn().changes() == 0 {
            return Err(Error::Failure(format!("record_walk: {root} is not a root")));
        }
        Ok(())
    }

    /// Deletes content records no file links to any more (no trigger does it; see the module doc).
    /// Returns how many went.
    pub fn gc_unlinked_contents(&self) -> Result<i64> {
        self.db.run(
            "DELETE FROM contents WHERE NOT EXISTS (SELECT 1 FROM file_contents fc WHERE fc.content = contents.id)",
            [],
        )?;
        Ok(self.db.conn().changes() as i64)
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use crate::index_store::{IndexStore, MAIN_FILE};

    /// An index an older build made (no side tables), while that build's helper holds the
    /// write lock, or on a share this user can't write.
    fn older_index(dir: &std::path::Path) {
        let store = IndexStore::open(dir, MAIN_FILE).expect("an index");
        for table in super::EXT_TABLES.iter().rev() {
            store
                .db
                .execute(&format!("DROP TABLE {table}"))
                .expect("drop a side table");
        }
        store
            .db
            .execute("DELETE FROM meta WHERE key = 'ext_version'")
            .expect("unstamp");
    }

    /// L8: opening an index (a search, `digup status`) writes nothing it must wait for. An
    /// older index whose writer is busy opens at once, without the side tables, and its reads
    /// (search, counts, the queue) work; a writer (`ensure_ext`) still adds them.
    #[test]
    fn a_reader_opens_an_older_index_its_writer_holds_without_waiting() {
        let tmp = tempfile::tempdir().expect("a temp folder");
        older_index(tmp.path());
        let writer = rusqlite::Connection::open(tmp.path().join(MAIN_FILE)).expect("a writer");
        writer
            .execute_batch("BEGIN IMMEDIATE")
            .expect("the writer's lock");

        let started = Instant::now();
        let store = IndexStore::open(tmp.path(), MAIN_FILE).expect("a reader opens");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "waited {:?} for the writer",
            started.elapsed()
        );
        assert_eq!(store.pending_count().expect("counts read"), 0);
        assert!(store
            .pending(None, None)
            .expect("the queue reads")
            .is_empty());
        store.counts().expect("status reads");

        writer.execute_batch("COMMIT").expect("the writer is done");
        store.ensure_ext().expect("a writer adds the side tables");
        assert_eq!(super::stamped(&store.db).unwrap(), super::EXT_VERSION);
        assert_eq!(store.pending_count().expect("counts read"), 0);
    }
}
