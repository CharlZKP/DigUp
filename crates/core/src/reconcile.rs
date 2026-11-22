//! Reconciliation of a crawl against the index — what `Indexer::sync` (and so a Recheck) does with
//! every file: unchanged, touched, changed, moved (by identity or by content), copied, added,
//! deferred, kept (an online-only placeholder) or removed. No Swift counterpart: a DigUp-RS
//! extension (plan-rust.md §2.4, `ext_version` 1).
//!
//! [`plan`] is a pure function of the crawl, the index's rows and a [`HashLookup`] (the disk and
//! the stored content links); the caller applies the [`Plan`] in its one transaction. Rules:
//!
//! - **Identity first.** A new path whose known `device:inode` equals exactly one row whose path
//!   was not seen this crawl, with the same size and mtime, is that row moved (`(0, 0)` means
//!   unknown and is never a key; see `crawler::file_info`). An identity whose stat differs is not
//!   taken on identity alone — ext4 and tmpfs hand a freed inode to the next file at once — and
//!   falls through to the content rules.
//! - **Content only where it can decide something.** A file is read (full SHA-256, the only proof
//!   of sameness) only when (a) its path is known, its size is the same and only its mtime moved,
//!   and the row has a stored hash to compare with (a touch); or (b) it is at a new path not
//!   matched by identity and some row of the same size could be compared with it (a stored hash,
//!   or a present file that can be read). Most media sizes are unique, so most walks read
//!   nothing. Each file is read at most once per plan; each row's stored hash is asked once.
//! - **Never read a placeholder.** Dataless (online-only) files are not candidates; their rows
//!   are kept untouched and only their stored hash may be used. A placeholder at a new path is
//!   a row that vanished with the same file name, size and mtime when exactly one fits (a moved
//!   online-only folder); it is re-pathed unread.
//! - **Never one row onto two files, never two rows onto one file.** A row is claimed by at most
//!   one move; a second file with the same bytes is a copy of it, and an ambiguous identity (two
//!   vanished rows with one identity: hard links) is decided by content instead.
//! - **Vectors are per kind.** A move that changes the kind (`a.txt` renamed `a.pdf`) keeps the
//!   row but queues it again; only a done row of the same kind is a copy source.
//! - **Inode reuse at the same size and mtime is a move** (accepted): on ext4, tmpfs or FAT a
//!   new file can take a deleted one's identity, and with the exact same size and mtime it is
//!   taken for that file moved, unread. Ruling it out would mean reading every moved file.
//! - **Unproven is new.** Anything not proven the same is added and embedded: no data is lost,
//!   at worst some work is repeated.

use std::collections::{HashMap, HashSet};

use serde::Serialize;

use crate::model::{Candidate, FileKind, FileRecord};

/// The outcome of reading a file whole for its SHA-256.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Hashed {
    /// Lowercase hex, as `content_hash::full` gives it.
    Hash(String),
    /// The file changed while it was read (size or mtime moved, or it grew): decide later.
    Unstable,
    /// Not readable (gone, no permission, a placeholder): treated as "no proof".
    Unavailable,
}

/// The disk and the stored content links, as `plan` sees them.
pub trait HashLookup {
    /// The full hash stored for `row`, only if it was taken at the row's size and mtime.
    fn stored(&mut self, row: &FileRecord) -> Option<String>;
    /// Reads the file at `path` (stat-ed as `size`/`mtime`) whole. Never called for a dataless
    /// file.
    fn live(&mut self, path: &str, size: i64, mtime: f64) -> Hashed;
}

/// A file the crawl left out as an online-only placeholder: its path, and its stat when the
/// caller has it (`CrawlReport::dataless` does). Without a stat it is only kept, never taken as
/// a move.
pub trait Placeholder {
    fn path(&self) -> &str;
    fn stat(&self) -> Option<(i64, f64)>;
}

impl Placeholder for String {
    fn path(&self) -> &str {
        self
    }
    fn stat(&self) -> Option<(i64, f64)> {
        None
    }
}

impl Placeholder for (String, i64, f64) {
    fn path(&self) -> &str {
        &self.0
    }
    fn stat(&self) -> Option<(i64, f64)> {
        Some((self.1, self.2))
    }
}

/// One decision. `at` is the candidate's index in the crawl, `id`/`src` a `files.id`.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// Same path, size, mtime and kind.
    Unchanged { id: i64 },
    /// Unchanged, but the row's identity is unknown (`(0, 0)`: an older build, a failed open)
    /// or another than the file's known one (a remount's new device): the row takes the file's.
    /// Counted as unchanged.
    Reidentified { id: i64, at: usize },
    /// Same path and bytes, a new mtime: the row takes the new stat, nothing is embedded.
    Touched { id: i64, at: usize, hash: String },
    /// Same path, other bytes (or kind): queued again. `hash` is the new content when it was read.
    Changed {
        id: i64,
        at: usize,
        hash: Option<String>,
    },
    /// A vanished row found at a new path by identity (same size and mtime): re-pathed.
    Moved { id: i64, at: usize },
    /// A vanished row found at a new path (by identity, or by content: `hash`) as a file of
    /// another kind (`a.txt` renamed `a.pdf`): re-pathed, takes the new stat, queued again.
    MovedRequeued {
        id: i64,
        at: usize,
        hash: Option<String>,
    },
    /// A vanished row found at a new path by content (a cross-volume move, copy + delete, an
    /// identity the OS doesn't give): re-pathed, takes the new stat.
    MovedByHash { id: i64, at: usize, hash: String },
    /// The same bytes as a row that is still there: a new row with that row's vectors.
    Copied { src: i64, at: usize, hash: String },
    /// New: inserted and queued.
    Added { at: usize, hash: Option<String> },
    /// The file changed while it was read: left as it is (a known row) or not inserted yet (a
    /// new path) until the next sync; nothing queued.
    Deferred { id: Option<i64>, at: usize },
    /// A known file that is now an online-only placeholder: kept, not read.
    KeptDataless { id: i64 },
    /// A vanished row found at a new path as an online-only placeholder (`to`: its place in
    /// `dataless`), by name, size and mtime: re-pathed, never read.
    MovedDataless { id: i64, to: usize },
    /// Not seen, not matched, not under a root that vanished mid-walk.
    Removed { id: i64 },
}

/// A present row that was read during planning: its content is linked so later syncs needn't
/// read it again.
#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    pub id: i64,
    pub size: i64,
    pub mtime: f64,
    pub hash: String,
}

/// What a sync or a Recheck found. `modified` is the engine's `changed`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct RecheckReport {
    pub added: i64,
    pub removed: i64,
    pub moved: i64,
    /// Of `moved`, those matched by content rather than identity.
    pub moved_by_hash: i64,
    pub copied: i64,
    pub modified: i64,
    pub unchanged: i64,
    pub touched: i64,
    pub deferred: i64,
    pub kept_dataless: i64,
    /// Files read whole to decide.
    pub hashed: i64,
}

impl RecheckReport {
    /// One JSON object (the `roots.last_report` form).
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}

/// The decisions in crawl order (one per candidate), then moved placeholders in `dataless` order,
/// then the kept and removed rows in the order `existing` listed them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Plan {
    pub actions: Vec<Action>,
    /// Present rows read while planning, to link to their content before anything else.
    pub links: Vec<Link>,
    pub report: RecheckReport,
}

#[derive(Debug, Clone, PartialEq)]
enum Status {
    /// Path not seen this crawl, not claimed.
    Unseen,
    /// Online-only placeholder.
    Kept,
    /// Still there; `live` is where it can be read (its current path and stat), `None` when its
    /// hash is already known.
    Present { live: Option<(String, i64, f64)> },
    /// Changed or deferred: its vectors are not the bytes on disk.
    Gone,
}

fn identity(device: u64, inode: u64) -> Option<(u64, u64)> {
    (device != 0 || inode != 0).then_some((device, inode))
}

/// The last path component (either separator: the index stores Windows paths as they are).
fn file_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

fn same_time(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.001
}

/// Rows whose vectors are worth copying: done ones. A pending or partial row is embedded as a
/// new file; a failed or skipped one too, since its failure may be its path's or its moment's
/// (MAX_PATH, a sharing violation, permissions) rather than its bytes'.
fn copyable(row: &FileRecord) -> bool {
    row.state == "done"
}

struct Planner<'a> {
    existing: &'a [FileRecord],
    hashes: &'a mut dyn HashLookup,
    status: Vec<Status>,
    claimed: HashSet<usize>,
    /// Row index → hash known this plan (touched, moved by hash, read live).
    known: HashMap<usize, String>,
    stored: HashMap<usize, Option<String>>,
    live: HashMap<String, Hashed>,
    links: Vec<Link>,
    linked: HashSet<usize>,
    hashed: i64,
}

impl Planner<'_> {
    fn stored(&mut self, row: usize) -> Option<String> {
        if let Some(found) = self.stored.get(&row) {
            return found.clone();
        }
        let found = self.hashes.stored(&self.existing[row]);
        self.stored.insert(row, found.clone());
        found
    }

    fn live(&mut self, path: &str, size: i64, mtime: f64) -> Hashed {
        if let Some(found) = self.live.get(path) {
            return found.clone();
        }
        self.hashed += 1;
        let found = self.hashes.live(path, size, mtime);
        self.live.insert(path.to_string(), found.clone());
        found
    }

    /// A row's hash for comparing with a new file, reading it only if it is present and has none
    /// stored. Unseen and kept rows are never read.
    fn row_hash(&mut self, row: usize) -> Option<String> {
        if let Some(hash) = self.known.get(&row) {
            return Some(hash.clone());
        }
        if let Some(hash) = self.stored(row) {
            return Some(hash);
        }
        let Status::Present {
            live: Some((path, size, mtime)),
        } = self.status[row].clone()
        else {
            return None;
        };
        match self.live(&path, size, mtime) {
            Hashed::Hash(hash) => {
                self.known.insert(row, hash.clone());
                if self.linked.insert(row) {
                    let record = &self.existing[row];
                    self.links.push(Link {
                        id: record.id,
                        size: record.size,
                        mtime: record.mtime,
                        hash: hash.clone(),
                    });
                }
                Some(hash)
            }
            _ => None,
        }
    }

    /// Whether `row` can give its vectors to a new file of `kind` (vectors are made per kind).
    fn copy_source(&self, row: usize, kind: FileKind) -> bool {
        matches!(self.status[row], Status::Present { .. } | Status::Kept)
            && copyable(&self.existing[row])
            && self.existing[row].kind == kind
    }
}

/// Decides what a sync does with `candidates` (the crawl) against `existing` (the index's rows
/// under the crawled roots). `dataless`: `(path, size, mtime)` of the files the crawl left out as
/// online-only placeholders (`CrawlReport::dataless`);
/// `keep_under`: path prefixes (folder bounds) of roots that vanished mid-walk, whose rows stay.
pub fn plan<D: Placeholder>(
    candidates: &[Candidate],
    existing: &[FileRecord],
    dataless: &[D],
    keep_under: &[String],
    hashes: &mut dyn HashLookup,
) -> Plan {
    let placeholders = dataless;
    let dataless: HashSet<&str> = dataless.iter().map(Placeholder::path).collect();
    let seen: HashSet<&str> = candidates.iter().map(|c| c.path.as_str()).collect();
    let mut by_path: HashMap<&str, usize> = HashMap::new();
    let mut by_identity: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
    let mut by_size: HashMap<i64, Vec<usize>> = HashMap::new();
    let mut status = Vec::with_capacity(existing.len());
    for (index, row) in existing.iter().enumerate() {
        by_path.insert(row.path.as_str(), index);
        if let Some(key) = identity(row.device, row.inode) {
            by_identity.entry(key).or_default().push(index);
        }
        by_size.entry(row.size).or_default().push(index);
        status.push(if dataless.contains(row.path.as_str()) {
            Status::Kept
        } else if seen.contains(row.path.as_str()) {
            Status::Present { live: None }
        } else {
            Status::Unseen
        });
    }
    // Lowest id first wherever several rows could match, so a plan doesn't depend on row order.
    for rows in by_size.values_mut().chain(by_identity.values_mut()) {
        rows.sort_by_key(|&index| existing[index].id);
    }

    let mut p = Planner {
        existing,
        hashes,
        status,
        claimed: HashSet::new(),
        known: HashMap::new(),
        stored: HashMap::new(),
        live: HashMap::new(),
        links: Vec::new(),
        linked: HashSet::new(),
        hashed: 0,
    };
    let mut actions: Vec<Option<Action>> = vec![None; candidates.len()];
    let mut by_content: Vec<usize> = Vec::new();

    // Known paths, then moves by identity.
    for (at, file) in candidates.iter().enumerate() {
        if let Some(&index) = by_path.get(file.path.as_str()) {
            let row = &existing[index];
            let id = row.id;
            let action = if row.kind != file.kind || row.size != file.size {
                Action::Changed { id, at, hash: None }
            } else if same_time(row.mtime, file.mtime) {
                // Path, size and mtime agree, so the file's own identity is the row's from now
                // on: a row an older build left at `0:0`, or one a remount renumbered, gets
                // moves by identity again. An unknown one never replaces a known one. (This is
                // no identity match: that rule, for new paths, still asks for size + mtime.)
                match identity(file.device, file.inode) {
                    Some(known) if identity(row.device, row.inode) != Some(known) => {
                        Action::Reidentified { id, at }
                    }
                    _ => Action::Unchanged { id },
                }
            } else if p.stored(index).is_none() {
                Action::Changed { id, at, hash: None }
            } else {
                let before = p.stored(index);
                match p.live(&file.path, file.size, file.mtime) {
                    Hashed::Hash(hash) if Some(&hash) == before.as_ref() => {
                        Action::Touched { id, at, hash }
                    }
                    Hashed::Hash(hash) => Action::Changed {
                        id,
                        at,
                        hash: Some(hash),
                    },
                    Hashed::Unstable => Action::Deferred { id: Some(id), at },
                    Hashed::Unavailable => Action::Changed { id, at, hash: None },
                }
            };
            p.status[index] = match &action {
                Action::Unchanged { .. } | Action::Reidentified { .. } => Status::Present {
                    live: Some((file.path.clone(), file.size, file.mtime)),
                },
                Action::Touched { hash, .. } => {
                    p.known.insert(index, hash.clone());
                    Status::Present { live: None }
                }
                _ => Status::Gone,
            };
            actions[at] = Some(action);
            continue;
        }
        let matches: Vec<usize> = identity(file.device, file.inode)
            .and_then(|key| by_identity.get(&key))
            .map(|rows| {
                rows.iter()
                    .copied()
                    .filter(|&index| {
                        let row = &existing[index];
                        p.status[index] == Status::Unseen
                            && !p.claimed.contains(&index)
                            && row.size == file.size
                            && same_time(row.mtime, file.mtime)
                    })
                    .collect()
            })
            .unwrap_or_default();
        if let [index] = matches[..] {
            p.claimed.insert(index);
            // Requeued for another kind: its vectors are no copy source.
            p.status[index] = if existing[index].kind == file.kind {
                Status::Present {
                    live: Some((file.path.clone(), file.size, file.mtime)),
                }
            } else {
                Status::Gone
            };
            let id = existing[index].id;
            actions[at] = Some(if existing[index].kind == file.kind {
                Action::Moved { id, at }
            } else {
                Action::MovedRequeued { id, at, hash: None }
            });
        } else {
            by_content.push(at);
        }
    }

    // New paths no identity explained: by content, where a row of that size could tell.
    for at in by_content {
        let file = &candidates[at];
        let group: Vec<usize> = by_size.get(&file.size).cloned().unwrap_or_default();
        let unseen: Vec<usize> = group
            .iter()
            .copied()
            .filter(|&index| p.status[index] == Status::Unseen && !p.claimed.contains(&index))
            .collect();
        let movable: Vec<(usize, String)> = unseen
            .into_iter()
            .filter_map(|index| p.stored(index).map(|hash| (index, hash)))
            .collect();
        let sources: Vec<usize> = group
            .iter()
            .copied()
            .filter(|&index| p.copy_source(index, file.kind))
            .collect();
        let can_compare = !movable.is_empty()
            || sources.iter().any(|&index| {
                p.known.contains_key(&index)
                    || matches!(p.status[index], Status::Present { live: Some(_) })
                    || p.stored(index).is_some()
            });
        if !can_compare {
            actions[at] = Some(Action::Added { at, hash: None });
            continue;
        }
        let hash = match p.live(&file.path, file.size, file.mtime) {
            Hashed::Hash(hash) => hash,
            Hashed::Unstable => {
                actions[at] = Some(Action::Deferred { id: None, at });
                continue;
            }
            Hashed::Unavailable => {
                actions[at] = Some(Action::Added { at, hash: None });
                continue;
            }
        };
        if let Some(&(index, _)) = movable.iter().find(|(_, stored)| *stored == hash) {
            p.claimed.insert(index);
            p.known.insert(index, hash.clone());
            p.status[index] = if existing[index].kind == file.kind {
                Status::Present { live: None }
            } else {
                Status::Gone
            };
            let id = existing[index].id;
            actions[at] = Some(if existing[index].kind == file.kind {
                Action::MovedByHash { id, at, hash }
            } else {
                Action::MovedRequeued {
                    id,
                    at,
                    hash: Some(hash),
                }
            });
            continue;
        }
        let mut source = None;
        for index in sources {
            if p.row_hash(index).as_ref() == Some(&hash) {
                source = Some(index);
                break;
            }
        }
        actions[at] = Some(match source {
            Some(index) => Action::Copied {
                src: existing[index].id,
                at,
                hash,
            },
            None => Action::Added {
                at,
                hash: Some(hash),
            },
        });
    }

    let mut out: Vec<Action> = actions.into_iter().flatten().collect();

    // Placeholders at new paths (an online-only folder moved, or moved on another device): a
    // vanished row no readable file claimed, with the same file name, size and mtime and no
    // other row fitting as well, is that file re-pathed. Nothing can be read to prove it, so
    // all three must agree and the match must be the only one.
    for (to, placeholder) in placeholders.iter().enumerate() {
        let path = placeholder.path();
        let Some((size, mtime)) = placeholder.stat() else {
            continue;
        };
        if by_path.contains_key(path) {
            continue;
        }
        let name = file_name(path);
        let fits: Vec<usize> = by_size
            .get(&size)
            .map(|rows| {
                rows.iter()
                    .copied()
                    .filter(|&index| {
                        let row = &existing[index];
                        p.status[index] == Status::Unseen
                            && !p.claimed.contains(&index)
                            && same_time(row.mtime, mtime)
                            && file_name(&row.path) == name
                    })
                    .collect()
            })
            .unwrap_or_default();
        if let [index] = fits[..] {
            p.claimed.insert(index);
            p.status[index] = Status::Kept;
            out.push(Action::MovedDataless {
                id: existing[index].id,
                to,
            });
        }
    }
    for (index, row) in existing.iter().enumerate() {
        match p.status[index] {
            Status::Kept if !p.claimed.contains(&index) => {
                out.push(Action::KeptDataless { id: row.id })
            }
            Status::Unseen
                if !p.claimed.contains(&index)
                    && !keep_under
                        .iter()
                        .any(|prefix| row.path.starts_with(prefix.as_str())) =>
            {
                out.push(Action::Removed { id: row.id })
            }
            _ => {}
        }
    }

    let mut report = RecheckReport {
        hashed: p.hashed,
        ..RecheckReport::default()
    };
    for action in &out {
        match action {
            Action::Unchanged { .. } | Action::Reidentified { .. } => report.unchanged += 1,
            Action::Touched { .. } => report.touched += 1,
            Action::Changed { .. } => report.modified += 1,
            Action::Moved { .. } => report.moved += 1,
            Action::MovedByHash { .. } | Action::MovedRequeued { hash: Some(_), .. } => {
                report.moved += 1;
                report.moved_by_hash += 1;
            }
            Action::MovedRequeued { hash: None, .. } => report.moved += 1,
            Action::Copied { .. } => report.copied += 1,
            Action::Added { .. } => report.added += 1,
            Action::Deferred { .. } => report.deferred += 1,
            Action::KeptDataless { .. } => report.kept_dataless += 1,
            Action::MovedDataless { .. } => report.moved += 1,
            Action::Removed { .. } => report.removed += 1,
        }
    }
    Plan {
        actions: out,
        links: p.links,
        report,
    }
}
