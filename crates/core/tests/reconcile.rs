//! `reconcile::plan` row by row (plan-rust.md §2.4), in memory: a fake `HashLookup` stands in for
//! the disk and the content links, counts every read and panics on a dataless path.

use std::collections::{HashMap, HashSet};

use digup_core::model::{Candidate, FileKind, FileRecord};
use digup_core::reconcile::{plan, Action, HashLookup, Hashed, Plan};

#[derive(Default)]
struct Fake {
    /// path → what a live read of it gives
    disk: HashMap<String, Hashed>,
    /// row id → stored full hash (valid for the row's stat)
    stored: HashMap<i64, String>,
    /// paths that must never be read (dataless placeholders)
    never: HashSet<String>,
    live_calls: Vec<String>,
    stored_calls: Vec<i64>,
}

impl HashLookup for Fake {
    fn stored(&mut self, row: &FileRecord) -> Option<String> {
        self.stored_calls.push(row.id);
        self.stored.get(&row.id).cloned()
    }

    fn live(&mut self, path: &str, _size: i64, _mtime: f64) -> Hashed {
        assert!(!self.never.contains(path), "read a dataless file: {path}");
        self.live_calls.push(path.to_string());
        self.disk.get(path).cloned().unwrap_or(Hashed::Unavailable)
    }
}

fn row(id: i64, path: &str, size: i64, mtime: f64, device: u64, inode: u64) -> FileRecord {
    FileRecord {
        id,
        path: path.to_string(),
        kind: FileKind::Doc,
        size,
        mtime,
        inode,
        device,
        state: "done".to_string(),
        detail: None,
    }
}

fn cand(path: &str, size: i64, mtime: f64, device: u64, inode: u64) -> Candidate {
    Candidate {
        path: path.to_string(),
        kind: FileKind::Doc,
        size,
        mtime,
        inode,
        device,
    }
}

fn h(text: &str) -> Hashed {
    Hashed::Hash(text.to_string())
}

fn run(candidates: &[Candidate], existing: &[FileRecord], fake: &mut Fake) -> Plan {
    plan::<String>(candidates, existing, &[], &[], fake)
}

#[test]
fn rule1_same_path_same_stat_is_unchanged_and_reads_nothing() {
    let mut fake = Fake::default();
    let p = run(
        &[cand("/r/a", 10, 1.0, 1, 5)],
        &[row(1, "/r/a", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(p.actions, vec![Action::Unchanged { id: 1 }]);
    assert!(fake.live_calls.is_empty() && fake.stored_calls.is_empty());
    assert_eq!(p.report.unchanged, 1);
    assert_eq!(p.report.hashed, 0);
}

#[test]
fn rule2_touched_when_the_stored_hash_equals_the_new_one() {
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.disk.insert("/r/a".into(), h("aa"));
    let p = run(
        &[cand("/r/a", 10, 9.0, 1, 5)],
        &[row(1, "/r/a", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![Action::Touched {
            id: 1,
            at: 0,
            hash: "aa".into()
        }]
    );
    assert_eq!(p.report.touched, 1);
    assert_eq!(p.report.modified, 0);
}

#[test]
fn rule3_same_size_new_bytes_is_changed_and_a_size_change_hashes_nothing() {
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.disk.insert("/r/a".into(), h("bb"));
    let p = run(
        &[cand("/r/a", 10, 9.0, 1, 5), cand("/r/b", 99, 9.0, 1, 6)],
        &[row(1, "/r/a", 10, 1.0, 1, 5), row(2, "/r/b", 20, 1.0, 1, 6)],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![
            Action::Changed {
                id: 1,
                at: 0,
                hash: Some("bb".into())
            },
            Action::Changed {
                id: 2,
                at: 1,
                hash: None
            },
        ]
    );
    assert_eq!(fake.live_calls, vec!["/r/a".to_string()]);
    assert_eq!(p.report.modified, 2);
}

#[test]
fn rule3_mtime_change_without_a_stored_hash_is_changed_without_reading() {
    let mut fake = Fake::default();
    let p = run(
        &[cand("/r/a", 10, 9.0, 1, 5)],
        &[row(1, "/r/a", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![Action::Changed {
            id: 1,
            at: 0,
            hash: None
        }]
    );
    assert!(fake.live_calls.is_empty());
}

#[test]
fn rule3_a_kind_change_is_changed() {
    let mut fake = Fake::default();
    let mut c = cand("/r/a", 10, 1.0, 1, 5);
    c.kind = FileKind::Pdf;
    let p = run(&[c], &[row(1, "/r/a", 10, 1.0, 1, 5)], &mut fake);
    assert!(matches!(p.actions[0], Action::Changed { id: 1, .. }));
}

#[test]
fn rule5_identity_move_reads_nothing() {
    let mut fake = Fake::default();
    let p = run(
        &[cand("/r/new/a", 10, 1.0, 1, 5)],
        &[row(1, "/r/a", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(p.actions, vec![Action::Moved { id: 1, at: 0 }]);
    assert!(fake.live_calls.is_empty());
    assert_eq!(p.report.moved, 1);
    assert_eq!(p.report.removed, 0);
}

/// Rule 6 is applied conservatively: an identity match whose size/mtime differ is not taken on
/// identity alone (ext4/tmpfs reuse a freed inode at once: delete A, create B). It falls through
/// to the hash rules and, unproven, is a new file while the old row goes.
#[test]
fn rule6_identity_match_with_other_stat_is_not_a_move_on_identity_alone() {
    let mut fake = Fake::default();
    let p = run(
        &[cand("/r/b", 10, 7.0, 1, 5)],
        &[row(1, "/r/a", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![
            Action::Added { at: 0, hash: None },
            Action::Removed { id: 1 }
        ]
    );
    assert!(
        fake.live_calls.is_empty(),
        "no row of that size has a hash to compare with: nothing is read"
    );
}

#[test]
fn rule7_a_copy_of_a_present_row_is_cloned() {
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.disk.insert("/r/copy".into(), h("aa"));
    let p = run(
        &[cand("/r/a", 10, 1.0, 1, 5), cand("/r/copy", 10, 3.0, 1, 9)],
        &[row(1, "/r/a", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![
            Action::Unchanged { id: 1 },
            Action::Copied {
                src: 1,
                at: 1,
                hash: "aa".into()
            },
        ]
    );
    assert!(p.links.is_empty(), "the source's hash was already stored");
    assert_eq!(p.report.copied, 1);
}

#[test]
fn rule7_a_present_source_without_a_stored_hash_is_hashed_live_once_and_linked() {
    let mut fake = Fake::default();
    fake.disk.insert("/r/a".into(), h("aa"));
    fake.disk.insert("/r/c1".into(), h("aa"));
    fake.disk.insert("/r/c2".into(), h("aa"));
    let p = run(
        &[
            cand("/r/a", 10, 1.0, 1, 5),
            cand("/r/c1", 10, 3.0, 1, 8),
            cand("/r/c2", 10, 3.0, 1, 9),
        ],
        &[row(1, "/r/a", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert!(matches!(p.actions[1], Action::Copied { src: 1, at: 1, .. }));
    assert!(matches!(p.actions[2], Action::Copied { src: 1, at: 2, .. }));
    let mut reads = fake.live_calls.clone();
    reads.sort();
    assert_eq!(reads, vec!["/r/a", "/r/c1", "/r/c2"], "each file read once");
    assert_eq!(p.report.hashed, 3);
    assert_eq!(p.links.len(), 1);
    assert_eq!(p.links[0].id, 1);
    assert_eq!(p.links[0].hash, "aa");
}

#[test]
fn rule7_a_pending_source_is_not_cloned() {
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.disk.insert("/r/copy".into(), h("aa"));
    let mut src = row(1, "/r/a", 10, 1.0, 1, 5);
    src.state = "pending".into();
    let p = run(
        &[cand("/r/a", 10, 1.0, 1, 5), cand("/r/copy", 10, 3.0, 1, 9)],
        &[src],
        &mut fake,
    );
    assert_eq!(p.actions[1], Action::Added { at: 1, hash: None });
    assert!(
        fake.live_calls.is_empty(),
        "nothing worth comparing with: not read"
    );
}

#[test]
fn rule7_an_equal_size_but_other_bytes_is_added() {
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.disk.insert("/r/other".into(), h("zz"));
    let p = run(
        &[cand("/r/a", 10, 1.0, 1, 5), cand("/r/other", 10, 3.0, 1, 9)],
        &[row(1, "/r/a", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(
        p.actions[1],
        Action::Added {
            at: 1,
            hash: Some("zz".into())
        }
    );
}

#[test]
fn rule8_hash_equal_to_an_unseen_row_is_a_move_by_hash() {
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.disk.insert("/r/elsewhere/a".into(), h("aa"));
    let p = run(
        &[cand("/r/elsewhere/a", 10, 5.0, 2, 77)],
        &[row(1, "/r/a", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![Action::MovedByHash {
            id: 1,
            at: 0,
            hash: "aa".into()
        }]
    );
    assert_eq!(p.report.moved, 1);
    assert_eq!(p.report.removed, 0);
}

#[test]
fn rule8_one_row_never_moves_onto_two_candidates() {
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.disk.insert("/r/x/a".into(), h("aa"));
    fake.disk.insert("/r/y/a".into(), h("aa"));
    let p = run(
        &[
            cand("/r/x/a", 10, 5.0, 2, 77),
            cand("/r/y/a", 10, 5.0, 2, 78),
        ],
        &[row(1, "/r/a", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![
            Action::MovedByHash {
                id: 1,
                at: 0,
                hash: "aa".into()
            },
            Action::Copied {
                src: 1,
                at: 1,
                hash: "aa".into()
            },
        ]
    );
}

#[test]
fn rule8_two_rows_never_move_onto_one_candidate() {
    // Two vanished duplicates, one new path: one row moves, the other is removed (same bytes).
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.stored.insert(2, "aa".into());
    fake.disk.insert("/r/n".into(), h("aa"));
    let p = run(
        &[cand("/r/n", 10, 5.0, 2, 77)],
        &[row(2, "/r/b", 10, 1.0, 1, 6), row(1, "/r/a", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![
            Action::MovedByHash {
                id: 1,
                at: 0,
                hash: "aa".into()
            },
            Action::Removed { id: 2 },
        ]
    );
}

#[test]
fn rule8_identity_shared_by_two_vanished_rows_is_ambiguous_and_goes_by_hash() {
    // Two hard-linked rows (same identity) vanished; one new path with that identity.
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.stored.insert(2, "aa".into());
    fake.disk.insert("/r/n".into(), h("aa"));
    let p = run(
        &[cand("/r/n", 10, 1.0, 1, 5)],
        &[row(1, "/r/a", 10, 1.0, 1, 5), row(2, "/r/b", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(p.report.moved, 1);
    assert_eq!(p.report.removed, 1);
    assert!(matches!(p.actions[0], Action::MovedByHash { id: 1, .. }));
}

#[test]
fn rule9_nothing_of_that_size_is_added_without_reading() {
    let mut fake = Fake::default();
    let p = run(
        &[cand("/r/new", 33, 1.0, 1, 9)],
        &[row(1, "/r/a", 10, 1.0, 1, 5), row(2, "/r/b", 10, 1.0, 1, 6)],
        &mut fake,
    );
    assert_eq!(p.actions[0], Action::Added { at: 0, hash: None });
    assert!(fake.live_calls.is_empty() && fake.stored_calls.is_empty());
    assert_eq!(p.report.added, 1);
    assert_eq!(p.report.removed, 2);
}

#[test]
fn rule10_unseen_and_unmatched_is_removed() {
    let mut fake = Fake::default();
    let p = run(&[], &[row(1, "/r/a", 10, 1.0, 1, 5)], &mut fake);
    assert_eq!(p.actions, vec![Action::Removed { id: 1 }]);
    assert_eq!(p.report.removed, 1);
}

#[test]
fn rule11_rows_under_a_vanished_root_are_kept() {
    let mut fake = Fake::default();
    let p = plan::<String>(
        &[],
        &[row(1, "/r/a", 10, 1.0, 1, 5), row(2, "/s/b", 10, 1.0, 1, 6)],
        &[],
        &["/r/".to_string()],
        &mut fake,
    );
    assert_eq!(p.actions, vec![Action::Removed { id: 2 }]);
}

#[test]
fn rule12_an_unstable_read_is_deferred_and_nothing_is_queued() {
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.disk.insert("/r/a".into(), Hashed::Unstable);
    fake.disk.insert("/r/grow".into(), Hashed::Unstable);
    fake.stored.insert(2, "bb".into());
    let p = run(
        &[cand("/r/a", 10, 9.0, 1, 5), cand("/r/grow", 10, 9.0, 1, 7)],
        &[
            row(1, "/r/a", 10, 1.0, 1, 5),
            row(2, "/r/gone", 10, 1.0, 1, 6),
        ],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![
            Action::Deferred { id: Some(1), at: 0 },
            Action::Deferred { id: None, at: 1 },
            Action::Removed { id: 2 },
        ]
    );
    assert_eq!(p.report.deferred, 2);
    assert_eq!((p.report.added, p.report.modified), (0, 0));
}

#[test]
fn rule13_a_hard_link_to_a_seen_row_is_not_a_move() {
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.disk.insert("/r/link".into(), h("aa"));
    let p = run(
        &[cand("/r/a", 10, 1.0, 1, 5), cand("/r/link", 10, 1.0, 1, 5)],
        &[row(1, "/r/a", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![
            Action::Unchanged { id: 1 },
            Action::Copied {
                src: 1,
                at: 1,
                hash: "aa".into()
            },
        ]
    );
    assert_eq!(p.report.moved, 0);
}

#[test]
fn rule14_two_unknown_identity_rows_and_an_unknown_new_path_is_added() {
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.stored.insert(2, "bb".into());
    fake.disk.insert("/r/n".into(), h("cc"));
    let p = run(
        &[cand("/r/n", 10, 1.0, 0, 0)],
        &[row(1, "/r/a", 10, 1.0, 0, 0), row(2, "/r/b", 10, 1.0, 0, 0)],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![
            Action::Added {
                at: 0,
                hash: Some("cc".into())
            },
            Action::Removed { id: 1 },
            Action::Removed { id: 2 },
        ]
    );
}

#[test]
fn rule14_unknown_identity_moves_by_hash() {
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.disk.insert("/r/n".into(), h("aa"));
    let p = run(
        &[cand("/r/n", 10, 1.0, 0, 0)],
        &[row(1, "/r/a", 10, 1.0, 0, 0)],
        &mut fake,
    );
    assert!(matches!(p.actions[0], Action::MovedByHash { id: 1, .. }));
}

#[test]
fn rule15_a_known_file_gone_dataless_is_kept_and_never_read() {
    let mut fake = Fake::default();
    fake.never.insert("/r/cloud".into());
    fake.stored.insert(1, "aa".into());
    fake.disk.insert("/r/copy".into(), h("aa"));
    let p = plan(
        &[cand("/r/copy", 10, 3.0, 1, 9)],
        &[row(1, "/r/cloud", 10, 1.0, 1, 5)],
        &[("/r/cloud".to_string(), 10, 1.0)],
        &[],
        &mut fake,
    );
    // Kept, not removed, and not "moved" away from its placeholder; a copy may still use its
    // stored hash (no read of the placeholder).
    assert_eq!(
        p.actions,
        vec![
            Action::Copied {
                src: 1,
                at: 0,
                hash: "aa".into()
            },
            Action::KeptDataless { id: 1 },
        ]
    );
    assert_eq!(p.report.kept_dataless, 1);
    assert_eq!(p.report.removed, 0);
}

#[test]
fn a_subtree_moved_without_identity_hashes_each_new_file_once() {
    let mut fake = Fake::default();
    let mut rows = Vec::new();
    let mut cands = Vec::new();
    for i in 0..50 {
        rows.push(row(i + 1, &format!("/r/old/{i}"), 10, 1.0, 0, 0));
        fake.stored.insert(i + 1, format!("h{i}"));
        let new = format!("/r/new/{i}");
        fake.disk.insert(new.clone(), h(&format!("h{i}")));
        cands.push(cand(&new, 10, 2.0, 0, 0));
    }
    let p = run(&cands, &rows, &mut fake);
    assert_eq!(p.report.moved, 50);
    assert_eq!(p.report.removed, 0);
    assert_eq!(p.report.hashed, 50);
    assert_eq!(fake.live_calls.len(), 50);
    let unique: HashSet<i64> = fake.stored_calls.iter().copied().collect();
    assert_eq!(
        unique.len(),
        fake.stored_calls.len(),
        "stored hash looked up once per row"
    );
    for (at, action) in p.actions.iter().enumerate() {
        assert_eq!(
            action,
            &Action::MovedByHash {
                id: at as i64 + 1,
                at,
                hash: format!("h{at}")
            }
        );
    }
}

#[test]
fn the_report_serializes_its_counts() {
    let mut fake = Fake::default();
    let p = run(&[cand("/r/a", 1, 1.0, 1, 1)], &[], &mut fake);
    let json = p.report.to_json();
    assert!(json.contains("\"added\":1"), "{json}");
    assert!(json.contains("\"copied\":0"), "{json}");
}

/// M2: a folder of online-only files moved (here, or on another device, arriving as
/// placeholders): the rows and their vectors follow by name, size and mtime, with no read.
#[test]
fn a_moved_placeholder_keeps_its_row_by_name_size_and_mtime() {
    let mut fake = Fake::default();
    fake.never.insert("/r/new/report.txt".into());
    fake.stored.insert(1, "aa".into());
    let p = plan(
        &[],
        &[row(1, "/r/old/report.txt", 10, 1.0, 1, 5)],
        &[("/r/new/report.txt".to_string(), 10, 1.0)],
        &[],
        &mut fake,
    );
    assert_eq!(p.actions, vec![Action::MovedDataless { id: 1, to: 0 }]);
    assert_eq!((p.report.moved, p.report.removed), (1, 0));
    assert!(fake.live_calls.is_empty());
}

/// Not proven the same: another name, another stat, or two vanished rows that fit equally.
#[test]
fn a_placeholder_is_a_move_only_of_one_row_with_its_name_and_stat() {
    let mut fake = Fake::default();
    let p = plan(
        &[],
        &[
            row(1, "/r/a/report.txt", 10, 1.0, 1, 5),
            row(2, "/r/b/report.txt", 10, 1.0, 1, 6),
            row(3, "/r/c/notes.txt", 20, 1.0, 1, 7),
            row(4, "/r/d/plan.txt", 30, 1.0, 1, 8),
        ],
        &[
            ("/r/new/report.txt".to_string(), 10, 1.0),
            ("/r/new/other.txt".to_string(), 20, 1.0),
            ("/r/new/plan.txt".to_string(), 30, 2.0),
        ],
        &[],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![
            Action::Removed { id: 1 },
            Action::Removed { id: 2 },
            Action::Removed { id: 3 },
            Action::Removed { id: 4 },
        ]
    );
}

/// A file moved by identity or content claims its row before a placeholder could.
#[test]
fn a_readable_move_wins_over_a_placeholder_of_the_same_name() {
    let mut fake = Fake::default();
    let p = plan(
        &[cand("/r/x/report.txt", 10, 1.0, 1, 5)],
        &[row(1, "/r/old/report.txt", 10, 1.0, 1, 5)],
        &[("/r/y/report.txt".to_string(), 10, 1.0)],
        &[],
        &mut fake,
    );
    assert_eq!(p.actions, vec![Action::Moved { id: 1, at: 0 }]);
}

/// M3: an unchanged file whose row has no identity (an index an older build made: `0:0`) or
/// another one (a remounted disk's new `st_dev`) takes the file's, so its next move is found
/// by identity, without reading it. An unknown identity never replaces a known one.
#[test]
fn an_unchanged_row_takes_the_files_identity_when_its_own_is_unknown_or_other() {
    let mut fake = Fake::default();
    let p = run(
        &[
            cand("/r/a", 10, 1.0, 1, 5),
            cand("/r/b", 10, 1.0, 2, 6),
            cand("/r/c", 10, 1.0, 0, 0),
            cand("/r/d", 10, 1.0, 1, 8),
        ],
        &[
            row(1, "/r/a", 10, 1.0, 0, 0),
            row(2, "/r/b", 10, 1.0, 1, 6),
            row(3, "/r/c", 10, 1.0, 1, 7),
            row(4, "/r/d", 10, 1.0, 1, 8),
        ],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![
            Action::Reidentified { id: 1, at: 0 },
            Action::Reidentified { id: 2, at: 1 },
            Action::Unchanged { id: 3 },
            Action::Unchanged { id: 4 },
        ]
    );
    assert_eq!(p.report.unchanged, 4);
    assert!(fake.live_calls.is_empty() && fake.stored_calls.is_empty());
}

/// L1: a move that changes the kind (`a.txt` renamed `a.pdf`) keeps the row but its vectors
/// were made for the other kind: re-pathed and queued again, by identity or by content.
#[test]
fn a_move_that_changes_the_kind_is_moved_and_queued_again() {
    let mut fake = Fake::default();
    fake.stored.insert(2, "bb".into());
    fake.disk.insert("/r/new/b.pdf".into(), h("bb"));
    let mut by_identity = cand("/r/new/a.pdf", 10, 1.0, 1, 5);
    by_identity.kind = FileKind::Pdf;
    let mut by_hash = cand("/r/new/b.pdf", 20, 1.0, 0, 0);
    by_hash.kind = FileKind::Pdf;
    let p = run(
        &[by_identity, by_hash],
        &[
            row(1, "/r/a.txt", 10, 1.0, 1, 5),
            row(2, "/r/b.txt", 20, 1.0, 0, 0),
        ],
        &mut fake,
    );
    assert_eq!(
        p.actions,
        vec![
            Action::MovedRequeued {
                id: 1,
                at: 0,
                hash: None
            },
            Action::MovedRequeued {
                id: 2,
                at: 1,
                hash: Some("bb".into())
            },
        ]
    );
    assert_eq!(
        (p.report.moved, p.report.removed, p.report.added),
        (2, 0, 0)
    );
}

/// L1: a copy whose kind differs from the source's is not given the source's vectors.
#[test]
fn a_copy_of_another_kind_is_added_not_cloned() {
    let mut fake = Fake::default();
    fake.stored.insert(1, "aa".into());
    fake.disk.insert("/r/copy.pdf".into(), h("aa"));
    let mut copy = cand("/r/copy.pdf", 10, 2.0, 1, 9);
    copy.kind = FileKind::Pdf;
    let p = run(
        &[cand("/r/a.txt", 10, 1.0, 1, 5), copy],
        &[row(1, "/r/a.txt", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(p.actions[1], Action::Added { at: 1, hash: None });
    assert_eq!(p.report.copied, 0);
}

/// L2: a copy of a failed or skipped file is tried itself (a failure can be the path's or the
/// moment's: MAX_PATH, a sharing violation, permissions), not marked failed unread.
#[test]
fn a_copy_of_a_failed_or_skipped_row_is_added_not_cloned() {
    for state in ["failed", "skipped"] {
        let mut fake = Fake::default();
        fake.stored.insert(1, "aa".into());
        fake.disk.insert("/r/copy".into(), h("aa"));
        let mut source = row(1, "/r/a", 10, 1.0, 1, 5);
        source.state = state.to_string();
        let p = run(
            &[cand("/r/a", 10, 1.0, 1, 5), cand("/r/copy", 10, 2.0, 1, 9)],
            &[source],
            &mut fake,
        );
        assert_eq!(p.actions[1], Action::Added { at: 1, hash: None }, "{state}");
        assert_eq!(p.report.copied, 0, "{state}");
    }
}

/// L3, an accepted trade-off: on ext4, tmpfs or FAT/exFAT a deleted file's identity can go to
/// a new file at once. When the new file also has the old one's exact size and mtime (to the
/// millisecond: `cp -p`, `rsync -a`, an archive extracted with its times), it is taken for the
/// old row moved and keeps that row's vectors, unread. Reading every identity move to rule this
/// out would cost a full read of every moved tree (goal 5); both stats matching exactly is rare,
/// and an edit of the file later re-queues it as usual.
#[test]
fn an_identity_reused_with_the_same_size_and_mtime_is_taken_as_a_move() {
    let mut fake = Fake::default();
    let p = run(
        &[cand("/r/new-file", 10, 1.0, 1, 5)],
        &[row(1, "/r/deleted", 10, 1.0, 1, 5)],
        &mut fake,
    );
    assert_eq!(p.actions, vec![Action::Moved { id: 1, at: 0 }]);
    assert!(fake.live_calls.is_empty(), "no read: the trade-off");
}
