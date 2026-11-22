//! Goal 1 (A1–A3): the searcher caches every vector at load, and the index keeps changing
//! under it — a helper deletes or requeues a file while the query encoder starts up, and
//! `segments.id` is `INTEGER PRIMARY KEY` without AUTOINCREMENT, so a freed id is handed to
//! the next segment of ANY file. A hit is only reported for a file row that still exists,
//! and only with a segment of that same file.

use std::collections::HashMap;

use digup_core::searcher::{SearchHit, SearchOptions, Searcher};
use digup_core::{Candidate, FileKind, IndexStore, Modality, SegmentKind, Sql, MAIN_FILE};

const DIMENSION: usize = 768;

/// The unit vector along `axis`: distinct axes are orthogonal, so the query along one axis
/// stands out for the file that holds it and for no other.
fn axis(axis: usize) -> Vec<f32> {
    let mut vector = vec![0.0f32; DIMENSION];
    vector[axis] = 1.0;
    vector
}

fn candidate(path: &str, kind: FileKind) -> Candidate {
    Candidate {
        path: path.to_string(),
        kind,
        size: 100,
        mtime: 1.0,
        inode: 0,
        device: 0,
    }
}

/// An indexed file with one segment per `(kind, modality, loc, excerpt, vector axis)`.
fn indexed(
    store: &IndexStore,
    path: &str,
    kind: FileKind,
    segments: &[(SegmentKind, Modality, Option<f64>, &str, usize)],
) -> i64 {
    let id = store.insert(&candidate(path, kind)).expect("a file row");
    for (segment, modality, loc, excerpt, vector) in segments {
        store
            .add_segment(
                id,
                *segment,
                *modality,
                *loc,
                None,
                Some(excerpt),
                None,
                Some(&axis(*vector)),
            )
            .expect("a segment");
    }
    store
        .finish(id, "done", None, HashMap::new())
        .expect("the file is done");
    id
}

/// Ten unrelated photos, so a single matching vector stands out (z) above the gate.
fn distractors(store: &IndexStore) {
    for n in 0..10 {
        indexed(
            store,
            &format!("/data/other/{n}.jpg"),
            FileKind::Image,
            &[(SegmentKind::Image, Modality::Image, None, "other", 10 + n)],
        );
    }
}

/// The file a segment id belongs to NOW, if the segment still exists.
fn owner_of(store: &IndexStore, segment: i64) -> Option<i64> {
    let mut owner = None;
    store
        .db
        .query(
            "SELECT file FROM segments WHERE id = ?",
            [Sql::Int(segment)],
            |row| {
                owner = Some(row.int(0));
                Ok(())
            },
        )
        .expect("the segment lookup runs");
    owner
}

fn file_of(store: &IndexStore, path: &str) -> Option<i64> {
    let mut id = None;
    store
        .db
        .query(
            "SELECT id FROM files WHERE path = ?",
            [Sql::Text(path.to_string())],
            |row| {
                id = Some(row.int(0));
                Ok(())
            },
        )
        .expect("the file lookup runs");
    id
}

fn search(searcher: &mut Searcher<'_>, query: &[f32]) -> Vec<SearchHit> {
    searcher
        .search("", Some(query), &SearchOptions::default())
        .expect("the search runs")
}

/// A1: the file row is gone (a helper deleted it after the vectors were loaded). The
/// engine looked the row up, found nothing, and pushed the hit anyway with `path = ""`
/// and `kind = doc`.
#[test]
fn a_hit_for_a_file_deleted_after_load_is_dropped() {
    let tmp = tempfile::tempdir().expect("a temp folder");
    let store = IndexStore::open(tmp.path(), MAIN_FILE).expect("an index");
    distractors(&store);
    let photo = indexed(
        &store,
        "/data/photos/beach.jpg",
        FileKind::Image,
        &[(SegmentKind::Image, Modality::Image, None, "a beach", 0)],
    );
    let mut searcher = Searcher::new(&store, true).expect("the vectors load");
    assert!(
        search(&mut searcher, &axis(0))
            .iter()
            .any(|hit| hit.path == "/data/photos/beach.jpg"),
        "the fixture's photo is found while it is indexed"
    );

    store.delete(photo).expect("the file row is deleted");
    let hits = search(&mut searcher, &axis(0));
    let empty: Vec<&SearchHit> = hits.iter().filter(|hit| hit.path.is_empty()).collect();
    assert!(
        empty.is_empty(),
        "a hit without a file row was reported: {empty:?}"
    );
}

/// A2: the video was requeued (its frames deleted, the name row kept) after the vectors
/// were loaded. The frame lookup found nothing, so the hit defaulted to the name segment
/// with no place — while still quoting the frame's cosine.
#[test]
fn a_requeued_video_keeps_no_phantom_name_location() {
    let tmp = tempfile::tempdir().expect("a temp folder");
    let store = IndexStore::open(tmp.path(), MAIN_FILE).expect("an index");
    distractors(&store);
    let video = indexed(
        &store,
        "/data/videos/trip.mp4",
        FileKind::Video,
        &[
            (
                SegmentKind::Frame,
                Modality::Image,
                Some(1.0),
                "frame one",
                0,
            ),
            (
                SegmentKind::Frame,
                Modality::Image,
                Some(5.0),
                "frame five",
                1,
            ),
        ],
    );
    let mut searcher = Searcher::new(&store, true).expect("the vectors load");
    let before = search(&mut searcher, &axis(0));
    let found = before
        .iter()
        .find(|hit| hit.path == "/data/videos/trip.mp4")
        .expect("the fixture's video is found while it is indexed");
    assert_eq!(found.segment, SegmentKind::Frame);
    assert_eq!(found.loc, Some(1.0));

    store.requeue(video).expect("the video is queued again");
    let hits = search(&mut searcher, &axis(0));
    let phantom: Vec<&SearchHit> = hits
        .iter()
        .filter(|hit| hit.segment == SegmentKind::Name && hit.cosine.is_some())
        .collect();
    assert!(
        phantom.is_empty(),
        "a name segment was reported with a cosine its vector never had: {phantom:?}"
    );
    for hit in &hits {
        let file = file_of(&store, &hit.path).expect("every hit has a file row");
        assert_eq!(
            owner_of(&store, hit.segment_id),
            Some(file),
            "{}: segment {} is not one of its own",
            hit.path,
            hit.segment_id
        );
    }
}

/// A3: the photo was requeued (its image segment freed) and the next segment written —
/// another file's OCR text — took the freed id. The stale vector row still points at that
/// id, and the hit reported the OTHER file's segment, place and excerpt.
#[test]
fn a_reused_segment_id_does_not_report_another_files_text() {
    let tmp = tempfile::tempdir().expect("a temp folder");
    let store = IndexStore::open(tmp.path(), MAIN_FILE).expect("an index");
    distractors(&store);
    let scan = indexed(&store, "/data/scans/receipt.png", FileKind::Image, &[]);
    let photo = indexed(
        &store,
        "/data/photos/beach.jpg",
        FileKind::Image,
        &[(SegmentKind::Image, Modality::Image, None, "a beach", 0)],
    );
    let mut searcher = Searcher::new(&store, true).expect("the vectors load");
    let stale = search(&mut searcher, &axis(0))
        .into_iter()
        .find(|hit| hit.path == "/data/photos/beach.jpg")
        .expect("the fixture's photo is found while it is indexed")
        .segment_id;

    store.requeue(photo).expect("the photo is queued again");
    store
        .add_segment(
            scan,
            SegmentKind::Ocr,
            Modality::Text,
            Some(7.0),
            None,
            Some("the receipt's text"),
            Some("the receipt's text"),
            None,
        )
        .expect("the scan's OCR segment");
    assert_eq!(
        owner_of(&store, stale),
        Some(scan),
        "the fixture reuses the freed segment id (no AUTOINCREMENT)"
    );

    let hits = search(&mut searcher, &axis(0));
    for hit in &hits {
        let file = file_of(&store, &hit.path).expect("every hit has a file row");
        assert_eq!(
            owner_of(&store, hit.segment_id),
            Some(file),
            "{}: segment {} belongs to another file (excerpt {:?}, loc {:?})",
            hit.path,
            hit.segment_id,
            hit.excerpt,
            hit.loc
        );
        assert_ne!(hit.excerpt.as_deref(), Some("the receipt's text"));
    }
}
