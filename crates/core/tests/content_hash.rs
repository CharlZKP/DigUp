use digup_core::content_hash::*;
use digup_core::crawler::{file_info, FileInfo};
use sha2::{Digest, Sha256};
use std::cell::Cell;
use std::io::Write;
use std::path::Path;

fn hex(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

fn tmp(name: &str, bytes: &[u8]) -> (tempfile::TempDir, String) {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join(name);
    std::fs::File::create(&p).unwrap().write_all(bytes).unwrap();
    let s = p.to_string_lossy().into_owned();
    (d, s)
}

fn info(path: &str) -> FileInfo {
    file_info(path).unwrap()
}

#[test]
fn fips_vectors() {
    assert_eq!(
        hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    let (_d, p) = tmp("abc", b"abc");
    assert_eq!(
        full(&p, &info(&p)).unwrap(),
        FullHash::Hash("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into())
    );
    let (_d, e) = tmp("empty", b"");
    assert_eq!(
        full(&e, &info(&e)).unwrap(),
        FullHash::Hash("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into())
    );
}

#[test]
fn one_mib_of_a() {
    let (_d, p) = tmp("a", &vec![0x61u8; 1 << 20]);
    assert_eq!(
        full(&p, &info(&p)).unwrap(),
        FullHash::Hash("9bc1b2a288b26af7257a36277ae3816a7d4f16e89c1e7e77d0a5c48bad62b360".into())
    );
}

#[test]
fn small_file_quick_is_full() {
    let data = vec![7u8; 128 * 1024];
    let (_d, p) = tmp("s", &data);
    assert_eq!(quick(&p, &info(&p)).unwrap(), QuickHash::Full(hex(&data)));
}

#[test]
fn middle_flip_equal_quick_different_full() {
    let mut a = vec![1u8; 1 << 20];
    let mut b = a.clone();
    b[512 * 1024] ^= 0xff;
    a[0] = 9;
    b[0] = 9;
    let (_d1, pa) = tmp("a", &a);
    let (_d2, pb) = tmp("b", &b);
    let (qa, qb) = (
        quick(&pa, &info(&pa)).unwrap(),
        quick(&pb, &info(&pb)).unwrap(),
    );
    assert!(matches!(qa, QuickHash::Sampled(_)));
    assert_eq!(qa, qb);
    assert_ne!(
        full(&pa, &info(&pa)).unwrap(),
        full(&pb, &info(&pb)).unwrap()
    );
}

#[test]
fn quick_depends_on_size() {
    let (_d1, pa) = tmp("a", &vec![1u8; 300_000]);
    let (_d2, pb) = tmp("b", &vec![1u8; 300_001]);
    assert_ne!(
        quick(&pa, &info(&pa)).unwrap(),
        quick(&pb, &info(&pb)).unwrap()
    );
}

#[test]
fn append_between_stats_is_unstable() {
    let (_d, p) = tmp("g", &vec![1u8; 300_000]);
    let before = info(&p);
    let calls = Cell::new(0);
    let stat = |_: &Path| {
        calls.set(calls.get() + 1);
        let mut i = info(&p);
        i.size += 1; // grew after the caller's stat
        Some(i)
    };
    let r = quick_with(Path::new(&p), &before, stat, |q| std::fs::File::open(q)).unwrap();
    assert_eq!(r, QuickHash::Unstable);
    assert_eq!(calls.get(), 1);
    let r = full_with(Path::new(&p), &before, stat, |q| std::fs::File::open(q)).unwrap();
    assert_eq!(r, FullHash::Unstable);
}

#[test]
fn vanished_after_read_is_unstable() {
    let (_d, p) = tmp("g", b"abc");
    let r = full_with(
        Path::new(&p),
        &info(&p),
        |_| None,
        |q| std::fs::File::open(q),
    )
    .unwrap();
    assert_eq!(r, FullHash::Unstable);
}

#[test]
fn dataless_is_refused_without_opening() {
    let (_d, p) = tmp("d", b"abc");
    let mut i = info(&p);
    i.dataless = true;
    let opens = Cell::new(0);
    let open = |q: &Path| {
        opens.set(opens.get() + 1);
        std::fs::File::open(q)
    };
    assert_eq!(
        quick_with(Path::new(&p), &i, |_| None, open).unwrap(),
        QuickHash::Refused
    );
    assert_eq!(
        full_with(Path::new(&p), &i, |_| None, open).unwrap(),
        FullHash::Refused
    );
    assert_eq!(opens.get(), 0);
}

#[test]
fn bench() {
    if std::env::var("DIGUP_BENCH").is_err() {
        return;
    }
    let (_d, p) = tmp("big", &vec![3u8; 256 << 20]);
    let t = std::time::Instant::now();
    full(&p, &info(&p)).unwrap();
    println!("full hash: {:.0} MB/s", 256.0 / t.elapsed().as_secs_f64());
}
