//! The single-writer lock (plan R7): one writer per index folder across processes, released by the
//! OS when the holder dies, and never touching the lock file's bytes.

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use digup_core::writer_lock::{LockError, WriterLock, LOCK_NAME};

/// The env var that turns [`child_holder`] from a no-op into a lock holder that sleeps.
const CHILD_DIR: &str = "DIGUP_WRITER_LOCK_CHILD_DIR";

fn assert_busy(result: Result<WriterLock, LockError>) -> LockError {
    match result {
        Err(err @ LockError::Busy { .. }) => err,
        Err(other) => panic!("expected Busy, got {other}"),
        Ok(_) => panic!("expected Busy, but the lock was acquired twice"),
    }
}

#[test]
fn second_handle_in_process_is_busy_until_drop() {
    let dir = tempfile::tempdir().unwrap();
    let first = WriterLock::try_acquire(dir.path()).expect("first acquire");
    assert_eq!(first.path(), dir.path().join(LOCK_NAME));

    let err = assert_busy(WriterLock::try_acquire(dir.path()));
    match &err {
        LockError::Busy { path, holder } => {
            assert_eq!(path, &dir.path().join(LOCK_NAME));
            assert_eq!(
                holder.as_deref(),
                Some(std::process::id().to_string().as_str())
            );
        }
        LockError::Io(_) => unreachable!(),
    }
    assert!(err.to_string().contains("another DigUp indexer"), "{err}");

    drop(first);
    let again = WriterLock::try_acquire(dir.path()).expect("acquire after drop");
    drop(again);
}

#[test]
fn lock_file_is_beside_the_index_and_never_truncated() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(LOCK_NAME);
    std::fs::write(&path, b"left by an older build").unwrap();

    let lock = WriterLock::try_acquire(dir.path()).unwrap();
    drop(lock);
    assert_eq!(std::fs::read(&path).unwrap(), b"left by an older build");
    assert!(
        path.exists(),
        "the lock file stays; only the OS lock is released"
    );
}

#[test]
fn acquire_timeout_waits_for_release_and_gives_up_when_held() {
    let dir = tempfile::tempdir().unwrap();
    let first = WriterLock::try_acquire(dir.path()).unwrap();

    let started = Instant::now();
    assert_busy(WriterLock::acquire_timeout(
        dir.path(),
        Duration::from_millis(200),
    ));
    assert!(started.elapsed() >= Duration::from_millis(200));

    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(150));
        drop(first);
    });
    let second = WriterLock::acquire_timeout(dir.path(), Duration::from_secs(10))
        .expect("acquired once the holder dropped");
    releaser.join().unwrap();
    drop(second);
}

#[test]
fn missing_index_dir_is_an_io_error_not_busy() {
    let dir = tempfile::tempdir().unwrap();
    match WriterLock::try_acquire(&dir.path().join("no-such-index")) {
        Err(LockError::Io(_)) => {}
        Err(other) => panic!("expected Io, got {other}"),
        Ok(_) => panic!("a lock in a missing folder"),
    }
}

/// Child side of [`child_process_holder_blocks_and_its_death_releases`]: a no-op unless the
/// parent set [`CHILD_DIR`]; then it takes the lock, says so, and sleeps until killed.
#[test]
fn child_holder() {
    let Some(dir) = std::env::var_os(CHILD_DIR) else {
        return;
    };
    let _lock = WriterLock::try_acquire(std::path::Path::new(&dir)).expect("child acquire");
    println!("WRITER_LOCK_HELD");
    std::thread::sleep(Duration::from_secs(120));
}

#[test]
fn child_process_holder_blocks_and_its_death_releases() {
    let dir = tempfile::tempdir().unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["child_holder", "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD_DIR, dir.path())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let stdout = child.stdout.take().unwrap();
    let mut held = false;
    for line in BufReader::new(stdout).lines() {
        if line.unwrap().contains("WRITER_LOCK_HELD") {
            held = true;
            break;
        }
    }
    assert!(held, "the child never reported holding the lock");

    let err = assert_busy(WriterLock::try_acquire(dir.path()));
    if let LockError::Busy { holder, .. } = &err {
        assert_eq!(holder.as_deref(), Some(child.id().to_string().as_str()));
    }

    // Killed, not dropped: no destructor runs, so only the OS can release the lock.
    child.kill().unwrap();
    child.wait().unwrap();
    let lock = WriterLock::acquire_timeout(dir.path(), Duration::from_secs(5))
        .expect("the dead child's lock was released by the OS");
    drop(lock);
}
