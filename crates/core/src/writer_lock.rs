//! The single-writer lock for an index folder (plan R7, §2.5 Control plane). No Swift counterpart:
//! a DigUp-RS extension, shaped after the server's writer lock (`server/src/jobs.rs:51-120`) but
//! owned by core so `index-service`, `digup index` and `digup recheck` share one rule.
//!
//! The lock is an OS advisory lock (std `File::try_lock`, stable since Rust 1.89 = the workspace
//! `rust-version`) on `<index dir>/.digup.writer.lock`: `flock(LOCK_EX)` on Unix, `LockFileEx` on
//! Windows. The OS drops it when the holding handle closes, including when the process dies, so
//! there is no PID-file staleness to guess at. The lock file's bytes are never truncated, written
//! or read (on Windows a locked range refuses reads from other handles anyway).
//!
//! Readers (`search`, `status`, `show`, `queue list`, `search-service`, `mcp`) never take it.
//!
//! Who holds the lock is a best-effort hint kept in a separate file, `.digup.writer.owner` (the
//! holder's PID), written after the lock is taken and removed before it is released. It is only
//! read when the lock is busy, i.e. while a live process holds it, so a crashed holder's leftover
//! is overwritten by the next holder before anyone can read it.

use std::fs::{File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use thiserror::Error;

/// The lock file's name inside the index folder. The server keeps its own
/// `.digup-server.writer.lock` (`server/src/jobs.rs:52`); unifying the two is a follow-up.
pub const LOCK_NAME: &str = ".digup.writer.lock";

/// The holder hint: the PID of the process holding [`LOCK_NAME`].
pub const OWNER_NAME: &str = ".digup.writer.owner";

/// How often [`WriterLock::acquire_timeout`] retries.
const POLL: Duration = Duration::from_millis(50);

#[derive(Debug, Error)]
pub enum LockError {
    /// Another handle (this process or another) holds the lock. `holder` is the holder's PID when
    /// its hint file could be read.
    #[error("another DigUp indexer is running ({})", holder_text(.holder, .path))]
    Busy {
        path: PathBuf,
        holder: Option<String>,
    },
    /// The lock file could not be opened or locked (missing folder, permissions, a filesystem
    /// without lock support).
    #[error("writer lock: {0}")]
    Io(#[from] io::Error),
}

fn holder_text(holder: &Option<String>, path: &Path) -> String {
    match holder {
        Some(pid) => format!("pid {pid} holds {}", path.display()),
        None => format!("{} is held", path.display()),
    }
}

/// The held writer lock. Dropping it releases the lock (RAII); a killed process releases it
/// through the OS.
#[derive(Debug)]
pub struct WriterLock {
    file: File,
    path: PathBuf,
    owner: PathBuf,
}

impl WriterLock {
    /// Take the lock now or fail with [`LockError::Busy`]. Never blocks.
    pub fn try_acquire(index_dir: &Path) -> Result<Self, LockError> {
        let path = index_dir.join(LOCK_NAME);
        let owner = index_dir.join(OWNER_NAME);
        // Opened for writing (Windows' LockFileEx needs read or write access) but never written,
        // and `truncate(false)` keeps whatever bytes an older build left.
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                let holder = std::fs::read_to_string(&owner)
                    .ok()
                    .map(|text| text.trim().to_string())
                    .filter(|text| !text.is_empty());
                return Err(LockError::Busy { path, holder });
            }
            Err(TryLockError::Error(err)) => return Err(LockError::Io(err)),
        }
        // The hint is best effort: a read-only hint file never costs the lock.
        let _ = std::fs::write(&owner, format!("{}\n", std::process::id()));
        Ok(Self { file, path, owner })
    }

    /// Retry [`Self::try_acquire`] until it succeeds or `timeout` passes; then the last
    /// [`LockError::Busy`]. Other errors return at once.
    pub fn acquire_timeout(index_dir: &Path, timeout: Duration) -> Result<Self, LockError> {
        let deadline = Instant::now() + timeout;
        loop {
            match Self::try_acquire(index_dir) {
                Err(busy @ LockError::Busy { .. }) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(busy);
                    }
                    std::thread::sleep(POLL.min(deadline - now));
                }
                other => return other,
            }
        }
    }

    /// The lock file, `<index dir>/.digup.writer.lock`.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for WriterLock {
    fn drop(&mut self) {
        // Hint first, while the lock still guards it; then unlock (closing the handle would too).
        let _ = std::fs::remove_file(&self.owner);
        let _ = self.file.unlock();
    }
}
