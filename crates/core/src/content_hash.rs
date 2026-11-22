//! Content identity of a file (size + sampled quick hash + SHA-256 of the bytes): lets a copy or a
//! cross-volume move be recognised without embedding it again.
//!
//! **Precondition: never call these on a dataless/placeholder file** (iCloud, OneDrive online-only):
//! opening it downloads it. Both entry points take the caller's [`FileInfo`] and return `Refused`,
//! without calling the opener, when `info.dataless` is set.
//!
//! Memory is bounded: the quick hash reads at most 128 KiB, the full hash streams in 1 MiB chunks.
//! Stability: the caller's `FileInfo` is the "before" stat; the file is stat-ed again afterwards and
//! if size or mtime moved (or fewer bytes than `info.size` could be read) the result is `Unstable`.
//! Only an equal *full* hash proves two files identical; an equal quick hash never does.

use crate::crawler::{file_info, FileInfo};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

/// Bytes sampled from each end by the quick hash.
pub const SAMPLE: u64 = 64 * 1024;
const CHUNK: usize = 1 << 20;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuickHash {
    /// File of at most 2 * SAMPLE bytes: this is already the SHA-256 of all bytes (lowercase hex).
    Full(String),
    /// `sha256(size_le64 || head || tail)`: a candidate key only, never proof of sameness.
    Sampled(String),
    Unstable,
    Refused,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FullHash {
    Hash(String),
    Unstable,
    Refused,
}

fn hex(d: impl AsRef<[u8]>) -> String {
    d.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

fn unchanged(before: &FileInfo, after: Option<FileInfo>) -> bool {
    matches!(after, Some(a) if a.size == before.size && a.mtime == before.mtime)
}

/// Quick hash with the real stat and open.
pub fn quick(path: &str, info: &FileInfo) -> io::Result<QuickHash> {
    quick_with(
        Path::new(path),
        info,
        |p| file_info(&p.to_string_lossy()),
        |p| File::open(p),
    )
}

/// Full SHA-256 with the real stat and open.
pub fn full(path: &str, info: &FileInfo) -> io::Result<FullHash> {
    full_with(
        Path::new(path),
        info,
        |p| file_info(&p.to_string_lossy()),
        |p| File::open(p),
    )
}

/// `quick` with an injectable stat (for the "after" check) and opener.
pub fn quick_with<R, S, O>(
    path: &Path,
    info: &FileInfo,
    mut stat: S,
    mut open: O,
) -> io::Result<QuickHash>
where
    R: Read + Seek,
    S: FnMut(&Path) -> Option<FileInfo>,
    O: FnMut(&Path) -> io::Result<R>,
{
    if info.dataless {
        return Ok(QuickHash::Refused);
    }
    let size = info.size.max(0) as u64;
    let mut f = open(path)?;
    let mut h = Sha256::new();
    let small = size <= 2 * SAMPLE;
    if small {
        if !feed(&mut f, &mut h, size)? {
            return Ok(QuickHash::Unstable);
        }
    } else {
        h.update(size.to_le_bytes());
        if !feed(&mut f, &mut h, SAMPLE)? {
            return Ok(QuickHash::Unstable);
        }
        f.seek(SeekFrom::Start(size - SAMPLE))?;
        if !feed(&mut f, &mut h, SAMPLE)? {
            return Ok(QuickHash::Unstable);
        }
    }
    if !unchanged(info, stat(path)) {
        return Ok(QuickHash::Unstable);
    }
    let d = hex(h.finalize());
    Ok(if small {
        QuickHash::Full(d)
    } else {
        QuickHash::Sampled(d)
    })
}

/// `full` with an injectable stat and opener.
pub fn full_with<R, S, O>(
    path: &Path,
    info: &FileInfo,
    mut stat: S,
    mut open: O,
) -> io::Result<FullHash>
where
    R: Read,
    S: FnMut(&Path) -> Option<FileInfo>,
    O: FnMut(&Path) -> io::Result<R>,
{
    if info.dataless {
        return Ok(FullHash::Refused);
    }
    let mut f = open(path)?;
    let mut h = Sha256::new();
    if !feed(&mut f, &mut h, info.size.max(0) as u64)? {
        return Ok(FullHash::Unstable);
    }
    // Growth shows as an extra byte after the expected length.
    if f.read(&mut [0u8; 1])? != 0 || !unchanged(info, stat(path)) {
        return Ok(FullHash::Unstable);
    }
    Ok(FullHash::Hash(hex(h.finalize())))
}

/// Stream exactly `n` bytes into the hasher; `false` if the reader ends early.
fn feed<R: Read>(r: &mut R, h: &mut Sha256, mut n: u64) -> io::Result<bool> {
    let mut buf = vec![0u8; CHUNK.min(n.max(1) as usize)];
    while n > 0 {
        let want = buf.len().min(n as usize);
        match r.read(&mut buf[..want]) {
            Ok(0) => return Ok(false),
            Ok(k) => {
                h.update(&buf[..k]);
                n -= k as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}
