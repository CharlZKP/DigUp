//! What `digup search` prints, measured against the binary this package builds. Model-free:
//! the index is built through `digup_core` (a file row and its name segment) and every query
//! is `--keyword`, which never starts the encoder.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

use digup_core::{Candidate, FileKind, IndexStore, MAIN_FILE};

/// The path string the index keeps for `path` (forward slashes, as the crawler writes them).
fn index_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// One indexed file: its row, its name segment (keyword search finds it by name), done.
fn index_file(store: &Path, path: &Path) {
    let index = IndexStore::open(store, MAIN_FILE).expect("the index opens");
    let id = index
        .insert(&Candidate {
            path: index_path(path),
            kind: FileKind::Doc,
            size: 5,
            mtime: 1.0,
            inode: 0,
            device: 0,
        })
        .expect("a file row");
    index
        .finish(id, "done", None, HashMap::new())
        .expect("the file is done");
}

fn search(store: &Path, args: &[&str], env: &[(&str, &str)]) -> (i32, Vec<u8>, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_digup"));
    command.arg("search").args(args).arg("--index").arg(store);
    command.env_remove("DIGUP_JSON_ASCII");
    for (key, value) in env {
        command.env(key, value);
    }
    let output = command
        .output()
        .expect("the digup binary runs (CARGO_BIN_EXE_digup)");
    (
        output.status.code().unwrap_or(-1),
        output.stdout,
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// Goal 1 (A4): a file deleted from disk since it was indexed is not a result — the
/// `search-service` rule (`search_service.rs`, `Path::new(&hit.path).exists()`), so the CLI
/// and the app answer the same rows.
#[test]
fn keyword_search_omits_a_deleted_file() {
    let work = tempfile::tempdir().expect("a work folder");
    let store = work.path().join("index");
    std::fs::create_dir_all(&store).expect("the store folder");
    let kept = work.path().join("zebrafinch-kept.txt");
    let gone = work.path().join("zebrafinch-gone.txt");
    std::fs::write(&kept, "kept\n").expect("kept file");
    std::fs::write(&gone, "gone\n").expect("gone file");
    index_file(&store, &kept);
    index_file(&store, &gone);
    std::fs::remove_file(&gone).expect("the file is deleted");

    let (exit, stdout, stderr) = search(&store, &["zebrafinch", "--keyword", "--json"], &[]);
    assert_eq!(exit, 0, "search failed: {stderr}");
    let rows: serde_json::Value = serde_json::from_slice(&stdout).expect("--json parses");
    let paths: Vec<&str> = rows
        .as_array()
        .expect("an array")
        .iter()
        .map(|row| row["path"].as_str().expect("a path"))
        .collect();
    assert_eq!(paths, vec![index_path(&kept).as_str()], "rows: {rows}");

    // The only match gone from disk: an empty answer.
    std::fs::remove_file(&kept).expect("the file is deleted");
    let (exit, stdout, stderr) = search(&store, &["zebrafinch", "--keyword", "--json"], &[]);
    assert_eq!(exit, 0, "search failed: {stderr}");
    let rows: serde_json::Value = serde_json::from_slice(&stdout).expect("--json parses");
    assert_eq!(rows, serde_json::json!([]), "rows: {rows}");
}

/// Goal 2: `--ascii` (or `DIGUP_JSON_ASCII=1`) prints pure-ASCII JSON — non-ASCII as `\uXXXX`
/// — that parses back to the same Thai path. The default on unix stays Swift's bytes (raw
/// UTF-8, `/` as `\/`); on Windows a piped stdout gets the ASCII form by default.
#[test]
fn ascii_json_is_pure_ascii_and_round_trips() {
    let work = tempfile::tempdir().expect("a work folder");
    let store = work.path().join("index");
    std::fs::create_dir_all(&store).expect("the store folder");
    let folder = work.path().join("รูป");
    std::fs::create_dir_all(&folder).expect("a Thai folder");
    let file = folder.join("zebrafinch-แมว.txt");
    std::fs::write(&file, "meow\n").expect("a Thai-named file");
    index_file(&store, &file);
    let want = index_path(&file);

    type Asked<'a> = (&'a [&'a str], &'a [(&'a str, &'a str)]);
    let asked: [Asked; 2] = [
        (&["zebrafinch", "--keyword", "--json", "--ascii"], &[]),
        (
            &["zebrafinch", "--keyword", "--json"],
            &[("DIGUP_JSON_ASCII", "1")],
        ),
    ];
    for (args, env) in asked {
        let (exit, stdout, stderr) = search(&store, args, env);
        assert_eq!(exit, 0, "search failed: {stderr}");
        assert!(
            stdout.is_ascii(),
            "{args:?} {env:?}: non-ASCII bytes in {}",
            String::from_utf8_lossy(&stdout)
        );
        let rows: serde_json::Value = serde_json::from_slice(&stdout).expect("--json parses");
        assert_eq!(
            rows[0]["path"].as_str(),
            Some(want.as_str()),
            "rows: {rows}"
        );
    }

    if cfg!(not(windows)) {
        let (exit, stdout, stderr) = search(&store, &["zebrafinch", "--keyword", "--json"], &[]);
        assert_eq!(exit, 0, "search failed: {stderr}");
        let text = String::from_utf8(stdout).expect("UTF-8");
        assert!(
            text.contains(&want.replace('/', "\\/")),
            "the unix default is Swift's bytes: {text}"
        );
    }
}
