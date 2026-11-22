//! `digup recheck` walks with the options the app's indexer walked with (review H2): the
//! index-service is run in-process (model-free: `DIGUP_MODELS` is an empty folder, so it syncs,
//! says it waits for the model and exits) with settings the CLI's defaults don't share, then the
//! binary rechecks with no options of its own.

#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use digup_core::options::IndexOptions;
use digup_core::MAIN_FILE;
use digup_services::index_service::{index_service, IndexServiceConfig};
use serde_json::Value;

fn no_models() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let empty =
            std::env::temp_dir().join(format!("digup-cli-no-models-{}", std::process::id()));
        std::fs::create_dir_all(&empty).unwrap();
        std::env::set_var("DIGUP_MODELS", &empty);
        empty
    })
    .clone()
}

struct Fixture {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    index: PathBuf,
}

impl Fixture {
    /// A note and a loose source file: the source file is only indexed with `--include-code`.
    fn new() -> Self {
        no_models();
        let tmp = tempfile::tempdir().expect("a work folder");
        let root = tmp.path().join("root");
        let index = tmp.path().join("index");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&index).unwrap();
        std::fs::write(
            root.join("notes.txt"),
            "notes about the garden and the shed",
        )
        .unwrap();
        std::fs::write(
            root.join("tool.rs"),
            "fn main() {\n    println!(\"a loose tool, not in a project\");\n}\n",
        )
        .unwrap();
        Fixture {
            _tmp: tmp,
            root,
            index,
        }
    }

    /// The app's helper, once, with `--include-code`.
    fn app_indexes_with_include_code(&self) {
        let options = IndexOptions {
            include_code: true,
            ..IndexOptions::default()
        };
        let config = IndexServiceConfig {
            index: self.index.clone(),
            roots: vec![self.root.clone()],
            code_roots: Vec::new(),
            options,
            code_options: IndexOptions {
                code: true,
                ..IndexOptions::default()
            },
            prune: false,
            backfill: false,
            new_files_limit: 50,
            linger: 0.0,
        };
        assert_eq!(index_service(config), 0);
        assert_eq!(self.rows(), 2, "the helper indexed the source file too");
    }

    fn digup(&self, args: &[&str]) -> (i32, String, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_digup"))
            .args(args)
            .arg("--index")
            .arg(&self.index)
            .env("DIGUP_MODELS", no_models())
            .output()
            .expect("the digup binary runs");
        (
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    }

    fn db(&self) -> rusqlite::Connection {
        rusqlite::Connection::open(self.index.join(MAIN_FILE)).unwrap()
    }

    fn rows(&self) -> i64 {
        self.db()
            .query_row("SELECT COUNT(*) FROM files", [], |row| row.get(0))
            .unwrap()
    }
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

#[test]
fn a_bare_recheck_walks_with_the_apps_options_and_deletes_nothing() {
    let fx = Fixture::new();
    fx.app_indexes_with_include_code();
    let (exit, out, err) = fx.digup(&["recheck", "--json"]);
    assert_eq!(exit, 0, "{out}{err}");
    let report: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(report["removed"], 0, "{report}");
    assert_eq!(report["unchanged"], 2, "{report}");
    assert_eq!(fx.rows(), 2);
    // A named folder (one of the app's roots) is walked the same way.
    let (exit, out, err) = fx.digup(&["recheck", &path_text(&fx.root), "--json"]);
    assert_eq!(exit, 0, "{out}{err}");
    let report: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(report["removed"], 0, "{report}");
    // The dry run too.
    let (exit, out, err) = fx.digup(&["recheck", "--dry-run", "--json"]);
    assert_eq!(exit, 0, "{out}{err}");
    let report: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(report["removed"], 0, "{report}");
}

#[test]
fn an_index_with_rows_and_no_stored_options_is_refused_not_pruned() {
    let fx = Fixture::new();
    fx.app_indexes_with_include_code();
    // An index from a build that stored no options.
    fx.db()
        .execute("DELETE FROM meta WHERE key = 'walk_options'", [])
        .unwrap();
    let (exit, out, err) = fx.digup(&["recheck", "--json"]);
    assert_eq!(exit, 1, "refused: {out}{err}");
    assert!(err.contains("--use-cli-defaults"), "{err}");
    assert_eq!(fx.rows(), 2, "nothing deleted");
    // Asked for: the CLI's defaults (no loose code) walk, and the source file goes.
    let (exit, out, err) = fx.digup(&["recheck", "--use-cli-defaults", "--json"]);
    assert_eq!(exit, 0, "{out}{err}");
    let report: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(report["removed"], 1, "{report}");
}

#[test]
fn explicit_flags_still_override_the_stored_options() {
    let fx = Fixture::new();
    fx.app_indexes_with_include_code();
    let (exit, out, err) = fx.digup(&["recheck", "--exclude-ext", "rs", "--json"]);
    assert_eq!(exit, 0, "{out}{err}");
    let report: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(report["removed"], 1, "{report}");
}
