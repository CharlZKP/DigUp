//! `digup recheck` (plan R12, §2.6; goals 4-6): walk the folders again and reconcile the index
//! with them — added, removed, moved, copied, changed, touched — without reading anything into
//! the model. Only files whose bytes changed (or are new) are queued; moves keep their rows and
//! vectors, copies get the source's vectors (`Indexer::sync`, `digup_core::reconcile`). What it
//! queues is indexed later by the app's helper or `digup index`. No Swift counterpart: a DigUp-RS
//! extension.
//!
//! The writer lock (`digup_core::writer_lock`, §2.5) decides where it runs:
//! - free: here, holding the lock for the walk and the write;
//! - held (the app's `index-service` or a `digup index` run): a `requests` row is posted for that
//!   indexer (the request protocol below) and the verb says "queued for the running indexer";
//!   `--wait` polls the row's `result` for up to ten minutes, or until the helper stops. Only the
//!   app's helper answers requests (its heartbeat is fresh): a lock held without one (a
//!   `digup index` run) is refused with "try again", never left a row nobody takes.
//!
//! The request protocol (the `requests` table, `digup_core::ext`): a row is one of the
//! index-service's stdin commands split at its first space — `op` the command, `arg` the rest or
//! NULL — posted with `state = 'new'` and `created` = Unix seconds. The indexer that takes it sets
//! `state` (`running`, then `done` or `failed`), `result` (for `recheck`: the `RecheckReport` JSON)
//! and `done`. `digup recheck` posts `recheck` (arg NULL) or `recheck` `code` (with `--code`);
//! the indexer rechecks its own folders. `digup queue` posts `queue` rows as a nudge only (see
//! `queue.rs`).

use std::path::PathBuf;
use std::time::{Duration, Instant};

use digup_core::writer_lock::{LockError, WriterLock};
use digup_core::{IndexStore, Sql};
use serde_json::{json, Map, Value};

use super::{folder_url, formats, json_text, Arguments};

/// What the verb prints when the running indexer will do the recheck.
pub(crate) const QUEUED_FOR_INDEXER: &str = "queued for the running indexer";

/// The lock is held by an indexer that takes no requests (review L5).
const NO_ANSWERING_INDEXER: &str = "another DigUp indexer holds this index and takes no requests (a `digup index` run, or the app's helper starting or stopping); try again when it ends";

/// How long `--wait` waits for the running indexer's answer.
const WAIT_LIMIT: Duration = Duration::from_secs(600);
const WAIT_POLL: Duration = Duration::from_millis(250);

/// Example paths listed per report by default (`--list N`).
const DEFAULT_LIST: i64 = 10;

pub(crate) fn recheck(args: &Arguments) -> Result<(), String> {
    use digup_runtime::indexer::{Indexer, MakeEmbedder};
    let code = args.flag("--code");
    let dry_run = args.flag("--dry-run");
    let list = args
        .value("--list")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(DEFAULT_LIST)
        .max(0);
    let index_folder = args.index_folder();
    let store = IndexStore::open(&index_folder, args.store_file()).map_err(|e| e.to_string())?;
    let named: Vec<PathBuf> = args.positional[1..].iter().map(|p| folder_url(p)).collect();
    let roots: Vec<PathBuf> = store
        .roots()
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|root| root.code == code)
        .map(|root| PathBuf::from(root.path))
        .collect();
    // Named folders widen to every root (review M5): a walk of one subfolder sees only the rows
    // under it, so a move into it from elsewhere in the roots would be a new file (re-embedded)
    // and its old row removed later. The whole roots are walked; nothing is read that isn't
    // needed (unchanged files are a stat each).
    let folders: Vec<PathBuf> = if named.is_empty() {
        roots.clone()
    } else {
        widened(&named, &roots)
    };
    let widened_to_roots = !named.is_empty() && folders != named;
    if folders.is_empty() {
        return Err(
            "which folders? e.g. digup recheck ~/Pictures (this index has no folders yet)"
                .to_string(),
        );
    }
    let lock = match WriterLock::try_acquire(&index_folder) {
        Ok(lock) => lock,
        Err(LockError::Busy { .. }) if dry_run => {
            return Err(
                "another DigUp indexer holds this index; --dry-run needs it free".to_string(),
            )
        }
        Err(LockError::Busy { .. }) if !super::queue::helper_answers(&index_folder)? => {
            return Err(NO_ANSWERING_INDEXER.to_string())
        }
        Err(LockError::Busy { .. }) => return post(args, &store, code, &named),
        Err(e) => return Err(e.to_string()),
    };
    let missing: Vec<String> = folders
        .iter()
        .filter(|folder| !folder.is_dir())
        .map(|folder| folder.to_string_lossy().into_owned())
        .collect();
    // Recheck never starts the model: a run that needed it would be a bug, so it fails loudly.
    let options = walk_options(args, &store, code)?;
    let index_file = store.file.to_string_lossy().into_owned();
    let (report, queued, queued_paths) = if dry_run {
        // The plan alone, no write transaction (review M1): the walk and the hashing run with
        // nothing held, and the plan is the report.
        let dry = dry_plan(&store, &options, &folders).map_err(|e| e.to_string())?;
        let shown: Vec<String> = dry.queued.iter().take(list as usize).cloned().collect();
        (dry.report, dry.queued.len(), shown)
    } else {
        // Recheck never starts the model: a run that needed it would be a bug, so it fails loudly.
        let make_embedder: MakeEmbedder = Box::new(|| {
            Err(digup_runtime::Error::worker(
                "recheck never starts the model",
            ))
        });
        let mut indexer = Indexer::new(store, options, make_embedder).map_err(|e| e.to_string())?;
        let summary = indexer
            .sync(&folders, &mut |_| {})
            .map_err(|e| e.to_string())?;
        adopt_roots(&indexer.store, &folders, code, &summary.report.to_json())
            .map_err(|e| e.to_string())?;
        adopt_walk_options(&indexer.store, &indexer.options)?;
        let shown = paths_of(&indexer.store, &summary.queued, list).map_err(|e| e.to_string())?;
        indexer.finish();
        (summary.report, summary.queued.len(), shown)
    };
    let home = std::env::var("HOME").unwrap_or_default();
    drop(lock);
    let report = &report;
    if args.flag("--json") {
        let mut row: Map<String, Value> =
            serde_json::from_str(&report.to_json()).unwrap_or_default();
        row.insert("ran".into(), json!("here"));
        row.insert("dry_run".into(), json!(dry_run));
        row.insert("index".into(), json!(index_file));
        row.insert("queued".into(), json!(queued));
        row.insert("queued_paths".into(), json!(queued_paths));
        row.insert("missing_roots".into(), json!(missing));
        row.insert("widened_to_roots".into(), json!(widened_to_roots));
        row.insert(
            "folders".into(),
            json!(folders
                .iter()
                .map(|f| f.to_string_lossy().into_owned())
                .collect::<Vec<_>>()),
        );
        println!("{}", json_text(args, &Value::Object(row)));
        return Ok(());
    }
    println!("index: {}", formats::tilde(&index_file, &home));
    println!(
        "recheck: {} new · {} removed · {} moved · {} copied · {} changed · {} touched · {} unchanged · {} deferred · {} kept (cloud)",
        formats::number(report.added),
        formats::number(report.removed),
        formats::number(report.moved),
        formats::number(report.copied),
        formats::number(report.modified),
        formats::number(report.touched),
        formats::number(report.unchanged),
        formats::number(report.deferred),
        formats::number(report.kept_dataless),
    );
    if !missing.is_empty() {
        let spelled: Vec<String> = missing.iter().map(|m| formats::tilde(m, &home)).collect();
        println!(
            "missing folders (their files are kept): {}",
            spelled.join(", ")
        );
    }
    if widened_to_roots {
        println!("rechecked all the index's folders (moves into or out of the named ones are kept as moves)");
    }
    if dry_run {
        println!("dry run: nothing was changed");
    }
    if queued == 0 {
        println!("queued: nothing (nothing needs reading again)");
    } else {
        println!(
            "queued: {} to read (`digup index` or the app indexes them; recheck never starts the model)",
            formats::number(queued as i64)
        );
        for path in &queued_paths {
            println!("  {}", formats::tilde(path, &home));
        }
        let more = queued as i64 - queued_paths.len() as i64;
        if more > 0 {
            println!("  … and {} more (--list N)", formats::number(more));
        }
    }
    Ok(())
}

/// The lock is held: the running indexer rechecks (its own folders) when it takes this request.
fn post(args: &Arguments, store: &IndexStore, code: bool, named: &[PathBuf]) -> Result<(), String> {
    let id = post_request(store, "recheck", code.then_some("code")).map_err(|e| e.to_string())?;
    let answer = if args.flag("--wait") {
        Some(wait_for(store, id, &args.index_folder())?)
    } else {
        None
    };
    if args.flag("--json") {
        let mut row = Map::new();
        row.insert("ran".into(), json!("queued"));
        row.insert("status".into(), json!(QUEUED_FOR_INDEXER));
        row.insert("request".into(), json!(id));
        row.insert("code".into(), json!(code));
        if let Some((state, result)) = answer {
            row.insert("state".into(), json!(state));
            row.insert(
                "result".into(),
                result
                    .as_deref()
                    .and_then(|r| serde_json::from_str(r).ok())
                    .unwrap_or(Value::Null),
            );
        }
        println!("{}", json_text(args, &Value::Object(row)));
        return Ok(());
    }
    println!("recheck: {QUEUED_FOR_INDEXER} (request #{id})");
    if !named.is_empty() {
        println!("  (the running indexer rechecks the folders it was started with)");
    }
    match answer {
        None => println!("  digup recheck --wait waits for its answer"),
        Some((state, result)) => println!(
            "  {state}: {}",
            result.unwrap_or_else(|| "no result".to_string())
        ),
    }
    Ok(())
}

/// Posts a request row (the protocol in the module doc); returns its id.
pub(crate) fn post_request(
    store: &IndexStore,
    op: &str,
    arg: Option<&str>,
) -> digup_core::db::Result<i64> {
    store.db.run(
        "INSERT INTO requests(op, arg, state, created) VALUES(?, ?, 'new', ?)",
        vec![
            Sql::Text(op.to_string()),
            Sql::opt_text(arg),
            Sql::Double(digup_core::queue::now()),
        ],
    )?;
    Ok(store.db.last_insert_rowid())
}

/// Polls request `id` until the indexer finishes it (`done`/`failed`): its state and result.
/// Gives up early when the helper stops running before it takes the request (it stays queued for
/// the next one).
fn wait_for(
    store: &IndexStore,
    id: i64,
    index_folder: &std::path::Path,
) -> Result<(String, Option<String>), String> {
    let started = Instant::now();
    loop {
        let mut found = None;
        store
            .db
            .query(
                "SELECT state, result FROM requests WHERE id = ?",
                vec![Sql::Int(id)],
                |row| {
                    found = Some((row.text(0).unwrap_or_default(), row.text(1)));
                    Ok(())
                },
            )
            .map_err(|e| e.to_string())?;
        match found {
            None => return Err(format!("request #{id} is gone")),
            Some((state, result)) if state != "new" && state != "running" => {
                return Ok((state, result))
            }
            Some(_) => {}
        }
        if !super::queue::helper_answers(index_folder)? {
            return Err(format!(
                "the running indexer stopped before answering request #{id} (it stays queued for the next one)"
            ));
        }
        if started.elapsed() >= WAIT_LIMIT {
            return Err(format!(
                "the running indexer hasn't answered request #{id} in {} (it stays queued)",
                formats::duration(WAIT_LIMIT.as_secs_f64())
            ));
        }
        std::thread::sleep(WAIT_POLL);
    }
}

/// After a walk run here (`recheck`, `digup index`): an index with no folders of this kind yet
/// takes `folders` as its roots (so a bare `digup recheck` and `status` know them), and every
/// root walked gets this walk's report.
pub(crate) fn adopt_roots(
    store: &IndexStore,
    folders: &[PathBuf],
    code: bool,
    report: &str,
) -> digup_core::db::Result<()> {
    let spelled: Vec<String> = folders
        .iter()
        .map(|f| f.to_string_lossy().into_owned())
        .collect();
    let roots = store.roots()?;
    if !roots.iter().any(|root| root.code == code) {
        store.set_roots(&spelled, code)?;
    }
    let roots = store.roots()?;
    for folder in &spelled {
        let standard = digup_core::paths::standardize(&digup_core::paths::to_slashes(folder));
        if roots
            .iter()
            .any(|root| root.code == code && root.path == standard)
        {
            store.record_walk(folder, report)?;
        }
    }
    Ok(())
}

/// Says why a walk with this command line's options is refused (review H2).
const NO_STORED_OPTIONS: &str = "this index holds files but no record of the options its indexer walks with (an older build made it); a walk with other options would remove or queue files the app's wouldn't. Run the app (or its helper) once so it records them, or pass --use-cli-defaults to walk with this command line's options";

/// The options a walk run here (`recheck`, `digup index`) uses: the ones the index's own indexer
/// stored (`index_service::WalkOptions`), never the CLI's defaults — with this command line's
/// explicit walk flags over them (`--include-code`, `--include-datasets`, `--exclude`
/// (`--code-exclude` too with `--code`), `--exclude-ext`). An index with nothing stored is walked
/// with the command line's options only when it holds no files yet or `--use-cli-defaults` says
/// so; otherwise refused.
pub(crate) fn walk_options(
    args: &Arguments,
    store: &IndexStore,
    code: bool,
) -> Result<digup_core::options::IndexOptions, String> {
    use digup_services::index_service::stored_walk_options;
    let mut options = args.options();
    options.code = code;
    if args.flag("--use-cli-defaults") {
        return Ok(options);
    }
    let Some(stored) = stored_walk_options(store).map_err(|e| e.to_string())? else {
        if has_files(store).map_err(|e| e.to_string())? {
            return Err(NO_STORED_OPTIONS.to_string());
        }
        return Ok(options);
    };
    let explicit = options.clone();
    stored.apply(&mut options);
    if args.flag("--include-code") {
        options.include_code = true;
    }
    if args.flag("--include-datasets") {
        options.include_datasets = true;
    }
    let mut folders = explicit.excluded_folders;
    if code {
        folders.extend(
            args.list("--code-exclude")
                .iter()
                .map(|folder| folder_url(folder).to_string_lossy().into_owned()),
        );
    }
    if !folders.is_empty() {
        options.excluded_folders = folders;
    }
    if !explicit.excluded_extensions.is_empty() {
        options.excluded_extensions = explicit.excluded_extensions;
    }
    Ok(options)
}

/// After a walk run here: an index with no walk options stored takes this walk's, so the next
/// recheck walks the same way (the app's helper overwrites them with its own when it starts).
pub(crate) fn adopt_walk_options(
    store: &IndexStore,
    options: &digup_core::options::IndexOptions,
) -> Result<(), String> {
    use digup_services::index_service::{store_walk_options, stored_walk_options};
    if stored_walk_options(store)
        .map_err(|e| e.to_string())?
        .is_none()
    {
        store_walk_options(store, options).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn has_files(store: &IndexStore) -> digup_core::db::Result<bool> {
    let mut any = false;
    store.db.query("SELECT 1 FROM files LIMIT 1", [], |_| {
        any = true;
        Ok(())
    })?;
    Ok(any)
}

/// The folders a recheck of `named` walks: every root, plus each named folder outside all of
/// them; a folder inside another one walked is left out (it is walked with it).
fn widened(named: &[PathBuf], roots: &[PathBuf]) -> Vec<PathBuf> {
    use digup_core::paths;
    let spelled = |p: &PathBuf| paths::standardize(&paths::to_slashes(&p.to_string_lossy()));
    let inside =
        |child: &str, parent: &str| child == parent || child.starts_with(&paths::bound(parent));
    let mut all: Vec<PathBuf> = roots.to_vec();
    all.extend(named.iter().cloned());
    let texts: Vec<String> = all.iter().map(spelled).collect();
    let mut out: Vec<PathBuf> = Vec::new();
    let mut kept: Vec<&str> = Vec::new();
    for (i, folder) in all.iter().enumerate() {
        let text = texts[i].as_str();
        let covered = texts
            .iter()
            .enumerate()
            .any(|(j, other)| j != i && inside(text, other) && (text != other || j < i));
        if !covered && !kept.contains(&text) {
            kept.push(text);
            out.push(folder.clone());
        }
    }
    out
}

/// What a sync would do, planned without writing (`--dry-run`).
struct DryRun {
    report: digup_core::reconcile::RecheckReport,
    /// The paths the sync would queue (new or changed bytes), in plan order.
    queued: Vec<String>,
}

/// `Indexer::sync`'s plan half (crawl, the rows under the walked folders, the reconcile with the
/// same hash rules), with nothing written and no transaction held: reads only.
fn dry_plan(
    store: &IndexStore,
    options: &digup_core::options::IndexOptions,
    folders: &[PathBuf],
) -> digup_core::db::Result<DryRun> {
    use digup_core::paths;
    use digup_core::reconcile::{self, Action};
    let crawl = digup_core::crawler::crawl(folders, options, &mut |_| {});
    let root_paths: Vec<String> = folders
        .iter()
        .map(|root| paths::standardize(&root.to_string_lossy()))
        .collect();
    let existing = store.files_under(&root_paths)?;
    let vanished: Vec<String> = root_paths
        .iter()
        .filter(|path| !std::path::Path::new(path).exists())
        .map(|path| paths::bound(path))
        .collect();
    let mut lookup = ReadOnlyHashes { store, error: None };
    let plan = reconcile::plan(
        &crawl.candidates,
        &existing,
        &crawl.dataless,
        &vanished,
        &mut lookup,
    );
    if let Some(error) = lookup.error {
        return Err(error);
    }
    let queued = plan
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::Changed { at, .. } | Action::Added { at, .. } => {
                Some(crawl.candidates[*at].path.clone())
            }
            _ => None,
        })
        .collect();
    Ok(DryRun {
        report: plan.report,
        queued,
    })
}

/// The indexer's hash lookup (`indexer.rs` `DiskHashes`, kept in step with it), for the dry run: the stored hash when
/// it was taken at the row's stat, else the file read whole.
struct ReadOnlyHashes<'a> {
    store: &'a IndexStore,
    error: Option<digup_core::db::Error>,
}

impl digup_core::reconcile::HashLookup for ReadOnlyHashes<'_> {
    fn stored(&mut self, row: &digup_core::FileRecord) -> Option<String> {
        match self.store.content_of(row.id) {
            Ok(Some(c)) if c.file_size == row.size && (c.file_mtime - row.mtime).abs() < 0.001 => {
                c.hash
            }
            Ok(_) => None,
            Err(error) => {
                self.error.get_or_insert(error);
                None
            }
        }
    }

    fn live(&mut self, path: &str, size: i64, mtime: f64) -> digup_core::reconcile::Hashed {
        use digup_core::content_hash::FullHash;
        use digup_core::reconcile::Hashed;
        let info = digup_core::crawler::FileInfo {
            is_regular: true,
            size,
            mtime,
            inode: 0,
            device: 0,
            // As the indexer's: a file that went online-only since the crawl is never opened.
            dataless: digup_core::crawler::file_info(path).is_some_and(|info| info.dataless),
        };
        match digup_core::content_hash::full(path, &info) {
            Ok(FullHash::Hash(hash)) => Hashed::Hash(hash),
            Ok(FullHash::Unstable) => Hashed::Unstable,
            Ok(FullHash::Refused) | Err(_) => Hashed::Unavailable,
        }
    }
}

/// The paths of up to `limit` of `ids`, in `ids`' order.
fn paths_of(store: &IndexStore, ids: &[i64], limit: i64) -> digup_core::db::Result<Vec<String>> {
    let mut out = Vec::new();
    for id in ids.iter().take(limit as usize) {
        store.db.query(
            "SELECT path FROM files WHERE id = ?",
            vec![Sql::Int(*id)],
            |row| {
                out.push(row.text(0).unwrap_or_default());
                Ok(())
            },
        )?;
    }
    Ok(out)
}
