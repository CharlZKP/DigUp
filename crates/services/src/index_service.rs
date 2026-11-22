//! `digup index-service` (`IndexService`, IndexService.swift): the app's
//! indexing helper, one process per stretch of work.
//!
//! Protocol: one command per line on stdin, one JSON event per line on stdout.
//!   stdin:  sync | sync code | stop | backfill on | backfill off      (EOF = stop)
//!           recheck | recheck code | pause | resume | cancel <dir> | retry [<dir>] | queue
//!   stdout: the events of `IndexService.swift` — missing, pruned, rescan,
//!           stopped, scanning, sync, file, rest, summary, waiting, idle,
//!           model, reindex, error (fatal), exit; events about the code index
//!           say "code": true. DigUp-RS adds `hashes`, `recheck {report, code}`
//!           (a `RecheckReport`), `queue {paused, queued, running, done, failed,
//!           held, total, roots}` (at most once a second unless something changed)
//!           and `sync`'s `copied`/`touched`/`deferred`.
//!
//! The loop: sync, index what the sync just queued (new files go first), then
//! the backfill if allowed; then the code index the same way; then the rest of
//! long files. Between batches it yields to stop and to "backfill off" at
//! once, and to a new sync once indexing has had about as long as the last
//! sync took (`yield_at`). Last, still under the backfill's rules, it hashes
//! files indexed before content hashes were kept (no model). When it's done it
//! keeps a warm model for `linger` seconds, then exits. Before the model has
//! downloaded it only syncs, says it's "waiting", and exits.
//!
//! The control plane (plan §2.5, a DigUp-RS extension): the helper holds the
//! index's writer lock (`digup_core::writer_lock`) for its life; a second one
//! says "another DigUp indexer is running" and exits 0. It stores its folders as
//! the index's `roots`, heartbeats `progress` once a second (cleared on exit),
//! and honours the persistent pause (`meta.paused`, `digup queue pause`): paused,
//! it still syncs and answers, but reads nothing until resumed — a restarted
//! helper is still paused. Other processes speak to it through the `requests`
//! table: a row is one of the stdin commands split at its first space (`op`,
//! `arg` or NULL, `state = 'new'`); the helper sets it `running`, then `done` or
//! `failed`, with `result` (a recheck's `RecheckReport` JSON) and `done`. An
//! `op = 'queue'` row only says "re-read the queue now" (the CLI made the change
//! itself). Between batches and on a 1 s tick while it waits, a moved
//! `PRAGMA data_version` makes it re-read the pause and the requests.
//!
//! The command thread speaks to the loop through atomics (the flags) and a
//! condvar (the wake) — Swift's NSLock over four Bools and a `yieldAt` date,
//! made concrete without handing the whole state to the stdin thread: the
//! loop owns the stores, the command thread only flips switches (and queues
//! the commands that need a store for the loop).
//!
//! Issue #155: the model takes its shape from the queue before any file is
//! read (`SharedEmbedder::note`); the code index is text alone. A queue read
//! that fails is answered conservatively: full, as it always was.

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

use digup_core::model::{FileKind, StoppedFile};
use digup_core::options::IndexOptions;
use digup_core::queue::{self, Heartbeat, Retry};
use digup_core::writer_lock::{LockError, WriterLock};
use digup_core::{IndexStore, Sql, CODE_FILE, MAIN_FILE};
use digup_runtime::indexer::{Event, Indexer, Step, SyncSummary};
use digup_runtime::models::LlamaModels;
use digup_runtime::worker::Embedder;
use digup_runtime::{model_info, LlamaEmbedder};

use crate::emit::emit;
use crate::sharedembedder::SharedEmbedder;

/// The daemon's start shape (`indexService(_:)`'s Arguments). `options`/
/// `code_options` are `args.options` with the code index's overrides applied
/// by the CLI; `memory_limit`/`time_limit` configure the `Watchdog` (the CLI
/// starts it beside this).
pub struct IndexServiceConfig {
    pub index: PathBuf,
    pub roots: Vec<PathBuf>,
    pub code_roots: Vec<PathBuf>,
    pub options: IndexOptions,
    pub code_options: IndexOptions,
    pub prune: bool,
    pub backfill: bool,
    pub new_files_limit: i64,
    pub linger: f64,
}

/// One index: its store (inside its indexer), its indexer, its folders —
/// `IndexService.Part`.
struct Part {
    indexer: Indexer,
    roots: Vec<PathBuf>,
    keep_only: Option<Vec<PathBuf>>,
}

/// Everything the loop owns. Shared like the engine's class: one lock
/// (`Shared`'s `unsafe impl Send/Sync` names the lock as the safety, Swift's
/// `@unchecked Sendable`).
struct Serve {
    main: Part,
    code: Option<Part>,
    folder: PathBuf,
    model: Arc<SharedEmbedder>,
    /// The last report of folders that aren't there or can't be read, by
    /// index (said again only when it changes).
    unavailable: HashMap<bool, (Vec<String>, Vec<String>)>,
    /// A pass's progress by index: files done and the total so far, across
    /// the runs a pass takes. Cleared when the index goes idle.
    pass: HashMap<bool, (i64, i64)>,
    /// The control connections (pause, requests, the `queue` event), shared
    /// with the stop checks that run while an indexer is borrowed.
    controls: Rc<Controls>,
    /// What the heartbeat thread writes next.
    beat: Arc<Mutex<Beat>>,
}

/// The four command flags + the yield deadline, as atomics (see the header).
/// `yield_at` is epoch milliseconds; `i64::MIN` is `Date.distantPast`.
pub struct Flags {
    sync_requested: AtomicBool,
    code_sync_requested: AtomicBool,
    stop_requested: AtomicBool,
    backfill_allowed: AtomicBool,
    yield_at: AtomicI64,
    /// A command that needs the stores is waiting (stdin's `recheck`,
    /// `pause`, …): the run yields at once and the loop takes it.
    control_requested: AtomicBool,
}

fn epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(i64::MIN)
}

impl Flags {
    fn new(backfill: bool) -> Self {
        Self {
            sync_requested: AtomicBool::new(true), // the first thing it does
            code_sync_requested: AtomicBool::new(true),
            stop_requested: AtomicBool::new(false),
            backfill_allowed: AtomicBool::new(backfill),
            yield_at: AtomicI64::new(i64::MIN),
            control_requested: AtomicBool::new(false),
        }
    }

    /// The engine's `{ defer { syncRequested = false }; return syncRequested }`.
    fn take_sync(&self) -> bool {
        self.sync_requested.swap(false, Ordering::SeqCst)
    }

    fn take_code_sync(&self) -> bool {
        self.code_sync_requested.swap(false, Ordering::SeqCst)
    }

    fn stop(&self) -> bool {
        self.stop_requested.load(Ordering::SeqCst)
    }

    fn backfill(&self) -> bool {
        self.backfill_allowed.load(Ordering::SeqCst)
    }

    fn control(&self) -> bool {
        self.control_requested.load(Ordering::SeqCst)
    }

    /// `Date() >= yieldAt`.
    fn yielded(&self) -> bool {
        epoch_ms() >= self.yield_at.load(Ordering::SeqCst)
    }

    /// The sync's `defer`: indexing gets at least as long as the sync before
    /// it, 2 s at the least.
    fn set_yield_after(&self, took: Duration) {
        let floor = took.max(Duration::from_secs(2));
        self.yield_at
            .store(epoch_ms() + floor.as_millis() as i64, Ordering::SeqCst);
    }

    /// `shouldStop` for a run: `stopRequested || (!isNew && !backfillAllowed)
    /// || Date() >= yieldAt && (syncRequested || part.code && codeSyncRequested)`.
    fn should_stop(&self, is_new: bool, code: bool) -> bool {
        let base = self.stop() || (!is_new && !self.backfill());
        let yield_to_sync = self.yielded()
            && (self.sync_requested.load(Ordering::SeqCst)
                || (code && self.code_sync_requested.load(Ordering::SeqCst)));
        base || yield_to_sync
    }

    /// `shouldStop` for `finishLongFiles` (the main index's only): `!backfill`
    /// joins the yield condition for the code sync only when a code index exists.
    fn should_stop_rest(&self, has_code: bool) -> bool {
        let yield_to_sync = self.yielded()
            && (self.sync_requested.load(Ordering::SeqCst)
                || (self.code_sync_requested.load(Ordering::SeqCst) && has_code));
        self.stop() || !self.backfill() || yield_to_sync
    }
}

/// The loop's lock + the wake pair. The engine's `Shared` shape: the flags
/// ride beside the lock (atomics, readable without it), the wake is a
/// condvar on its own little mutex — Swift's `wake` DispatchSemaphore, which
/// likewise never touches the state lock.
struct Shared {
    flags: Flags,
    lock: Mutex<Serve>,
    wake: Condvar,
    wake_lock: Mutex<()>,
    /// Commands from stdin that need the stores, for the loop.
    commands: Mutex<VecDeque<Command>>,
}

unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

fn event(fields: Value) {
    emit(&fields);
}

/// `indexService(_:)` + `serve()`. Returns the process's exit code; the CLI
/// process-exits with it.
pub fn index_service(config: IndexServiceConfig) -> i32 {
    match run(config) {
        Ok(code) => code,
        Err(error) => {
            event(serde_json::json!({"event": "error", "message": error, "fatal": true}));
            1
        }
    }
}

fn run(config: IndexServiceConfig) -> Result<i32, String> {
    // One writer per index (plan §2.5): taken before anything is opened, held
    // for the helper's life, released by the OS should it die.
    std::fs::create_dir_all(&config.index).map_err(|e| e.to_string())?;
    let _writer = match WriterLock::try_acquire(&config.index) {
        Ok(lock) => lock,
        Err(LockError::Busy { .. }) => {
            event(serde_json::json!({"event": "error", "message": BUSY_MESSAGE, "fatal": true}));
            return Ok(0);
        }
        Err(error) => return Err(error.to_string()),
    };
    // Issue #155's shape knob: text-only keeps the 2048-token document budget
    // (only the media encoders are left out), so #155 changes no stored vector.
    let log = config.index.join(digup_core::paths::WORKER_LOG);
    // The Arc is a SAME-THREAD lifetime handle: the embedder wraps FFI
    // contexts that belong to the thread that opened them (the engine's
    // serial-queue confinement, reproduced), and the model never crosses a
    // thread — the daemon's own loop is its only user. clippy's Send/Sync
    // advice is about sharing; this Arc is never shared.
    #[allow(clippy::arc_with_non_send_sync)] // same-thread lifetime handle, never shared
    let model = Arc::new(SharedEmbedder::new(Arc::new(move |text_only: bool| {
        let models = LlamaModels::locate()?;
        let context = if text_only { Some(2048usize) } else { None };
        let embedder = LlamaEmbedder::new(&models, text_only, context, Some(&log))?;
        #[allow(clippy::arc_with_non_send_sync)] // same-thread lifetime handle, never shared
        Ok(Arc::new(embedder) as Arc<dyn Embedder>)
    })));
    let main = make_part(
        &config,
        &model,
        MAIN_FILE,
        &config.roots,
        config.options.clone(),
    )?;
    let code = if config.code_roots.is_empty() {
        None
    } else {
        Some(make_part(
            &config,
            &model,
            CODE_FILE,
            &config.code_roots,
            config.code_options.clone(),
        )?)
    };
    // The index knows its folders (`digup recheck` and `status` read them).
    main.indexer
        .store
        .set_roots(&path_texts(&config.roots), false)
        .map_err(|e| e.to_string())?;
    if let Some(code) = &code {
        code.indexer
            .store
            .set_roots(&path_texts(&config.code_roots), true)
            .map_err(|e| e.to_string())?;
    }
    // …and how it walks them: `digup recheck`/`digup index` walk with these, never the CLI's
    // defaults (a walk with other options removes or queues files the app's walk wouldn't).
    store_walk_options(&main.indexer.store, &config.options).map_err(|e| e.to_string())?;
    if let Some(code) = &code {
        store_walk_options(&code.indexer.store, &config.code_options).map_err(|e| e.to_string())?;
    }
    let controls = Rc::new(Controls::open(&config.index, code.is_some())?);
    controls.take_back_orphans();
    let beat = Arc::new(Mutex::new(Beat::new("starting")));
    let heart = Heart::start(config.index.clone(), beat.clone());
    let serve = Serve {
        main,
        code,
        folder: config.index.clone(),
        model,
        unavailable: HashMap::new(),
        pass: HashMap::new(),
        controls: controls.clone(),
        beat,
    };
    let shared = Arc::new(Shared {
        flags: Flags::new(config.backfill),
        lock: Mutex::new(serve),
        wake: Condvar::new(),
        wake_lock: Mutex::new(()),
        commands: Mutex::new(VecDeque::new()),
    });
    let result = serve_loop(&shared, config.new_files_limit, config.linger);
    heart.stop();
    let _ = queue::heartbeat_clear(&controls.main.store, HEARTBEAT_OWNER);
    controls.fail_untaken();
    result
}

fn path_texts(paths: &[PathBuf]) -> Vec<String> {
    paths
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect()
}

/// The `meta` key holding the walk options of the indexer that owns the index ([`WalkOptions`]).
pub const WALK_OPTIONS_KEY: &str = "walk_options";

/// The fields of `IndexOptions` that decide which files a walk finds (the crawl's filters), as
/// the index's owner walked with them. Stored in `meta.walk_options` as JSON by the helper at
/// start (beside its roots), read back by `digup recheck` and `digup index`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkOptions {
    pub include_code: bool,
    pub include_datasets: bool,
    pub max_code_bytes: i64,
    pub max_notebook_bytes: i64,
    pub excluded_folders: Vec<String>,
    pub excluded_extensions: Vec<String>,
}

impl WalkOptions {
    pub fn of(options: &IndexOptions) -> Self {
        let mut extensions: Vec<String> = options.excluded_extensions.iter().cloned().collect();
        extensions.sort();
        WalkOptions {
            include_code: options.include_code,
            include_datasets: options.include_datasets,
            max_code_bytes: options.max_code_bytes,
            max_notebook_bytes: options.max_notebook_bytes,
            excluded_folders: options.excluded_folders.clone(),
            excluded_extensions: extensions,
        }
    }

    /// `options` with these walk fields (the rest — `code`, the media budgets — kept).
    pub fn apply(&self, options: &mut IndexOptions) {
        options.include_code = self.include_code;
        options.include_datasets = self.include_datasets;
        options.max_code_bytes = self.max_code_bytes;
        options.max_notebook_bytes = self.max_notebook_bytes;
        options.excluded_folders = self.excluded_folders.clone();
        options.excluded_extensions = self.excluded_extensions.iter().cloned().collect();
    }

    pub fn to_json(&self) -> String {
        serde_json::json!({
            "include_code": self.include_code,
            "include_datasets": self.include_datasets,
            "max_code_bytes": self.max_code_bytes,
            "max_notebook_bytes": self.max_notebook_bytes,
            "excluded_folders": self.excluded_folders,
            "excluded_extensions": self.excluded_extensions,
        })
        .to_string()
    }

    /// None when `text` isn't this shape (every field is required: a partial row is not trusted).
    pub fn from_json(text: &str) -> Option<Self> {
        let value: Value = serde_json::from_str(text).ok()?;
        let strings = |key: &str| -> Option<Vec<String>> {
            value
                .get(key)?
                .as_array()?
                .iter()
                .map(|v| v.as_str().map(str::to_string))
                .collect()
        };
        Some(WalkOptions {
            include_code: value.get("include_code")?.as_bool()?,
            include_datasets: value.get("include_datasets")?.as_bool()?,
            max_code_bytes: value.get("max_code_bytes")?.as_i64()?,
            max_notebook_bytes: value.get("max_notebook_bytes")?.as_i64()?,
            excluded_folders: strings("excluded_folders")?,
            excluded_extensions: strings("excluded_extensions")?,
        })
    }
}

/// Stores `options`' walk fields as this index's (`meta.walk_options`).
pub fn store_walk_options(store: &IndexStore, options: &IndexOptions) -> digup_core::Result<()> {
    store.set_meta(WALK_OPTIONS_KEY, Some(&WalkOptions::of(options).to_json()))
}

/// The walk options stored in this index, if any (and readable).
pub fn stored_walk_options(store: &IndexStore) -> digup_core::Result<Option<WalkOptions>> {
    Ok(store
        .meta(WALK_OPTIONS_KEY)?
        .as_deref()
        .and_then(WalkOptions::from_json))
}

/// `IndexService.Part` + `indexService`'s `part(_:)`: the store, its indexer
/// (costs beside the index, the model's known source, the `reindex` event on a
/// model change), the folders, `--prune`'s keep-only.
fn make_part(
    config: &IndexServiceConfig,
    model: &Arc<SharedEmbedder>,
    file: &str,
    roots: &[PathBuf],
    options: IndexOptions,
) -> Result<Part, String> {
    let store = IndexStore::open(&config.index, file).map_err(|e| e.to_string())?;
    let embedder_owner = model.clone();
    let make_embedder: digup_runtime::indexer::MakeEmbedder = Box::new(move || {
        let owner = embedder_owner.clone();
        owner.embedder()
    });
    let mut indexer =
        Indexer::new(store, options.clone(), make_embedder).map_err(|e| e.to_string())?;
    indexer.costs_folder = Some(config.index.clone()); // measured costs, for later estimates
    indexer.embedder_source = Some(model_info().vector_source()); // known without starting one
    let code = options.code;
    indexer.reset_on_model_change = Some(Box::new(move |indexed: &str, now: &str| {
        event(serde_json::json!({"event": "reindex", "from": indexed, "to": now, "code": code}));
    }));
    Ok(Part {
        indexer,
        roots: roots.to_vec(),
        keep_only: if config.prune {
            Some(roots.to_vec())
        } else {
            None
        },
    })
}

/// `readCommands()`: the stdin thread. Sets the flags and signals the wake;
/// EOF means the app went away — stop.
fn read_commands(shared: &Arc<Shared>) {
    let shared = shared.clone();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lines() {
            let Ok(line) = line else { break };
            if let Some(command) = command(&line) {
                if !shared.flags.apply(&command) {
                    // Needs the stores: the loop takes it.
                    shared
                        .commands
                        .lock()
                        .expect("the command queue")
                        .push_back(command);
                    shared.flags.control_requested.store(true, Ordering::SeqCst);
                }
            }
            shared.wake_signal();
        }
        shared.flags.stop_requested.store(true, Ordering::SeqCst); // the app went away
        shared.wake_signal();
    });
}

impl Shared {
    fn wake_signal(&self) {
        let _guard = self.wake_lock.lock().expect("the wake lock");
        self.wake.notify_all();
    }
}

/// What a second helper says before it exits 0 (plan R11).
const BUSY_MESSAGE: &str = "another DigUp indexer is running";

/// The `result` of a request taken back from a helper that died while running it (its `result`
/// is NULL until answered, so the mark is free to use).
pub const RETAKEN: &str = r#"{"retaken":true}"#;

/// The `progress.owner` of this helper's heartbeat.
pub const HEARTBEAT_OWNER: &str = "index-service";

/// How often the heartbeat is written, and the wait's tick for the control plane.
const TICK: Duration = Duration::from_secs(1);

/// The `queue` event's pace while work goes on (§2.5: at most two a second).
const QUEUE_EVERY: Duration = Duration::from_secs(1);

/// One stdin command, or one `requests` row (`op` + " " + `arg`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Command {
    Sync,
    SyncCode,
    Stop,
    BackfillOn,
    BackfillOff,
    /// Walk the folders again and report (`true`: the code index's).
    Recheck(bool),
    Pause,
    Resume,
    /// Hold the queued files under this folder.
    Cancel(String),
    /// Failed and held files (under this folder, or everywhere) back to the queue.
    Retry(Option<String>),
    /// Re-read the queue and the pause now and report them (`digup queue`'s nudge: the
    /// change is already made; whatever follows the word is ignored).
    Queue,
}

/// A command line: the word, then the rest (a folder may hold spaces). Unknown: None.
pub(crate) fn command(line: &str) -> Option<Command> {
    let line = line.trim();
    let (word, rest) = match line.split_once(' ') {
        Some((word, rest)) => (word, rest.trim()),
        None => (line, ""),
    };
    let rest = (!rest.is_empty()).then(|| rest.to_string());
    Some(match (word, rest.as_deref()) {
        ("sync", None) => Command::Sync,
        ("sync", Some("code")) => Command::SyncCode,
        ("stop", None) => Command::Stop,
        ("backfill", Some("on")) => Command::BackfillOn,
        ("backfill", Some("off")) => Command::BackfillOff,
        ("recheck", None) => Command::Recheck(false),
        ("recheck", Some("code")) => Command::Recheck(true),
        ("pause", None) => Command::Pause,
        ("resume", None) => Command::Resume,
        ("cancel", Some(_)) => Command::Cancel(rest?),
        ("retry", _) => Command::Retry(rest),
        ("queue", _) => Command::Queue,
        _ => return None,
    })
}

impl Flags {
    /// Applies a command that is only a switch; false: it needs the stores.
    fn apply(&self, command: &Command) -> bool {
        let (flag, value) = match command {
            Command::Sync => (&self.sync_requested, true),
            Command::SyncCode => (&self.code_sync_requested, true),
            Command::Stop => (&self.stop_requested, true),
            Command::BackfillOn => (&self.backfill_allowed, true),
            Command::BackfillOff => (&self.backfill_allowed, false),
            _ => return false,
        };
        flag.store(value, Ordering::SeqCst);
        true
    }
}

/// A `requests` row this helper took (it is `running` now).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Request {
    pub id: i64,
    pub op: String,
    pub arg: Option<String>,
}

impl Request {
    /// The stdin line the row stands for.
    fn line(&self) -> String {
        match &self.arg {
            Some(arg) => format!("{} {arg}", self.op),
            None => self.op.clone(),
        }
    }
}

/// Takes the oldest `new` request: it becomes `running`. None when there is none (or another
/// connection took it first, or the read failed).
pub(crate) fn take_request(store: &IndexStore) -> Option<Request> {
    let mut found = None;
    store
        .db
        .query(
            "SELECT id, op, arg FROM requests WHERE state = 'new' ORDER BY id LIMIT 1",
            [],
            |row| {
                found = Some(Request {
                    id: row.int(0),
                    op: row.text(1).unwrap_or_default(),
                    arg: row.text(2),
                });
                Ok(())
            },
        )
        .ok()?;
    let request = found?;
    store
        .db
        .run(
            "UPDATE requests SET state = 'running' WHERE id = ? AND state = 'new'",
            vec![Sql::Int(request.id)],
        )
        .ok()?;
    (store.db.conn().changes() == 1).then_some(request)
}

/// Answers a request: `done` or `failed`, its result, the time.
pub(crate) fn finish_request(store: &IndexStore, id: i64, ok: bool, result: &str) {
    let _ = store.db.run(
        "UPDATE requests SET state = ?, result = ?, done = ? WHERE id = ?",
        vec![
            Sql::Text(if ok { "done" } else { "failed" }.to_string()),
            Sql::Text(result.to_string()),
            Sql::Double(queue::now()),
            Sql::Int(id),
        ],
    );
}

/// One index's control connection: a second connection beside the indexer's, so the stop
/// checks can read while the indexer is busy. `version` is the last `PRAGMA data_version` seen
/// (it moves when another connection commits).
struct Control {
    store: IndexStore,
    version: Cell<i64>,
}

impl Control {
    fn data_version(&self) -> i64 {
        let mut version = -1;
        let _ = self.store.db.query("PRAGMA data_version", [], |row| {
            version = row.int(0);
            Ok(())
        });
        version
    }

    fn has_requests(&self) -> bool {
        let mut any = false;
        let _ = self.store.db.query(
            "SELECT 1 FROM requests WHERE state = 'new' LIMIT 1",
            [],
            |_| {
                any = true;
                Ok(())
            },
        );
        any
    }
}

/// The pause and the waiting requests of both indexes, re-read when either database moved.
/// Paused is global: either index's `meta.paused` pauses the helper.
pub(crate) struct Controls {
    main: Control,
    code: Option<Control>,
    paused: Cell<bool>,
    waiting: Cell<bool>,
    /// The pause the last `queue` event said (None: none said yet).
    said_paused: Cell<Option<bool>>,
    last_queue: Cell<Option<Instant>>,
}

impl Controls {
    fn open(folder: &Path, code: bool) -> Result<Self, String> {
        let control = |file: &str| -> Result<Control, String> {
            Ok(Control {
                store: IndexStore::open(folder, file).map_err(|e| e.to_string())?,
                version: Cell::new(i64::MIN),
            })
        };
        let controls = Controls {
            main: control(MAIN_FILE)?,
            code: if code {
                Some(control(CODE_FILE)?)
            } else {
                None
            },
            paused: Cell::new(false),
            waiting: Cell::new(false),
            said_paused: Cell::new(None),
            last_queue: Cell::new(None),
        };
        controls.refresh(true);
        Ok(controls)
    }

    fn all(&self) -> impl Iterator<Item = &Control> {
        std::iter::once(&self.main).chain(self.code.as_ref())
    }

    /// Re-reads the pause and the requests when a database moved (or `force`). True when the
    /// pause changed.
    fn refresh(&self, force: bool) -> bool {
        let mut moved = force;
        for control in self.all() {
            let version = control.data_version();
            if version != control.version.get() {
                control.version.set(version);
                moved = true;
            }
        }
        if !moved {
            return false;
        }
        let paused = self
            .all()
            .any(|c| queue::is_paused(&c.store).unwrap_or(false));
        let waiting = self.all().any(Control::has_requests);
        let changed = paused != self.paused.get();
        self.paused.set(paused);
        self.waiting.set(waiting);
        changed
    }

    fn paused(&self) -> bool {
        self.paused.get()
    }

    /// The stop check's part: paused, or a request is waiting.
    fn should_yield(&self) -> bool {
        self.refresh(false);
        self.paused.get() || self.waiting.get()
    }

    /// The pause changed since the last `queue` event said it.
    fn pause_unsaid(&self) -> bool {
        self.said_paused.get() != Some(self.paused.get())
    }

    /// Requests a helper that died left `running` (this one holds the lock, so nobody is
    /// answering them): taken again once, marked [`RETAKEN`]. One left `running` a second time
    /// killed two helpers: it fails, rather than kill every helper after them (review L5).
    fn take_back_orphans(&self) {
        for control in self.all() {
            let _ = control.store.db.run(
                "UPDATE requests SET state = 'failed', result = ?, done = ? WHERE state = 'running' AND result = ?",
                vec![
                    Sql::Text(
                        serde_json::json!({"error": "the indexer stopped twice while doing this; not tried again"})
                            .to_string(),
                    ),
                    Sql::Double(queue::now()),
                    Sql::Text(RETAKEN.to_string()),
                ],
            );
            let _ = control.store.db.run(
                "UPDATE requests SET state = 'new', result = ? WHERE state = 'running'",
                vec![Sql::Text(RETAKEN.to_string())],
            );
        }
        self.refresh(true);
    }

    /// On the way out (heartbeat cleared, lock still held): requests nobody will take now are
    /// answered `failed`, not left for a later helper to run when they are no longer wanted.
    fn fail_untaken(&self) {
        for control in self.all() {
            let _ = control.store.db.run(
                "UPDATE requests SET state = 'failed', result = ?, done = ? WHERE state = 'new'",
                vec![
                    Sql::Text(
                        serde_json::json!({"error": "the indexer stopped before taking this; ask again"})
                            .to_string(),
                    ),
                    Sql::Double(queue::now()),
                ],
            );
        }
    }
}

/// What the heartbeat says: the phase, the file being read (`files.path` form), the pass's
/// progress.
#[derive(Debug, Clone, Default)]
struct Beat {
    phase: String,
    current: Option<String>,
    done: Option<i64>,
    total: Option<i64>,
}

impl Beat {
    fn new(phase: &str) -> Self {
        Beat {
            phase: phase.to_string(),
            ..Beat::default()
        }
    }
}

/// Sets the heartbeat's phase (and clears its file and counts).
fn set_phase(state: &Serve, phase: &str) {
    if let Ok(mut beat) = state.beat.lock() {
        if beat.phase != phase {
            *beat = Beat::new(phase);
        }
    }
}

/// The heartbeat thread: its own connection to the main index, a `progress` row once a second
/// for as long as the helper lives — a long file never makes a live helper look stale.
struct Heart {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Heart {
    fn start(folder: PathBuf, beat: Arc<Mutex<Beat>>) -> Heart {
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = stop.clone();
        let handle = std::thread::spawn(move || {
            let Ok(store) = IndexStore::open(&folder, MAIN_FILE) else {
                return;
            };
            let pid = std::process::id() as i64;
            while !stopping.load(Ordering::SeqCst) {
                let now = beat.lock().map(|b| b.clone()).unwrap_or_default();
                // A busy database skips a beat; the next one comes a second later.
                let _ = queue::heartbeat_write(
                    &store,
                    &Heartbeat {
                        owner: HEARTBEAT_OWNER.to_string(),
                        pid: Some(pid),
                        phase: Some(now.phase),
                        current: now.current,
                        done: now.done,
                        total: now.total,
                        at: queue::now(),
                    },
                );
                std::thread::park_timeout(TICK);
            }
        });
        Heart {
            stop,
            handle: Some(handle),
        }
    }

    /// Stops the thread (its last beat is written before this returns); the caller clears.
    fn stop(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

/// The `queue` event: the pause, the queue overall and per root, both indexes. Unforced, at
/// most one per `QUEUE_EVERY`.
fn emit_queue(controls: &Controls, force: bool) {
    let now = Instant::now();
    if !force {
        if let Some(last) = controls.last_queue.get() {
            if now.duration_since(last) < QUEUE_EVERY {
                return;
            }
        }
    }
    controls.last_queue.set(Some(now));
    let mut overall = queue::Tally::default();
    let mut roots = Vec::new();
    for control in controls.all() {
        let Ok(status) = queue::queue_status(&control.store, None) else {
            continue;
        };
        let t = &status.overall;
        overall.total += t.total;
        overall.queued += t.queued;
        overall.running += t.running;
        overall.done += t.done;
        overall.failed += t.failed;
        overall.skipped += t.skipped;
        overall.held += t.held;
        for root in status.roots {
            let t = &root.tally;
            roots.push(serde_json::json!({
                "path": root.path,
                "code": root.code,
                "total": t.total,
                "done": t.done,
                "queued": t.queued,
                "failed": t.failed,
                "held": t.held,
            }));
        }
    }
    let paused = controls.paused();
    controls.said_paused.set(Some(paused));
    event(serde_json::json!({
        "event": "queue",
        "paused": paused,
        "total": overall.total,
        "queued": overall.queued,
        "running": overall.running,
        "done": overall.done,
        "failed": overall.failed,
        "held": overall.held,
        "roots": roots,
    }));
}

/// The loop's control step: the commands stdin queued, then the requests of both indexes, each
/// answered. Then the pause is re-read and, when anything was done, the queue reported.
fn control_step(
    shared: &Shared,
    state: &mut Serve,
    new_files: &mut HashSet<i64>,
    new_code: &mut HashSet<i64>,
    new_files_limit: i64,
) {
    let flags = &shared.flags;
    flags.control_requested.store(false, Ordering::SeqCst);
    let controls = state.controls.clone();
    let mut acted = false;
    let queued: Vec<Command> = shared
        .commands
        .lock()
        .map(|mut q| q.drain(..).collect())
        .unwrap_or_default();
    for command in queued {
        acted = true;
        if let Err(error) = execute(state, flags, &command, new_files, new_code, new_files_limit) {
            event(serde_json::json!({"event": "error", "message": error}));
        }
    }
    for control in controls.all() {
        while let Some(request) = take_request(&control.store) {
            acted = true;
            let (ok, result) = match command(&request.line()) {
                None => (
                    false,
                    serde_json::json!({"error": format!("unknown request: {}", request.line())}),
                ),
                Some(command) => {
                    match execute(state, flags, &command, new_files, new_code, new_files_limit) {
                        Ok(result) => (true, result),
                        Err(error) => (false, serde_json::json!({ "error": error })),
                    }
                }
            };
            finish_request(&control.store, request.id, ok, &result.to_string());
        }
    }
    controls.refresh(true);
    if acted || controls.pause_unsaid() {
        emit_queue(&controls, true);
    }
}

/// Runs one command that needs the stores; its result (a request's `result`).
fn execute(
    state: &mut Serve,
    flags: &Flags,
    command: &Command,
    new_files: &mut HashSet<i64>,
    new_code: &mut HashSet<i64>,
    new_files_limit: i64,
) -> Result<Value, String> {
    if flags.apply(command) {
        return Ok(serde_json::json!({}));
    }
    let controls = state.controls.clone();
    let each = |act: &dyn Fn(&IndexStore) -> digup_core::Result<i64>| -> Result<i64, String> {
        let mut total = 0;
        for control in controls.all() {
            total += act(&control.store).map_err(|e| e.to_string())?;
        }
        Ok(total)
    };
    let result = match command {
        Command::Recheck(code) => {
            let code = *code;
            if code && state.code.is_none() {
                return Err("this helper has no code index".to_string());
            }
            let into = if code { new_code } else { new_files };
            let summary = sync_part(state, flags, code, into, new_files_limit, true)
                .ok_or_else(|| "the recheck's sync failed".to_string())?;
            serde_json::from_str(&summary.report.to_json()).unwrap_or(Value::Null)
        }
        Command::Pause => {
            queue::pause(&controls.main.store).map_err(|e| e.to_string())?;
            serde_json::json!({"paused": true})
        }
        Command::Resume => {
            for control in controls.all() {
                queue::resume(&control.store).map_err(|e| e.to_string())?;
            }
            serde_json::json!({"paused": false})
        }
        Command::Cancel(dir) => {
            serde_json::json!({"held": each(&|store| queue::cancel_under(store, dir))?})
        }
        Command::Retry(dir) => serde_json::json!({
            "requeued": each(&|store| queue::retry(store, dir.as_deref(), Retry::All))?
        }),
        Command::Queue => serde_json::json!({}),
        _ => serde_json::json!({}),
    };
    controls.refresh(true);
    Ok(result)
}

/// `serve()`'s main loop, on the thread that owns the stores. Swift takes
/// its lock per flag read; here the flags are atomics and the loop holds the
/// store lock for its stretches — the command thread never touches the
/// stores, so nothing waits on it.
fn serve_loop(shared: &Arc<Shared>, new_files_limit: i64, linger: f64) -> Result<i32, String> {
    // serve(): stale scratch folders first, then the startup pass (stopped
    // note, rescan, model check, prune). A startup failure is fatal: the
    // event says so and the helper ends.
    remove_stale_scratch_folders();
    let mut state = shared.lock.lock().expect("the serve lock");
    if let Err(error) = startup(&state) {
        finish_all(&mut state);
        event(serde_json::json!({"event": "error", "message": error, "fatal": true}));
        return Ok(1);
    }
    drop(state);

    // `Thread.detachNewThread { readCommands() }` (IndexService.swift:104):
    // the stdin thread starts AFTER the startup pass, and the loop's first
    // flag consumption (the `defer { syncRequested = false }` at the loop
    // top) lands before the reader thread can set the flag. A client that
    // writes `sync` right after spawning it — the server's `start(); sync()`
    // — is therefore a RE-request, not part of the first sync: the pass
    // yields at `yield_at`, re-syncs, and the batch summaries land as the
    // suite pins them. Measured 2026-11-13: a reader started before the
    // startup pass merged that line into the first latch — one batch, six
    // files, ONE summary (the suite asks for >= 2).
    read_commands(shared);

    let mut new_files: HashSet<i64> = HashSet::new();
    let mut new_code: HashSet<i64> = HashSet::new();
    let flags = &shared.flags;
    let mut state = shared.lock.lock().expect("the serve lock");
    let mut code_counted = state.code.is_none();
    loop {
        // Commands and requests first: a `recheck` posted before this helper
        // started is answered by its own walk, not hidden in the startup sync.
        control_step(
            shared,
            &mut state,
            &mut new_files,
            &mut new_code,
            new_files_limit,
        );
        if flags.take_sync() {
            let _ = sync_part(
                &mut state,
                flags,
                false,
                &mut new_files,
                new_files_limit,
                false,
            );
        }
        // The code folders are crawled with the first sync, so their counts
        // show from the start; their files are read once the main index has
        // nothing waiting, below.
        if !code_counted && state.code.is_some() {
            code_counted = true;
            if flags.take_code_sync() {
                let _ = sync_part(
                    &mut state,
                    flags,
                    true,
                    &mut new_code,
                    new_files_limit,
                    false,
                );
            }
        }
        if flags.stop() {
            break;
        }
        if !model_ready() {
            // Nothing to embed with yet; the app starts another helper once
            // the download is done.
            let mut extra = Map::new();
            extra.insert("for".into(), Value::String("model".to_string()));
            emit_counts(&state, "waiting", extra);
            break;
        }
        // Paused (`meta.paused`, persistent): syncs and requests go on, nothing
        // is read. A warm model waits out its linger for a resume.
        if state.controls.paused() {
            set_phase(&state, "paused");
            if state.controls.pause_unsaid() {
                emit_queue(&state.controls, true);
            }
            if !state.model.is_running() || !wait_for_work(shared, &state, flags, linger) {
                break;
            }
            continue;
        }
        if !new_files.is_empty() {
            if !run_part(&mut state, flags, false, Some(&new_files)) {
                break;
            }
            new_files = left(&state, flags, false, &new_files);
            continue;
        }
        if pending_count(&state, false) > 0 && flags.backfill() {
            if !run_part(&mut state, flags, false, None) {
                break;
            }
            if flags.sync_requested.load(Ordering::SeqCst) || control_due(&state, flags) {
                continue;
            }
        }
        // The code index once the main one has nothing waiting: its own sync,
        // what it just queued at once, the rest under the backfill's rules.
        if state.code.is_some() && (pending_count(&state, false) == 0 || !flags.backfill()) {
            if flags.take_code_sync() {
                let _ = sync_part(
                    &mut state,
                    flags,
                    true,
                    &mut new_code,
                    new_files_limit,
                    false,
                );
            }
            if !new_code.is_empty() {
                if !run_part(&mut state, flags, true, Some(&new_code)) {
                    break;
                }
                new_code = left(&state, flags, true, &new_code);
                continue;
            }
            if pending_count(&state, true) > 0 && flags.backfill() {
                if !run_part(&mut state, flags, true, None) {
                    break;
                }
                if flags.sync_requested.load(Ordering::SeqCst)
                    || flags.code_sync_requested.load(Ordering::SeqCst)
                    || control_due(&state, flags)
                {
                    continue;
                }
            }
        }
        // Once nothing is waiting: the rest of long PDFs and documents.
        if flags.backfill()
            && pending_count(&state, false) == 0
            && pending_count(&state, true) == 0
            && unfinished_files(&state) > 0
        {
            if !finish_long_files(&mut state, flags) {
                break;
            }
            if flags.sync_requested.load(Ordering::SeqCst)
                || flags.code_sync_requested.load(Ordering::SeqCst)
                || control_due(&state, flags)
            {
                continue;
            }
        }
        // Then, with nothing else to do: content hashes for rows indexed before the content
        // tables existed (reads files, never the model; skips placeholders and changed files).
        if flags.backfill()
            && pending_count(&state, false) == 0
            && pending_count(&state, true) == 0
            && unfinished_files(&state) == 0
        {
            if !hash_backfill(&mut state, flags) {
                break;
            }
            if flags.sync_requested.load(Ordering::SeqCst)
                || flags.code_sync_requested.load(Ordering::SeqCst)
                || control_due(&state, flags)
            {
                continue;
            }
        }
        if state.code.is_some() && flags.code_sync_requested.load(Ordering::SeqCst) {
            continue;
        }
        state.pass = HashMap::new(); // the pass is over: the next one counts from zero
        set_phase(&state, "idle");
        emit_counts(&state, "idle", Map::new());
        // Nothing warm to keep around: leave now. Else wait a little for more work.
        if !state.model.is_running() {
            break;
        }
        if !wait_for_work(shared, &state, flags, linger) {
            break;
        }
    }
    finish_all(&mut state);
    drop(state);
    event(serde_json::json!({"event": "exit"}));
    Ok(0)
}

/// A command, a request or the pause wants the loop's attention (a run that
/// stopped for it goes back to the top, not on to the next step).
fn control_due(state: &Serve, flags: &Flags) -> bool {
    flags.control() || state.controls.should_yield()
}

/// `serve()`'s startup pass: the stopped-file note (a file an earlier helper
/// had to stop on isn't read again until it changes), the once-per-index
/// rescan, the model check, the `--prune` folders.
fn startup(state: &Serve) -> Result<(), String> {
    if let Some(stopped) = StoppedFile::take(&state.folder) {
        let parts: Vec<(&Part, bool)> = {
            let mut parts = vec![(&state.main, false)];
            if let Some(code) = state.code.as_ref() {
                parts.push((code, true));
            }
            parts
        };
        if let Some(path) = &stopped.path {
            for (part, code) in &parts {
                if part
                    .indexer
                    .store
                    .mark_stopped(path, &stopped.why)
                    .map_err(|e| e.to_string())?
                {
                    event(
                        serde_json::json!({"event": "stopped", "path": path, "why": stopped.why, "code": code}),
                    );
                }
            }
        } else {
            // A note without a path is "the helper died on the file it was
            // reading" (`CrashNotes`). The app names that file for the next
            // helper (`DIGUP_STOPPED_FILE`); the queue's head is *not*
            // necessarily it — marking the head stays for a spawn that
            // carries no name, and marks nothing when the queue has moved on.
            let mut marked = false;
            if let Ok(named) = std::env::var("DIGUP_STOPPED_FILE") {
                for (part, code) in &parts {
                    if part
                        .indexer
                        .store
                        .mark_stopped(&named, &stopped.why)
                        .map_err(|e| e.to_string())?
                    {
                        event(
                            serde_json::json!({"event": "stopped", "path": named, "why": stopped.why, "code": code}),
                        );
                        marked = true;
                    }
                }
            }
            if !marked {
                let head = state
                    .main
                    .indexer
                    .store
                    .pending(Some(1), None)
                    .map_err(|e| e.to_string())?
                    .into_iter()
                    .next();
                if let Some(head) = head {
                    state
                        .main
                        .indexer
                        .store
                        .mark_stopped(&head.path, &stopped.why)
                        .map_err(|e| e.to_string())?;
                    event(
                        serde_json::json!({"event": "stopped", "path": head.path, "why": stopped.why}),
                    );
                }
            }
        }
    }
    let again = state
        .main
        .indexer
        .store
        .read_again_once()
        .map_err(|e| e.to_string())?;
    if again > 0 {
        event(serde_json::json!({"event": "rescan", "files": again}));
    }
    let parts: Vec<(&Part, bool)> = {
        let mut parts = vec![(&state.main, false)];
        if let Some(code) = state.code.as_ref() {
            parts.push((code, true));
        }
        parts
    };
    for (part, code) in parts {
        part.indexer.check_model().map_err(|e| e.to_string())?;
        if let Some(keep) = &part.keep_only {
            let keep: Vec<String> = keep
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect();
            let pruned = part
                .indexer
                .store
                .prune_keeping_under(&keep)
                .map_err(|e| e.to_string())?;
            if pruned > 0 {
                event(serde_json::json!({"event": "pruned", "files": pruned, "code": code}));
            }
        }
    }
    Ok(())
}

fn part(state: &Serve, code: bool) -> &Part {
    if code {
        state.code.as_ref().expect("the code part")
    } else {
        &state.main
    }
}

fn part_mut(state: &mut Serve, code: bool) -> &mut Part {
    if code {
        state.code.as_mut().expect("the code part")
    } else {
        &mut state.main
    }
}

/// `(try? part.store.pendingCount()) ?? 0` — a missing code index is 0 too
/// (`(try? code?.store.pendingCount()) ?? 0`).
fn pending_count(state: &Serve, code: bool) -> i64 {
    if code && state.code.is_none() {
        return 0;
    }
    part(state, code).indexer.store.pending_count().unwrap_or(0)
}

/// `(try? main.store.unfinishedCount().files) ?? 0`.
fn unfinished_files(state: &Serve) -> i64 {
    state
        .main
        .indexer
        .store
        .unfinished_count()
        .map(|(files, _)| files)
        .unwrap_or(0)
}

/// `modelReady`: `embedderSource() == nil || LlamaModels.complete` — the
/// portable source is always known (the in-process model), so it's the files.
fn model_ready() -> bool {
    LlamaModels::complete()
}

/// `availableRoots(_:)`: the part's folders that are there and readable right
/// now; also what `pending` and the counts look at. The missing report is
/// said again only when it changes (a drive ejected mid-run must not crawl
/// as "all deleted").
fn available_roots(state: &mut Serve, code: bool) -> Result<Vec<PathBuf>, String> {
    let roots: Vec<PathBuf> = part(state, code).roots.clone();
    let missing: Vec<PathBuf> = roots
        .iter()
        .filter(|folder| !folder.is_dir())
        .cloned()
        .collect();
    let unreadable: Vec<PathBuf> = roots
        .iter()
        .filter(|folder| {
            !missing.contains(folder) && !digup_core::crawler::can_list(&folder.to_string_lossy())
        })
        .cloned()
        .collect();
    let report = (
        missing
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect::<Vec<_>>(),
        unreadable
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect::<Vec<_>>(),
    );
    let say = match state.unavailable.get(&code) {
        Some(previous) => *previous != report,
        None => !(report.0.is_empty() && report.1.is_empty()),
    };
    if say {
        event(
            serde_json::json!({"event": "missing", "folders": report.0, "unreadable": report.1, "code": code}),
        );
    }
    state.unavailable.insert(code, report);
    let available: Vec<PathBuf> = roots
        .into_iter()
        .filter(|folder| !missing.contains(folder) && !unreadable.contains(folder))
        .collect();
    part(state, code)
        .indexer
        .store
        .set_scope(Some(
            available
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
        ))
        .map_err(|e| e.to_string())?;
    Ok(available)
}

/// `sync(_ part:, into:)`: crawl the part's available folders, queue what
/// changed, report. A sync's failure is an event, not the run's end. Every
/// walked root keeps the report (`roots.last_report`); a `recheck` (the same
/// walk, asked for) also says it in a `recheck` event. None: it failed.
fn sync_part(
    state: &mut Serve,
    flags: &Flags,
    code: bool,
    new_files: &mut HashSet<i64>,
    new_files_limit: i64,
    recheck: bool,
) -> Option<SyncSummary> {
    set_phase(state, if recheck { "recheck" } else { "sync" });
    let started = SystemTime::now();
    let instant = Instant::now();
    let mut walked: Vec<PathBuf> = Vec::new();
    let result = match available_roots(state, code) {
        Ok(roots) => {
            walked = roots.clone();
            event(serde_json::json!({"event": "scanning", "checked": 0, "code": code}));
            let mut progress = move |p: &digup_core::crawler::CrawlProgress| {
                let mut fields = Map::new();
                fields.insert("event".into(), Value::String("scanning".to_string()));
                fields.insert("checked".into(), serde_json::json!(p.checked));
                fields.insert("code".into(), Value::Bool(code));
                if let Some(root) = &p.root {
                    fields.insert("root".into(), Value::String(root.clone()));
                }
                event(Value::Object(fields));
            };
            part(state, code)
                .indexer
                .sync(&roots, &mut progress)
                .map_err(|e| e.to_string())
        }
        Err(error) => Err(error),
    };
    // The sync's `defer`: indexing gets at least as long as the sync took.
    flags.set_yield_after(instant.elapsed());
    match result {
        Ok(summary) => {
            if (summary.queued.len() as i64) <= new_files_limit {
                new_files.extend(summary.queued.iter().copied());
            }
            let mut extras = Map::new();
            extras.insert("code".into(), Value::Bool(code));
            extras.insert("new".into(), serde_json::json!(new_files.len()));
            extras.insert("added".into(), serde_json::json!(summary.added));
            extras.insert("changed".into(), serde_json::json!(summary.changed));
            extras.insert("moved".into(), serde_json::json!(summary.moved));
            extras.insert("removed".into(), serde_json::json!(summary.removed));
            extras.insert("unchanged".into(), serde_json::json!(summary.unchanged));
            extras.insert("copied".into(), serde_json::json!(summary.copied));
            extras.insert("touched".into(), serde_json::json!(summary.touched));
            extras.insert("deferred".into(), serde_json::json!(summary.deferred));
            extras.insert(
                "ms".into(),
                serde_json::json!((instant.elapsed().as_secs_f64() * 1000.0) as i64),
            );
            // The app checks its sync request came before this.
            extras.insert(
                "started".into(),
                serde_json::json!(started
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0)),
            );
            extras.insert("left_out".into(), serde_json::json!(summary.crawl.left_out));
            emit_counts(state, "sync", extras);
            let report = summary.report.to_json();
            for root in &walked {
                // A root this helper wasn't started with (none today) has no row: nothing kept.
                let _ = part(state, code)
                    .indexer
                    .store
                    .record_walk(&root.to_string_lossy(), &report);
            }
            if recheck {
                event(serde_json::json!({
                    "event": "recheck",
                    "report": serde_json::from_str::<Value>(&report).unwrap_or(Value::Null),
                    "code": code,
                }));
            }
            Some(summary)
        }
        Err(error) => {
            event(
                serde_json::json!({"event": "error", "message": format!("sync failed: {error}"), "code": code}),
            );
            None
        }
    }
}

/// `run(_ part:, only:)`: embed the part's pending files. False when
/// indexing has to stop (the model died, or the index was built with other
/// settings). Issue #155: the model takes its shape from the queue before any
/// file is read; a queue read that fails is answered conservatively: full.
fn run_part(state: &mut Serve, flags: &Flags, code: bool, ids: Option<&HashSet<i64>>) -> bool {
    let started = Instant::now();
    let is_new = ids.is_some();
    if !code {
        let kinds = part(state, code)
            .indexer
            .store
            .pending_kinds(ids)
            .unwrap_or_else(|_| {
                [
                    FileKind::Screenshot,
                    FileKind::Image,
                    FileKind::Pdf,
                    FileKind::Doc,
                    FileKind::Audio,
                    FileKind::Video,
                    FileKind::Code,
                ]
                .into_iter()
                .collect()
            });
        let needs_media = kinds.iter().any(FileKind::needs_media_encoders);
        state.model.note(needs_media);
    }
    // Cumulative over the pass: what earlier runs did, plus everything
    // pending now (what a sync just added too).
    let so_far = state.pass.get(&code).copied().unwrap_or((0, 0));
    let mut total = so_far.1.max(so_far.0 + pending_count(state, code));
    let mut done_this_run: i64 = 0;
    // The heartbeat names the file being read: first the head of the queue
    // (`Indexer::run` takes the same `pending` order; one row, never the whole
    // queue — review L7), then each event's `next`, the file the run takes
    // after the one it just did.
    set_phase(state, if code { "index code" } else { "index" });
    let first: Option<String> = part(state, code)
        .indexer
        .store
        .pending(Some(1), ids)
        .unwrap_or_default()
        .into_iter()
        .next()
        .map(|file| file.path);
    let beat = state.beat.clone();
    let controls = state.controls.clone();
    let beat_at = |done: i64, total: i64, current: Option<String>| {
        if let Ok(mut b) = beat.lock() {
            b.current = current;
            b.done = Some(done);
            b.total = Some(total);
        }
    };
    beat_at(so_far.0, total, first);
    let on_event = &mut |event: &Event| {
        done_this_run = event.done as i64;
        total = total.max(so_far.0 + event.total as i64);
        beat_at(so_far.0 + event.done as i64, total, event.next.clone());
        emit(&serde_json::json!({
            "event": "file",
            "new": is_new,
            "done": so_far.0 + event.done as i64,
            "total": total,
            "path": event.path,
            "kind": event.kind.as_str(),
            "state": event.state,
            "seconds": event.seconds,
            "note": event.note.clone().unwrap_or_default(),
            "code": code,
        }));
        emit_queue(&controls, false);
    };
    let should_stop =
        &|| flags.should_stop(is_new, code) || flags.control() || controls.should_yield();
    let result = part_mut(state, code)
        .indexer
        .run(None, ids, should_stop, on_event);
    state.pass.insert(code, (so_far.0 + done_this_run, total));
    match result {
        Ok(states) => {
            if !states.is_empty() {
                emit(&serde_json::json!({
                    "event": "summary",
                    "new": is_new,
                    "states": states,
                    "code": code,
                    "ms": (started.elapsed().as_secs_f64() * 1000.0) as i64,
                }));
            }
            true
        }
        Err(error) => {
            emit(
                &serde_json::json!({"event": "error", "message": error.to_string(), "fatal": true, "code": code}),
            );
            false
        }
    }
}

/// `finishLongFiles()`: the rest of long files, yielding as the backfill does.
fn finish_long_files(state: &mut Serve, flags: &Flags) -> bool {
    let started = Instant::now();
    let has_code = state.code.is_some();
    set_phase(state, "rest");
    let beat = state.beat.clone();
    let controls = state.controls.clone();
    let on_step = &mut |step: &Step| {
        emit(&serde_json::json!({
            "event": "rest",
            "done": step.done,
            "total": step.total,
            "files": step.files,
            "path": step.path,
            "kind": step.kind.as_str(),
            "state": step.state,
            "seconds": step.seconds,
            "note": step.note.clone().unwrap_or_default(),
        }));
        if let Ok(mut b) = beat.lock() {
            b.current = Some(step.path.clone());
            b.done = Some(step.done as i64);
            b.total = Some(step.total as i64);
        }
    };
    let should_stop =
        &|| flags.should_stop_rest(has_code) || flags.control() || controls.should_yield();
    match state.main.indexer.finish_long_files(should_stop, on_step) {
        Ok(states) => {
            if !states.is_empty() {
                emit(&serde_json::json!({
                    "event": "summary",
                    "rest": true,
                    "states": states,
                    "ms": (started.elapsed().as_secs_f64() * 1000.0) as i64,
                }));
            }
            true
        }
        Err(error) => {
            emit(
                &serde_json::json!({"event": "error", "message": error.to_string(), "fatal": true}),
            );
            false
        }
    }
}

/// The hash backfill (`Indexer::hash_backfill`) of both indexes, yielding as the rest of long
/// files does. Each indexer remembers how far it got, so once through, a pass costs one query.
/// A "hashes" event (only when something was read) says what it did; false: a database error,
/// which is fatal like the other steps'.
fn hash_backfill(state: &mut Serve, flags: &Flags) -> bool {
    let has_code = state.code.is_some();
    set_phase(state, "hashes");
    let controls = state.controls.clone();
    let should_stop =
        &|| flags.should_stop_rest(has_code) || flags.control() || controls.should_yield();
    for code in [false, true] {
        if code && !has_code {
            continue;
        }
        match part_mut(state, code)
            .indexer
            .hash_backfill(None, should_stop)
        {
            Ok(done) => {
                if done.hashed + done.skipped > 0 {
                    emit(&serde_json::json!({
                        "event": "hashes",
                        "hashed": done.hashed,
                        "skipped": done.skipped,
                        "finished": done.finished,
                        "code": code,
                    }));
                }
                if !done.finished {
                    return true;
                }
            }
            Err(error) => {
                emit(
                    &serde_json::json!({"event": "error", "message": error.to_string(), "fatal": true}),
                );
                return false;
            }
        }
    }
    true
}

/// `left(_:of:)`: new files a run stopped before (a sync or stop came first),
/// kept for the next round. Done: anything still pending joins the backfill.
fn left(state: &Serve, flags: &Flags, code: bool, files: &HashSet<i64>) -> HashSet<i64> {
    let yielded = flags.sync_requested.load(Ordering::SeqCst)
        || flags.stop()
        || (code && flags.code_sync_requested.load(Ordering::SeqCst))
        || control_due(state, flags);
    if !yielded {
        return HashSet::new();
    }
    part(state, code)
        .indexer
        .store
        .pending(None, Some(files))
        .unwrap_or_default()
        .into_iter()
        .map(|file| file.id)
        .collect()
}

/// `waitForWork(_:of:)`: waits up to `linger` seconds for something to do.
/// False: time's up, or told to stop. A 1 s tick looks at the control plane:
/// a request, or a pause or resume, is something to do.
fn wait_for_work(shared: &Shared, state: &Serve, flags: &Flags, linger: f64) -> bool {
    let deadline = Instant::now() + Duration::from_secs_f64(linger);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        let guard = shared.wake_lock.lock().expect("the wake lock");
        let (guard, _tick) = shared
            .wake
            .wait_timeout(guard, remaining.min(TICK))
            .expect("the wake lock");
        drop(guard);
        if flags.stop() {
            return false;
        }
        if flags.control() {
            return true;
        }
        state.controls.refresh(false);
        if state.controls.waiting.get() || state.controls.pause_unsaid() {
            return true;
        }
        let (sync, code_sync, stop, backfill) = (
            flags.sync_requested.load(Ordering::SeqCst),
            flags.code_sync_requested.load(Ordering::SeqCst),
            flags.stop(),
            flags.backfill(),
        );
        if stop {
            return false;
        }
        if sync || (code_sync && state.code.is_some()) {
            return true;
        }
        if backfill
            && !state.controls.paused()
            && (pending_count(state, false) > 0
                || pending_count(state, true) > 0
                || unfinished_files(state) > 0)
        {
            return true;
        }
    }
}

/// `emitCounts(_:_)`: an event with both indexes' counts — the main one's as
/// they are, the code index's prefixed "code_".
fn emit_counts(state: &Serve, event_name: &str, extra: Map<String, Value>) {
    let mut fields = extra;
    fields.insert("event".into(), Value::String(event_name.to_string()));
    let mut parts: Vec<(&Part, bool)> = vec![(&state.main, false)];
    if let Some(code) = state.code.as_ref() {
        parts.push((code, true));
    }
    for (part, code) in parts {
        let Ok(counts) = part.indexer.store.counts() else {
            continue;
        };
        let prefix = if code { "code_" } else { "" };
        let (mut files, mut searchable, mut pending) = (0i64, 0i64, 0i64);
        for states in counts.by_kind_and_state.values() {
            for (state_name, count) in states {
                files += count;
                if state_name == "done" || state_name == "partial" {
                    searchable += count;
                }
                if state_name == "pending" {
                    pending += count;
                }
            }
        }
        fields.insert(format!("{prefix}files"), serde_json::json!(files));
        fields.insert(format!("{prefix}searchable"), serde_json::json!(searchable));
        fields.insert(format!("{prefix}pending"), serde_json::json!(pending));
        fields.insert(
            format!("{prefix}vectors"),
            serde_json::json!(counts.vectors),
        );
        if !code {
            fields.insert("unfinished".into(), serde_json::json!(counts.unfinished));
        }
    }
    event(Value::Object(fields));
}

/// `finish()`: both indexers stop their worker and clear their scratch
/// folders, the shared model goes.
fn finish_all(state: &mut Serve) {
    state.main.indexer.finish();
    if let Some(code) = state.code.as_mut() {
        code.indexer.finish();
    }
    state.model.close();
}

/// `removeStaleScratchFolders()`: scratch folders ($TMPDIR/DigUp-<pid>) of
/// indexing processes that are gone (killed mid-batch).
fn remove_stale_scratch_folders() {
    let temp = std::env::temp_dir();
    let Ok(entries) = std::fs::read_dir(&temp) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix("DigUp-") else {
            continue;
        };
        let Ok(pid) = rest.parse::<i32>() else {
            continue;
        };
        if pid == std::process::id() as i32 || !is_gone(pid) {
            continue;
        }
        let _ = std::fs::remove_dir_all(entry.path());
    }
}

/// `isGone(_:)`: no process has this id now (`kill(pid, 0)` fails with ESRCH).
#[cfg(unix)]
pub(crate) fn is_gone(pid: i32) -> bool {
    unsafe {
        libc::kill(pid, 0) != 0
            && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
    }
}

/// Windows has no `kill`: the libc crate maps `kill` to SIGNAL DELIVERY
/// (TerminateProcess) there, so `kill(pid, 0)` would answer "gone" for
/// every live pid and delete the live helpers' temp dirs. The liveness
/// question, asked of the NT kernel directly: `OpenProcess` with the
/// query-limited right — a live pid answers a handle (closed here), a
/// dead one answers NULL. (The libc crate's own `OpenProcess` is gated to
/// msvc only — measured by the gnu cross-check — so the probe rides
/// windows-sys, which compiles on every windows target.)
#[cfg(windows)]
pub(crate) fn is_gone(pid: i32) -> bool {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid as u32);
        if handle.is_null() {
            true
        } else {
            CloseHandle(handle);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_index(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "digup-index-service-{name}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn commands_parse() {
        assert_eq!(command("cancel /a b"), Some(Command::Cancel("/a b".into())));
        assert_eq!(command("recheck code"), Some(Command::Recheck(true)));
        assert_eq!(command(" recheck "), Some(Command::Recheck(false)));
        assert_eq!(command("retry"), Some(Command::Retry(None)));
        assert_eq!(
            command("retry /x/y"),
            Some(Command::Retry(Some("/x/y".into())))
        );
        assert_eq!(
            command("queue pause"),
            Some(Command::Queue),
            "a nudge, not a pause"
        );
        assert_eq!(command("pause"), Some(Command::Pause));
        assert_eq!(command("sync code"), Some(Command::SyncCode));
        assert_eq!(command("backfill off"), Some(Command::BackfillOff));
        assert_eq!(command("cancel"), None, "cancel names a folder");
        assert_eq!(command("recheck everything"), None);
        assert_eq!(command("frobnicate"), None);
        assert_eq!(command(""), None);
    }

    #[test]
    fn a_request_is_taken_once() {
        let dir = temp_index("take");
        let poster = IndexStore::open(&dir, MAIN_FILE).unwrap();
        let taker = IndexStore::open(&dir, MAIN_FILE).unwrap();
        assert_eq!(take_request(&taker), None);
        poster
            .db
            .run(
                "INSERT INTO requests(op, arg, state, created) VALUES('cancel', '/a b', 'new', 0)",
                [],
            )
            .unwrap();
        let request = take_request(&taker).expect("the row");
        assert_eq!(request.line(), "cancel /a b");
        assert_eq!(take_request(&taker), None, "running now, not new");
        finish_request(&taker, request.id, true, "{}");
        let mut state = String::new();
        poster
            .db
            .query("SELECT state FROM requests", [], |row| {
                state = row.text(0).unwrap_or_default();
                Ok(())
            })
            .unwrap();
        assert_eq!(state, "done");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_pause_from_another_connection_is_seen_between_batches() {
        let dir = temp_index("pause");
        let other = IndexStore::open(&dir, MAIN_FILE).unwrap();
        let controls = Controls::open(&dir, false).unwrap();
        assert!(!controls.should_yield());
        queue::pause(&other).unwrap();
        assert!(
            controls.should_yield(),
            "the moved data_version re-reads the pause"
        );
        assert!(controls.paused());
        queue::resume(&other).unwrap();
        assert!(!controls.should_yield());
        other
            .db
            .run(
                "INSERT INTO requests(op, state) VALUES('recheck', 'new')",
                [],
            )
            .unwrap();
        assert!(controls.should_yield(), "a waiting request yields too");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
