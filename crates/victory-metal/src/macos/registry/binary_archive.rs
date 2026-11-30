//! Persistent Metal pipeline binaries for the native host.
//!
//! Recording is **opt-in** (`VICTORY_METAL_BINARY_ARCHIVE_RECORD=1`) as of
//! Cycle 48: a fresh archive saves cleanly with the add-refusal handling below
//! (8,192 entries, `add_failures=0`, 175 MB), but *loading* that archive on the
//! next identical boot pushed 14,984 requests through a 38 s bind frame and
//! ended in Metal's own descriptor-validation abort ("Blending is enabled for
//! render target 2; however, the pixelformat MTLPixelFormatR8Uint ... is not
//! blendable"). The default therefore stays off until that descriptor class and
//! the archive size are fixed; when enabled, a clean boot snapshots the
//! pipelines it did not resolve and writes
//! `~/Library/Caches/victory-macos/cache/metal-pso-archive-v1.metallib` (or the
//! path in `VICTORY_METAL_BINARY_ARCHIVE`) at shutdown.
//!
//! - `VICTORY_METAL_BINARY_ARCHIVE=none` disables the archive completely (it is
//!   neither loaded nor recorded);
//! - `VICTORY_METAL_BINARY_ARCHIVE_RECORD=1` opens the archive for appending;
//!   without it the archive is read-only, so lookups still serve hits but
//!   nothing is appended or saved.
//!
//! The default lives here, in the daemon's own `initialize`, rather than in the
//! launcher, so every caller of the host binary gets the same behaviour. One
//! archive object is opened once (Metal appends to the archive it was opened
//! from) and a populated archive is published with an atomic temporary file and
//! `rename`, so a failed save never touches the previous file.
use std::ffi::{CStr, c_char};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::super::objc::{self, AutoreleasePool, Id, ObjcObject, Sel};

static ARCHIVE: OnceLock<Option<BinaryArchive>> = OnceLock::new();

pub(super) fn initialize(device: Id) {
    ARCHIVE.get_or_init(|| {
        let path = match std::env::var_os("VICTORY_METAL_BINARY_ARCHIVE") {
            Some(value) if value == "none" => return None,
            Some(value) if !value.is_empty() => PathBuf::from(value),
            _ => PathBuf::from(std::env::var_os("HOME")?)
                .join("Library/Caches/victory-macos/cache/metal-pso-archive-v1.metallib"),
        };
        BinaryArchive::open(device, path)
    });
}

pub(super) fn flush() {
    if let Some(Some(archive)) = ARCHIVE.get() {
        let _pool = AutoreleasePool::new();
        archive.flush();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Compute,
    Render,
    Mesh,
}

impl Kind {
    fn create(self) -> &'static CStr {
        match self {
            Self::Compute => c"newComputePipelineStateWithDescriptor:options:reflection:error:",
            Self::Render => c"newRenderPipelineStateWithDescriptor:options:reflection:error:",
            Self::Mesh => c"newRenderPipelineStateWithMeshDescriptor:options:reflection:error:",
        }
    }

    fn add(self) -> &'static CStr {
        match self {
            Self::Compute => c"addComputePipelineFunctionsWithDescriptor:error:",
            Self::Render => c"addRenderPipelineFunctionsWithDescriptor:error:",
            Self::Mesh => c"addMeshRenderPipelineFunctionsWithDescriptor:error:",
        }
    }
}

/// Whether Metal's archiver can take this descriptor.
///
/// A render pipeline without a fragment stage compiles and runs, but the
/// archiver refuses to write an archive that contains one: "expecting
/// 'fragment' stage in pipeline no. N", and one such entry fails the whole
/// save (Boot #117). Those pipelines stay out of the archive and are compiled
/// normally; the depth-only passes are few and cheap.
fn archivable(kind: Kind, descriptor: Id) -> bool {
    if kind == Kind::Compute {
        return true;
    }
    let fragment = objc::sel(c"fragmentFunction");
    if !unsafe { objc::msg_send_responds_to(descriptor, fragment) } {
        return false;
    }
    !unsafe { objc::msg_send_id_0(descriptor, fragment) }.is_null()
}

pub(super) fn compile(device: Id, descriptor: Id, kind: Kind, error: &mut Id) -> Id {
    if let Some(Some(archive)) = ARCHIVE.get() {
        return archive.compile(device, descriptor, kind, error);
    }
    create_pipeline(device, descriptor, kind, 0, error)
}

// The SDK's MTLPipelineOptionFailOnBinaryArchiveMiss lets a successful
// archive lookup avoid updating and reserializing the writer on every boot.
const FAIL_ON_ARCHIVE_MISS: usize = 1 << 2;

/// One Metal pipeline creation at a time.
///
/// Boot #116 measured the same pipeline set with five independent guest
/// sockets: per-call pipeline creation went from a 2.0 s boot total to 86 calls
/// over 50 ms and an 86.0 s total, which is no better than the serialized
/// boot. Guest sockets stay independent for conversion and transport, and only
/// the compiler entry point is serialized here.
static COMPILE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn create_pipeline(device: Id, descriptor: Id, kind: Kind, options: usize, error: &mut Id) -> Id {
    let _serialized = {
        let _wait = crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::CompileWait);
        COMPILE_LOCK.lock()
            .unwrap_or_else(|poison| poison.into_inner())
    };
    let _pso = crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Pso);
    unsafe {
        let send: unsafe extern "C" fn(Id, Sel, Id, usize, *mut Id, *mut Id) -> Id =
            std::mem::transmute(objc::msg_send_entry());
        send(
            device,
            objc::sel(kind.create()),
            descriptor,
            options,
            std::ptr::null_mut(),
            error,
        )
    }
}

/// Host pipeline-creation time, so the shutdown line answers how much of a
/// stalled frame the Metal compiler owned (Cycle 46 timeline).
static COMPILE_COUNT: AtomicUsize = AtomicUsize::new(0);
static COMPILE_TOTAL_US: AtomicUsize = AtomicUsize::new(0);
static COMPILE_MAX_US: AtomicUsize = AtomicUsize::new(0);

fn note_compile_ms(elapsed: std::time::Duration, kind: Kind, archive: bool) {
    let us: usize = elapsed.as_micros().try_into().unwrap_or(usize::MAX);
    COMPILE_COUNT.fetch_add(1, Ordering::Relaxed);
    COMPILE_TOTAL_US.fetch_add(us, Ordering::Relaxed);
    COMPILE_MAX_US.fetch_max(us, Ordering::Relaxed);
    if us >= 50_000 {
        eprintln!(
            "victory-metal-host: binary_archive_compile kind={kind:?} ms={} archive={archive}",
            us / 1_000
        );
    }
}

fn file_url(path: &Path) -> Option<Id> {
    let path = objc::nsstring(path.to_str()?)?;
    let url = unsafe {
        objc::msg_send_id_1(
            objc::class(c"NSURL"),
            objc::sel(c"fileURLWithPath:"),
            path.as_raw(),
        )
    };
    (!url.is_null()).then_some(url)
}

fn open_archive(device: Id, path: Option<&Path>) -> Option<ObjcObject> {
    let selector = objc::sel(c"newBinaryArchiveWithDescriptor:error:");
    if !unsafe { objc::msg_send_responds_to(device, selector) } {
        return None;
    }
    let descriptor = ObjcObject::from_retained(unsafe {
        objc::msg_send_id_0(
            objc::class(c"MTLBinaryArchiveDescriptor"),
            objc::sel(c"new"),
        )
    })?;
    if let Some(path) = path {
        unsafe {
            objc::msg_send_void_1(descriptor.as_raw(), objc::sel(c"setUrl:"), file_url(path)?)
        };
    }
    let mut error = objc::empty_id();
    let archive = ObjcObject::from_retained(unsafe {
        objc::msg_send_id_err(device, selector, descriptor.as_raw(), &mut error)
    });
    if archive.is_none() {
        log_error("open", None, error);
    }
    archive
}

fn log_error(operation: &str, kind: Option<Kind>, error: Id) {
    if error.is_null() {
        eprintln!("victory-metal-host: binary_archive_{operation} kind={kind:?} NSError=nil");
        return;
    }
    unsafe {
        let domain = objc::msg_send_id_0(error, objc::sel(c"domain"));
        let domain = objc::msg_send_cstr_0(domain, objc::sel(c"UTF8String"));
        let domain = if domain.is_null() {
            std::borrow::Cow::Borrowed("unknown")
        } else {
            CStr::from_ptr(domain).to_string_lossy()
        };
        let code: unsafe extern "C" fn(Id, Sel) -> isize =
            std::mem::transmute(objc::msg_send_entry());
        let code = code(error, objc::sel(c"code"));
        let message = objc::nserror_message(error);
        eprintln!(
            "victory-metal-host: binary_archive_{operation} kind={kind:?} domain={domain} code={code} localizedDescription={message:?}"
        );
    }
}

#[link(name = "objc")]
unsafe extern "C" {
    /// `const char *object_getClassName(id obj)` from the Objective-C runtime.
    fn object_getClassName(object: Id) -> *const c_char;
}

/// Names the descriptor class Metal refused and keeps the rest of the save.
///
/// `add*PipelineFunctionsWithDescriptor:error:` is per-descriptor, so a refused
/// class (a descriptor shape Metal cannot pack) costs that one pipeline, not the
/// whole archive. The refusal is always logged with its class and `NSError`;
/// a serialization failure is reported separately by [`Recorder::save`] and is
/// never turned into a silent success.
fn log_add_failure(kind: Kind, descriptor: Id, error: Id) {
    let class = unsafe { object_getClassName(descriptor) };
    let class = if class.is_null() {
        std::borrow::Cow::Borrowed("unknown")
    } else {
        unsafe { CStr::from_ptr(class) }.to_string_lossy()
    };
    eprintln!(
        "victory-metal-host: binary_archive_add_refused kind={kind:?} descriptor_class={class} (skipping this descriptor)"
    );
    log_error("add_failure", Some(kind), error);
}

fn archive_call(archive: Id, selector: Sel, argument: Id, error: &mut Id) -> bool {
    unsafe {
        let send: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> bool =
            std::mem::transmute(objc::msg_send_entry());
        send(archive, selector, argument, error)
    }
}

struct BinaryArchive {
    loaded: Option<ObjcObject>,
    recorder: Option<Recorder>,
    strict: bool,
    probes: [AtomicUsize; 3],
    hits: AtomicUsize,
    misses: AtomicUsize,
    unchecked: AtomicUsize,
}

/// Whether the daemon appends compiled pipelines to the archive.
///
/// Recording is opt-in (Cycle 48 measurement: a populated archive is not yet
/// safe to load - see the module doc). Any value other than `1` leaves the
/// archive read-only.
fn record_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|value| value == "1")
}

impl BinaryArchive {
    fn open(device: Id, path: PathBuf) -> Option<Self> {
        Self::open_with(
            device,
            path,
            record_enabled(std::env::var_os("VICTORY_METAL_BINARY_ARCHIVE_RECORD").as_deref()),
            std::env::var_os("VICTORY_METAL_BINARY_ARCHIVE_STRICT").is_some_and(|v| v == "1"),
        )
    }

    fn open_with(device: Id, path: PathBuf, record: bool, strict: bool) -> Option<Self> {
        let _pool = AutoreleasePool::new();
        let loaded = path
            .is_file()
            .then(|| open_archive(device, Some(&path)))
            .flatten();
        let recorder = if record {
            let object = open_archive(device, loaded.as_ref().map(|_| path.as_path()))?;
            Some(Recorder {
                object,
                path,
                next: AtomicUsize::new(0),
                jobs: (0..8192).map(|_| OnceLock::new()).collect(),
                skipped: AtomicUsize::new(0),
                added: AtomicUsize::new(0),
                add_failures: AtomicUsize::new(0),
                saved: AtomicUsize::new(0),
                once: OnceLock::new(),
            })
        } else {
            None
        };
        eprintln!(
            "victory-metal-host: binary_archive_loaded={} record={record} strict={strict}",
            loaded.is_some()
        );
        Some(Self {
            loaded,
            recorder,
            strict,
            probes: Default::default(),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
            unchecked: AtomicUsize::new(0),
        })
    }

    fn compile(&self, device: Id, descriptor: Id, kind: Kind, error: &mut Id) -> Id {
        let setter = objc::sel(c"setBinaryArchives:");
        let loaded = self
            .loaded
            .as_ref()
            .filter(|_| unsafe { objc::msg_send_responds_to(descriptor, setter) });
        // Cycle 48: the archive check bucket covers attaching the archive and
        // the miss probe; it is dropped before any fallback compile so a
        // pipeline that misses cannot be charged to the check.
        let mut check = loaded
            .is_some()
            .then(|| crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::ArchiveCheck));
        if let Some(loaded) = loaded {
            unsafe {
                let array = objc::msg_send_id_1(
                    objc::class(c"NSArray"),
                    objc::sel(c"arrayWithObject:"),
                    loaded.as_raw(),
                );
                objc::msg_send_void_1(descriptor, setter, array);
            }
        }

        let started = std::time::Instant::now();
        let probe = loaded.is_some()
            && (self.strict
                || self.recorder.is_some()
                || self.probes[kind as usize].fetch_add(1, Ordering::Relaxed) < 8);
        let mut verified_hit = false;
        let result = if probe {
            let mut lookup_error = objc::empty_id();
            let hit = create_pipeline(
                device,
                descriptor,
                kind,
                FAIL_ON_ARCHIVE_MISS,
                &mut lookup_error,
            );
            drop(check.take());
            if hit.is_null() {
                if self.misses.fetch_add(1, Ordering::Relaxed) < 3 {
                    log_error("lookup_miss", Some(kind), lookup_error);
                }
                // Leave the archive attached and let Metal fall back normally.
                create_pipeline(device, descriptor, kind, 0, error)
            } else {
                verified_hit = true;
                self.hits.fetch_add(1, Ordering::Relaxed);
                hit
            }
        } else {
            drop(check.take());
            if loaded.is_some() {
                self.unchecked.fetch_add(1, Ordering::Relaxed);
            } else {
                self.misses.fetch_add(1, Ordering::Relaxed);
            }
            create_pipeline(device, descriptor, kind, 0, error)
        };
        note_compile_ms(started.elapsed(), kind, loaded.is_some());
        if loaded.is_some() {
            unsafe { objc::msg_send_void_1(descriptor, setter, objc::empty_id()) };
        }
        if !result.is_null() && !verified_hit {
            if let Some(recorder) = &self.recorder {
                recorder.enqueue(kind, descriptor);
            }
        }
        result
    }

    fn flush(&self) {
        if let Some(recorder) = &self.recorder {
            recorder.once.get_or_init(|| recorder.save());
        }
        eprintln!(
            "victory-metal-host: binary_archive_hits={} binary_archive_misses={} binary_archive_unchecked={}",
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.unchecked.load(Ordering::Relaxed),
        );
        eprintln!(
            "victory-metal-host: binary_archive_compile_ms total={} max={} count={}",
            COMPILE_TOTAL_US.load(Ordering::Relaxed) / 1_000,
            COMPILE_MAX_US.load(Ordering::Relaxed) / 1_000,
            COMPILE_COUNT.load(Ordering::Relaxed),
        );
    }
}

struct Recorder {
    /// The archive this session adds to. Metal appends to the archive it was
    /// opened from; a second, fresh archive started from a warm file crashed
    /// the host during serialization (Boot #120), so one object is kept.
    object: ObjcObject,
    path: PathBuf,
    next: AtomicUsize,
    jobs: Box<[OnceLock<(Kind, ObjcObject)>]>,
    skipped: AtomicUsize,
    added: AtomicUsize,
    add_failures: AtomicUsize,
    saved: AtomicUsize,
    once: OnceLock<()>,
}

impl Recorder {
    fn enqueue(&self, kind: Kind, descriptor: Id) {
        let _record =
            crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::ArchiveRecord);
        if !archivable(kind, descriptor) {
            self.skipped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if let Some(slot) = self.jobs.get(self.next.fetch_add(1, Ordering::Relaxed)) {
            // Each snapshot is exclusively consumed at shutdown. The live
            // descriptor may be released immediately after compilation.
            let copy = unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"copy")) };
            if let Some(copy) = ObjcObject::from_retained(copy) {
                let _ = slot.set((kind, copy));
            }
        }
    }

    /// Adds every snapshot and publishes the archive once.
    ///
    /// `serializeToURL:` is all-or-nothing, and Metal refuses to pack a render
    /// pipeline that has no fragment stage (Boot #117/#118: "expecting
    /// 'fragment' stage in pipeline no. N"), so those descriptors never reach
    /// the recorder. A descriptor Metal still refuses at add time is named and
    /// skipped: the remaining snapshots are added and saved, so one unsupported
    /// class cannot cost the boot its whole archive. Everything the archiver
    /// accepts is reported, including a failure with its error domain and code,
    /// and a failed save leaves the previous archive in place.
    fn save(&self) {
        let _pool = AutoreleasePool::new();
        // The save is archive work too: with recording on, this keeps
        // `archive_record` nonzero even on a boot whose pipelines all hit.
        let _record =
            crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::ArchiveRecord);
        let archive = self.object.as_raw();
        let mut added = 0;
        let mut failures = 0;
        for (kind, descriptor) in self.jobs.iter().filter_map(OnceLock::get) {
            let selector = objc::sel(kind.add());
            let mut error = objc::empty_id();
            if unsafe { objc::msg_send_responds_to(archive, selector) }
                && archive_call(archive, selector, descriptor.as_raw(), &mut error)
            {
                added += 1;
            } else {
                if failures < 3 {
                    log_add_failure(*kind, descriptor.as_raw(), error);
                }
                failures += 1;
            }
        }
        self.added.store(added, Ordering::Relaxed);
        self.add_failures.store(failures, Ordering::Relaxed);
        if added == 0 {
            self.report(false);
            return;
        }
        let parent = self
            .path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let saved = (|| -> std::io::Result<bool> {
            std::fs::create_dir_all(parent)?;
            let temp = parent.join(format!(".victory-pso-{}.metallib", std::process::id()));
            let mut error = objc::empty_id();
            let serialized = file_url(&temp).is_some_and(|url| {
                archive_call(
                    archive,
                    objc::sel(c"serializeToURL:error:"),
                    url,
                    &mut error,
                )
            });
            if !serialized {
                log_error("save_failure", None, error);
                let _ = std::fs::remove_file(&temp);
                return Ok(false);
            }
            if let Err(error) = std::fs::rename(&temp, &self.path) {
                let _ = std::fs::remove_file(&temp);
                return Err(error);
            }
            Ok(true)
        })()
        .unwrap_or_else(|error| {
            eprintln!("victory-metal-host: binary_archive_save_io_failure error={error}");
            false
        });
        self.saved.store(usize::from(saved), Ordering::Relaxed);
        self.report(saved);
    }

    /// One line per boot: what was enqueued, added, refused and published.
    ///
    /// `added == 0` with `skipped_no_fragment == recorded` is a boot that
    /// compiled only depth-only render pipelines; `saved=false` is always a
    /// real refusal or I/O failure and is never hidden.
    fn report(&self, saved: bool) {
        eprintln!(
            "victory-metal-host: binary_archive_added={} binary_archive_saved={saved} add_failures={} dropped={} skipped_no_fragment={}",
            self.added.load(Ordering::Relaxed),
            self.add_failures.load(Ordering::Relaxed),
            self.next
                .load(Ordering::Relaxed)
                .saturating_sub(self.jobs.len()),
            self.skipped.load(Ordering::Relaxed),
        );
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;
    use std::process::Command;
    use std::time::{Duration, Instant};

    use super::*;

    /// Shader source shared by both proofs: two compute kernels, one
    /// vertex/fragment pair. Real Metal compiles it; nothing is prebuilt.
    const SOURCE: &str = "#include <metal_stdlib>\nusing namespace metal;\n\
         kernel void test_kernel(device uint* out [[buffer(0)]]) { *out = 7; }\n\
         kernel void uncached_kernel(device uint* out [[buffer(0)]]) { *out = 9; }\n\
         vertex float4 test_vertex() { return float4(0, 0, 0, 1); }\n\
         fragment float4 test_fragment() { return float4(1, 0, 0, 1); }";

    /// `/tmp/victory-gpu.lock`, the repository's cross-session GPU lock.
    ///
    /// The tests take it themselves so a direct `cargo test --lib binary_archive`
    /// serialises against every other GPU run. A lock held by a live process for
    /// 60 s makes the proof print `PARTIAL` and skip instead of hanging the lib
    /// test binary.
    struct GpuLock {
        path: PathBuf,
    }

    impl GpuLock {
        fn acquire(case: &str) -> Option<Self> {
            let path = PathBuf::from("/tmp/victory-gpu.lock");
            let deadline = Instant::now() + Duration::from_secs(60);
            loop {
                match std::fs::create_dir(&path) {
                    Ok(()) => {
                        let _ = std::fs::write(
                            path.join("owner"),
                            format!("{} 0\n", std::process::id()),
                        );
                        return Some(Self { path });
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                        if lock_is_stale(&path) {
                            let _ = std::fs::remove_dir_all(&path);
                            continue;
                        }
                        if Instant::now() >= deadline {
                            eprintln!(
                                "PARTIAL {case}: another GPU run holds /tmp/victory-gpu.lock; proof skipped"
                            );
                            return None;
                        }
                        std::thread::sleep(Duration::from_millis(250));
                    }
                    Err(error) => {
                        eprintln!("PARTIAL {case}: cannot take /tmp/victory-gpu.lock: {error}");
                        return None;
                    }
                }
            }
        }
    }

    impl Drop for GpuLock {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn lock_is_stale(path: &Path) -> bool {
        let owner = std::fs::read_to_string(path.join("owner")).unwrap_or_default();
        let pid = owner
            .split_whitespace()
            .next()
            .and_then(|pid| pid.parse::<u32>().ok());
        let Some(pid) = pid else {
            // No parseable owner: reclaim only an old directory.
            return std::fs::metadata(path)
                .and_then(|metadata| metadata.modified())
                .ok()
                .and_then(|modified| modified.elapsed().ok())
                .is_some_and(|age| age > Duration::from_secs(900));
        };
        !Command::new("kill")
            .args(["-0", &pid.to_string()])
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "victory-archive-{label}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create archive test dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            // A failure-injection test may leave the directory read-only.
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn open_device(case: &str) -> Option<ObjcObject> {
        match objc::create_system_default_device() {
            Some(device) => Some(device),
            None => {
                eprintln!("PARTIAL {case}: no Metal device is available; proof skipped");
                None
            }
        }
    }

    fn compile_library(device: Id) -> ObjcObject {
        let source = objc::nsstring(SOURCE).unwrap();
        let mut error = objc::empty_id();
        ObjcObject::from_retained(unsafe {
            objc::msg_send_id_3_err(
                device,
                objc::sel(c"newLibraryWithSource:options:error:"),
                source.as_raw(),
                objc::empty_id(),
                &mut error,
            )
        })
        .unwrap_or_else(|| panic!("{}", unsafe { objc::nserror_message(error) }))
    }

    fn function(library: &ObjcObject, entry: &str) -> ObjcObject {
        let name = objc::nsstring(entry).unwrap();
        ObjcObject::from_retained(unsafe {
            objc::msg_send_id_1(
                library.as_raw(),
                objc::sel(c"newFunctionWithName:"),
                name.as_raw(),
            )
        })
        .unwrap_or_else(|| panic!("function {entry} not found"))
    }

    fn compute_descriptor(library: &ObjcObject, entry: &str) -> ObjcObject {
        let descriptor = ObjcObject::from_retained(unsafe {
            objc::msg_send_id_0(objc::class(c"MTLComputePipelineDescriptor"), objc::sel(c"new"))
        })
        .unwrap();
        unsafe {
            objc::msg_send_void_1(
                descriptor.as_raw(),
                objc::sel(c"setComputeFunction:"),
                function(library, entry).as_raw(),
            );
        }
        descriptor
    }

    /// `fragment: None` is a depth-only render descriptor: it compiles, but the
    /// archiver refuses to pack it (ADR-186).
    fn render_descriptor(library: &ObjcObject, fragment: Option<&str>) -> ObjcObject {
        let descriptor = ObjcObject::from_retained(unsafe {
            objc::msg_send_id_0(objc::class(c"MTLRenderPipelineDescriptor"), objc::sel(c"new"))
        })
        .unwrap();
        unsafe {
            objc::msg_send_void_1(
                descriptor.as_raw(),
                objc::sel(c"setVertexFunction:"),
                function(library, "test_vertex").as_raw(),
            );
            if let Some(entry) = fragment {
                objc::msg_send_void_1(
                    descriptor.as_raw(),
                    objc::sel(c"setFragmentFunction:"),
                    function(library, entry).as_raw(),
                );
            }
            // A depth-only pipeline still requires an attachment format.
            objc::msg_send_void_usize(
                descriptor.as_raw(),
                objc::sel(c"setDepthAttachmentPixelFormat:"),
                252,
            );
        }
        descriptor
    }

    /// (a) A populated archive is saved, reopened and proves real hits; (b) a
    /// fragment-less render descriptor is skipped without failing the save.
    #[test]
    fn binary_archive_compute_and_render_roundtrip() {
        let case = "binary_archive_compute_and_render_roundtrip";
        let Some(_gpu) = GpuLock::acquire(case) else {
            return;
        };
        let Some(retained_device) = open_device(case) else {
            return;
        };
        let _pool = AutoreleasePool::new();
        let device = retained_device.as_raw();
        let library = compile_library(device);
        let dir = TempDir::new("roundtrip");
        let path = dir.path().join("roundtrip.metallib");
        // An unreadable archive must recover to a fresh one.
        std::fs::write(&path, b"corrupt").unwrap();
        let cold = BinaryArchive::open_with(device, path.clone(), true, true).unwrap();
        assert!(cold.loaded.is_none());

        let mut error = objc::empty_id();
        let compute = compute_descriptor(&library, "test_kernel");
        let render = render_descriptor(&library, Some("test_fragment"));
        let descriptors = [(Kind::Compute, compute), (Kind::Render, render)];
        for (kind, descriptor) in &descriptors {
            let raw = cold.compile(device, descriptor.as_raw(), *kind, &mut error);
            let _state = ObjcObject::from_retained(raw)
                .unwrap_or_else(|| panic!("{}", unsafe { objc::nserror_message(error) }));
        }

        // (b) The depth-only descriptor compiles but is not enqueued: the save
        // must still succeed for the archivable pipelines.
        let depth_only = render_descriptor(&library, None);
        let raw = cold.compile(device, depth_only.as_raw(), Kind::Render, &mut error);
        let _depth_state = ObjcObject::from_retained(raw).unwrap_or_else(|| {
            panic!("depth-only pipeline: {}", unsafe {
                objc::nserror_message(error)
            })
        });
        assert!(
            !archivable(Kind::Render, depth_only.as_raw()),
            "no fragment stage"
        );
        assert!(
            archivable(Kind::Compute, descriptors[0].1.as_raw()),
            "compute"
        );
        let recorder = cold.recorder.as_ref().expect("recording");
        assert_eq!(
            recorder.skipped.load(Ordering::Relaxed),
            1,
            "the fragment-less descriptor must be skipped, not added"
        );

        // Three cold compiles: compute, render and the skipped depth-only.
        assert_eq!(cold.misses.load(Ordering::Relaxed), 3);
        assert_eq!(std::fs::read(&path).unwrap(), b"corrupt");
        cold.flush();
        assert_eq!(
            recorder.added.load(Ordering::Relaxed),
            2,
            "compute + render reach the archive"
        );
        assert_eq!(recorder.add_failures.load(Ordering::Relaxed), 0);
        assert_eq!(
            recorder.saved.load(Ordering::Relaxed),
            1,
            "a populated archive must serialize"
        );
        drop(cold);

        let warm = BinaryArchive::open_with(device, path.clone(), false, true).unwrap();
        assert!(warm.loaded.is_some());
        for (kind, descriptor) in &descriptors {
            let raw = warm.compile(device, descriptor.as_raw(), *kind, &mut error);
            let _state = ObjcObject::from_retained(raw).expect("warm pipeline");
        }
        assert_eq!(warm.hits.load(Ordering::Relaxed), 2, "archive hits");
        assert_eq!(warm.misses.load(Ordering::Relaxed), 0);

        let fallback = BinaryArchive::open_with(device, path, false, false).unwrap();
        let (kind, descriptor) = &descriptors[0];
        // Bypass the bounded strict sample and exercise both cached and
        // uncached functions through Metal's single-call fallback.
        fallback.probes[*kind as usize].store(8, Ordering::Relaxed);
        let cached = fallback.compile(device, descriptor.as_raw(), *kind, &mut error);
        let _cached = ObjcObject::from_retained(cached).expect("cached pipeline");
        unsafe {
            objc::msg_send_void_1(
                descriptor.as_raw(),
                objc::sel(c"setComputeFunction:"),
                function(&library, "uncached_kernel").as_raw(),
            );
        }
        let uncached = fallback.compile(device, descriptor.as_raw(), *kind, &mut error);
        let _uncached = ObjcObject::from_retained(uncached).expect("fallback pipeline");
        assert_eq!(fallback.unchecked.load(Ordering::Relaxed), 2);
    }

    /// A failed serialization keeps the previous archive byte-for-byte.
    #[test]
    fn binary_archive_failed_save_keeps_previous_archive() {
        let case = "binary_archive_failed_save_keeps_previous_archive";
        let Some(_gpu) = GpuLock::acquire(case) else {
            return;
        };
        let Some(retained_device) = open_device(case) else {
            return;
        };
        let _pool = AutoreleasePool::new();
        let device = retained_device.as_raw();
        let library = compile_library(device);
        let dir = TempDir::new("keep-previous");
        let path = dir.path().join("keep.metallib");
        let mut error = objc::empty_id();

        // Publish one real archive.
        let cold = BinaryArchive::open_with(device, path.clone(), true, false).unwrap();
        let compute = compute_descriptor(&library, "test_kernel");
        let raw = cold.compile(device, compute.as_raw(), Kind::Compute, &mut error);
        let _state = ObjcObject::from_retained(raw).expect("cold pipeline");
        cold.flush();
        let recorder = cold.recorder.as_ref().unwrap();
        assert_eq!(recorder.saved.load(Ordering::Relaxed), 1);
        drop(cold);
        let previous = std::fs::read(&path).unwrap();
        assert!(!previous.is_empty(), "a saved archive must be non-empty");

        // Record a new pipeline, then make the directory refuse the temp file.
        let failing = BinaryArchive::open_with(device, path.clone(), true, false).unwrap();
        assert!(failing.loaded.is_some(), "the saved archive must reopen");
        let uncached = compute_descriptor(&library, "uncached_kernel");
        let raw = failing.compile(device, uncached.as_raw(), Kind::Compute, &mut error);
        let _state = ObjcObject::from_retained(raw).expect("second pipeline");
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
        // Root (or a writable-by-policy sandbox) would not fail; only claim the
        // failure branch when the directory really refuses a new file.
        if std::fs::File::create(dir.path().join(".write-probe")).is_ok() {
            let _ = std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700));
            eprintln!("PARTIAL {case}: the test directory is still writable; skip skipped");
            return;
        }
        failing.flush();
        let recorder = failing.recorder.as_ref().unwrap();
        assert_eq!(recorder.added.load(Ordering::Relaxed), 1);
        assert_eq!(
            recorder.saved.load(Ordering::Relaxed),
            0,
            "serializeToURL: must report the refusal"
        );
        drop(failing);
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            previous,
            "a failed save must leave the previous archive intact"
        );
        let leftover = dir
            .path()
            .join(format!(".victory-pso-{}.metallib", std::process::id()));
        assert!(!leftover.exists(), "a failed save must remove its temp file");
    }

    #[test]
    fn binary_archive_recording_is_opt_in() {
        // Cycle 48 measured a loaded archive regressing the next identical boot
        // (14,984 requests, a 38 s bind frame) and aborting the host in Metal's
        // own descriptor validation, so only an explicit switch records.
        assert!(!record_enabled(None));
        assert!(!record_enabled(Some(std::ffi::OsStr::new("0"))));
        assert!(!record_enabled(Some(std::ffi::OsStr::new("false"))));
        assert!(!record_enabled(Some(std::ffi::OsStr::new("true"))));
        assert!(record_enabled(Some(std::ffi::OsStr::new("1"))));
    }
}
