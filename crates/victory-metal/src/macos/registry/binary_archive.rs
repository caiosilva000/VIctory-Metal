//! Persistent Metal pipeline binaries for the native host.
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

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
        archive
            .writer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .save();
        eprintln!(
            "victory-metal-host: binary_archive_hits={} binary_archive_misses={}",
            archive.hits.load(Ordering::Relaxed),
            archive.misses.load(Ordering::Relaxed),
        );
    }
}

#[derive(Clone, Copy)]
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

pub(super) fn compile(device: Id, descriptor: Id, kind: Kind, error: &mut Id) -> Id {
    if let Some(Some(archive)) = ARCHIVE.get() {
        return archive.compile(device, descriptor, kind, error);
    }
    create_pipeline(device, descriptor, kind, 0, error)
}

// The SDK's MTLPipelineOptionFailOnBinaryArchiveMiss lets a successful
// archive lookup avoid updating and reserializing the writer on every boot.
const FAIL_ON_ARCHIVE_MISS: usize = 1 << 2;

fn create_pipeline(device: Id, descriptor: Id, kind: Kind, options: usize, error: &mut Id) -> Id {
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
    ObjcObject::from_retained(unsafe {
        objc::msg_send_id_err(device, selector, descriptor.as_raw(), &mut error)
    })
}

fn archive_call(archive: Id, selector: Sel, argument: Id) -> bool {
    unsafe {
        let send: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> bool =
            std::mem::transmute(objc::msg_send_entry());
        let mut error = objc::empty_id();
        send(archive, selector, argument, &mut error)
    }
}

struct BinaryArchive {
    // A read-only archive supports concurrent lookups while a separate
    // instance receives misses under its own mutex.
    loaded: Option<ObjcObject>,
    writer: Mutex<ArchiveWriter>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl BinaryArchive {
    fn open(device: Id, path: PathBuf) -> Option<Self> {
        let _pool = AutoreleasePool::new();
        let loaded = path
            .is_file()
            .then(|| open_archive(device, Some(&path)))
            .flatten();
        let writer = if loaded.is_some() {
            open_archive(device, Some(&path))
        } else {
            open_archive(device, None)
        }?;
        eprintln!(
            "victory-metal-host: binary_archive_loaded={}",
            loaded.is_some()
        );
        Some(Self {
            loaded,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            writer: Mutex::new(ArchiveWriter {
                object: writer,
                path,
                pending: 0,
                added: 0,
            }),
        })
    }

    fn lookup(&self, device: Id, descriptor: Id, kind: Kind) -> Id {
        let Some(loaded) = &self.loaded else {
            return objc::empty_id();
        };
        let selector = objc::sel(c"setBinaryArchives:");
        if !unsafe { objc::msg_send_responds_to(descriptor, selector) } {
            return objc::empty_id();
        }
        unsafe {
            let array = objc::msg_send_id_1(
                objc::class(c"NSArray"),
                objc::sel(c"arrayWithObject:"),
                loaded.as_raw(),
            );
            objc::msg_send_void_1(descriptor, selector, array);
            let result = create_pipeline(
                device,
                descriptor,
                kind,
                FAIL_ON_ARCHIVE_MISS,
                &mut objc::empty_id(),
            );
            objc::msg_send_void_1(descriptor, selector, objc::empty_id());
            result
        }
    }

    fn compile(&self, device: Id, descriptor: Id, kind: Kind, error: &mut Id) -> Id {
        let hit = self.lookup(device, descriptor, kind);
        if !hit.is_null() {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return hit;
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let result = create_pipeline(device, descriptor, kind, 0, error);
        if !result.is_null() {
            let mut writer = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            let selector = objc::sel(kind.add());
            let archive = writer.object.as_raw();
            if unsafe { objc::msg_send_responds_to(archive, selector) }
                && archive_call(archive, selector, descriptor)
            {
                writer.pending += 1;
                writer.added += 1;
                if writer.pending == 256 || writer.added % 256 == 0 {
                    writer.save();
                }
            }
        }
        result
    }
}

struct ArchiveWriter {
    object: ObjcObject,
    path: PathBuf,
    pending: u64,
    added: u64,
}

impl ArchiveWriter {
    fn save(&mut self) {
        if self.pending == 0 {
            return;
        }
        let parent = self
            .path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let saved = (|| {
            std::fs::create_dir_all(parent).ok()?;
            let temp = parent.join(format!(".victory-pso-{}.metallib", std::process::id()));
            let success = file_url(&temp).is_some_and(|url| {
                archive_call(
                    self.object.as_raw(),
                    objc::sel(c"serializeToURL:error:"),
                    url,
                ) && std::fs::rename(&temp, &self.path).is_ok()
            });
            if !success {
                let _ = std::fs::remove_file(temp);
            }
            Some(success)
        })()
        .unwrap_or(false);
        eprintln!(
            "victory-metal-host: binary_archive_added={} binary_archive_saved={saved}",
            self.added
        );
        if saved {
            self.pending = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_archive_compute_and_render_roundtrip() {
        let _pool = AutoreleasePool::new();
        let retained_device = objc::create_system_default_device().expect("Metal device");
        let device = retained_device.as_raw();
        let source = objc::nsstring(
            "#include <metal_stdlib>\nusing namespace metal;\n\
             kernel void test_kernel(device uint* out [[buffer(0)]]) { *out = 7; }\n\
             vertex float4 test_vertex() { return float4(0, 0, 0, 1); }",
        )
        .unwrap();
        let mut error = objc::empty_id();
        let library = ObjcObject::from_retained(unsafe {
            objc::msg_send_id_3_err(
                device,
                objc::sel(c"newLibraryWithSource:options:error:"),
                source.as_raw(),
                objc::empty_id(),
                &mut error,
            )
        })
        .unwrap_or_else(|| panic!("{}", unsafe { objc::nserror_message(error) }));
        let dir = std::env::temp_dir().join(format!("victory-archive-test-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        let path = dir.join("roundtrip.metallib");
        // An unreadable archive must recover to a fresh one.
        std::fs::write(&path, b"corrupt").unwrap();
        let cold = BinaryArchive::open(device, path.clone()).unwrap();
        assert!(cold.loaded.is_none());

        let pipelines = [
            (
                Kind::Compute,
                c"MTLComputePipelineDescriptor",
                c"setComputeFunction:",
                "test_kernel",
            ),
            (
                Kind::Render,
                c"MTLRenderPipelineDescriptor",
                c"setVertexFunction:",
                "test_vertex",
            ),
        ];
        let descriptors: Vec<_> = pipelines
            .into_iter()
            .map(|(kind, class, setter, entry)| {
                let name = objc::nsstring(entry).unwrap();
                let function = ObjcObject::from_retained(unsafe {
                    objc::msg_send_id_1(
                        library.as_raw(),
                        objc::sel(c"newFunctionWithName:"),
                        name.as_raw(),
                    )
                })
                .unwrap();
                let descriptor = ObjcObject::from_retained(unsafe {
                    objc::msg_send_id_0(objc::class(class), objc::sel(c"new"))
                })
                .unwrap();
                unsafe {
                    objc::msg_send_void_1(
                        descriptor.as_raw(),
                        objc::sel(setter),
                        function.as_raw(),
                    );
                    if matches!(kind, Kind::Render) {
                        // Depth-only pipelines still require an attachment format.
                        objc::msg_send_void_usize(
                            descriptor.as_raw(),
                            objc::sel(c"setDepthAttachmentPixelFormat:"),
                            252,
                        );
                    }
                }
                let raw = cold.compile(device, descriptor.as_raw(), kind, &mut error);
                let _state = ObjcObject::from_retained(raw).unwrap_or_else(|| {
                    panic!("{entry}: {}", unsafe { objc::nserror_message(error) })
                });
                (kind, descriptor)
            })
            .collect();
        {
            let mut writer = cold.writer.lock().unwrap();
            assert_eq!(writer.added, 2);
            writer.save();
            assert_eq!(writer.pending, 0);
        }
        drop(cold);
        let warm = BinaryArchive::open(device, path).unwrap();
        assert!(warm.loaded.is_some());
        for (kind, descriptor) in descriptors {
            let raw = warm.lookup(device, descriptor.as_raw(), kind);
            let _state = ObjcObject::from_retained(raw).expect("required archive hit");
        }
    }
}
