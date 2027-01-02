//! Fetch the CPU ONNX Runtime for this platform into `<root>/runtime/ort` (U9): a pinned
//! Microsoft release archive, size- and sha256-checked by [`crate::models::fetch`], of which
//! only the runtime libraries are extracted (the archive's symlinks are kept on Unix). The GPU
//! (CUDA) build is not fetched: it needs cuDNN/CUDA beside it (README -> GPU).

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail};

use crate::models::{DlEvent, FileSpec, fetch};
use crate::runtime::{ORT_LIB, ort_in};

/// Pinned ONNX Runtime version (the one the engine is built and tested against).
pub const VERSION: &str = "1.32.0";

/// Pseudo model id used in download events, `sumi download-models onnxruntime` and the TUI.
pub const ID: &str = "onnxruntime";

const BASE: &str = "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/";

/// One release archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pin {
    pub archive: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

/// The archive for an OS/arch pair (sizes and hashes measured from the v1.32.0 release).
pub fn pin_for(os: &str, arch: &str) -> Option<Pin> {
    let (archive, bytes, sha256) = match (os, arch) {
        ("linux", "x86_64") => (
            "onnxruntime-linux-x64-1.32.0.tgz",
            13_425_244,
            "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503",
        ),
        ("linux", "aarch64") => (
            "onnxruntime-linux-aarch64-1.32.0.tgz",
            11_167_120,
            "81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939",
        ),
        ("macos", "aarch64") => (
            "onnxruntime-osx-arm64-1.32.0.tgz",
            38_721_388,
            "8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043",
        ),
        ("windows", "x86_64") => (
            "onnxruntime-win-x64-1.32.0.zip",
            96_945_131,
            "aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127",
        ),
        _ => return None,
    };
    Some(Pin {
        archive,
        bytes,
        sha256,
    })
}

/// The archive for this build's platform; None where Microsoft ships none (e.g. Android).
pub fn pin() -> Option<Pin> {
    pin_for(std::env::consts::OS, std::env::consts::ARCH)
}

/// `<root>/runtime/ort`.
pub fn dir(root: &Path) -> PathBuf {
    root.join("runtime").join("ort")
}

/// The library a fetch installs (or already installed) in `<root>/runtime/ort`, if present.
pub fn installed(root: &Path) -> Option<PathBuf> {
    Some(ort_in(&dir(root))).filter(|p| p.is_file())
}

/// Archive members to keep: `<top>/lib/<runtime library>` (no debug symbols, cmake, headers).
fn wanted(p: &Path) -> Option<String> {
    let parts: Vec<&str> = p.iter().filter_map(|c| c.to_str()).collect();
    let [_, "lib", name] = parts.as_slice() else {
        return None;
    };
    let lib = name.starts_with("libonnxruntime") || name.starts_with("onnxruntime");
    let ext = name.ends_with(".dll") || name.ends_with(".dylib") || name.contains(".so");
    (lib && ext).then(|| name.to_string())
}

/// Download, verify and unpack the runtime into `<root>/runtime/ort`. Emits the same
/// [`DlEvent`]s as a model download (key [`ID`]). Returns the library path.
pub fn fetch_ort(root: &Path, cancel: &AtomicBool, on: &mut dyn FnMut(DlEvent)) -> Result<PathBuf> {
    let Some(pin) = pin() else {
        bail!(
            "no ONNX Runtime {VERSION} download for {}-{}: {}",
            std::env::consts::OS,
            std::env::consts::ARCH,
            crate::runtime::ort_missing_hint()
        );
    };
    let out = dir(root);
    let stage = out.join(".download");
    std::fs::create_dir_all(&stage).with_context(|| format!("creating {}", stage.display()))?;
    fetch(
        ID,
        &[BASE.to_string()],
        &[FileSpec {
            path: pin.archive,
            bytes: pin.bytes,
            sha256: pin.sha256,
        }],
        &stage,
        None,
        cancel,
        on,
    )?;
    let archive = stage.join(pin.archive);
    let unpacked = stage.join("lib");
    let _ = std::fs::remove_dir_all(&unpacked);
    std::fs::create_dir_all(&unpacked)?;
    let n =
        unpack(&archive, &unpacked).with_context(|| format!("unpacking {}", archive.display()))?;
    if n == 0 {
        bail!("{} holds no ONNX Runtime library", pin.archive);
    }
    // move into place; a present file of the same name is replaced
    for e in std::fs::read_dir(&unpacked)? {
        let e = e?;
        let dest = out.join(e.file_name());
        if dest.symlink_metadata().is_ok() {
            std::fs::remove_file(&dest).with_context(|| format!("replacing {}", dest.display()))?;
        }
        std::fs::rename(e.path(), &dest)
            .with_context(|| format!("installing {}", dest.display()))?;
    }
    let _ = std::fs::remove_dir_all(&stage);
    let lib = ort_in(&out);
    if !lib.is_file() {
        bail!("{ORT_LIB} missing after unpacking {}", pin.archive);
    }
    on(DlEvent::Done {
        key: ID.to_string(),
    });
    Ok(lib)
}

#[cfg(not(windows))]
fn unpack(archive: &Path, to: &Path) -> Result<usize> {
    let f = std::fs::File::open(archive)?;
    let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(f));
    let mut n = 0;
    for e in ar.entries()? {
        let mut e = e?;
        let path = e.path()?.into_owned();
        let Some(name) = wanted(&path) else { continue };
        let kind = e.header().entry_type();
        if kind.is_file() {
            e.unpack(to.join(&name))?;
            n += 1;
        } else if kind.is_symlink()
            && let Some(target) = e.link_name()?
        {
            // only links to a sibling library (libonnxruntime.so -> libonnxruntime.so.1)
            let target = target.into_owned();
            if target.components().count() == 1 {
                std::os::unix::fs::symlink(&target, to.join(&name))?;
            }
        }
    }
    Ok(n)
}

#[cfg(windows)]
fn unpack(archive: &Path, to: &Path) -> Result<usize> {
    let f = std::fs::File::open(archive)?;
    let mut z = zip::ZipArchive::new(f)?;
    let mut n = 0;
    for i in 0..z.len() {
        let mut e = z.by_index(i)?;
        if !e.is_file() {
            continue;
        }
        let Some(path) = e.enclosed_name() else {
            continue;
        };
        let Some(name) = wanted(&path) else { continue };
        let mut out = std::fs::File::create(to.join(&name))?;
        std::io::copy(&mut e, &mut out)?;
        n += 1;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_cover_the_release_platforms() {
        for (os, arch) in [
            ("linux", "x86_64"),
            ("linux", "aarch64"),
            ("macos", "aarch64"),
            ("windows", "x86_64"),
        ] {
            let p = pin_for(os, arch).unwrap();
            assert!(p.archive.contains(VERSION) && p.sha256.len() == 64 && p.bytes > 1_000_000);
        }
        assert_eq!(pin_for("android", "aarch64"), None);
    }

    #[test]
    fn only_runtime_libraries_are_kept() {
        let w = |s: &str| wanted(Path::new(s));
        assert_eq!(
            w("onnxruntime-linux-x64-1.32.0/lib/libonnxruntime.so.1.32.0").as_deref(),
            Some("libonnxruntime.so.1.32.0")
        );
        assert!(w("onnxruntime-linux-x64-1.32.0/lib/libonnxruntime_providers_shared.so").is_some());
        assert!(w("onnxruntime-win-x64-1.32.0/lib/onnxruntime.dll").is_some());
        assert!(w("onnxruntime-win-x64-1.32.0/lib/onnxruntime.lib").is_none());
        assert!(w("onnxruntime-linux-x64-1.32.0/lib/pkgconfig/libonnxruntime.pc").is_none());
        assert!(w("onnxruntime-linux-x64-1.32.0/include/onnxruntime_c_api.h").is_none());
        assert!(
            w("onnxruntime-osx-arm64-1.32.0/lib/libonnxruntime.1.32.0.dylib.dSYM/Contents/Info.plist")
                .is_none()
        );
    }
}
