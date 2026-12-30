//! Model downloader: fetches a model's files from its base URLs in fallback order and checks
//! size and sha256 before a file is put in place. Which models exist, their files and hashes
//! come from the caller (the model catalogue); a Hugging Face token is sent to huggingface.co only.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};

/// One file of a model: path relative to the model folder (and to each base URL).
#[derive(Debug, Clone, Copy)]
pub struct FileSpec<'a> {
    pub path: &'a str,
    pub bytes: u64,
    pub sha256: &'a str,
}

/// Download progress for one model.
#[derive(Debug, Clone)]
pub enum DlEvent {
    File {
        key: String,
        path: String,
        index: usize,
        count: usize,
        size: u64,
    },
    Bytes {
        key: String,
        done: u64,
        total: u64,
    },
    Done {
        key: String,
    },
}

fn agent() -> ureq::Agent {
    crate::http::agent(
        None,
        Some(Duration::from_secs(30)),
        Some(Duration::from_secs(120)),
    )
}

pub fn human(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.2} GB", bytes as f64 / 1e9)
    } else if bytes >= 1_000_000 {
        format!("{:.1} MB", bytes as f64 / 1e6)
    } else {
        format!("{:.0} kB", bytes as f64 / 1e3)
    }
}

/// GET a small text resource (catalogue, release metadata).
pub fn get_text(url: &str) -> Result<String> {
    let agent = crate::http::agent(
        Some(Duration::from_secs(60)),
        Some(Duration::from_secs(15)),
        Some(Duration::from_secs(30)),
    );
    let mut resp = agent
        .get(url)
        .header("User-Agent", "sumi")
        .header("Accept", "application/vnd.github+json, */*")
        .call()
        .map_err(|e| anyhow::anyhow!("GET {url}: {e}"))?;
    resp.body_mut()
        .read_to_string()
        .map_err(|e| anyhow::anyhow!("reading {url}: {e}"))
}

pub fn sha256_file(p: &Path) -> Result<String> {
    let mut f = std::fs::File::open(p).with_context(|| format!("opening {}", p.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

#[allow(clippy::too_many_arguments)]
fn download_file(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    spec: FileSpec<'_>,
    token: Option<&str>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let tmp = PathBuf::from(format!("{}.part", dest.display()));
    let mut req = agent.get(url);
    if let Some(t) = token {
        req = req.header("Authorization", &format!("Bearer {t}"));
    }
    let mut resp = req.call().map_err(|e| anyhow::anyhow!("GET {url}: {e}"))?;
    let total = spec.bytes;
    let mut reader = resp.body_mut().as_reader();
    let mut out = std::io::BufWriter::new(
        std::fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?,
    );
    let mut buf = vec![0u8; 1 << 20];
    let mut h = Sha256::new();
    let mut done = 0u64;
    let mut last = Instant::now() - Duration::from_secs(1);
    loop {
        if cancel.load(Ordering::Relaxed) {
            drop(out);
            let _ = std::fs::remove_file(&tmp);
            bail!("cancelled");
        }
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("reading {url}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        h.update(&buf[..n]);
        done += n as u64;
        if last.elapsed() >= Duration::from_millis(150) {
            last = Instant::now();
            progress(done, total);
        }
    }
    out.flush()?;
    drop(out);
    let got = format!("{:x}", h.finalize());
    if done != spec.bytes || got != spec.sha256 {
        let _ = std::fs::remove_file(&tmp);
        bail!(
            "{} failed verification: {done} bytes sha256 {got}, expected {} bytes sha256 {}",
            dest.display(),
            spec.bytes,
            spec.sha256
        );
    }
    std::fs::rename(&tmp, dest).with_context(|| format!("finalising {}", dest.display()))?;
    progress(done, total);
    Ok(())
}

/// Download `files` into `dest_dir`, trying each base URL in order (file URL = base + path).
/// Files already present with the expected size are kept; every downloaded file must match its
/// size and sha256. Stops when `cancel` is set.
pub fn fetch(
    key: &str,
    urls: &[String],
    files: &[FileSpec<'_>],
    dest_dir: &Path,
    token: Option<&str>,
    cancel: &AtomicBool,
    on: &mut dyn FnMut(DlEvent),
) -> Result<()> {
    ensure!(!urls.is_empty(), "{key} has no download URL");
    let agent = agent();
    let count = files.len();
    for (index, f) in files.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        on(DlEvent::File {
            key: key.to_string(),
            path: f.path.to_string(),
            index,
            count,
            size: f.bytes,
        });
        let dest = dest_dir.join(f.path);
        if std::fs::metadata(&dest).is_ok_and(|m| m.is_file() && m.len() == f.bytes) {
            on(DlEvent::Bytes {
                key: key.to_string(),
                done: f.bytes,
                total: f.bytes,
            });
            continue;
        }
        let mut errors = Vec::new();
        for base in urls {
            let url = format!("{base}{}", f.path);
            let tok = token.filter(|_| base.starts_with("https://huggingface.co/"));
            let mut progress = |done, total| {
                on(DlEvent::Bytes {
                    key: key.to_string(),
                    done,
                    total,
                })
            };
            match download_file(&agent, &url, &dest, *f, tok, cancel, &mut progress) {
                Ok(()) => {
                    errors.clear();
                    break;
                }
                Err(e) if cancel.load(Ordering::Relaxed) => return Err(e),
                Err(e) => errors.push(format!("{e:#}")),
            }
        }
        if !errors.is_empty() {
            bail!("{key}/{}: {}", f.path, errors.join("; "));
        }
    }
    on(DlEvent::Done {
        key: key.to_string(),
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_of_a_file() {
        let p = std::env::temp_dir().join(format!("sumi-sha-{}", std::process::id()));
        std::fs::write(&p, b"abc").unwrap();
        assert_eq!(
            sha256_file(&p).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn present_files_are_kept_and_no_url_is_an_error() {
        let d = std::env::temp_dir().join(format!("sumi-fetch-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a.bin"), b"abc").unwrap();
        let f = [FileSpec {
            path: "a.bin",
            bytes: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        }];
        let cancel = AtomicBool::new(false);
        let mut done = false;
        // present with the right size: no network needed
        fetch(
            "x",
            &["https://invalid.example/".into()],
            &f,
            &d,
            None,
            &cancel,
            &mut |e| done |= matches!(e, DlEvent::Done { .. }),
        )
        .unwrap();
        assert!(done);
        assert!(fetch("x", &[], &f, &d, None, &cancel, &mut |_| {}).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
