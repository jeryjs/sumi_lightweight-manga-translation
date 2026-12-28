//! Model specs and the Hugging Face downloader (moved out of the CLI in R1). Each application
//! owns its spec list; callers pass the models directory and an optional HF token explicitly.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::Value;

#[derive(Debug)]
pub struct ModelSpec {
    pub key: &'static str,
    pub repo: &'static str,
    /// destination directory under `models/`
    pub local: &'static str,
    /// allow patterns: exact relative paths, or `dir/*` for whole directories
    pub allow: &'static [&'static str],
    pub info: ModelInfo,
}

fn allowed(path: &str, allow: &[&str]) -> bool {
    allow.iter().any(|pat| match pat.strip_suffix('*') {
        Some(prefix) => path.starts_with(prefix),
        None => path == *pat,
    })
}

fn agent() -> ureq::Agent {
    crate::http::agent(
        None,
        Some(Duration::from_secs(30)),
        Some(Duration::from_secs(120)),
    )
}

fn list_repo_files(
    agent: &ureq::Agent,
    repo: &str,
    token: Option<&str>,
) -> Result<Vec<(String, u64)>> {
    let url = format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true");
    let mut req = agent.get(&url);
    if let Some(t) = token {
        req = req.header("Authorization", &format!("Bearer {t}"));
    }
    let mut resp = req
        .call()
        .map_err(|e| anyhow::anyhow!("listing {url}: {e}"))?;
    let text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| anyhow::anyhow!("reading {url}: {e}"))?;
    let entries: Vec<Value> =
        serde_json::from_str(&text).with_context(|| format!("parsing file list for {repo}"))?;
    let mut files = Vec::new();
    for e in entries {
        if e["type"].as_str() == Some("file")
            && let Some(path) = e["path"].as_str()
        {
            files.push((path.to_string(), e["size"].as_u64().unwrap_or(0)));
        }
    }
    Ok(files)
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

/// Size, purpose and the files whose presence means "installed" (relative to the model folder).
#[derive(Debug, Clone, Copy)]
pub struct ModelInfo {
    pub mb: u32,
    pub about: &'static str,
    pub required: &'static [&'static str],
}

/// All required files of spec exist under models.
pub fn installed(spec: &ModelSpec, models: &Path) -> bool {
    let d = models.join(spec.local);
    spec.info.required.iter().all(|f| d.join(f).is_file())
}

/// Download progress for one model.
#[derive(Debug, Clone)]
pub enum DlEvent {
    Listing {
        key: &'static str,
    },
    File {
        key: &'static str,
        path: String,
        index: usize,
        count: usize,
        size: u64,
    },
    Bytes {
        key: &'static str,
        done: u64,
        total: u64,
    },
    Done {
        key: &'static str,
    },
}

fn download_file(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    expected: u64,
    token: Option<&str>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<()> {
    if let Ok(md) = std::fs::metadata(dest)
        && md.is_file()
        && (expected == 0 || md.len() == expected)
    {
        progress(md.len(), md.len());
        return Ok(());
    }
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
    let total = expected.max(resp.body().content_length().unwrap_or(0));
    let mut reader = resp.body_mut().as_reader();
    let mut out = std::io::BufWriter::new(
        std::fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?,
    );
    let mut buf = vec![0u8; 1 << 20];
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
        done += n as u64;
        if last.elapsed() >= Duration::from_millis(150) {
            last = Instant::now();
            progress(done, total);
        }
    }
    out.flush()?;
    drop(out);
    if expected > 0 && done != expected {
        let _ = std::fs::remove_file(&tmp);
        bail!(
            "size mismatch for {}: got {done} bytes, expected {expected}",
            dest.display()
        );
    }
    std::fs::rename(&tmp, dest).with_context(|| format!("finalising {}", dest.display()))?;
    progress(done, total.max(done));
    Ok(())
}

/// Download one model into models/<spec.local>, reporting progress; stops when cancel is set.
pub fn fetch(
    spec: &'static ModelSpec,
    models: &Path,
    token: Option<&str>,
    cancel: &AtomicBool,
    on: &mut dyn FnMut(DlEvent),
) -> Result<()> {
    let key = spec.key;
    let agent = agent();
    on(DlEvent::Listing { key });
    let picked: Vec<(String, u64)> = list_repo_files(&agent, spec.repo, token)?
        .into_iter()
        .filter(|(p, _)| allowed(p, spec.allow))
        .collect();
    if picked.is_empty() {
        bail!("no files matched the allow-list for {key} ({})", spec.repo);
    }
    let dest_dir = models.join(spec.local);
    let count = picked.len();
    for (index, (path, size)) in picked.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        on(DlEvent::File {
            key,
            path: path.clone(),
            index,
            count,
            size,
        });
        let url = format!("https://huggingface.co/{}/resolve/main/{}", spec.repo, path);
        download_file(
            &agent,
            &url,
            &dest_dir.join(&path),
            size,
            token,
            cancel,
            &mut |done, total| on(DlEvent::Bytes { key, done, total }),
        )
        .with_context(|| format!("downloading {path} from {}", spec.repo))?;
    }
    on(DlEvent::Done { key });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allow_patterns() {
        assert!(allowed("model.onnx", &["model.onnx"]));
        assert!(!allowed("model.onnx.bak", &["model.onnx"]));
        assert!(allowed("int8/encoder.int8.onnx", &["int8/*"]));
        assert!(!allowed("int8", &["int8/*"]));
        assert!(allowed("config.json", &["int8/*", "config.json"]));
    }
}
