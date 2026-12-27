//! `download-models`: fetch the free ONNX model stack from Hugging Face into `<root>/models/`.
//!
//! Sources (all public, ONNX-exported, small):
//!   detector      ogkalu/comic-text-and-bubble-detector            RT-DETR-v2 r50vd, 3 classes
//!   ocr           ogkalu/manga-ocr-onnx                            manga-ocr int8 encoder/decoder
//!   inpaint       ogkalu/lama-manga-onnx-dynamic                   LaMa fine-tuned for manga
//!   translate     fumetodev/fumetotranslate-manga-ja-translator    JP->EN page-context translator (int8)
//!   moji-detect   adambarbato/moji-detect-rfdetr                   RF-DETR-Large, 5 classes incl. `sfx`
//!   baberu-ocr    genshiai-daichi/baberu-ocr                       char-level OCR trained on SFX (ja/zh/en)
//!   koharu-layout erdeneetemp/koharu-layout-highres-onnx           glyph/layout segmentation masks
//!
//! Files already present with the expected size are skipped, so re-running is cheap.

use std::io::{Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::Value;

pub struct ModelSpec {
    pub key: &'static str,
    pub repo: &'static str,
    /// destination directory under `models/`
    pub local: &'static str,
    /// allow patterns: exact relative paths, or `dir/*` for whole directories
    pub allow: &'static [&'static str],
}

pub const SPECS: &[ModelSpec] = &[
    ModelSpec {
        key: "detector",
        repo: "ogkalu/comic-text-and-bubble-detector",
        local: "detector",
        allow: &["detector-v4-s_int8.onnx"],
    },
    ModelSpec {
        key: "ocr",
        repo: "ogkalu/manga-ocr-onnx",
        local: "ocr-manga",
        allow: &[
            "encoder_model_int8.onnx",
            "decoder_model_int8.onnx",
            "vocab.txt",
        ],
    },
    ModelSpec {
        key: "inpaint",
        repo: "ogkalu/lama-manga-onnx-dynamic",
        local: "inpaint-lama",
        allow: &["lama-manga-dynamic.onnx"],
    },
    ModelSpec {
        key: "translate",
        repo: "fumetodev/fumetotranslate-manga-ja-translator",
        local: "fume-translate",
        allow: &["int8/*", "run.py", "config.json"],
    },
    ModelSpec {
        key: "moji-detect",
        repo: "adambarbato/moji-detect-rfdetr",
        local: "moji-detect",
        allow: &["model.onnx", "config.json", "LICENSE"],
    },
    ModelSpec {
        key: "baberu-ocr",
        repo: "genshiai-daichi/baberu-ocr",
        local: "baberu-ocr",
        allow: &[
            "onnx/vision_int4.onnx",
            "onnx/decoder_prefill_int8.onnx",
            "onnx/decoder_step_int8.onnx",
            "tokenizer/vocab.json",
            "config.json",
            "LICENSE",
        ],
    },
    ModelSpec {
        key: "koharu-layout",
        repo: "erdeneetemp/koharu-layout-highres-onnx",
        local: "koharu-layout",
        allow: &["model.onnx", "LICENSE", "NOTICE"],
    },
    ModelSpec {
        key: "zh-ocr",
        repo: "SWHL/RapidOCR",
        local: "ocr-paddle-zh",
        allow: &["PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx"],
    },
    ModelSpec {
        key: "zh-translate",
        repo: "Xenova/opus-mt-zh-en",
        local: "opus-zh-en",
        allow: &[
            "config.json",
            "tokenizer.json",
            "onnx/encoder_model_quantized.onnx",
            "onnx/decoder_model_merged_quantized.onnx",
        ],
    },
];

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

/// Hugging Face token: `[paths].hf_token` in sumi.toml, else the standard `HF_TOKEN` env var.
fn hf_token() -> Option<String> {
    crate::config::get()
        .paths
        .hf_token
        .clone()
        .filter(|t| !t.is_empty())
        .or_else(|| std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty()))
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

fn human(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.2} GB", bytes as f64 / 1e9)
    } else if bytes >= 1_000_000 {
        format!("{:.1} MB", bytes as f64 / 1e6)
    } else {
        format!("{:.0} kB", bytes as f64 / 1e3)
    }
}

fn download_file(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    expected: u64,
    token: Option<&str>,
) -> Result<()> {
    if let Ok(md) = std::fs::metadata(dest)
        && md.is_file()
        && (expected == 0 || md.len() == expected)
    {
        println!("    up to date: {}", dest.display());
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let tmp = Path::new(&format!("{}.part", dest.display())).to_path_buf();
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
    let t0 = Instant::now();
    let mut last = Instant::now() - Duration::from_secs(1);
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("reading {url}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        done += n as u64;
        if last.elapsed() >= Duration::from_millis(250) {
            last = Instant::now();
            let pct = if total > 0 {
                format!(" {:.0}%", done as f64 * 100.0 / total as f64)
            } else {
                String::new()
            };
            print!(
                "\r    {} / {}{} [{:.1} MB/s]",
                human(done),
                human(total),
                pct,
                done as f64 / 1e6 / t0.elapsed().as_secs_f64().max(1e-3)
            );
            let _ = std::io::stdout().flush();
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
    println!(
        "\r    {} -> {} in {:.1}s                ",
        human(done),
        dest.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Fetch the model stack into `<root>/models/`. `only` limits to the given spec keys.
pub fn download_models(root: &Path, only: &[String]) -> Result<()> {
    for k in only {
        if !SPECS.iter().any(|s| s.key == k) {
            let keys: Vec<&str> = SPECS.iter().map(|s| s.key).collect();
            bail!("unknown model key {k:?}; valid keys: {}", keys.join(", "));
        }
    }
    let agent = agent();
    let token = hf_token();
    let models = root.join("models");
    for spec in SPECS {
        if !only.is_empty() && !only.iter().any(|k| k == spec.key) {
            continue;
        }
        let dest_dir = models.join(spec.local);
        println!(
            "[download] {}: {} -> {}",
            spec.key,
            spec.repo,
            dest_dir.display()
        );
        let files = list_repo_files(&agent, spec.repo, token.as_deref())?;
        let picked: Vec<(String, u64)> = files
            .into_iter()
            .filter(|(p, _)| allowed(p, spec.allow))
            .collect();
        if picked.is_empty() {
            bail!(
                "no files matched the allow-list for {} ({})",
                spec.key,
                spec.repo
            );
        }
        let total: u64 = picked.iter().map(|(_, s)| *s).sum();
        println!("           {} file(s), {}", picked.len(), human(total));
        for (path, size) in picked {
            let url = format!("https://huggingface.co/{}/resolve/main/{}", spec.repo, path);
            let dest = dest_dir.join(&path);
            println!("  {path} ({})", human(size));
            download_file(&agent, &url, &dest, size, token.as_deref())
                .with_context(|| format!("downloading {path} from {}", spec.repo))?;
        }
        println!("[download] {}: done", spec.key);
    }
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

    #[test]
    fn specs_cover_every_model_dir() {
        let keys: Vec<&str> = SPECS.iter().map(|s| s.key).collect();
        assert_eq!(keys.len(), 9);
        assert!(keys.contains(&"koharu-layout"));
        assert!(keys.contains(&"baberu-ocr"));
    }
}
