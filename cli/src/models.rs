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
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::pipeline::PipelineOptions;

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

pub const SPECS: &[ModelSpec] = &[
    ModelSpec {
        key: "detector",
        repo: "ogkalu/comic-text-and-bubble-detector",
        local: "detector",
        info: ModelInfo {
            mb: 11,
            about: "bubble + text detector (RT-DETR)",
            required: &["detector-v4-s_int8.onnx"],
        },
        allow: &["detector-v4-s_int8.onnx"],
    },
    ModelSpec {
        key: "ocr",
        repo: "ogkalu/manga-ocr-onnx",
        local: "ocr-manga",
        info: ModelInfo {
            mb: 112,
            about: "Japanese OCR (manga-ocr)",
            required: &[
                "encoder_model_int8.onnx",
                "decoder_model_int8.onnx",
                "vocab.txt",
            ],
        },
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
        info: ModelInfo {
            mb: 197,
            about: "text removal (LaMa manga)",
            required: &["lama-manga-dynamic.onnx"],
        },
        allow: &["lama-manga-dynamic.onnx"],
    },
    ModelSpec {
        key: "translate",
        repo: "fumetodev/fumetotranslate-manga-ja-translator",
        local: "fume-translate",
        info: ModelInfo {
            mb: 439,
            about: "offline JP to EN translator (Fume)",
            required: &[
                "int8/encoder.int8.onnx",
                "int8/decoder.int8.onnx",
                "int8/meta.json",
            ],
        },
        allow: &["int8/*", "run.py", "config.json"],
    },
    ModelSpec {
        key: "moji-detect",
        repo: "adambarbato/moji-detect-rfdetr",
        local: "moji-detect",
        info: ModelInfo {
            mb: 116,
            about: "SFX detector (Moji RF-DETR)",
            required: &["model.onnx"],
        },
        allow: &["model.onnx", "config.json", "LICENSE"],
    },
    ModelSpec {
        key: "baberu-ocr",
        repo: "genshiai-daichi/baberu-ocr",
        local: "baberu-ocr",
        info: ModelInfo {
            mb: 117,
            about: "SFX OCR (Baberu)",
            required: &[
                "onnx/vision_int4.onnx",
                "onnx/decoder_prefill_int8.onnx",
                "onnx/decoder_step_int8.onnx",
                "tokenizer/vocab.json",
            ],
        },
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
        info: ModelInfo {
            mb: 167,
            about: "glyph masks (Koharu layout)",
            required: &["model.onnx"],
        },
        allow: &["model.onnx", "LICENSE", "NOTICE"],
    },
    ModelSpec {
        key: "zh-ocr",
        repo: "SWHL/RapidOCR",
        local: "ocr-paddle-zh",
        info: ModelInfo {
            mb: 11,
            about: "Chinese OCR (PaddleOCR v4)",
            required: &["PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx"],
        },
        allow: &["PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx"],
    },
    ModelSpec {
        key: "zh-translate",
        repo: "Xenova/opus-mt-zh-en",
        local: "opus-zh-en",
        info: ModelInfo {
            mb: 113,
            about: "offline ZH to EN translator (Opus-MT)",
            required: &[
                "tokenizer.json",
                "onnx/encoder_model_quantized.onnx",
                "onnx/decoder_model_merged_quantized.onnx",
            ],
        },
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

/// What a model is needed for under the current settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Need {
    Required,
    Optional,
    Unused,
}

impl Need {
    pub fn label(self) -> &'static str {
        match self {
            Need::Required => "required",
            Need::Optional => "optional",
            Need::Unused => "unused",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelStatus {
    pub spec: &'static ModelSpec,
    pub info: ModelInfo,
    pub need: Need,
    pub why: &'static str,
    pub present: bool,
    pub dir: PathBuf,
}

fn need_for(key: &str, opts: &PipelineOptions) -> (Need, &'static str) {
    let local = opts.backend == "local";
    let zh = opts.lang == "zh";
    match key {
        "detector" => (Need::Required, "finds bubbles and text"),
        "inpaint" => (Need::Required, "erases the original text"),
        "ocr" if !zh => (Need::Required, "reads Japanese dialogue"),
        "zh-ocr" if zh => (Need::Required, "reads Chinese dialogue"),
        "translate" if local && !zh => (Need::Required, "offline Japanese to English translator"),
        "zh-translate" if local && zh => (Need::Required, "offline Chinese to English translator"),
        "moji-detect" | "baberu-ocr" if opts.sfx => {
            (Need::Required, "SFX lettering is on (turn SFX off to skip)")
        }
        "koharu-layout" if opts.layout_mask || opts.sfx => (
            Need::Optional,
            "glyph-accurate text removal; boxes are used without it",
        ),
        "ocr" | "zh-ocr" => (Need::Unused, "other source language"),
        "translate" | "zh-translate" if local => (Need::Unused, "other source language"),
        "translate" | "zh-translate" => (Need::Unused, "API translator in use"),
        _ => (Need::Unused, "stage is off"),
    }
}

/// All required files of spec exist under models.
pub fn installed(spec: &ModelSpec, models: &Path) -> bool {
    let d = models.join(spec.local);
    spec.info.required.iter().all(|f| d.join(f).is_file())
}

/// Every model with its need under opts and whether it is installed.
pub fn status(opts: &PipelineOptions) -> Vec<ModelStatus> {
    let models = crate::config::models_dir();
    SPECS
        .iter()
        .map(|spec| {
            let (need, why) = need_for(spec.key, opts);
            ModelStatus {
                spec,
                info: spec.info,
                need,
                why,
                present: installed(spec, &models),
                dir: models.join(spec.local),
            }
        })
        .collect()
}

/// Keys of required models that are not installed.
pub fn missing_required(opts: &PipelineOptions) -> Vec<&'static str> {
    status(opts)
        .into_iter()
        .filter(|m| m.need == Need::Required && !m.present)
        .map(|m| m.spec.key)
        .collect()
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
    cancel: &AtomicBool,
    on: &mut dyn FnMut(DlEvent),
) -> Result<()> {
    let key = spec.key;
    let agent = agent();
    let token = hf_token();
    on(DlEvent::Listing { key });
    let picked: Vec<(String, u64)> = list_repo_files(&agent, spec.repo, token.as_deref())?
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
            token.as_deref(),
            cancel,
            &mut |done, total| on(DlEvent::Bytes { key, done, total }),
        )
        .with_context(|| format!("downloading {path} from {}", spec.repo))?;
    }
    on(DlEvent::Done { key });
    Ok(())
}

/// CLI: fetch only (by key), or everything the current settings use.
pub fn download_models(only: &[String], opts: &PipelineOptions) -> Result<()> {
    for k in only {
        if !SPECS.iter().any(|s| s.key == k) {
            let keys: Vec<&str> = SPECS.iter().map(|s| s.key).collect();
            bail!("unknown model key {k:?}; valid keys: {}", keys.join(", "));
        }
    }
    let models = crate::config::models_dir();
    println!("models -> {}", models.display());
    let cancel = AtomicBool::new(false);
    for s in status(opts) {
        let pick = if only.is_empty() {
            s.need != Need::Unused
        } else {
            only.iter().any(|k| k == s.spec.key)
        };
        if !pick {
            continue;
        }
        println!(
            "[download] {}: {} -> {}",
            s.spec.key,
            s.spec.repo,
            s.dir.display()
        );
        let mut last = Instant::now() - Duration::from_secs(1);
        fetch(s.spec, &models, &cancel, &mut |ev| match ev {
            DlEvent::File { path, size, .. } => println!("  {path} ({})", human(size)),
            DlEvent::Bytes { done, total, .. }
                if done >= total || last.elapsed() >= Duration::from_millis(250) =>
            {
                last = Instant::now();
                print!("\r    {} / {}        ", human(done), human(total));
                let _ = std::io::stdout().flush();
                if done >= total {
                    println!();
                }
            }
            _ => {}
        })?;
        println!("[download] {}: done", s.spec.key);
    }
    if only.is_empty() {
        println!(
            "models unused by the current settings were skipped; fetch them by name, e.g. sumi download-models zh-ocr zh-translate"
        );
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
