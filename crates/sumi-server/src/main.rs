//! `sumi-server` binary. Flags mirror the CLI's engine wiring; defaults point at `cli/` models.

use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, bail};
use sumi_engine::inpaint::{InpaintKind, InpaintMode};
use sumi_engine::runtime::RuntimeConfig;
use sumi_engine::{EngineConfig, MemCaps, TranslateConfig};
use sumi_runtime::bind::{self, Layer};
use sumi_server::{ConfigFile, DEFAULT_HOST, DEFAULT_PORT, ServerConfig, Settings, TestHooks};

/// The token in `DATA_DIR/token`, or a new `sumi-<32 hex>` one written there (D29).
fn generated_token(data_dir: &std::path::Path) -> Result<String> {
    let path = data_dir.join("token");
    if let Ok(t) = std::fs::read_to_string(&path) {
        let t = t.trim();
        if !t.is_empty() {
            return Ok(t.to_string());
        }
    }
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| anyhow::anyhow!("generate token: {e}"))?;
    let token = format!(
        "sumi-{}",
        bytes.iter().map(|b| format!("{b:02x}")).collect::<String>()
    );
    std::fs::create_dir_all(data_dir).with_context(|| format!("create {}", data_dir.display()))?;
    std::fs::write(&path, &token).with_context(|| format!("write {}", path.display()))?;
    Ok(token)
}

const USAGE: &str = "\
sumi-server — Sumi protocol v1 HTTP server

USAGE:
  sumi-server [OPTIONS]

Options:
  --host HOST              bind address (default 0.0.0.0 = all interfaces; env HOST)
  --port PORT              bind port (default 5031; 0 = free port; env PORT)
  --config FILE            TOML file with host / port (below flags and env)
  --token TOKEN            bearer token (default: a generated sumi-<random> token, saved as
                           DATA_DIR/token and reused on later starts; printed at start)
  --token-file PATH        read the bearer token from a file (overrides --token)
  --data-dir DIR           spool/cache directory (default sumi-server-data)
  --root DIR               cli dir with models/, runtime/, assets/ (default cli)
  --layout-dir DIR         layout model dir (default ROOT/models/layout-highres)
  --ocr-dir DIR            OCR model dir (default by --source-lang: zh ROOT/models/ocr-paddle-zh,
                           else ROOT/models/ocr-charspot-base, or -small if only it is installed)
  --inpaint FILE           LaMa ONNX (default ROOT/models/inpaint-lama/lama-manga-dynamic.onnx)
  --inpaint-fallback FILE  int8 Liiesl fallback (default ROOT/models/inpaint-lama-int8/*.onnx if present)
  --tier TIER              model tier: auto|gpu-8g|gpu-4g|cpu-16g|phone|lite (default auto =
                           picked from free VRAM/RAM at start, D33; logged with the reason)
  --inpaint-mode MODE      auto|whole|buckets|windows (default auto)
  --inpaint-kind KIND      ogkalu|liiesl (default ogkalu)
  --inpaint-mem MB         inpaint memory cap (default 4096)
  --backend BACKEND        local|openai|none (default local)
  --source-lang LANG       engine translate source language (default ja)
  --translate-mem MB       translate memory cap override
  --no-warm                skip the warm-up run at load
  --no-gpu                 run CPU-only (device reports cpu)
  --no-server-fetch        disable image.url server fetch
  --queue-max N            queued jobs before busy (default 64)
  --cache-bytes N          blob LRU cap in bytes (default 4 GiB; 0 = unlimited)
  --max-upload N           max upload/fetch bytes (default 50 MiB)
  --wait-max SECS          ?wait= clamp (default 60)
  --priority-hold SECS     priority=stream hold without SSE (default 30)
  --ping SECS              SSE keep-alive interval (default 15)
  --fetch-timeout SECS     server fetch timeout (default 10)
  --context-kinds LIST     info.context.kinds, comma list (default source)
  --retry-after SECS       Retry-After on busy (default 2)
  --quiet                  quiet logging
  --test-hooks             enable test-only fault injection (protocol conformance tests):
    --busy                   every new job -> 503 busy
    --fail-fetch KIND        server fetch fails: forbidden|bad_image|timeout
    --fail-stage STAGE       jobs fail when they reach STAGE
    --fail-code CODE         error code for --fail-stage (default internal)
    --hold-stage STAGE       the first job reaching STAGE holds the GPU until restarted/cancelled
  --help                   show this help

Bind address: host and port each come from --host / --port, else env HOST / PORT,
else --config FILE, else 0.0.0.0:5031. The result and its source go to stderr at start.
";

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut settings = Settings::default();
    let mut token_file: Option<PathBuf> = None;
    let (mut flag_host, mut flag_port, mut config_file) =
        (None::<String>, None::<u16>, None::<PathBuf>);
    let (mut root, mut layout_dir, mut ocr_dir, mut inpaint, mut inpaint_fallback) = (
        None::<PathBuf>,
        None::<PathBuf>,
        None::<PathBuf>,
        None::<PathBuf>,
        None::<Option<PathBuf>>,
    );
    let (mut backend, mut source_lang) = ("local".to_string(), "ja".to_string());
    let (mut mode, mut kind) = (InpaintMode::Auto, InpaintKind::Ogkalu);
    let mut gpu = true;
    let mut tier: Option<sumi_engine::Tier> = None;
    let mut warm = true;
    let mut inpaint_mem: usize = MemCaps::default().inpaint;
    let mut translate_mem: Option<usize> = None;
    let mut device: Option<String> = None;
    let mut test_hooks = false;
    let mut hooks = TestHooks::default();
    let mut hook_flags: Vec<String> = Vec::new();
    const STAGES: [&str; 6] = ["detect", "ocr", "translate", "inpaint", "letter", "sfx"];

    while let Some(a) = args.next() {
        let mut val = |name: &str| {
            args.next()
                .with_context(|| format!("missing value for {name}"))
        };
        match a.as_str() {
            "--host" => flag_host = Some(val("--host")?),
            "--port" => {
                let v = val("--port")?;
                flag_port = Some(bind::parse_port(&v).map_err(|e| anyhow!("--port {v:?}: {e}"))?)
            }
            "--config" => config_file = Some(PathBuf::from(val("--config")?)),
            "--token" => settings.token = val("--token")?,
            "--token-file" => token_file = Some(PathBuf::from(val("--token-file")?)),
            "--data-dir" => settings.data_dir = PathBuf::from(val("--data-dir")?),
            "--root" => root = Some(PathBuf::from(val("--root")?)),
            "--layout-dir" => layout_dir = Some(PathBuf::from(val("--layout-dir")?)),
            "--ocr-dir" => ocr_dir = Some(PathBuf::from(val("--ocr-dir")?)),
            "--inpaint" => inpaint = Some(PathBuf::from(val("--inpaint")?)),
            "--inpaint-fallback" => {
                inpaint_fallback = Some(Some(PathBuf::from(val("--inpaint-fallback")?)))
            }
            "--inpaint-mode" => {
                mode = match val("--inpaint-mode")?.as_str() {
                    "auto" => InpaintMode::Auto,
                    "whole" => InpaintMode::Whole,
                    "buckets" => InpaintMode::Buckets,
                    "windows" => InpaintMode::Windows,
                    m => bail!("unknown --inpaint-mode {m}"),
                }
            }
            "--inpaint-kind" => {
                kind = match val("--inpaint-kind")?.as_str() {
                    "ogkalu" => InpaintKind::Ogkalu,
                    "liiesl" => InpaintKind::Liiesl,
                    k => bail!("unknown --inpaint-kind {k}"),
                }
            }
            "--inpaint-mem" => inpaint_mem = val("--inpaint-mem")?.parse()?,
            "--backend" => backend = val("--backend")?,
            "--source-lang" => source_lang = val("--source-lang")?,
            "--translate-mem" => translate_mem = Some(val("--translate-mem")?.parse()?),
            "--no-warm" => warm = false,
            "--no-gpu" => gpu = false,
            "--tier" => tier = sumi_engine::Tier::parse(&val("--tier")?).map_err(|e| anyhow!(e))?,
            "--no-server-fetch" => settings.server_fetch = false,
            "--queue-max" => settings.queue_max = val("--queue-max")?.parse()?,
            "--cache-bytes" => settings.cache_bytes = val("--cache-bytes")?.parse()?,
            "--max-upload" => settings.max_upload_bytes = val("--max-upload")?.parse()?,
            "--wait-max" => settings.max_wait_s = val("--wait-max")?.parse()?,
            "--priority-hold" => settings.priority_hold_secs = val("--priority-hold")?.parse()?,
            "--ping" => settings.ping_secs = val("--ping")?.parse()?,
            "--fetch-timeout" => settings.fetch_timeout_secs = val("--fetch-timeout")?.parse()?,
            "--context-kinds" => {
                settings.context.kinds = val("--context-kinds")?
                    .split(',')
                    .filter(|k| !k.is_empty())
                    .map(String::from)
                    .collect()
            }
            "--retry-after" => settings.retry_after_s = val("--retry-after")?.parse()?,
            "--device" => device = Some(val("--device")?),
            "--quiet" => settings.quiet = true,
            "--test-hooks" => test_hooks = true,
            "--busy" => {
                hook_flags.push(a.clone());
                hooks.busy = true
            }
            "--fail-fetch" => {
                hook_flags.push(a.clone());
                let k = val("--fail-fetch")?;
                if !["forbidden", "bad_image", "timeout"].contains(&k.as_str()) {
                    bail!("--fail-fetch must be forbidden|bad_image|timeout");
                }
                hooks.fail_fetch = Some(k)
            }
            "--fail-stage" | "--hold-stage" => {
                hook_flags.push(a.clone());
                let s = val(&a)?;
                if !STAGES.contains(&s.as_str()) {
                    bail!("{a}: unknown stage {s}");
                }
                if a == "--fail-stage" {
                    hooks.fail_stage = Some(s)
                } else {
                    hooks.hold_stage = Some(s)
                }
            }
            "--fail-code" => {
                hook_flags.push(a.clone());
                hooks.fail_code = Some(val("--fail-code")?)
            }
            "--help" | "-h" => {
                print!("{USAGE}");
                return Ok(());
            }
            other => bail!("unknown argument {other} (see --help)"),
        }
    }
    if !test_hooks && !hook_flags.is_empty() {
        bail!(
            "{} requires --test-hooks (test-only fault injection)",
            hook_flags.join(", ")
        );
    }
    // S1: host and port each: flag > env HOST / PORT > --config FILE > 0.0.0.0:5031
    let file = config_file
        .as_ref()
        .map(|p| ConfigFile::load(p).map(|c| (p.display().to_string(), c.layer())))
        .transpose()?;
    let listen = bind::resolve(
        &Layer {
            host: flag_host,
            port: flag_port,
        },
        bind::process_env,
        file.as_ref().map(|(p, l)| (p.as_str(), l)),
        DEFAULT_HOST,
        DEFAULT_PORT,
    )?;
    // stderr: stdout's first line stays `LISTENING ...` for harnesses
    eprintln!("sumi-server bind: {listen}");
    settings.host = listen.host;
    settings.port = listen.port;
    if let Some(f) = token_file {
        settings.token = std::fs::read_to_string(&f)
            .with_context(|| format!("read token file {}", f.display()))?
            .trim()
            .to_string();
    }
    if settings.token.is_empty() {
        settings.token = generated_token(&settings.data_dir)?;
        // stderr: stdout's first line stays `LISTENING ...` for harnesses
        eprintln!("sumi-server token: {}", settings.token);
    }
    let root = root.unwrap_or_else(|| PathBuf::from("cli"));
    let layout = layout_dir.unwrap_or_else(|| root.join("models/layout-highres"));
    // D24 routing: zh -> Paddle, ja -> charspot (small tier if only it is installed)
    let ocr =
        ocr_dir.unwrap_or_else(|| sumi_engine::models::ocr_dir(&root.join("models"), &source_lang));
    let inpaint =
        inpaint.unwrap_or_else(|| root.join("models/inpaint-lama/lama-manga-dynamic.onnx"));
    let fallback = match inpaint_fallback {
        Some(v) => v,
        None => {
            let p = root.join("models/inpaint-lama-int8/lama-manga_int8.onnx");
            p.is_file().then_some(p)
        }
    };
    let (kind, mode) = match mode {
        InpaintMode::Auto => sumi_engine::stages::pick_inpaint(
            sumi_engine::stages::free_vram_mib(),
            fallback.is_some(),
        ),
        m => (kind, m),
    };
    settings.device = device.unwrap_or_else(|| if gpu { "cuda".into() } else { "cpu".into() });

    let runtime = RuntimeConfig {
        translate_mem_mb: translate_mem.unwrap_or(RuntimeConfig::from_root(&root).translate_mem_mb),
        ..RuntimeConfig::from_root(&root)
    };
    let translate = if backend == "none" {
        None
    } else {
        Some(TranslateConfig {
            backend,
            lang: source_lang,
            settings: sumi_translate::TranslateSettings {
                models_dir: root.join("models"),
                openai: sumi_translate::OpenAiSettings::default(),
            },
        })
    };
    let mut engine = EngineConfig {
        runtime,
        gpu,
        mem: MemCaps {
            inpaint: inpaint_mem,
            ..MemCaps::default()
        },
        layout_main: layout.join("koharu-layout-highres.onnx"),
        layout_head: layout.join("koharu-layout-highres-mask-head-fp16.onnx"),
        tier,
        models_dir: root.join("models"),
        ocr_dir: ocr,
        inpaint,
        inpaint_kind: kind,
        inpaint_mode: mode,
        warm_up: warm,
        inpaint_fallback: fallback,
        dialogue_font: root.join("assets/fonts/anime_ace.ttf"),
        sfx_font: root.join("assets/fonts/Bangers-Regular.ttf"),
        translate,
    };
    // D33: resolve once here so the identity (job ids, D27) and /v1/info see the loaded tier
    let (picked, why) = engine.resolve_tier();
    eprintln!("sumi-server tier: {} ({why})", picked.as_str());
    engine.tier = Some(picked);
    let mut tiers: Vec<String> = engine
        .installed_tiers()
        .into_iter()
        .filter(|t| *t != picked)
        .map(|t| t.as_str().to_string())
        .collect();
    tiers.insert(0, format!("{}*", picked.as_str()));
    settings.models.insert("detect".into(), tiers);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(sumi_server::serve(ServerConfig {
        settings,
        engine,
        hooks,
    }))
}
