//! The CLI's front-end to `sumi-engine` (D17/D23: one pipeline). `sumi run`, the TUI, `serve`
//! and `doctor` / the models dialog all go through the engine: build an [`EngineConfig`] from
//! `sumi.toml`, load the stages on the GPU queue worker, submit pages and turn the engine's
//! protocol-shaped events into `<stem>-translated.png` (+ optional clean plate / `<stem>.json`).
//!
//! Pages are pipelined: page N+1 is submitted as soon as page N's OCR text is known, so it
//! carries the depth-1 previous-page context (D19) and overlaps N's post phase (I3c).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use image::RgbImage;
use serde::Serialize;

use sumi_engine::inpaint::{InpaintKind, InpaintMode};
use sumi_engine::runtime::RuntimeConfig;
use sumi_engine::{
    BlockKind, Engine, EngineConfig, Event, GpuQueue, MemCaps, PageOptions, PageResult, Stage,
    TranslateConfig,
};

use crate::config;
use crate::models;
use sumi_runtime::runtime::DevicePref;

const DIALOGUE_FONT: &str = "assets/fonts/anime_ace.ttf";
const SFX_FONT: &str = "assets/fonts/Bangers-Regular.ttf";

/// Per-page processing options (the CLI flags that the engine honours).
#[derive(Debug, Clone, Serialize)]
pub struct PipelineOptions {
    /// also write the clean plate (`<stem>-03-clean.png`)
    pub debug: bool,
    /// also write `<stem>.json` page metadata
    pub meta: bool,
    /// translator: `config` (`[translate.route]` + profiles in sumi.toml) | `local` (every
    /// language offline)
    pub backend: String,
    /// source language: ja (manga) | zh (manhua)
    pub lang: String,
    pub uppercase: bool,
    pub sfx: bool,
    /// D33 model tier name (auto = pick from free VRAM/RAM at load)
    pub tier: String,
    /// custom instructions for endpoint translators (`[translate] instructions`, D43)
    pub instructions: String,
    /// send the page image to endpoint translators that accept images (`[translate] vision`)
    pub vision: bool,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            debug: false,
            meta: false,
            backend: "config".to_string(),
            lang: "auto".to_string(),
            uppercase: true,
            sfx: true,
            tier: "auto".to_string(),
            instructions: String::new(),
            vision: false,
        }
    }
}

/// Devices each engine stage actually loaded on.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Devices {
    pub detect: String,
    pub ocr: String,
    pub inpaint: String,
    pub translate: String,
}

impl Devices {
    /// From the engine's (stage, device) list; a stage it did not load is "none".
    pub fn from_engine(list: &[(&'static str, String)]) -> Self {
        let get = |name: &str| {
            list.iter()
                .find(|(k, _)| *k == name)
                .map_or_else(|| "none".to_string(), |(_, v)| v.clone())
        };
        Self {
            detect: get("detect"),
            ocr: get("ocr"),
            inpaint: get("inpaint"),
            translate: get("translate"),
        }
    }
}

/// Per-stage timings in seconds (engine stage names).
#[derive(Debug, Clone, Default, Serialize)]
pub struct Timings {
    pub detect: Option<f64>,
    pub ocr: Option<f64>,
    pub translate: Option<f64>,
    pub inpaint: Option<f64>,
    pub letter: Option<f64>,
    pub sfx: Option<f64>,
    pub post: Option<f64>,
    pub total: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BlockInfo {
    pub kind: &'static str,
    /// `[x, y, w, h]` in source pixels
    pub rect: [i32; 4],
    pub text: String,
    pub translation: String,
    pub sfx_fallback: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct PageInfo {
    pub input: String,
    pub output: String,
    pub size: [u32; 2],
    pub devices: Devices,
    pub timings_s: Timings,
    pub blocks: Vec<BlockInfo>,
    pub inpaint_model: String,
    pub patches: u32,
}

/// The defaults `sumi serve` takes from sumi.toml (shared by the command and the TUI's in-process
/// server); `config_label` names the config file in the bind-address log.
pub fn serve_host(config_label: String) -> Result<sumi_server::launch::Host> {
    let cfg = config::get();
    // [serve] is read from the file now: a TUI Settings change applies at the next Serve API
    let path = config::active_path();
    let serve = if path.is_file() {
        config::Config::load(&path)?.serve
    } else {
        cfg.serve.clone()
    };
    Ok(sumi_server::launch::Host {
        root: config::project_root(),
        models_dir: config::models_dir(),
        runtime: runtime_config(cfg.runtime.device != "cpu"),
        // D50: the tier serve will load decides the default route (same pick as the engine's)
        translate: config::translate_settings_for(
            models::preset_tier(&cfg.models.preset)?
                .unwrap_or_else(|| models::auto_pick().0)
                .low_mem(),
        )
        .map_err(|e| format!("{e:#}")),
        config: Some((config_label, serve.layer())),
        tier: models::preset_tier(&cfg.models.preset)?,
        overrides: cfg.models.overrides(),
        gpu: cfg.runtime.device != "cpu",
        show_token: serve.show_token.unwrap_or(true),
        instructions: config::translate_cfg().instructions,
        vision: config::translate_cfg().vision,
    })
}

/// Default output directory (`<project>/outputs`).
pub fn default_out_dir() -> PathBuf {
    config::project_root().join("outputs")
}

/// Runtime config from sumi.toml (`[paths]`, `[runtime]`); shared by the pipeline and `sumi serve`.
pub fn runtime_config(gpu: bool) -> RuntimeConfig {
    let c = config::get();
    let mut rc = RuntimeConfig::from_root(&config::project_root());
    if let Some(p) = &c.paths.ort_dylib {
        rc.ort_dylib = p.clone();
    }
    if let Some(p) = &c.paths.cudnn_bin {
        rc.cudnn_bin = Some(p.clone());
    }
    if c.runtime.threads > 0 {
        // an explicit count pins every session, the heavy graphs included
        rc.threads = c.runtime.threads;
        rc.heavy_threads = c.runtime.threads;
    }
    rc.cuda = gpu;
    rc.translate_mem_mb = c.runtime.gpu_mem_mb as usize;
    rc
}

/// Per-language routes in effect (no keys needed): `local` forces the offline translators.
pub fn routes(opts: &PipelineOptions) -> sumi_translate::Routes {
    if opts.backend == "local" {
        sumi_translate::Routes::all(sumi_translate::Target::Local)
    } else {
        config::translate_cfg().routes_for(low_tier(opts))
    }
}

/// lite-4g / mobile-8g: the external translator is the default, local Fume is opt-in (D50).
pub fn low_tier(opts: &PipelineOptions) -> bool {
    crate::models::preset(opts).0.low_mem()
}

/// The offline translator was chosen explicitly (`--backend local` or a route to "local").
pub fn local_opt_in(opts: &PipelineOptions) -> bool {
    opts.backend == "local" || config::translate_cfg().local_opt_in()
}

/// The engine language is translated by a local catalogue model (not an endpoint).
pub fn local_translate(opts: &PipelineOptions) -> bool {
    !matches!(
        sumi_translate::slot(
            &routes(opts),
            &opts.lang,
            sumi_translate::primary(&opts.lang),
        ),
        sumi_translate::Slot::Profile(_)
    )
}

/// Translator settings with keys resolved (keyring / env / file).
pub fn translate_settings(opts: &PipelineOptions) -> Result<sumi_translate::TranslateSettings> {
    if opts.backend == "local" {
        Ok(sumi_translate::TranslateSettings::local(
            config::models_dir(),
        ))
    } else {
        config::translate_settings_for(low_tier(opts))
    }
}

fn engine_config(opts: &PipelineOptions, pref: DevicePref) -> Result<EngineConfig> {
    let root = config::project_root();
    let models_dir = config::models_dir();
    let gpu = pref != DevicePref::Cpu;
    let rc = runtime_config(gpu);
    let (cat, _) = models::catalog();
    let file = |id: &str, i: usize| {
        models::dir_of(&cat, id).join(&cat.get(id).expect("required catalogue id").files[i].path)
    };
    let fallback = file("inpaint-lama-int8", 0);
    Ok(EngineConfig {
        runtime: rc,
        gpu,
        mem: MemCaps::default(),
        layout_main: file("layout-highres", 0),
        layout_head: file("layout-highres", 1),
        tier: models::preset_tier(&opts.tier)?,
        overrides: models::overrides(),
        models_dir: models_dir.clone(),
        ocr_dir: models::ocr_dir(&models_dir, &opts.lang),
        inpaint: file("inpaint-lama", 0),
        inpaint_kind: InpaintKind::Ogkalu,
        // D20/I3c: whole-page LaMa when VRAM allows, buckets / int8 fallback otherwise
        inpaint_mode: InpaintMode::Auto,
        // first page skips CUDA init; never warm the API translator (network/key at load)
        warm_up: local_translate(opts),
        inpaint_fallback: fallback.is_file().then_some(fallback),
        dialogue_font: root.join(DIALOGUE_FONT),
        sfx_font: root.join(SFX_FONT),
        translate: Some(TranslateConfig {
            lang: opts.lang.clone(),
            settings: {
                // D43: endpoint capabilities (short timeouts), as sumi serve resolves them
                let mut t = translate_settings(opts)?;
                sumi_translate::profile::resolve_caps_all(&mut t);
                t
            },
        }),
    })
}

/// Page options for the engine (stage subset, source language, casing, context).
pub fn page_options(opts: &PipelineOptions, previous_source: Vec<String>) -> PageOptions {
    let stages: Vec<Stage> = Stage::ALL
        .iter()
        .copied()
        .filter(|s| opts.sfx || *s != Stage::Sfx)
        .collect();
    PageOptions {
        stages,
        source_lang: opts.lang.clone(),
        uppercase: opts.uppercase,
        previous_source,
        instructions: opts.instructions.clone(),
        vision: opts.vision,
        context: None,
    }
}

/// Log span of one page: its events carry the file name as the job id.
fn page_span(path: &Path) -> tracing::Span {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
    tracing::info_span!("job", id = %name.unwrap_or_default())
}

struct Active {
    index: usize,
    rx: Receiver<Event>,
    t0: Instant,
}

/// Events of [`EngineHost::run_batch`].
pub enum BatchEvent<'a> {
    Start {
        index: usize,
        path: &'a Path,
    },
    Stage {
        index: usize,
        stage: &'static str,
    },
    Done {
        index: usize,
        path: &'a Path,
        info: &'a PageInfo,
        secs: f64,
    },
    Failed {
        index: usize,
        path: &'a Path,
        error: String,
    },
}

/// A loaded engine behind the single-owner GPU queue (one worker owns every model session).
pub struct EngineHost {
    queue: GpuQueue,
    devices: Devices,
    /// "stage: reason" for stages that asked for CUDA but run on CPU
    cuda_fallbacks: Vec<String>,
    pub load_secs: f64,
    pub pref: DevicePref,
}

impl EngineHost {
    /// Start the engine's threads and load every stage (blocks until loaded).
    pub fn load(opts: &PipelineOptions, pref: DevicePref) -> Result<Self> {
        anyhow::ensure!(
            sumi_runtime::runtime::ort_dll_path().is_some(),
            "ONNX Runtime not found: {}",
            sumi_runtime::runtime::ort_missing_hint()
        );
        let cfg = engine_config(opts, pref)?;
        let t = Instant::now();
        let devices = Arc::new(Mutex::new(Vec::new()));
        let d2 = devices.clone();
        let fallbacks = Arc::new(Mutex::new(Vec::new()));
        let f2 = fallbacks.clone();
        let queue = GpuQueue::start(16, move || {
            // OCR is routed by cfg.translate.lang inside the engine (D24)
            let engine = Engine::load(&cfg)?;
            *d2.lock().unwrap() = engine.devices.clone();
            *f2.lock().unwrap() = engine
                .cuda_fallbacks
                .iter()
                .map(|(s, why)| format!("{s}: {why}"))
                .collect::<Vec<_>>();
            Ok(engine)
        })
        .context("loading sumi-engine")?;
        let load_secs = t.elapsed().as_secs_f64();
        let list = devices.lock().unwrap().clone();
        let cuda_fallbacks = fallbacks.lock().unwrap().clone();
        Ok(Self {
            queue,
            devices: Devices::from_engine(&list),
            cuda_fallbacks,
            load_secs,
            pref,
        })
    }

    pub fn devices(&self) -> &Devices {
        &self.devices
    }

    /// One warning line when CUDA was requested but some stage runs on CPU.
    pub fn cuda_fallback_warning(&self) -> Option<String> {
        (!self.cuda_fallbacks.is_empty())
            .then(|| format!("CUDA fallback to CPU: {}", self.cuda_fallbacks.join("; ")))
    }

    /// One-line summary of the devices each stage resolved to.
    pub fn device_summary(&self) -> String {
        format!(
            "device[{}]: detect={} ocr={} inpaint={} translate={}",
            self.pref.as_str(),
            self.devices.detect,
            self.devices.ocr,
            self.devices.inpaint,
            self.devices.translate
        )
    }

    /// Run one page through the queue and wait for its result.
    pub fn run_page(&self, image: RgbImage, options: PageOptions) -> Result<PageResult> {
        let (_, rx) = self
            .queue
            .submit(image, options, true)
            .map_err(|b| anyhow!("engine busy ({} queued)", b.queued))?;
        let mut done = None;
        for ev in rx {
            match ev {
                Event::Done(r) => done = Some(*r),
                Event::Failed { stage, message } => {
                    return Err(anyhow!(
                        "{}: {message}",
                        stage.map_or("engine", |s| s.as_str())
                    ));
                }
                _ => {}
            }
        }
        done.ok_or_else(|| anyhow!("engine stopped without a result"))
    }

    /// Process `pages` in order, pipelining one page ahead: page N+1 is submitted as soon as
    /// page N's OCR text is known (depth-1 context for N+1, N's post overlaps N+1's GPU phase).
    /// Emits [`BatchEvent`]s in page order; `cancel` stops new submissions after the current page.
    pub fn run_batch(
        &self,
        pages: &[PathBuf],
        out_dir: &Path,
        opts: &PipelineOptions,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(BatchEvent<'_>),
    ) -> (usize, usize) {
        run_batch_on(
            &|img, o| self.queue.submit(img, o, true),
            &self.devices,
            pages,
            out_dir,
            opts,
            cancel,
            emit,
        )
    }
}

/// How a batch submits a page: the host's own queue, or a running server's queue at local
/// priority ([`GpuQueue::submit_local`]).
pub type Submit<'a> =
    dyn Fn(RgbImage, PageOptions) -> Result<(u64, Receiver<Event>), sumi_engine::Busy> + 'a;

/// [`EngineHost::run_batch`] on any queue: `devices` goes into each page's metadata.
pub fn run_batch_on(
    submit: &Submit<'_>,
    devices: &Devices,
    pages: &[PathBuf],
    out_dir: &Path,
    opts: &PipelineOptions,
    cancel: &AtomicBool,
    emit: &mut dyn FnMut(BatchEvent<'_>),
) -> (usize, usize) {
    {
        let (mut ok, mut failed) = (0usize, 0usize);
        let mut next = 0usize;
        let mut cur: Option<Active> = None;
        let mut upcoming: Option<Active> = None;
        let mut prev_lines: Vec<String> = Vec::new();
        loop {
            if cur.is_none() {
                if next >= pages.len() || cancel.load(Ordering::Relaxed) {
                    break;
                }
                let idx = next;
                next += 1;
                emit(BatchEvent::Start {
                    index: idx,
                    path: &pages[idx],
                });
                let img = match image::open(&pages[idx])
                    .with_context(|| format!("open {}", pages[idx].display()))
                {
                    Ok(i) => i.to_rgb8(),
                    Err(e) => {
                        failed += 1;
                        emit(BatchEvent::Failed {
                            index: idx,
                            path: &pages[idx],
                            error: format!("{e:#}"),
                        });
                        continue;
                    }
                };
                let opts_page = page_options(opts, std::mem::take(&mut prev_lines));
                match page_span(&pages[idx]).in_scope(|| submit(img, opts_page)) {
                    Ok((_, rx)) => {
                        cur = Some(Active {
                            index: idx,
                            rx,
                            t0: Instant::now(),
                        });
                    }
                    Err(b) => {
                        failed += 1;
                        emit(BatchEvent::Failed {
                            index: idx,
                            path: &pages[idx],
                            error: format!("engine busy ({} queued)", b.queued),
                        });
                        continue;
                    }
                }
            }
            let active = cur.take().expect("current job");
            let idx = active.index;
            let t0 = active.t0;
            let mut outcome: Option<Result<PageResult, String>> = None;
            for ev in active.rx {
                match ev {
                    Event::Stage(s) => emit(BatchEvent::Stage {
                        index: idx,
                        stage: s.as_str(),
                    }),
                    Event::Blocks(ref bs) => {
                        // after OCR every block has a source string: submit the next page now
                        if upcoming.is_none()
                            && next < pages.len()
                            && !cancel.load(Ordering::Relaxed)
                            && bs.iter().any(|b| b.source.is_some())
                        {
                            let lines = sumi_engine::pipeline::dialogue_lines(bs, &opts.lang);
                            let nidx = next;
                            let img = match image::open(&pages[nidx])
                                .with_context(|| format!("open {}", pages[nidx].display()))
                            {
                                Ok(i) => i.to_rgb8(),
                                Err(_) => continue, // retried (and reported) as the current page
                            };
                            let page_opts = page_options(opts, lines.clone());
                            if let Ok((_, rx)) =
                                page_span(&pages[nidx]).in_scope(|| submit(img, page_opts))
                            {
                                next += 1;
                                prev_lines = lines;
                                upcoming = Some(Active {
                                    index: nidx,
                                    rx,
                                    t0: Instant::now(),
                                });
                            }
                        }
                    }
                    Event::Patch(_) => {}
                    Event::Done(r) => {
                        outcome = Some(Ok(*r));
                        break;
                    }
                    Event::Failed { stage, message } => {
                        outcome = Some(Err(format!(
                            "{}: {message}",
                            stage.map_or("engine", |s| s.as_str())
                        )));
                        break;
                    }
                }
            }
            let secs = t0.elapsed().as_secs_f64();
            match outcome {
                Some(Ok(res)) => {
                    prev_lines = res.source_lines.clone();
                    match save_page(&res, &pages[idx], out_dir, opts, devices) {
                        Ok(info) => {
                            ok += 1;
                            page_span(&pages[idx]).in_scope(|| {
                                tracing::info!(secs = format!("{secs:.2}"), "page done")
                            });
                            emit(BatchEvent::Done {
                                index: idx,
                                path: &pages[idx],
                                info: &info,
                                secs,
                            });
                        }
                        Err(e) => {
                            failed += 1;
                            page_span(&pages[idx]).in_scope(
                                || tracing::info!(error = %format!("{e:#}"), "page failed"),
                            );
                            emit(BatchEvent::Failed {
                                index: idx,
                                path: &pages[idx],
                                error: format!("{e:#}"),
                            });
                        }
                    }
                }
                Some(Err(error)) => {
                    failed += 1;
                    page_span(&pages[idx])
                        .in_scope(|| tracing::info!(error = %error, "page failed"));
                    emit(BatchEvent::Failed {
                        index: idx,
                        path: &pages[idx],
                        error,
                    });
                }
                None => {
                    failed += 1;
                    emit(BatchEvent::Failed {
                        index: idx,
                        path: &pages[idx],
                        error: "engine stopped without a result".into(),
                    });
                }
            }
            cur = upcoming.take();
            if let Some(a) = &cur {
                emit(BatchEvent::Start {
                    index: a.index,
                    path: &pages[a.index],
                });
            }
        }
        (ok, failed)
    }
}

/// Write the engine result (`<stem>-translated.png`, optional clean plate and `<stem>.json`)
/// and build its [`PageInfo`].
pub fn save_page(
    res: &PageResult,
    img_path: &Path,
    out_dir: &Path,
    opts: &PipelineOptions,
    devices: &Devices,
) -> Result<PageInfo> {
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("creating output dir {}", out_dir.display()))?;
    let stem = img_path
        .file_stem()
        .and_then(|s| s.to_str())
        .context("input path has no file stem")?;
    let final_path = out_dir.join(format!("{stem}-translated.png"));
    res.image
        .save(&final_path)
        .with_context(|| format!("saving {}", final_path.display()))?;
    if opts.debug {
        let clean = out_dir.join(format!("{stem}-03-clean.png"));
        res.plate
            .save(&clean)
            .with_context(|| format!("saving {}", clean.display()))?;
    }
    let info = page_info(
        res,
        img_path.display().to_string(),
        final_path.display().to_string(),
        devices,
    );
    if opts.meta {
        let p = out_dir.join(format!("{stem}.json"));
        std::fs::write(&p, serde_json::to_string_pretty(&info)?)
            .with_context(|| format!("writing {}", p.display()))?;
    }
    Ok(info)
}

/// Build the serialisable metadata of one engine result.
pub fn page_info(res: &PageResult, input: String, output: String, devices: &Devices) -> PageInfo {
    let secs = |k: &str| res.timings_ms.get(k).map(|ms| ms.round() / 1000.0);
    let timings = Timings {
        detect: secs("detect"),
        ocr: secs("ocr"),
        translate: secs("translate"),
        inpaint: secs("inpaint"),
        letter: secs("letter"),
        sfx: secs("sfx"),
        post: secs("post"),
        total: secs("total"),
    };
    PageInfo {
        input,
        output,
        size: [res.image.width(), res.image.height()],
        devices: devices.clone(),
        timings_s: timings,
        blocks: res
            .blocks
            .iter()
            .map(|b| BlockInfo {
                kind: match b.kind {
                    BlockKind::Dialogue => "dialogue",
                    BlockKind::Caption => "caption",
                    BlockKind::Sfx => "sfx",
                },
                rect: b.rect,
                text: b.source.clone().unwrap_or_default(),
                translation: b.translation.clone().unwrap_or_default(),
                sfx_fallback: b.sfx_fallback,
            })
            .collect(),
        inpaint_model: res.inpaint_model.to_string(),
        patches: res.patches,
    }
}
