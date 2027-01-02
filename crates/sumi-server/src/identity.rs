//! Engine identity for job ids (I4b). A job id must change whenever the bytes a page would
//! produce can change, so `engine_version` is the SHA-256 of a manifest of:
//! - the build: crate versions + a digest of the source of sumi-server and every workspace crate
//!   it reaches through path dependencies (`build.rs`);
//! - every model file the engine loads (content SHA-256, not paths), the ONNX Runtime library,
//!   the fonts, the inpaint model/mode actually selected and the device;
//! - per reachable page language, the translator it is routed to (local model files, or the
//!   OpenAI-compatible endpoint + model name; never the key).
//!
//! Hashing ~1 GB of models costs seconds, so file digests are cached in
//! `<data_dir>/identity-cache.json` keyed by canonical path + size + mtime, hashed in parallel
//! and computed while the engine loads (no added startup latency after the first run).

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sumi_engine::EngineConfig;

/// Build part of the identity (versions + source digest), fixed at compile time.
pub const BUILD: &str = concat!(
    "sumi-server ",
    env!("CARGO_PKG_VERSION"),
    "; sumi-engine ",
    env!("SUMI_ENGINE_VERSION"),
    "; sumi-translate ",
    env!("SUMI_TRANSLATE_VERSION"),
    "; src ",
    env!("SUMI_SRC_DIGEST")
);

const CACHE_FILE: &str = "identity-cache.json";

/// (file, digest, fresh cache entry to store)
type Hashed = (PathBuf, String, Option<(String, Entry)>);

#[derive(Debug, Clone)]
pub struct Identity {
    /// The value that goes into job ids.
    pub version: String,
    /// `key = value` lines it was derived from (logged at startup, used by tests).
    pub manifest: BTreeMap<String, String>,
}

#[derive(Serialize, Deserialize, Default)]
struct Cache {
    files: BTreeMap<String, Entry>,
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
struct Entry {
    len: u64,
    mtime_ns: u64,
    sha256: String,
}

/// What a manifest entry needs hashed.
enum Src {
    Text(String),
    File(PathBuf),
    /// every file under a directory (recursive, `.cache` dirs skipped), by relative path
    Dir(PathBuf),
}

fn stat(p: &Path) -> Option<(u64, u64)> {
    let m = fs::metadata(p).ok()?;
    let mtime = m
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_nanos() as u64;
    Some((m.len(), mtime))
}

fn hash_file(p: &Path) -> std::io::Result<String> {
    let mut f = fs::File::open(p)?;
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

fn dir_files(root: &Path) -> Vec<PathBuf> {
    fn walk(d: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = fs::read_dir(d) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                if p.file_name().map(|n| n != ".cache").unwrap_or(true) {
                    walk(&p, out);
                }
            } else {
                out.push(p);
            }
        }
    }
    let mut out = Vec::new();
    walk(root, &mut out);
    out.sort();
    out
}

fn key_of(p: &Path) -> String {
    p.canonicalize()
        .unwrap_or_else(|_| p.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

/// The manifest sources for an engine config (no I/O).
fn sources(cfg: &EngineConfig) -> BTreeMap<String, Src> {
    let mut m = BTreeMap::new();
    m.insert("build".into(), Src::Text(BUILD.into()));
    m.insert(
        "device".into(),
        Src::Text(if cfg.gpu { "cuda" } else { "cpu" }.into()),
    );
    m.insert("ort".into(), Src::File(cfg.runtime.ort_dylib.clone()));
    // D33: the tier and exactly the detection files it loads
    let tier = cfg.tier.unwrap_or_else(|| cfg.resolve_tier().0);
    m.insert("tier".into(), Src::Text(tier.as_str().into()));
    match cfg.resolve_models(tier) {
        Ok(r) => {
            for (st, id) in &r.models {
                m.insert(format!("model.{}", st.as_str()), Src::Text(id.clone()));
            }
        }
        Err(e) => {
            m.insert("model.error".into(), Src::Text(format!("{e:#}")));
        }
    }
    if let Ok(plan) = cfg.detect_plan(tier) {
        for (k, p) in plan.files {
            m.insert(k.into(), Src::File(p));
        }
    }
    m.insert("ocr".into(), Src::Dir(cfg.ocr_dir.clone()));
    // E5: the inpaint model the tier actually loads
    let (inp, kind, mode) = cfg.inpaint_plan(tier);
    m.insert("inpaint".into(), Src::File(inp));
    m.insert(
        "inpaint.select".into(),
        Src::Text(format!("{kind:?}/{mode:?}")),
    );
    m.insert(
        "inpaint.fallback".into(),
        match &cfg.inpaint_fallback {
            Some(p) => Src::File(p.clone()),
            None => Src::Text("none".into()),
        },
    );
    m.insert("font.dialogue".into(), Src::File(cfg.dialogue_font.clone()));
    m.insert("font.sfx".into(), Src::File(cfg.sfx_font.clone()));
    match &cfg.translate {
        None => {
            m.insert("translate".into(), Src::Text("none".into()));
        }
        Some(t) => {
            let models = &t.settings.models_dir;
            // every page language the run can reach, through the translator it is routed to
            // (sumi_translate::slot is the Router's rule)
            for lang in sumi_translate::reachable(&t.lang) {
                let k = format!("translate.{lang}");
                match sumi_translate::slot(&t.settings.routes, &t.lang, lang) {
                    sumi_translate::Slot::Fume => {
                        m.insert(k, Src::Dir(models.join("fume-translate")));
                    }
                    sumi_translate::Slot::Opus => {
                        m.insert(k, Src::Dir(models.join("opus-zh-en")));
                    }
                    sumi_translate::Slot::Profile(p) => {
                        // remote model: endpoint, model name, reasoning mode and whether page
                        // images are accepted are the identity (never the key; D43)
                        let o = t.settings.profiles.get(&p);
                        m.insert(
                            k,
                            Src::Text(format!(
                                "endpoint {} model={} reasoning={} images={}",
                                o.map_or("<undefined>", |o| o.base_url.trim_end_matches('/')),
                                o.and_then(|o| o.model.as_deref()).unwrap_or("<default>"),
                                o.map_or(String::new(), |o| o.reasoning_mode()),
                                o.is_some_and(|o| o.accepts_image()),
                            )),
                        );
                    }
                }
            }
            m.insert("translate.lang".into(), Src::Text(t.lang.clone()));
        }
    }
    m
}

/// Digest of one file, from the cache when size + mtime still match.
fn file_digest(p: &Path, cache: &BTreeMap<String, Entry>) -> (String, Option<(String, Entry)>) {
    let Some((len, mtime_ns)) = stat(p) else {
        return ("missing".into(), None);
    };
    let key = key_of(p);
    if let Some(e) = cache.get(&key)
        && e.len == len
        && e.mtime_ns == mtime_ns
    {
        return (e.sha256.clone(), None);
    }
    match hash_file(p) {
        Ok(sha) => (
            sha.clone(),
            Some((
                key,
                Entry {
                    len,
                    mtime_ns,
                    sha256: sha,
                },
            )),
        ),
        Err(e) => (format!("unreadable ({})", e.kind()), None),
    }
}

/// Compute the identity. `cache_dir` holds the digest cache (None = no cache, always hash).
pub fn compute(cfg: &EngineConfig, cache_dir: Option<&Path>) -> Identity {
    let cache_path = cache_dir.map(|d| d.join(CACHE_FILE));
    let cache: Cache = cache_path
        .as_ref()
        .and_then(|p| fs::read(p).ok())
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();

    // every file to hash, so they can be hashed in parallel
    let srcs = sources(cfg);
    let mut files: Vec<PathBuf> = Vec::new();
    for s in srcs.values() {
        match s {
            Src::File(p) => files.push(p.clone()),
            Src::Dir(d) => files.extend(dir_files(d)),
            Src::Text(_) => {}
        }
    }
    files.sort();
    files.dedup();
    let results: Vec<Hashed> = std::thread::scope(|s| {
        let handles: Vec<_> = files
            .iter()
            .map(|p| {
                let c = &cache.files;
                s.spawn(move || {
                    let (d, fresh) = file_digest(p, c);
                    (p.clone(), d, fresh)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("hash thread"))
            .collect()
    });
    let digests: BTreeMap<PathBuf, String> = results
        .iter()
        .map(|(p, d, _)| (p.clone(), d.clone()))
        .collect();

    let mut manifest = BTreeMap::new();
    for (k, s) in &srcs {
        let v = match s {
            Src::Text(t) => t.clone(),
            Src::File(p) => digests[p].clone(),
            Src::Dir(d) => {
                let fs_ = dir_files(d);
                if fs_.is_empty() {
                    "missing".to_string()
                } else {
                    let mut h = Sha256::new();
                    for f in fs_ {
                        let rel = f
                            .strip_prefix(d)
                            .unwrap_or(&f)
                            .to_string_lossy()
                            .replace('\\', "/");
                        h.update(rel.as_bytes());
                        h.update([0u8]);
                        h.update(digests.get(&f).map(String::as_str).unwrap_or("missing"));
                        h.update(b"\n");
                    }
                    format!("{:x}", h.finalize())
                }
            }
        };
        manifest.insert(k.clone(), v);
    }

    let fresh: Vec<(String, Entry)> = results.into_iter().filter_map(|(_, _, f)| f).collect();
    if let Some(path) = &cache_path
        && !fresh.is_empty()
    {
        let mut c = cache;
        c.files.extend(fresh);
        if let Ok(bytes) = serde_json::to_vec_pretty(&c) {
            let tmp = path.with_extension("json.tmp");
            if fs::write(&tmp, bytes).is_ok() {
                let _ = fs::rename(&tmp, path);
            }
        }
    }

    let text: String = manifest.iter().map(|(k, v)| format!("{k}={v}\n")).collect();
    let version = format!("{} {:x}", crate::product(), Sha256::digest(text.as_bytes()));
    Identity { version, manifest }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sumi_engine::inpaint::{InpaintKind, InpaintMode};
    use sumi_engine::runtime::RuntimeConfig;
    use sumi_engine::{MemCaps, TranslateConfig};

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "sumi-identity-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    /// The ORT library path the identity hashes on this platform (onnxruntime.dll / libonnxruntime.so).
    const ORT: &str = if cfg!(windows) {
        "runtime/ort/onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "runtime/ort/libonnxruntime.dylib"
    } else {
        "runtime/ort/libonnxruntime.so"
    };

    fn write(p: &Path, b: &[u8]) {
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, b).unwrap();
    }

    /// A fake model tree with every file the config references.
    fn setup(root: &Path) -> EngineConfig {
        for (f, b) in [
            (ORT, "ort"),
            ("models/layout-highres/main.onnx", "layout"),
            ("models/layout-highres/head.onnx", "head"),
            ("models/ocr/model.onnx", "ocr"),
            ("models/ocr/vocab.json", "vocab"),
            ("models/ocr/.cache/meta", "ignored"),
            ("models/lama.onnx", "lama"),
            ("models/fume-translate/int8/encoder.int8.onnx", "fume-enc"),
            ("models/opus-zh-en/onnx/model.onnx", "opus"),
            ("fonts/a.ttf", "font-a"),
            ("fonts/b.ttf", "font-b"),
        ] {
            write(&root.join(f), b.as_bytes());
        }
        EngineConfig {
            runtime: RuntimeConfig::from_root(root),
            gpu: true,
            mem: MemCaps::default(),
            layout_main: root.join("models/layout-highres/main.onnx"),
            layout_head: root.join("models/layout-highres/head.onnx"),
            tier: Some(sumi_engine::Tier::Gpu8),
            overrides: Default::default(),
            models_dir: root.join("models"),
            ocr_dir: root.join("models/ocr"),
            inpaint: root.join("models/lama.onnx"),
            inpaint_kind: InpaintKind::Ogkalu,
            inpaint_mode: InpaintMode::Whole,
            warm_up: false,
            inpaint_fallback: None,
            dialogue_font: root.join("fonts/a.ttf"),
            sfx_font: root.join("fonts/b.ttf"),
            translate: Some(TranslateConfig {
                lang: "ja".into(),
                settings: sumi_translate::TranslateSettings::local(root.join("models")),
            }),
        }
    }

    fn route_to_endpoint(c: &mut EngineConfig) {
        let s = &mut c.translate.as_mut().unwrap().settings;
        s.profiles.insert(
            "ep".into(),
            sumi_translate::OpenAiSettings {
                api_key: Some("k".into()),
                model: Some("m".into()),
                ..Default::default()
            },
        );
        s.routes = sumi_translate::Routes::all(sumi_translate::Target::Profile("ep".into()));
    }

    #[test]
    fn every_identity_input_changes_the_version() {
        let root = tmpdir("inputs");
        let cfg = setup(&root);
        let base = compute(&cfg, None).version;
        assert_eq!(compute(&cfg, None).version, base, "deterministic");
        assert!(
            base.starts_with(&format!("{} ", crate::product())),
            "{base}"
        );
        assert!(base.starts_with("sumi "), "{base}");

        // model file contents (same path, same size: content hash, not path/size)
        for f in [
            "models/layout-highres/main.onnx",
            "models/layout-highres/head.onnx",
            "models/ocr/vocab.json",
            "models/lama.onnx",
            "models/fume-translate/int8/encoder.int8.onnx",
            ORT,
            "fonts/a.ttf",
        ] {
            let p = root.join(f);
            let old = fs::read(&p).unwrap();
            let mut new = old.clone();
            new[0] ^= 0x55;
            fs::write(&p, &new).unwrap();
            assert_ne!(compute(&cfg, None).version, base, "{f} content");
            fs::write(&p, &old).unwrap();
            assert_eq!(compute(&cfg, None).version, base, "{f} restored");
        }
        // a new file in a model dir; .cache contents do not count
        write(&root.join("models/ocr/extra.json"), b"x");
        assert_ne!(compute(&cfg, None).version, base, "new ocr file");
        fs::remove_file(root.join("models/ocr/extra.json")).unwrap();
        write(&root.join("models/ocr/.cache/meta"), b"changed");
        assert_eq!(compute(&cfg, None).version, base, ".cache ignored");

        type Variant = (&'static str, Box<dyn Fn(&mut EngineConfig)>);
        let variants: Vec<Variant> = vec![
            ("cpu", Box::new(|c| c.gpu = false)),
            (
                "inpaint mode",
                Box::new(|c| c.inpaint_mode = InpaintMode::Buckets),
            ),
            (
                "inpaint kind",
                Box::new(|c| c.inpaint_kind = InpaintKind::Liiesl),
            ),
            (
                "fallback",
                Box::new(|c| c.inpaint_fallback = Some(c.inpaint.clone())),
            ),
            ("no translate", Box::new(|c| c.translate = None)),
            (
                "zh routes to opus",
                Box::new(|c| c.translate.as_mut().unwrap().lang = "zh".into()),
            ),
            ("endpoint route", Box::new(route_to_endpoint)),
        ];
        for (name, f) in &variants {
            let mut c = cfg.clone();
            f(&mut c);
            assert_ne!(compute(&c, None).version, base, "{name}");
        }
        // remote model name and endpoint
        let mut a = cfg.clone();
        route_to_endpoint(&mut a);
        let va = compute(&a, None).version;
        let ep = |c: &mut EngineConfig| {
            c.translate
                .as_mut()
                .unwrap()
                .settings
                .profiles
                .get_mut("ep")
                .unwrap()
                .clone()
        };
        let mut b = a.clone();
        let mut p = ep(&mut b);
        p.model = Some("other-model".into());
        b.translate
            .as_mut()
            .unwrap()
            .settings
            .profiles
            .insert("ep".into(), p);
        assert_ne!(compute(&b, None).version, va, "endpoint model");
        let mut b = a.clone();
        let mut p = ep(&mut b);
        p.base_url = "http://localhost:1/v1".into();
        b.translate
            .as_mut()
            .unwrap()
            .settings
            .profiles
            .insert("ep".into(), p);
        assert_ne!(compute(&b, None).version, va, "endpoint url");
        let mut b = a.clone();
        let mut p = ep(&mut b);
        p.api_key = Some("another key".into());
        b.translate
            .as_mut()
            .unwrap()
            .settings
            .profiles
            .insert("ep".into(), p);
        assert_eq!(compute(&b, None).version, va, "the key is not identity");
        // reasoning mode and image acceptance (D43)
        let mut b = a.clone();
        let mut p = ep(&mut b);
        p.caps.reasoning.supported = sumi_translate::Known::yes(sumi_translate::CapSource::Preset);
        b.translate
            .as_mut()
            .unwrap()
            .settings
            .profiles
            .insert("ep".into(), p.clone());
        let vr = compute(&b, None).version;
        assert_ne!(vr, va, "reasoning control known");
        p.reasoning = sumi_translate::ReasoningPref::Provider;
        b.translate
            .as_mut()
            .unwrap()
            .settings
            .profiles
            .insert("ep".into(), p.clone());
        assert_ne!(compute(&b, None).version, vr, "reasoning setting");
        p.caps.vision = sumi_translate::Known::yes(sumi_translate::CapSource::Override);
        b.translate
            .as_mut()
            .unwrap()
            .settings
            .profiles
            .insert("ep".into(), p);
        assert_ne!(compute(&b, None).version, va, "images accepted");
        // auto reaches zh too: routing zh elsewhere changes the identity
        let mut c = cfg.clone();
        c.translate.as_mut().unwrap().lang = "auto".into();
        let vc = compute(&c, None).version;
        route_to_endpoint(&mut c);
        assert_ne!(compute(&c, None).version, vc, "auto routes");
        // opus model files matter only when routed to opus
        let mut z = cfg.clone();
        z.translate.as_mut().unwrap().lang = "zh".into();
        let vz = compute(&z, None).version;
        write(&root.join("models/opus-zh-en/onnx/model.onnx"), b"opus2");
        assert_ne!(compute(&z, None).version, vz, "opus model");
        assert_eq!(
            compute(&cfg, None).version,
            base,
            "fume config ignores opus files"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn build_identity_is_part_of_the_manifest() {
        let root = tmpdir("build");
        let cfg = setup(&root);
        let id = compute(&cfg, None);
        assert_eq!(id.manifest["build"], BUILD);
        assert!(BUILD.contains(env!("CARGO_PKG_VERSION")));
        assert_eq!(env!("SUMI_SRC_DIGEST").len(), 64);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cache_is_used_and_invalidated_by_size_or_mtime() {
        let root = tmpdir("cache");
        let cfg = setup(&root);
        let cache = root.join("data");
        fs::create_dir_all(&cache).unwrap();
        let cold = compute(&cfg, Some(&cache));
        assert!(cache.join(CACHE_FILE).is_file());
        assert_eq!(
            compute(&cfg, Some(&cache)).version,
            cold.version,
            "warm == cold"
        );

        // poison the cached digest: a matching stat must be trusted (proves the cache is read)
        let p = cache.join(CACHE_FILE);
        let mut c: Cache = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
        let lama = key_of(&root.join("models/lama.onnx"));
        c.files.get_mut(&lama).unwrap().sha256 = "poisoned".into();
        fs::write(&p, serde_json::to_vec(&c).unwrap()).unwrap();
        let warm = compute(&cfg, Some(&cache));
        assert_eq!(warm.manifest["inpaint"], "poisoned");

        // a content change (different size) re-hashes and repairs the entry
        write(&root.join("models/lama.onnx"), b"lama-v2");
        let changed = compute(&cfg, Some(&cache));
        assert_ne!(changed.manifest["inpaint"], "poisoned");
        assert_ne!(changed.version, cold.version);
        assert_eq!(
            changed.version,
            compute(&cfg, None).version,
            "cache == no cache"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_files_are_recorded_not_fatal() {
        let root = tmpdir("missing");
        let mut cfg = setup(&root);
        cfg.inpaint = root.join("nope.onnx");
        let id = compute(&cfg, None);
        assert_eq!(id.manifest["inpaint"], "missing");
        let _ = fs::remove_dir_all(&root);
    }
}
