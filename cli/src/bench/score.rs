//! `sumi bench score RUN`: objective metrics from a run's files (original, clean plate, final,
//! page metadata) and the labels, per page and aggregated overall and per group (tag, lang:XX,
//! split:XX). Writes RUN/score.json; `sumi bench diff` compares two of them.
//!
//! Lettering is measured from pixels (the engine API exposes neither font sizes nor bubble
//! masks): ink = final differs from the plate; a block's lettered line heights are the ink row
//! runs in its lettering region ([`lettering_region`]); overflow = ink outside every region.
//! Upper-case lettering makes a run close to the cap height.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result};
use image::RgbImage;
use serde_json::{Map, Value, json};

use super::label::{self, Label, class_of_kind, rect_of};
use super::metrics::{self as m, Det, Rect};
use super::{ScoreArgs, groups, read_json, read_pages, round4, run_dir, write_json};
use crate::agent;

/// Lettered cap height under this is micro-text (P1c).
pub const MICRO_PX: u32 = 10;
/// Channel-sum difference that counts as a changed pixel.
pub const CHANGED: u32 = 60;
const STAGES: [&str; 8] = [
    "detect",
    "ocr",
    "translate",
    "inpaint",
    "letter",
    "sfx",
    "post",
    "total",
];

/// Raw counts of one page; groups add them up.
#[derive(Debug, Default, Clone)]
pub struct Agg {
    pub pages: usize,
    pub failed: usize,
    pub blocks: usize,
    pub translated: usize,
    pub untranslated: usize,
    pub neg_pages: usize,
    pub neg_translated: usize,
    pub neg_mad: Vec<f64>,
    pub lettered: usize,
    pub line_px: Vec<f64>,
    pub fit: Vec<f64>,
    pub micro: usize,
    pub no_ink: usize,
    pub ink_px: u64,
    pub overflow_px: u64,
    pub dark: u64,
    pub residue: u64,
    pub erased_px: u64,
    pub over_erased_px: u64,
    pub labelled: usize,
    pub det: Det,
    pub det_class: BTreeMap<String, Det>,
    pub ocr_edits: usize,
    pub ocr_chars: usize,
    pub agree_edits: usize,
    pub agree_chars: usize,
    pub timings: BTreeMap<String, Vec<f64>>,
}

impl Agg {
    pub fn add(&mut self, o: &Agg) {
        self.pages += o.pages;
        self.failed += o.failed;
        self.blocks += o.blocks;
        self.translated += o.translated;
        self.untranslated += o.untranslated;
        self.neg_pages += o.neg_pages;
        self.neg_translated += o.neg_translated;
        self.neg_mad.extend(&o.neg_mad);
        self.lettered += o.lettered;
        self.line_px.extend(&o.line_px);
        self.fit.extend(&o.fit);
        self.micro += o.micro;
        self.no_ink += o.no_ink;
        self.ink_px += o.ink_px;
        self.overflow_px += o.overflow_px;
        self.dark += o.dark;
        self.residue += o.residue;
        self.erased_px += o.erased_px;
        self.over_erased_px += o.over_erased_px;
        self.labelled += o.labelled;
        self.det.add(&o.det);
        for (k, d) in &o.det_class {
            self.det_class.entry(k.clone()).or_default().add(d);
        }
        self.ocr_edits += o.ocr_edits;
        self.ocr_chars += o.ocr_chars;
        self.agree_edits += o.agree_edits;
        self.agree_chars += o.agree_chars;
        for (k, v) in &o.timings {
            self.timings.entry(k.clone()).or_default().extend(v);
        }
    }

    /// Flat metric map (None = not measurable for this group).
    pub fn metrics(&self) -> BTreeMap<String, Option<f64>> {
        let ratio = |a: f64, b: f64| (b > 0.0).then_some(a / b);
        let mut o: BTreeMap<String, Option<f64>> = BTreeMap::new();
        let mut put = |k: &str, v: Option<f64>| {
            o.insert(k.to_string(), v.map(round4));
        };
        put("pages", Some(self.pages as f64));
        put("failed", Some(self.failed as f64));
        put("blocks", Some(self.blocks as f64));
        put("untranslated", Some(self.untranslated as f64));
        put(
            "untranslated_rate",
            ratio(
                self.untranslated as f64,
                (self.translated + self.untranslated) as f64,
            ),
        );
        if self.neg_pages > 0 {
            put("neg.translated_blocks", Some(self.neg_translated as f64));
            put("neg.mean_abs_diff", m::mean(&self.neg_mad));
        }
        if self.lettered > 0 {
            put("letter.min_line_px_p10", m::percentile(&self.line_px, 10.0));
            put("letter.min_line_px_p50", m::percentile(&self.line_px, 50.0));
            put("letter.fit_p10", m::percentile(&self.fit, 10.0));
            put("letter.fit_p50", m::percentile(&self.fit, 50.0));
            put("letter.micro_blocks", Some(self.micro as f64));
            put("letter.no_ink_blocks", Some(self.no_ink as f64));
            put(
                "letter.overflow_share",
                ratio(self.overflow_px as f64, self.ink_px as f64),
            );
            put(
                "erase.residue_share",
                ratio(self.residue as f64, self.dark as f64),
            );
        }
        if self.labelled > 0 {
            put("labels.pages", Some(self.labelled as f64));
            put("det.precision", self.det.precision());
            put("det.recall", self.det.recall());
            put("det.f1", self.det.f1());
            put("det.merges", Some(self.det.merges as f64));
            put("det.splits", Some(self.det.splits as f64));
            for (c, d) in &self.det_class {
                put(&format!("det.{c}.recall"), d.recall());
                put(&format!("det.{c}.f1"), d.f1());
            }
            put(
                "ocr.cer",
                ratio(self.ocr_edits as f64, self.ocr_chars as f64),
            );
            put(
                "erase.over_share",
                ratio(self.over_erased_px as f64, self.erased_px as f64),
            );
        }
        if self.agree_chars > 0 {
            put(
                "ocr.disagreement",
                ratio(self.agree_edits as f64, self.agree_chars as f64),
            );
        }
        for (k, v) in &self.timings {
            put(&format!("perf.{k}_ms_p50"), m::percentile(v, 50.0));
            put(&format!("perf.{k}_ms_p90"), m::percentile(v, 90.0));
        }
        o
    }
}

/// An engine block from a run's page metadata.
#[derive(Debug, Clone)]
pub struct Blk {
    pub kind: String,
    pub rect: Rect,
    pub text: String,
    pub translation: String,
}

pub fn blocks(run: &Path, id: &str) -> Result<Vec<Blk>> {
    let meta = read_json(&run.join("pages").join(format!("{id}.json")))?;
    Ok(meta["blocks"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|b| Blk {
                    kind: b["kind"].as_str().unwrap_or_default().to_string(),
                    rect: rect_of(&b["rect"]),
                    text: b["text"].as_str().unwrap_or_default().to_string(),
                    translation: b["translation"].as_str().unwrap_or_default().to_string(),
                })
                .collect()
        })
        .unwrap_or_default())
}

pub fn load_rgb(p: &Path) -> Result<RgbImage> {
    Ok(image::open(p)
        .with_context(|| format!("opening {}", p.display()))?
        .to_rgb8())
}

/// (original, plate, final) of a page.
pub fn images(run: &Path, rec: &Value) -> Result<(RgbImage, RgbImage, RgbImage)> {
    let id = rec["id"].as_str().unwrap_or_default();
    let orig = load_rgb(&run.join(rec["input"].as_str().unwrap_or_default()))?;
    let pages = run.join("pages");
    let plate = load_rgb(&pages.join(format!("{id}-03-clean.png")))?;
    let fin = load_rgb(&pages.join(format!("{id}-translated.png")))?;
    anyhow::ensure!(
        orig.dimensions() == plate.dimensions() && orig.dimensions() == fin.dimensions(),
        "{id}: original, plate and final differ in size"
    );
    Ok((orig, plate, fin))
}

fn fill_rect(mask: &mut [bool], w: u32, h: u32, r: Rect) {
    let (x0, y0, x1, y1) = m::clip(r, w, h);
    for y in y0..y1 {
        mask[y * w as usize + x0..y * w as usize + x1].fill(true);
    }
}

/// Where a block's lettering may land: a square centred on its rect with side 1.1x the long
/// side. The engine letters into the whole bubble or caption box, which for a vertical source
/// column is much wider than the column's rect (seen on maxed_out_p02).
pub fn lettering_region(r: Rect) -> Rect {
    let side = (r[2].max(r[3]) as f64 * 1.1) as i32 + 12;
    let (cx, cy) = (r[0] + r[2] / 2, r[1] + r[3] / 2);
    [cx - side / 2, cy - side / 2, side, side]
}

fn no_ws(s: &str) -> Vec<char> {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

/// Score one page of a run.
pub fn page(
    run: &Path,
    rec: &Value,
    label: Option<&Label>,
    vs: Option<&[Blk]>,
) -> Result<(Agg, Value)> {
    let mut a = Agg {
        pages: 1,
        ..Default::default()
    };
    if rec["ok"] != true {
        a.failed = 1;
        return Ok((a, json!({ "failed": true })));
    }
    let id = rec["id"].as_str().unwrap_or_default();
    for s in STAGES {
        if let Some(v) = rec["timings_ms"][s].as_f64() {
            a.timings.insert(s.to_string(), vec![v]);
        }
    }
    let bl = blocks(run, id)?;
    let (orig, plate, fin) = images(run, rec)?;
    let (w, h) = orig.dimensions();
    a.blocks = bl.len();
    a.translated = rec["translated"].as_u64().unwrap_or(0) as usize;
    // a negative page's text must stay untranslated: not a miss
    if rec["split"] != "negative" {
        a.untranslated = rec["untranslated"].as_u64().unwrap_or(0) as usize;
    }

    if rec["split"] == "negative" {
        a.neg_pages = 1;
        a.neg_translated = a.translated;
        a.neg_mad.push(m::mean_abs_diff(&orig, &fin));
    }

    // lettering + residue over the translated blocks
    let ink = m::changed_mask(&plate, &fin, CHANGED);
    let mut inside = vec![false; ink.len()];
    let mut min_lines = Vec::new();
    for b in bl.iter().filter(|b| !b.translation.trim().is_empty()) {
        let g = lettering_region(b.rect);
        fill_rect(&mut inside, w, h, g);
        if b.kind == "sfx" {
            continue;
        }
        a.lettered += 1;
        match m::line_heights(&ink, w, h, g).iter().min() {
            Some(&px) => {
                a.line_px.push(px as f64);
                let short = b.rect[2].min(b.rect[3]).max(1) as f64;
                a.fit.push(px as f64 / short);
                if px < MICRO_PX {
                    a.micro += 1;
                }
                min_lines.push(px);
            }
            None => a.no_ink += 1,
        }
        let (dark, left) = m::residue(&orig, &plate, b.rect);
        a.dark += dark as u64;
        a.residue += left as u64;
    }
    if a.lettered > 0 {
        for (i, on) in ink.iter().enumerate() {
            if *on {
                a.ink_px += 1;
                if !inside[i] {
                    a.overflow_px += 1;
                }
            }
        }
    }

    // labels: detection, OCR, over-erase
    let mut page_det = Value::Null;
    if let Some(l) = label {
        a.labelled = 1;
        let keep = l.keep();
        let preds: Vec<&Blk> = bl
            .iter()
            .filter(|b| !keep.iter().any(|k| m::ioa(b.rect, *k) >= 0.5))
            .collect();
        let truth = l.truth();
        let pr: Vec<Rect> = preds.iter().map(|b| b.rect).collect();
        let tr: Vec<Rect> = truth.iter().map(|t| t.rect).collect();
        a.det = m::detection(&pr, &tr);
        for c in ["text", "free_text", "sfx"] {
            let p: Vec<Rect> = preds
                .iter()
                .filter(|b| class_of_kind(&b.kind) == c)
                .map(|b| b.rect)
                .collect();
            let t: Vec<Rect> = truth
                .iter()
                .filter(|t| t.class == c)
                .map(|t| t.rect)
                .collect();
            if !p.is_empty() || !t.is_empty() {
                a.det_class.insert(c.to_string(), m::detection(&p, &t));
            }
        }
        for (pi, ti) in m::match_greedy(&pr, &tr, 0.5) {
            let r = no_ws(&truth[ti].transcript);
            if r.is_empty() || truth[ti].class == "sfx" {
                continue;
            }
            a.ocr_edits += m::levenshtein(&no_ws(&preds[pi].text), &r);
            a.ocr_chars += r.len();
        }
        let erased = m::changed_mask(&orig, &plate, CHANGED);
        let mut ok = vec![false; erased.len()];
        for b in l
            .boxes
            .iter()
            .filter(|b| label::is_text_class(&b.class) && b.translate)
        {
            fill_rect(&mut ok, w, h, m::grow(b.rect, 0.15, 4));
        }
        for (i, e) in erased.iter().enumerate() {
            if *e {
                a.erased_px += 1;
                if !ok[i] {
                    a.over_erased_px += 1;
                }
            }
        }
        page_det = json!({ "tp": a.det.tp, "fp": a.det.fp, "fn": a.det.fn_,
            "merges": a.det.merges, "splits": a.det.splits });
    }

    // agreement with a second run on matched boxes (label-free OCR check)
    if let Some(other) = vs {
        let pa: Vec<Rect> = bl.iter().map(|b| b.rect).collect();
        let pb: Vec<Rect> = other.iter().map(|b| b.rect).collect();
        for (i, j) in m::match_greedy(&pa, &pb, 0.5) {
            let r = no_ws(&other[j].text);
            if bl[i].kind == "sfx" || r.is_empty() {
                continue;
            }
            a.agree_edits += m::levenshtein(&no_ws(&bl[i].text), &r);
            a.agree_chars += r.len();
        }
    }

    let detail = json!({
        "blocks": a.blocks,
        "untranslated": a.untranslated,
        "min_line_px": min_lines.iter().min(),
        "micro_blocks": a.micro,
        "no_ink_blocks": a.no_ink,
        "overflow_px": a.overflow_px,
        "residue": [a.residue, a.dark],
        "neg_mean_abs_diff": a.neg_mad.first().map(|v| round4(*v)),
        "det": page_det,
    });
    Ok((a, detail))
}

fn to_json(mm: &BTreeMap<String, Option<f64>>) -> Value {
    Value::Object(
        mm.iter()
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect::<Map<String, Value>>(),
    )
}

pub fn run(a: &ScoreArgs) -> Result<()> {
    let run = run_dir(&a.run)?;
    let records = read_pages(&run)?;
    let labels = label::load(&label::labels_dir(a.labels.as_deref()), a.unreviewed)?;
    let vs_dir = a.vs.as_deref().map(run_dir).transpose()?;
    let vs_ok: HashMap<String, bool> = match &vs_dir {
        Some(d) => read_pages(d)?
            .iter()
            .map(|r| {
                (
                    r["id"].as_str().unwrap_or_default().to_string(),
                    r["ok"] == true,
                )
            })
            .collect(),
        None => HashMap::new(),
    };

    let mut overall = Agg::default();
    let mut by_group: BTreeMap<String, Agg> = BTreeMap::new();
    let mut pages = Map::new();
    for rec in &records {
        let id = rec["id"].as_str().unwrap_or_default().to_string();
        let other = match &vs_dir {
            Some(d) if vs_ok.get(&id) == Some(&true) => Some(blocks(d, &id)?),
            _ => None,
        };
        let (pa, detail) = page(&run, rec, labels.get(&id), other.as_deref())
            .with_context(|| format!("scoring {id}"))?;
        overall.add(&pa);
        for g in groups(rec) {
            by_group.entry(g).or_default().add(&pa);
        }
        if a.json {
            agent::emit(&json!({ "event": "page", "id": id, "score": detail }));
        }
        pages.insert(id, detail);
    }

    let mut out = json!({
        "version": 1,
        "run": run.display().to_string(),
        "vs": vs_dir.as_ref().map(|d| d.display().to_string()),
        "labels": labels.len(),
        "overall": to_json(&overall.metrics()),
        "groups": Value::Object(
            by_group.iter().map(|(k, g)| (k.clone(), to_json(&g.metrics()))).collect()
        ),
        "pages": pages,
    });
    if let (Some(profile), Some(vs)) = (&a.judge, &vs_dir) {
        out["judge"] = super::judge::run(a, profile, &run, vs, &records)?;
    }
    write_json(&run.join("score.json"), &out)?;
    if a.json {
        agent::emit(&json!({
            "done": true, "run": run.display().to_string(), "pages": records.len(),
            "failed": overall.failed, "metrics": out["overall"], "judge": out.get("judge"),
        }));
    } else {
        println!(
            "score {} ({} pages, {} labelled)",
            run.display(),
            records.len(),
            overall.labelled
        );
        for (k, v) in overall.metrics() {
            if let Some(v) = v {
                println!("  {k:<28} {v}");
            }
        }
        if let Some(j) = out.get("judge") {
            println!("  judge: {}", j["summary"]);
        }
    }
    Ok(())
}
