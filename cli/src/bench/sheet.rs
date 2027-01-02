//! `sumi bench sheet RUN...`: per page and stage one JPEG with a column per run (same scale,
//! long side 1400 px, labelled header in the run's colour), a zoom row of labelled regions at
//! 2x, detection grids (`--grid` pages per row, fixed class legend) and index.html grouped by tag.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use image::imageops::{self, FilterType};
use image::{Rgb, RgbImage};
use serde_json::{Value, json};

use super::draw::{self, BUBBLE, ERASED, FREE, PANEL, RUNS, SFX, TEXT};
use super::label::{self, Label};
use super::metrics::{self as m, Rect};
use super::score::{Blk, CHANGED, blocks, images};
use super::{BENCH_DIR, SheetArgs, groups, read_json, read_pages, run_dir};
use crate::agent;

/// Long side of one column.
pub const COLUMN: u32 = 1400;
const HEADER: u32 = 40;
const GRID_CELL: u32 = 640;
const WHITE: [u8; 3] = [255, 255, 255];
const BLACK: [u8; 3] = [0, 0, 0];

struct RunView {
    name: String,
    dir: PathBuf,
    recs: HashMap<String, Value>,
}

/// One page of one run: (original, plate, final, blocks).
type PageData = (RgbImage, RgbImage, RgbImage, Vec<Blk>);

fn scale_to(img: &RgbImage, long: u32) -> (RgbImage, f64) {
    let (w, h) = img.dimensions();
    let s = long as f64 / w.max(h).max(1) as f64;
    let nw = ((w as f64 * s).round() as u32).max(1);
    let nh = ((h as f64 * s).round() as u32).max(1);
    (imageops::resize(img, nw, nh, FilterType::Triangle), s)
}

fn sc(r: Rect, s: f64) -> [i64; 4] {
    [
        (r[0] as f64 * s) as i64,
        (r[1] as f64 * s) as i64,
        (r[2] as f64 * s).ceil() as i64,
        (r[3] as f64 * s).ceil() as i64,
    ]
}

/// The boxes stage: engine blocks (solid, class colour, index) and label boxes (dashed).
fn boxes_layer(orig: &RgbImage, bl: &[Blk], label: Option<&Label>, long: u32) -> RgbImage {
    let (mut img, s) = scale_to(orig, long);
    let t = (long / 500).max(2) as i64;
    if let Some(l) = label {
        for b in &l.boxes {
            let c = draw::class_colour(&b.class);
            draw::outline(&mut img, sc(b.rect, s), (t - 1).max(1), c, true);
        }
    }
    for (i, b) in bl.iter().enumerate() {
        let r = sc(b.rect, s);
        let c = draw::class_colour(&b.kind);
        draw::outline(&mut img, r, t, c, false);
        draw::label(
            &mut img,
            r[0],
            (r[1] - 14).max(0),
            &i.to_string(),
            1,
            WHITE,
            c,
        );
    }
    img
}

/// The masks stage: erased pixels (original vs plate) tinted red.
fn mask_layer(orig: &RgbImage, plate: &RgbImage, long: u32) -> RgbImage {
    let mut o = orig.clone();
    let mask = m::changed_mask(orig, plate, CHANGED);
    draw::tint(&mut o, &mask, ERASED, 0.55);
    scale_to(&o, long).0
}

/// Columns side by side under a coloured header each; `None` = the run lacks this page.
fn columns(cols: &[(String, Option<RgbImage>)]) -> RgbImage {
    let h = cols
        .iter()
        .filter_map(|c| c.1.as_ref().map(RgbImage::height))
        .max()
        .unwrap_or(200);
    let ws: Vec<u32> = cols
        .iter()
        .map(|c| c.1.as_ref().map_or(600, RgbImage::width).max(300))
        .collect();
    let gap = 12u32;
    let total_w = ws.iter().sum::<u32>() + gap * (cols.len().max(1) as u32 - 1);
    let mut out = RgbImage::from_pixel(total_w, h + HEADER, Rgb([235, 235, 235]));
    let mut x = 0i64;
    for (i, (name, img)) in cols.iter().enumerate() {
        draw::fill(
            &mut out,
            [x, 0, ws[i] as i64, HEADER as i64],
            RUNS[i % RUNS.len()],
        );
        draw::text(&mut out, x + 8, 8, name, 3, WHITE);
        match img {
            Some(im) => imageops::overlay(&mut out, im, x, HEADER as i64),
            None => {
                draw::text(
                    &mut out,
                    x + 20,
                    HEADER as i64 + 40,
                    "MISSING OR FAILED",
                    3,
                    [180, 0, 0],
                );
            }
        }
        x += (ws[i] + gap) as i64;
    }
    out
}

fn save_jpg(img: &RgbImage, p: &Path) -> Result<()> {
    let f = std::fs::File::create(p).with_context(|| format!("creating {}", p.display()))?;
    let mut w = std::io::BufWriter::new(f);
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut w, 85)
        .encode_image(img)
        .with_context(|| format!("writing {}", p.display()))
}

fn legend(img: &mut RgbImage, y: i64) {
    let mut x = 8;
    for (name, c) in [
        ("BUBBLE", BUBBLE),
        ("TEXT", TEXT),
        ("FREE TEXT", FREE),
        ("SFX", SFX),
        ("PANEL", PANEL),
        ("DASHED = LABEL", BLACK),
    ] {
        draw::fill(img, [x, y + 4, 18, 18], c);
        x = draw::text(img, x + 24, y + 6, name, 2, BLACK) + 18;
    }
}

fn with_legend(sheet: RgbImage) -> RgbImage {
    let mut out = RgbImage::from_pixel(sheet.width(), sheet.height() + 30, Rgb(WHITE));
    imageops::overlay(&mut out, &sheet, 0, 30);
    legend(&mut out, 0);
    out
}

/// Zoom rows: each labelled text box (reading order, at most 6) cropped from every run's final
/// image at 2x (bounded to 700 px), one row per box.
fn zoom(finals: &[(String, Option<&RgbImage>)], l: &Label) -> Option<RgbImage> {
    let mut boxes = l.truth();
    boxes.sort_by_key(|b| b.order);
    boxes.truncate(6);
    let mut rows = Vec::new();
    for b in boxes {
        let cols: Vec<(String, Option<RgbImage>)> = finals
            .iter()
            .map(|(n, img)| {
                let crop = img.map(|im| {
                    let (x0, y0, x1, y1) =
                        m::clip(m::grow(b.rect, 0.2, 8), im.width(), im.height());
                    let (cw, ch) = ((x1 - x0).max(1) as u32, (y1 - y0).max(1) as u32);
                    let c = imageops::crop_imm(im, x0 as u32, y0 as u32, cw, ch).to_image();
                    let f = 2.0f64.min(700.0 / cw.max(ch) as f64).max(0.5);
                    let (nw, nh) = (
                        ((cw as f64 * f) as u32).max(1),
                        ((ch as f64 * f) as u32).max(1),
                    );
                    imageops::resize(&c, nw, nh, FilterType::Triangle)
                });
                (format!("{n} #{}", b.order), crop)
            })
            .collect();
        rows.push(columns(&cols));
    }
    let w = rows.iter().map(RgbImage::width).max()?;
    let h: u32 = rows.iter().map(|r| r.height() + 8).sum();
    let mut out = RgbImage::from_pixel(w, h, Rgb([250, 250, 250]));
    let mut y = 0i64;
    for r in rows {
        imageops::overlay(&mut out, &r, 0, y);
        y += r.height() as i64 + 8;
    }
    Some(out)
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn load_views(runs: &[String]) -> Result<Vec<RunView>> {
    let mut views = Vec::new();
    for r in runs {
        let dir = run_dir(r)?;
        let name = read_json(&dir.join("run.json"))?["name"]
            .as_str()
            .map_or_else(|| r.clone(), str::to_string);
        let recs = read_pages(&dir)?
            .into_iter()
            .filter_map(|v| v["id"].as_str().map(str::to_string).map(|i| (i, v)))
            .collect();
        views.push(RunView { name, dir, recs });
    }
    Ok(views)
}

pub fn run(a: &SheetArgs) -> Result<()> {
    let views = load_views(&a.runs)?;
    let out = a.out.clone().unwrap_or_else(|| {
        if views.len() == 1 {
            views[0].dir.join("sheets")
        } else {
            let n: Vec<&str> = views.iter().map(|v| v.name.as_str()).collect();
            Path::new(BENCH_DIR).join("sheets").join(n.join("_vs_"))
        }
    });
    std::fs::create_dir_all(&out).with_context(|| format!("creating {}", out.display()))?;
    let labels = label::load(&label::labels_dir(a.labels.as_deref()), true)?;

    // pages: the first run's order, filtered
    let first = read_pages(&views[0].dir)?;
    let pages: Vec<&Value> = first
        .iter()
        .filter(|r| {
            a.tags.is_empty()
                || r["tags"]
                    .as_array()
                    .is_some_and(|t| t.iter().any(|x| a.tags.iter().any(|w| x == w.as_str())))
        })
        .filter(|r| a.ids.is_empty() || a.ids.iter().any(|i| r["id"] == i.as_str()))
        .collect();
    if pages.is_empty() {
        return Err(agent::usage(
            "no page of the first run matches --tags / --ids",
        ));
    }

    let mut written: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut grid_cells: Vec<(String, RgbImage)> = Vec::new();
    for rec in &pages {
        let id = rec["id"].as_str().unwrap_or_default().to_string();
        let label = labels.get(&id);
        let data: Vec<Option<PageData>> = views
            .iter()
            .map(|v| {
                let r = v.recs.get(&id).filter(|r| r["ok"] == true)?;
                let (o, p, f) = images(&v.dir, r).ok()?;
                let b = blocks(&v.dir, &id).ok()?;
                Some((o, p, f, b))
            })
            .collect();
        let mut files = Vec::new();
        for stage in &a.stage {
            let cols: Vec<(String, Option<RgbImage>)> = views
                .iter()
                .zip(&data)
                .map(|(v, d)| {
                    let img = d.as_ref().map(|(o, p, f, b)| match stage.as_str() {
                        "boxes" => boxes_layer(o, b, label, COLUMN),
                        "masks" => mask_layer(o, p, COLUMN),
                        "plate" => scale_to(p, COLUMN).0,
                        _ => scale_to(f, COLUMN).0,
                    });
                    (format!("{} {stage}", v.name), img)
                })
                .collect();
            let mut sheet = columns(&cols);
            if stage == "boxes" {
                sheet = with_legend(sheet);
            }
            let name = format!("{id}-{stage}.jpg");
            save_jpg(&sheet, &out.join(&name))?;
            files.push(name);
        }
        if let Some(l) = label {
            let finals: Vec<(String, Option<&RgbImage>)> = views
                .iter()
                .zip(&data)
                .map(|(v, d)| (v.name.clone(), d.as_ref().map(|x| &x.2)))
                .collect();
            if let Some(z) = zoom(&finals, l) {
                let name = format!("{id}-zoom.jpg");
                save_jpg(&z, &out.join(&name))?;
                files.push(name);
            }
        }
        if let Some(Some((o, _, _, b))) = data.first() {
            grid_cells.push((id.clone(), boxes_layer(o, b, label, GRID_CELL)));
        }
        if a.json {
            agent::emit(&json!({ "event": "sheet", "id": id, "files": files }));
        }
        written.insert(id, files);
    }

    // detection grids of the first run: `grid` per row, 3 rows per image
    let per_row = a.grid.max(1);
    let mut grids = Vec::new();
    for (gi, chunk) in grid_cells.chunks(per_row * 3).enumerate() {
        let cw = GRID_CELL + 10;
        let rows = chunk.len().div_ceil(per_row) as u32;
        let mut g = RgbImage::from_pixel(
            cw * per_row as u32,
            30 + rows * (GRID_CELL + 30),
            Rgb(WHITE),
        );
        legend(&mut g, 0);
        for (i, (id, cell)) in chunk.iter().enumerate() {
            let x = (i % per_row) as i64 * cw as i64;
            let y = 30 + (i / per_row) as i64 * (GRID_CELL + 30) as i64;
            draw::text(&mut g, x + 4, y + 4, id, 2, BLACK);
            imageops::overlay(&mut g, cell, x, y + 24);
        }
        let name = format!("grid-{gi:02}.jpg");
        save_jpg(&g, &out.join(&name))?;
        grids.push(name);
    }

    // index.html grouped by tag, with the per-tag metrics of the first two runs
    let scores: Vec<Option<Value>> = views
        .iter()
        .take(2)
        .map(|v| read_json(&v.dir.join("score.json")).ok())
        .collect();
    let mut by_tag: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for rec in &pages {
        let id = rec["id"].as_str().unwrap_or_default().to_string();
        for g in groups(rec) {
            by_tag.entry(g).or_default().push(id.clone());
        }
    }
    let names: Vec<&str> = views.iter().map(|v| v.name.as_str()).collect();
    let mut html = String::from(
        "<!doctype html><meta charset=utf-8><title>sumi bench sheets</title>\
         <style>body{font:13px sans-serif}td,th{padding:2px 6px;border-bottom:1px solid #ddd}\
         .w{color:#b00}.b{color:#070}</style>",
    );
    let _ = write!(
        html,
        "<h1>{}</h1><p>detection grids: ",
        esc(&names.join(" vs "))
    );
    for g in &grids {
        let _ = write!(html, "<a href='{g}'>{g}</a> ");
    }
    html.push_str("</p><p>tags: ");
    for tag in by_tag.keys() {
        let _ = write!(html, "<a href='#{0}'>{0}</a> ", esc(tag));
    }
    html.push_str("</p>");
    for (tag, ids) in &by_tag {
        let _ = write!(html, "<h2 id='{0}'>{0} ({1})</h2>", esc(tag), ids.len());
        if let Some(Some(sa)) = scores.first() {
            let sb = scores.get(1).and_then(Option::as_ref);
            html.push_str("<table><tr><th>metric</th>");
            for n in names.iter().take(if sb.is_some() { 2 } else { 1 }) {
                let _ = write!(html, "<th>{}</th>", esc(n));
            }
            html.push_str("</tr>");
            if let Some(ga) = sa["groups"][tag].as_object() {
                for (k, va) in ga {
                    let vb = sb.map(|s| s["groups"][tag][k].as_f64());
                    let cls = match vb.map(|b| super::diff::compare(tag, k, va.as_f64(), b).verdict)
                    {
                        Some("worse") => "w",
                        Some("better") => "b",
                        _ => "",
                    };
                    let _ = write!(html, "<tr class='{cls}'><td>{}</td><td>{va}</td>", esc(k));
                    if let Some(b) = vb {
                        let _ =
                            write!(html, "<td>{}</td>", b.map_or("-".into(), |x| x.to_string()));
                    }
                    html.push_str("</tr>");
                }
            }
            html.push_str("</table>");
        }
        html.push_str("<ul>");
        for id in ids {
            let _ = write!(html, "<li>{}: ", esc(id));
            for f in written.get(id).into_iter().flatten() {
                let _ = write!(html, "<a href='{f}'>{f}</a> ");
            }
            html.push_str("</li>");
        }
        html.push_str("</ul>");
    }
    std::fs::write(out.join("index.html"), html)?;

    let n: usize = written.values().map(Vec::len).sum();
    if a.json {
        agent::emit(&json!({
            "done": true, "out": out.display().to_string(), "pages": written.len(),
            "sheets": n, "grids": grids, "index": out.join("index.html").display().to_string(),
        }));
    } else {
        println!(
            "{} pages, {n} sheets, {} grids -> {}",
            written.len(),
            grids.len(),
            out.join("index.html").display()
        );
    }
    Ok(())
}
