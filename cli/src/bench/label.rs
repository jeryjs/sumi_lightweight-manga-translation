//! Labels for the detection / OCR metrics: `labels/<id>.json` per page, pre-filled from a run
//! (`sumi bench label RUN`) and fixed by hand in `labels/labeller.html` (a local page: open the
//! image and the draft, edit boxes, save the JSON back over the draft). A label counts for
//! scoring only once a person set `reviewed: true` (or with `score --unreviewed`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::metrics::Rect;
use super::{BENCH_DIR, LabelArgs, read_json, read_pages, run_dir};
use crate::agent;

/// The label class an engine block kind corresponds to.
pub fn class_of_kind(kind: &str) -> &'static str {
    match kind {
        "caption" => "free_text",
        "sfx" => "sfx",
        _ => "text",
    }
}

pub fn is_text_class(c: &str) -> bool {
    matches!(c, "text" | "free_text" | "sfx")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelBox {
    /// [x, y, w, h] in page pixels
    pub rect: Rect,
    /// text | free_text | sfx | bubble | panel
    pub class: String,
    /// reading order (0 = first)
    #[serde(default)]
    pub order: u32,
    /// source text as printed (OCR reference)
    #[serde(default)]
    pub transcript: String,
    /// false for text that must stay untouched (logos, barcodes, watermarks, target language)
    #[serde(default = "yes")]
    pub translate: bool,
    /// optional reference English
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reference: String,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Label {
    pub id: String,
    /// [w, h] of the page
    pub size: [u32; 2],
    /// a person checked every box (drafts start false)
    #[serde(default)]
    pub reviewed: bool,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub boxes: Vec<LabelBox>,
}

impl Label {
    /// Scored truth: text-class boxes to translate.
    pub fn truth(&self) -> Vec<&LabelBox> {
        self.boxes
            .iter()
            .filter(|b| is_text_class(&b.class) && b.translate)
            .collect()
    }
    /// Text that must stay untouched: predictions on it are ignored, not false positives.
    pub fn keep(&self) -> Vec<Rect> {
        self.boxes
            .iter()
            .filter(|b| is_text_class(&b.class) && !b.translate)
            .map(|b| b.rect)
            .collect()
    }
}

pub fn labels_dir(p: Option<&Path>) -> PathBuf {
    p.map_or_else(|| Path::new(BENCH_DIR).join("labels"), Path::to_path_buf)
}

/// Labels in `dir` by page id (reviewed only unless `unreviewed`); unreadable files are errors.
pub fn load(dir: &Path, unreviewed: bool) -> Result<HashMap<String, Label>> {
    let mut out = HashMap::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Ok(out);
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) != Some("json") {
            continue;
        }
        let text = std::fs::read_to_string(&p)?;
        let l: Label =
            serde_json::from_str(&text).with_context(|| format!("label {}", p.display()))?;
        if l.reviewed || unreviewed {
            out.insert(l.id.clone(), l);
        }
    }
    Ok(out)
}

/// Spec subset: 2 pages per major tag + 2 negatives, manifest order, no page twice.
pub const PICK_TAGS: [&str; 12] = [
    "vertical",
    "horizontal",
    "colour",
    "webtoon",
    "sfx",
    "dense",
    "handwriting",
    "furigana",
    "logo",
    "dark",
    "low_res",
    "yonkoma",
];

pub fn pick(records: &[Value]) -> Vec<String> {
    let mut chosen: Vec<String> = Vec::new();
    let mut seen = BTreeSet::new();
    let has = |r: &Value, t: &str| {
        r["tags"]
            .as_array()
            .is_some_and(|a| a.iter().any(|x| x == t))
    };
    for tag in PICK_TAGS {
        let mut n = 0;
        for r in records
            .iter()
            .filter(|r| r["split"] == "main" && r["ok"] == true && has(r, tag))
        {
            let id = r["id"].as_str().unwrap_or_default().to_string();
            if n < 2 && seen.insert(id.clone()) {
                chosen.push(id);
                n += 1;
            }
        }
    }
    for r in records
        .iter()
        .filter(|r| r["split"] == "negative" && r["ok"] == true)
        .take(2)
    {
        let id = r["id"].as_str().unwrap_or_default().to_string();
        if seen.insert(id.clone()) {
            chosen.push(id);
        }
    }
    chosen
}

pub fn rect_of(v: &Value) -> Rect {
    let g = |i: usize| v[i].as_i64().unwrap_or(0) as i32;
    [g(0), g(1), g(2), g(3)]
}

/// A draft label from a run's page metadata (engine blocks as boxes, OCR text as transcript).
pub fn draft(run: &Path, run_name: &str, rec: &Value) -> Result<Label> {
    let id = rec["id"].as_str().unwrap_or_default().to_string();
    let meta = read_json(&run.join("pages").join(format!("{id}.json")))?;
    let size = [
        meta["size"][0].as_u64().unwrap_or(0) as u32,
        meta["size"][1].as_u64().unwrap_or(0) as u32,
    ];
    let boxes = meta["blocks"]
        .as_array()
        .map(|a| {
            a.iter()
                .enumerate()
                .map(|(i, b)| LabelBox {
                    rect: rect_of(&b["rect"]),
                    class: class_of_kind(b["kind"].as_str().unwrap_or("")).to_string(),
                    order: i as u32,
                    transcript: b["text"].as_str().unwrap_or_default().to_string(),
                    translate: true,
                    reference: String::new(),
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(Label {
        id,
        size,
        reviewed: false,
        source: format!("draft from bench run {run_name}"),
        boxes,
    })
}

pub fn run(a: &LabelArgs) -> Result<()> {
    let run = run_dir(&a.run)?;
    let run_name = run
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("run")
        .to_string();
    let records = read_pages(&run)?;
    let ids: Vec<String> = if a.pick {
        pick(&records)
    } else if !a.ids.is_empty() {
        a.ids.clone()
    } else {
        return Err(agent::usage("name the pages: --ids A,B or --pick"));
    };
    let by_id: BTreeMap<&str, &Value> = records
        .iter()
        .filter_map(|r| r["id"].as_str().map(|i| (i, r)))
        .collect();
    let dir = labels_dir(a.labels.as_deref());
    let img_dir = dir.join("img");
    std::fs::create_dir_all(&img_dir)?;
    std::fs::write(dir.join("labeller.html"), LABELLER)?;
    let (mut written, mut kept, mut missing) = (Vec::new(), Vec::new(), Vec::new());
    for id in &ids {
        let Some(rec) = by_id.get(id.as_str()).filter(|r| r["ok"] == true) else {
            missing.push(id.clone());
            continue;
        };
        let input = run.join(rec["input"].as_str().unwrap_or_default());
        if let Some(name) = input.file_name() {
            let _ = std::fs::copy(&input, img_dir.join(name));
        }
        let path = dir.join(format!("{id}.json"));
        // never overwrite hand work
        if path.exists() {
            kept.push(id.clone());
            continue;
        }
        let l = draft(&run, &run_name, rec)?;
        std::fs::write(&path, serde_json::to_string_pretty(&l)?)?;
        written.push(id.clone());
    }
    let out = json!({
        "ok": true, "labels": dir.display().to_string(),
        "labeller": dir.join("labeller.html").display().to_string(),
        "written": written, "kept": kept, "missing": missing,
    });
    if a.json {
        agent::emit(&out);
    } else {
        println!(
            "{} drafts written, {} kept (already there), {} missing from the run -> {}",
            written.len(),
            kept.len(),
            missing.len(),
            dir.display()
        );
        println!(
            "open {} in a browser, load img/<id>.* and <id>.json, fix the boxes, tick reviewed, save",
            dir.join("labeller.html").display()
        );
    }
    if !missing.is_empty() {
        agent::mark_partial();
    }
    Ok(())
}

/// The local labeller (no server, no network): canvas with the page, draggable boxes, a form per
/// box, save = download the JSON (put it back over labels/<id>.json).
const LABELLER: &str = r##"<!doctype html>
<meta charset="utf-8"><title>sumi bench labeller</title>
<style>
body{font:13px sans-serif;margin:0;display:flex;height:100vh}
#side{width:340px;padding:8px;overflow:auto;border-right:1px solid #ccc}
#wrap{flex:1;overflow:auto;position:relative}
canvas{display:block}
.row{margin:4px 0} textarea{width:100%;height:60px}
.sel{background:#eef}
#list div{cursor:pointer;padding:2px;border-bottom:1px solid #eee}
</style>
<div id="side">
<div class="row">image <input type="file" id="img" accept="image/*"></div>
<div class="row">label <input type="file" id="lab" accept=".json"></div>
<div class="row"><label><input type="checkbox" id="rev"> reviewed (every box checked by a person)</label></div>
<div class="row">zoom <input type="range" id="zoom" min="0.2" max="2" step="0.05" value="0.6"></div>
<div class="row"><button id="add">add box (then drag on the page)</button> <button id="del">delete box</button> <button id="save">save JSON</button></div>
<div class="row">click = select, drag inside = move, drag bottom-right corner = resize, Del = delete</div>
<div id="form"></div>
<div id="list"></div>
</div>
<div id="wrap"><canvas id="cv"></canvas></div>
<script>
const COL={text:"#00aa3c",free_text:"#ff8c00",sfx:"#e600c8",bubble:"#286eff",panel:"#808080"};
const CLS=Object.keys(COL);
let L={id:"",size:[0,0],reviewed:false,source:"",boxes:[]},img=null,sel=-1,z=0.6,drag=null,adding=false;
const cv=document.getElementById("cv"),cx=cv.getContext("2d");
function draw(){if(!img)return;cv.width=img.width*z;cv.height=img.height*z;cx.drawImage(img,0,0,cv.width,cv.height);
L.boxes.forEach((b,i)=>{const[x,y,w,h]=b.rect;cx.lineWidth=i==sel?3:2;cx.strokeStyle=COL[b.class]||"#000";
cx.setLineDash(b.translate?[]:[6,4]);cx.strokeRect(x*z,y*z,w*z,h*z);cx.setLineDash([]);
cx.fillStyle=COL[b.class]||"#000";cx.fillText(b.order+" "+b.class,x*z+2,y*z+10);});list();}
function list(){const d=document.getElementById("list");d.innerHTML="";L.boxes.forEach((b,i)=>{const e=document.createElement("div");
e.textContent=b.order+" "+b.class+" "+(b.transcript||"").slice(0,30);if(i==sel)e.className="sel";e.onclick=()=>{sel=i;form();draw();};d.appendChild(e);});}
function form(){const f=document.getElementById("form");if(sel<0){f.innerHTML="";return;}const b=L.boxes[sel];
f.innerHTML='<div class="row">class <select id="fc">'+CLS.map(c=>'<option'+(c==b.class?' selected':'')+'>'+c+'</option>').join("")+'</select> order <input id="fo" type="number" style="width:50px" value="'+b.order+'"></div>'+
'<div class="row"><label><input type="checkbox" id="ft"'+(b.translate?" checked":"")+'> translate (off: logo, barcode, watermark, target language)</label></div>'+
'<div class="row">transcript<textarea id="fx"></textarea></div><div class="row">reference EN (optional)<textarea id="fr"></textarea></div>';
document.getElementById("fx").value=b.transcript||"";document.getElementById("fr").value=b.reference||"";
fc.onchange=e=>{b.class=e.target.value;draw();};fo.onchange=e=>{b.order=+e.target.value;draw();};
ft.onchange=e=>{b.translate=e.target.checked;draw();};fx.oninput=e=>{b.transcript=e.target.value;list();};fr.oninput=e=>{b.reference=e.target.value;};}
function pt(e){const r=cv.getBoundingClientRect();return[(e.clientX-r.left)/z,(e.clientY-r.top)/z];}
cv.onmousedown=e=>{const[px,py]=pt(e);if(adding){L.boxes.push({rect:[px|0,py|0,1,1],class:"text",order:L.boxes.length,transcript:"",translate:true});
sel=L.boxes.length-1;drag={mode:"size",sx:px,sy:py,r:L.boxes[sel].rect.slice()};adding=false;form();return;}
sel=-1;for(let i=L.boxes.length-1;i>=0;i--){const[x,y,w,h]=L.boxes[i].rect;if(px>=x&&px<=x+w&&py>=y&&py<=y+h){sel=i;break;}}
if(sel>=0){const[x,y,w,h]=L.boxes[sel].rect;const near=Math.abs(px-(x+w))<12/z&&Math.abs(py-(y+h))<12/z;
drag={mode:near?"size":"move",sx:px,sy:py,r:[x,y,w,h]};}form();draw();};
cv.onmousemove=e=>{if(!drag||sel<0)return;const[px,py]=pt(e),b=L.boxes[sel],r=drag.r,dx=px-drag.sx,dy=py-drag.sy;
b.rect=drag.mode=="move"?[Math.round(r[0]+dx),Math.round(r[1]+dy),r[2],r[3]]:[r[0],r[1],Math.max(2,Math.round(r[2]+dx)),Math.max(2,Math.round(r[3]+dy))];draw();};
onmouseup=()=>drag=null;
onkeydown=e=>{if(e.key=="Delete"&&sel>=0&&!/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)){L.boxes.splice(sel,1);sel=-1;form();draw();}};
add.onclick=()=>adding=true;del.onclick=()=>{if(sel>=0){L.boxes.splice(sel,1);sel=-1;form();draw();}};
zoom.oninput=e=>{z=+e.target.value;draw();};rev.onchange=e=>L.reviewed=e.target.checked;
document.getElementById("img").onchange=e=>{const u=URL.createObjectURL(e.target.files[0]);img=new Image();img.onload=()=>{if(!L.size[0])L.size=[img.width,img.height];draw();};img.src=u;};
lab.onchange=e=>e.target.files[0].text().then(t=>{L=JSON.parse(t);rev.checked=!!L.reviewed;sel=-1;form();draw();});
save.onclick=()=>{L.source=(L.source||"")+((L.source||"").includes("edited")?"":" | edited in labeller");
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(L,null,2)],{type:"application/json"}));a.download=(L.id||"label")+".json";a.click();};
</script>
"##;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_round_trip_and_truth() {
        let t = r#"{"id":"p","size":[10,10],"boxes":[
            {"rect":[0,0,5,5],"class":"text","transcript":"あ"},
            {"rect":[5,5,5,5],"class":"text","translate":false},
            {"rect":[0,0,10,10],"class":"bubble"}]}"#;
        let l: Label = serde_json::from_str(t).unwrap();
        assert!(!l.reviewed);
        assert_eq!(l.truth().len(), 1);
        assert_eq!(l.keep(), vec![[5, 5, 5, 5]]);
    }

    #[test]
    fn pick_two_per_tag_and_negatives() {
        let r = |id: &str, split: &str, tags: &[&str]| json!({"id": id, "split": split, "ok": true, "tags": tags});
        let recs = vec![
            r("a", "main", &["vertical", "dense"]),
            r("b", "main", &["vertical"]),
            r("c", "main", &["vertical"]),
            r("d", "main", &["dense"]),
            r("n1", "negative", &["blank"]),
        ];
        assert_eq!(pick(&recs), vec!["a", "b", "d", "n1"]);
    }
}
