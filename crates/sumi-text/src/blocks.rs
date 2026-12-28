//! Block grouping (bubble association + free-text clustering) and manga reading order.
//! Implements `build_blocks` / `reading_order` / `has_japanese`.

use std::cmp::Ordering;

use crate::detect::{DetBox, LABEL_BUBBLE, LABEL_TEXT_BUBBLE, LABEL_TEXT_FREE};

/// Axis-aligned box `[x1, y1, x2, y2]` in source-image pixels.
pub type BBox = [i32; 4];

/// What a block represents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Bubble,
    Free,
    Sfx,
}

impl Kind {
    /// Lower-case name used in JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Bubble => "bubble",
            Kind::Free => "free",
            Kind::Sfx => "sfx",
        }
    }
}

/// A text block: text associated with a bubble, clustered free text, or an SFX candidate.
#[derive(Debug, Clone)]
pub struct Block {
    /// Text boxes that make up this block.
    pub boxes: Vec<BBox>,
    /// Union bbox of those text boxes.
    pub union: BBox,
    /// Bubble bbox if the block sits inside a speech bubble.
    pub bubble: Option<BBox>,
    pub kind: Kind,
    pub text: String,
    pub translation: String,
    pub ocr_conf: f32,
    pub fit: Option<serde_json::Value>,
}

impl Block {
    pub fn new(boxes: Vec<BBox>, union: BBox, bubble: Option<BBox>, kind: Kind) -> Self {
        Self {
            boxes,
            union,
            bubble,
            kind,
            text: String::new(),
            translation: String::new(),
            ocr_conf: 1.0,
            fit: None,
        }
    }

    /// Centre of the block's union box.
    pub fn reading_xy(&self) -> (f64, f64) {
        let [x1, y1, x2, y2] = self.union;
        ((x1 + x2) as f64 / 2.0, (y1 + y2) as f64 / 2.0)
    }
}

/// Smallest box covering every box in `boxes`.
pub fn union(boxes: &[BBox]) -> BBox {
    let mut u = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
    for b in boxes {
        u[0] = u[0].min(b[0]);
        u[1] = u[1].min(b[1]);
        u[2] = u[2].max(b[2]);
        u[3] = u[3].max(b[3]);
    }
    u
}

/// Should two free-text boxes be treated as one block?
fn close(a: BBox, b: BBox) -> bool {
    let (aw, ah) = ((a[2] - a[0]).max(1) as f64, (a[3] - a[1]).max(1) as f64);
    let (bw, bh) = ((b[2] - b[0]).max(1) as f64, (b[3] - b[1]).max(1) as f64);
    let gx = 0.0f64.max((a[0].max(b[0]) - a[2].min(b[2])) as f64);
    let gy = 0.0f64.max((a[1].max(b[1]) - a[3].min(b[3])) as f64);
    let ox = 0.0f64.max((a[2].min(b[2]) - a[0].max(b[0])) as f64);
    let oy = 0.0f64.max((a[3].min(b[3]) - a[1].max(b[1])) as f64);
    let v_overlap = oy / ah.min(bh).max(1.0);
    let h_overlap = ox / aw.min(bw).max(1.0);
    // side-by-side vertical columns
    if gx <= 0.6 * aw.min(bw) && v_overlap >= 0.5 {
        return true;
    }
    // stacked horizontal lines
    if gy <= 0.5 * ah.min(bh) && h_overlap >= 0.5 {
        return true;
    }
    false
}

/// Group detector boxes into blocks: text inside bubbles, plus clustered free text.
pub fn build_blocks(boxes: &[DetBox]) -> Vec<Block> {
    let bubbles: Vec<&DetBox> = boxes.iter().filter(|b| b.label == LABEL_BUBBLE).collect();
    let texts: Vec<&DetBox> = boxes
        .iter()
        .filter(|b| b.label == LABEL_TEXT_BUBBLE || b.label == LABEL_TEXT_FREE)
        .collect();

    // Groups in first-seen bubble order (like Python dict insertion order).
    let mut groups: Vec<(usize, Vec<BBox>)> = Vec::new();
    let mut free: Vec<BBox> = Vec::new();
    for t in &texts {
        let cx = (t.x1 + t.x2) as f64 / 2.0;
        let cy = (t.y1 + t.y2) as f64 / 2.0;
        let mut best: Option<usize> = None;
        for (i, bu) in bubbles.iter().enumerate() {
            if (bu.x1 - 2) as f64 <= cx
                && cx <= (bu.x2 + 2) as f64
                && (bu.y1 - 2) as f64 <= cy
                && cy <= (bu.y2 + 2) as f64
                && best.is_none_or(|bi| {
                    (bu.w() as i64) * (bu.h() as i64)
                        < (bubbles[bi].w() as i64) * (bubbles[bi].h() as i64)
                })
            {
                best = Some(i);
            }
        }
        if let Some(i) = best {
            if let Some(g) = groups.iter_mut().find(|(gi, _)| *gi == i) {
                g.1.push(t.bbox());
            } else {
                groups.push((i, vec![t.bbox()]));
            }
        } else {
            free.push(t.bbox());
        }
    }

    let mut blocks: Vec<Block> = Vec::new();
    for (i, tbs) in groups {
        let bu = bubbles[i];
        blocks.push(Block::new(
            tbs.clone(),
            union(&tbs),
            Some(bu.bbox()),
            Kind::Bubble,
        ));
    }

    // Iteratively merge free boxes that are close to each other.
    let mut clusters: Vec<Vec<BBox>> = free.into_iter().map(|b| vec![b]).collect();
    let mut changed = true;
    while changed {
        changed = false;
        'outer: for i in 0..clusters.len() {
            let ui = union(&clusters[i]);
            for j in (i + 1)..clusters.len() {
                if close(ui, union(&clusters[j])) {
                    let other = clusters.remove(j);
                    clusters[i].extend(other);
                    changed = true;
                    break 'outer;
                }
            }
        }
    }
    for c in clusters {
        blocks.push(Block::new(c.clone(), union(&c), None, Kind::Free));
    }
    blocks
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

/// Manga reading order: top-to-bottom, right-to-left, rows detected by vertical centre.
pub fn reading_order(blocks: Vec<Block>) -> Vec<Block> {
    if blocks.is_empty() {
        return blocks;
    }
    let mut heights: Vec<f64> = blocks
        .iter()
        .map(|b| (b.union[3] - b.union[1]) as f64)
        .collect();
    let mh = median(&mut heights);

    let mut ordered = blocks;
    ordered.sort_by(|a, b| {
        let ay = a.reading_xy().1;
        let by = b.reading_xy().1;
        ay.partial_cmp(&by)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.union[0].cmp(&a.union[0]))
    });

    let mut out: Vec<Block> = Vec::with_capacity(ordered.len());
    let mut row: Vec<Block> = Vec::new();
    let mut row_y: Option<f64> = None;
    for b in ordered {
        let cy = b.reading_xy().1;
        if !row.is_empty()
            && let Some(ry) = row_y
            && cy - ry > mh * 0.6
        {
            row.sort_by(|a, b| b.union[0].cmp(&a.union[0]));
            out.append(&mut row);
            row_y = None;
        }
        if row.is_empty() {
            row_y = Some(cy);
        }
        row.push(b);
    }
    row.sort_by(|a, b| b.union[0].cmp(&a.union[0]));
    out.append(&mut row);
    out
}

/// Does the text contain Japanese kana / kanji / CJK punctuation?
pub fn has_japanese(text: &str) -> bool {
    text.chars().any(|c| {
        let u = c as u32;
        (0x3040..=0x30ff).contains(&u)
            || (0x4e00..=0x9fff).contains(&u)
            || (0x3000..=0x303f).contains(&u)
    })
}
