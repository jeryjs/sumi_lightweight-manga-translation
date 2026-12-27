//! Stage 6 — SFX (onomatopoeia): lexicon translation + in-place display lettering.
//!
//! Mirrors `pipeline/sfx.py`: a curated lexicon of ~235 Japanese sound effects (keys folded
//! to hiragana, trailing っ/ー/ん trimmed, doubled/rendaku forms handled) and lettering with
//! Bangers (one line or a balanced 2-word split, vertical boxes rotated 90°, heavy outline,
//! ink picked from the cleaned background). Unknown SFX return `None` and are left untouched.

use std::collections::HashMap;
use std::sync::OnceLock;

use anyhow::Result;
use serde_json::{Value, json};
use unicode_normalization::UnicodeNormalization;

use crate::image_util::RgbImage;
use crate::typeset::{Font, TextColors, blit_centered, hex_color, render_lines_layer, rotate_cw};

static LEXICON: &[(&str, &str)] = &[
    ("どき", "THUMP"),
    ("どきどき", "BA-DUMP BA-DUMP"),
    ("どくん", "THROB"),
    ("どくどく", "POUND POUND"),
    ("びく", "FLINCH"),
    ("びくびく", "TREMBLE"),
    ("ぞく", "SHIVER"),
    ("ぞくぞく", "SHIVER"),
    ("ずき", "THROB"),
    ("ずきずき", "THROB THROB"),
    ("ちく", "PRICK"),
    ("がく", "JOLT"),
    ("がくん", "JOLT"),
    ("がーん", "SHOCK"),
    ("きゅん", "ACHE"),
    ("ぴゅー", "WHOOSH"),
    ("ぴゅーん", "WHOOSH"),
    ("ぴゅん", "WHOOSH"),
    ("ぴしゅー", "WHOOSH"),
    ("ぴしゅーん", "WHOOSH"),
    ("びゅー", "WHOOSH"),
    ("びゅーん", "WHOOSH"),
    ("ひゅー", "WHISTLE"),
    ("ひゅーん", "WHISTLE"),
    ("しゅっ", "SWISH"),
    ("さっ", "SWISH"),
    ("すっ", "SLIP"),
    ("だっ", "DASH"),
    ("ばっ", "WHOOSH"),
    ("ばばっ", "WHOOSH"),
    ("すた", "TAP"),
    ("すたすた", "TAP TAP"),
    ("とことこ", "TAP TAP"),
    ("どた", "STOMP"),
    ("どたばた", "STOMP"),
    ("ずー", "ROLL"),
    ("ずず", "SLIDE"),
    ("じり", "INCH"),
    ("ずり", "SHIFT"),
    ("ずるずる", "DRAG"),
    ("ぐるぐる", "SPIN SPIN"),
    ("ぐるり", "SPIN"),
    ("くるり", "TWIRL"),
    ("ふわ", "FLOAT"),
    ("ふわり", "FLOAT"),
    ("はぁ", "SIGH..."),
    ("はあ", "SIGH..."),
    ("はー", "SIGH..."),
    ("はぁっ", "HAAH"),
    ("ぜー", "PANT"),
    ("ぜーはー", "PANT PANT"),
    ("ぜいぜい", "PANT PANT"),
    ("はーはー", "PANT PANT"),
    ("ふー", "PHEW"),
    ("ふぅ", "PHEW"),
    ("ほっ", "PHEW"),
    ("ほっと", "PHEW"),
    ("ひそ", "PSST"),
    ("ひそひそ", "PSST PSST"),
    ("こそこそ", "SNEAK"),
    ("こっそり", "SNEAK"),
    ("ぼそ", "MUTTER"),
    ("ぼそっ", "MUTTER"),
    ("ぶつぶつ", "MUTTER"),
    ("ごにょ", "MUTTER"),
    ("ばん", "BANG"),
    ("ばーん", "BANG"),
    ("どん", "BOOM"),
    ("どーん", "BOOM"),
    ("ずどん", "KA-BOOM"),
    ("ずどーん", "KA-BOOM"),
    ("どかん", "BAM"),
    ("どかーん", "BAM"),
    ("ずば", "SLASH"),
    ("ずばば", "SLASH"),
    ("がし", "GRAB"),
    ("がっ", "CLAMP"),
    ("ぐっ", "GRIP"),
    ("ぎゅ", "SQUEEZE"),
    ("ぎゅー", "SQUEEZE"),
    ("ばし", "SMACK"),
    ("ぱし", "SLAP"),
    ("ぱん", "POP"),
    ("ぽん", "POP"),
    ("ぽか", "BOP"),
    ("すぱ", "SWAT"),
    ("ごつ", "THUD"),
    ("ごっ", "THUD"),
    ("どす", "THUD"),
    ("ずし", "THUD"),
    ("どたん", "THUD"),
    ("ばたん", "SLAM"),
    ("とん", "TAP"),
    ("こつ", "TAP"),
    ("たん", "TAP"),
    ("かち", "CLICK"),
    ("かちかち", "CLICK CLICK"),
    ("がちゃ", "CLICK"),
    ("がちゃん", "CLANK"),
    ("かん", "CLANG"),
    ("かんかん", "CLANG CLANG"),
    ("がしゃ", "CLATTER"),
    ("がしゃん", "CLATTER"),
    ("がた", "CLATTER"),
    ("がたがた", "RATTLE"),
    ("がらがら", "RATTLE"),
    ("からから", "RATTLE"),
    ("からん", "CLINK"),
    ("ちりん", "DING"),
    ("ぴし", "SNAP"),
    ("びし", "SNAP"),
    ("ぴしぴし", "CRACK"),
    ("ばき", "CRACK"),
    ("ぼき", "SNAP"),
    ("ぐしゃ", "CRUNCH"),
    ("めり", "CRUNCH"),
    ("ぐに", "SQUISH"),
    ("ぷに", "SQUISH"),
    ("ぷにぷに", "SQUISH SQUISH"),
    ("むに", "SQUISH"),
    ("ぽたぽた", "DRIP DRIP"),
    ("ぽと", "DRIP"),
    ("ぽたり", "DRIP"),
    ("ざば", "SPLASH"),
    ("ざばん", "SPLASH"),
    ("ぱしゃ", "SPLASH"),
    ("ぱしゃぱしゃ", "SPLASH SPLASH"),
    ("ぼちゃん", "PLOP"),
    ("ぽちゃん", "PLOP"),
    ("ぶくぶく", "BUBBLE"),
    ("にょき", "SPROUT"),
    ("ずぼ", "THRUST"),
    ("にゅ", "SLIP"),
    ("ぬる", "SLIDE"),
    ("ぺた", "PAT"),
    ("ぺたぺた", "PAT PAT"),
    ("とす", "TOSS"),
    ("すとん", "PLOP"),
    ("ばさ", "FLUMP"),
    ("ばさばさ", "FLAP"),
    ("ぱた", "FLOP"),
    ("ぱたぱた", "FLUTTER"),
    ("ばたばた", "FLAP"),
    ("ばち", "ZAP"),
    ("びり", "ZAP"),
    ("びりびり", "ZAP ZAP"),
    ("ばちばち", "ZAP ZAP"),
    ("ぱち", "BLINK"),
    ("ぱちぱち", "CLAP CLAP"),
    ("ぱちくり", "BLINK"),
    ("しゅわ", "FIZZ"),
    ("しゅわしゅわ", "FIZZ"),
    ("もわ", "STEAM"),
    ("ぽかぽか", "WARM"),
    ("ほかほか", "STEAMY"),
    ("ひたひた", "SLAP SLAP"),
    ("ずる", "SLURP"),
    ("ちゅる", "SLURP"),
    ("ごそ", "RUSTLE"),
    ("ごそごそ", "RUSTLE"),
    ("さわさわ", "RUSTLE"),
    ("さらさら", "RUSTLE"),
    ("しゅる", "SHLIP"),
    ("しゅるる", "SHLIP"),
    ("ぐにゅ", "SQUISH"),
    ("もぐ", "MUNCH"),
    ("もぐもぐ", "MUNCH MUNCH"),
    ("ぱく", "CHOMP"),
    ("ぱくぱく", "CHOMP"),
    ("がつ", "CHOMP"),
    ("がつがつ", "CHOMP CHOMP"),
    ("ごく", "GULP"),
    ("ごくり", "GULP"),
    ("ごくん", "GULP"),
    ("げほ", "COUGH"),
    ("ごほ", "COUGH"),
    ("くしゅん", "SNIFF"),
    ("めそめそ", "SOB"),
    ("しくしく", "SOB"),
    ("びえー", "WAIL"),
    ("にや", "GRIN"),
    ("にやり", "GRIN"),
    ("にっぱ", "GRIN"),
    ("にこ", "SMILE"),
    ("にこにこ", "SMILE"),
    ("へへ", "HEH"),
    ("ふふ", "HEH"),
    ("ふん", "HUMPH"),
    ("ふつ", "HUFF"),
    ("ちっ", "TCH"),
    ("ちぇっ", "TCH"),
    ("おどおど", "JITTER"),
    ("きょろきょろ", "LOOK AROUND"),
    ("じろじろ", "STARE"),
    ("ちら", "GLANCE"),
    ("ちらり", "GLANCE"),
    ("じー", "STARE"),
    ("じっ", "STARE"),
    ("うずうず", "FIDGET"),
    ("そわそわ", "FIDGET"),
    ("うろうろ", "PACE"),
    ("ぺこ", "BOW"),
    ("ぺこり", "BOW"),
    ("ぷ", "PFFT"),
    ("ぷっ", "PFFT"),
    ("ぷー", "PFFT"),
    ("ぷく", "PUFF"),
    ("きら", "SPARKLE"),
    ("きらきら", "SPARKLE"),
    ("ぴか", "FLASH"),
    ("ぴかぴか", "SPARKLE"),
    ("ぴっ", "BEEP"),
    ("ぴぴ", "BEEP BEEP"),
    ("ぴこ", "DING"),
    ("ぴこーん", "DING"),
    ("しーん", "SILENCE"),
    ("しいん", "SILENCE"),
    ("ざわざわ", "MURMUR"),
    ("ざわ", "RUMBLE"),
    ("わいわい", "CHATTER"),
    ("ごごご", "RUMBLE"),
    ("ごろごろ", "RUMBLE"),
    ("ぐー", "GRRR"),
    ("にゃ", "MEOW"),
    ("にゃー", "MEOW"),
    ("わん", "WOOF"),
    ("わんわん", "WOOF WOOF"),
    ("ははは", "HAHAHA"),
    ("あはは", "AHAHA"),
    ("わはは", "WAHAHA"),
    ("くすくす", "GIGGLE"),
    ("げらげら", "GUFFAW"),
    ("ちゅっ", "SMOOCH"),
    ("ちゅー", "SMOOCH"),
    ("すくらっぷ", "SCRAP"),
];

fn lexicon() -> &'static HashMap<&'static str, &'static str> {
    static MAP: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    MAP.get_or_init(|| LEXICON.iter().copied().collect())
}

fn kata_to_hira(s: &str) -> String {
    s.chars()
        .map(|ch| {
            let u = ch as u32;
            if (0x30A1..=0x30F6).contains(&u) {
                char::from_u32(u - 0x60).unwrap_or(ch)
            } else {
                ch
            }
        })
        .collect()
}

/// NFKC, katakana -> hiragana, keep only kana + kanji + ー.
pub fn normalise(text: &str) -> String {
    let nfkc: String = text.trim().nfkc().collect();
    let hira = kata_to_hira(&nfkc);
    hira.chars()
        .filter(|&ch| {
            let u = ch as u32;
            (0x3040..=0x309f).contains(&u) || (0x4e00..=0x9fff).contains(&u) || ch == 'ー'
        })
        .collect()
}

/// Lookup candidates: exact, then progressively trimmed endings (っ ー ん っ ー ん っ).
fn variants(n: &str) -> Vec<&str> {
    let mut out = vec![n];
    let trims = ['っ', 'ー', 'ん', 'っ', 'ー', 'ん', 'っ'];
    let mut cur = n;
    for trim in trims {
        if cur.chars().count() > 1 && cur.ends_with(trim) {
            cur = &cur[..cur.len() - trim.len_utf8()];
            out.push(cur);
        } else {
            break;
        }
    }
    out
}

fn lookup_norm(n: &str, depth: u32) -> Option<String> {
    if n.is_empty() {
        return None;
    }
    for v in variants(n) {
        if let Some(&t) = lexicon().get(v) {
            return Some(t.to_string());
        }
    }
    let chars: Vec<char> = n.chars().collect();
    // doubled SFX: ドキドキ, ピシューンヒシューン (rendaku: first char differs), わんわん
    if depth == 0 && chars.len() >= 4 && chars.len() % 2 == 0 {
        let half = chars.len() / 2;
        let a: String = chars[..half].iter().collect();
        let b: String = chars[half..].iter().collect();
        let ac: Vec<char> = a.chars().collect();
        let bc: Vec<char> = b.chars().collect();
        if (a == b || (ac.len() > 1 && ac[1..] == bc[1..]))
            && let Some(base) = lookup_norm(&a, depth + 1)
        {
            let core = base.trim_end_matches(['.', '!', '…']);
            return Some(format!("{core} {core}"));
        }
    }
    None
}

/// English SFX for a Japanese onomatopoeia, or `None` when unknown.
pub fn lookup_sfx(text: &str) -> Option<String> {
    let n = normalise(text);
    if n.is_empty() {
        return None;
    }
    lookup_norm(&n, 0)
}

/// Split `text` into two balanced word lines (`None` when it is a single word).
fn split_two_lines(text: &str) -> Option<Vec<String>> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 2 {
        return None;
    }
    let mut best = 0usize;
    let mut best_diff = usize::MAX;
    for i in 1..words.len() {
        let l: String = words[..i].join(" ");
        let r: String = words[i..].join(" ");
        let diff = (l.chars().count() as i64 - r.chars().count() as i64).unsigned_abs() as usize;
        if diff < best_diff {
            best_diff = diff;
            best = i;
        }
    }
    Some(vec![words[..best].join(" "), words[best..].join(" ")])
}

/// Largest font size at which all `lines` fit (single line or stacked), scanning down from
/// `max_size` like the reference. Returns `(size, line_height)`.
fn fit_lines(lines: &[String], avail_w: f32, avail_h: f32, font: &Font) -> (u32, f32) {
    let min_size = 5u32;
    let max_size = 150u32;
    let spacing = 1.05f32;
    for size in (min_size..=max_size).rev() {
        let lh = size as f32 * spacing;
        let mut max_w = 0.0f32;
        let mut max_h = 0.0f32;
        for ln in lines {
            let (w, h) = font.ink_size(size as f32, ln);
            max_w = max_w.max(w);
            max_h = max_h.max(h);
        }
        let total_h = lh * (lines.len().saturating_sub(1)) as f32 + max_h;
        if max_w <= avail_w && total_h <= avail_h {
            return (size, lh);
        }
    }
    (min_size, min_size as f32 * spacing)
}

/// Fill + outline colours from the cleaned background under the box (mean luma threshold 128).
fn ink_for(img: &RgbImage, box_: [i32; 4]) -> ([u8; 3], [u8; 3]) {
    let x1 = box_[0].max(0) as usize;
    let y1 = box_[1].max(0) as usize;
    let x2 = box_[2].max(0) as usize;
    let y2 = box_[3].max(0) as usize;
    let (mean, _) = img.luma_stats(x1, y1, x2, y2);
    if mean > 128.0 {
        ([0, 0, 0], [255, 255, 255])
    } else {
        ([255, 255, 255], [0, 0, 0])
    }
}

/// Draw `text` as an in-place SFX inside `box_` (the original was erased from the clean plate).
/// Vertical boxes (h > 1.3 w) are rotated 90° clockwise so the text reads top-to-bottom.
pub fn typeset_sfx(
    img: &mut RgbImage,
    box_: [i32; 4],
    text: &str,
    font: &Font,
    uppercase: bool,
    allow_grow: f32,
) -> Result<Value> {
    let [bx1, by1, bx2, by2] = box_;
    let bw = (bx2 - bx1).max(1) as f32;
    let bh = (by2 - by1).max(1) as f32;
    let t = if uppercase {
        text.to_uppercase()
    } else {
        text.to_string()
    };
    let vertical = bh > 1.30 * bw;

    let (aw, ah) = (bw * allow_grow, bh * allow_grow);
    let (avail_w, avail_h) = if vertical { (ah, aw) } else { (aw, ah) };
    let stroke_ratio = 0.10f32;
    let eff_w = avail_w / 1.06;
    let eff_h = avail_h / 1.06;

    let mut candidates: Vec<Vec<String>> = vec![vec![t.clone()]];
    if let Some(two) = split_two_lines(&t) {
        candidates.push(two);
    }
    struct FitChoice {
        score: (u32, i32),
        size: u32,
        line_height: f32,
        lines: Vec<String>,
    }
    let mut best: Option<FitChoice> = None;
    for cand in candidates {
        let (s, lh_) = fit_lines(&cand, eff_w, eff_h, font);
        let score = (s, -(cand.len() as i32)); // bigger font wins; ties go to fewer lines
        if best.as_ref().is_none_or(|b| score > b.score) {
            best = Some(FitChoice {
                score,
                size: s,
                line_height: lh_,
                lines: cand,
            });
        }
    }
    let FitChoice {
        size,
        line_height: lh_,
        lines,
        ..
    } = best.expect("at least one candidate");
    let sw = ((size as f32 * stroke_ratio).round() as u32).max(1);

    let (fill, stroke_fill) = ink_for(img, box_);
    let colors = TextColors {
        fill,
        stroke: Some((stroke_fill, sw)),
    };
    let mut layer = render_lines_layer(&lines, font, size as f32, lh_, &colors);
    if vertical {
        layer = rotate_cw(&layer);
    }
    let cx = (bx1 + bx2) / 2;
    let cy = (by1 + by2) / 2;
    blit_centered(img, &layer, cx, cy);
    Ok(json!({
        "font_size": size,
        "lines": lines,
        "vertical": vertical,
        "stroke": sw,
        "fill": hex_color(fill),
        "stroke_fill": hex_color(stroke_fill),
        "sfx": true,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexicon_lookup_handles_variants() {
        assert_eq!(lookup_sfx("ドキッ！").as_deref(), Some("THUMP"));
        assert_eq!(lookup_sfx("はぁ。").as_deref(), Some("SIGH..."));
        assert_eq!(lookup_sfx("ひそ♡").as_deref(), Some("PSST"));
        assert_eq!(lookup_sfx("ぷ").as_deref(), Some("PFFT"));
        assert_eq!(
            lookup_sfx("ピシューンヒシューン").as_deref(),
            Some("WHOOSH WHOOSH")
        );
        assert_eq!(lookup_sfx("ピューン").as_deref(), Some("WHOOSH"));
        assert_eq!(lookup_sfx("スクラップ").as_deref(), Some("SCRAP"));
        assert_eq!(lookup_sfx(""), None);
        assert_eq!(lookup_sfx(""), None);
    }

    #[test]
    fn normalise_folds_katakana_and_punct() {
        assert_eq!(normalise("ピシューン"), "ぴしゅーん");
        assert_eq!(normalise("ドキッ！"), "どきっ");
        assert_eq!(normalise("ﾋﾟｭｰﾝ"), "ぴゅーん");
    }

    #[test]
    fn two_line_split_is_balanced() {
        assert_eq!(
            split_two_lines("WHOOSH WHOOSH"),
            Some(vec!["WHOOSH".into(), "WHOOSH".into()])
        );
        assert_eq!(split_two_lines("SIGH..."), None);
    }
}
