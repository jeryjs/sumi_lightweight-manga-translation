//! Script of OCR'd text by Unicode range, and the page language vote. No model, O(chars).
//!
//! A block's script: kana (with or without kanji) -> Japanese; Han without kana -> Chinese;
//! Hangul -> Korean; Latin letters -> Latin; any other letters -> Other. Mixed text takes the
//! script with the most characters (Japanese counts its kana and kanji), ties in [`Script`]
//! order. Digits, punctuation and symbols have no script.

/// Writing systems, in tie-break order (ja > zh > ko > the rest).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Script {
    Ja,
    Zh,
    Ko,
    Latin,
    Other,
}

const ALL: [Script; 5] = [
    Script::Ja,
    Script::Zh,
    Script::Ko,
    Script::Latin,
    Script::Other,
];

impl Script {
    /// Script of a language code (BCP-47 primary subtag); None for `auto` or an unknown code.
    pub fn of_lang(lang: &str) -> Option<Self> {
        match lang.split(['-', '_']).next().unwrap_or("") {
            "ja" => Some(Self::Ja),
            "zh" => Some(Self::Zh),
            "ko" => Some(Self::Ko),
            "en" | "es" | "fr" | "de" | "it" | "pt" | "nl" | "id" | "vi" | "pl" | "tr" => {
                Some(Self::Latin)
            }
            _ => None,
        }
    }
}

fn is_kana(u: u32) -> bool {
    (0x3040..=0x30ff).contains(&u)
        || (0x31f0..=0x31ff).contains(&u)
        || (0xff66..=0xff9f).contains(&u)
}

fn is_han(u: u32) -> bool {
    (0x4e00..=0x9fff).contains(&u)
        || (0x3400..=0x4dbf).contains(&u)
        || (0xf900..=0xfaff).contains(&u)
        || (0x20000..=0x2fa1f).contains(&u)
        || u == 0x3005
        || u == 0x3007
}

fn is_hangul(u: u32) -> bool {
    (0xac00..=0xd7ff).contains(&u)
        || (0x1100..=0x11ff).contains(&u)
        || (0x3130..=0x318f).contains(&u)
        || (0xa960..=0xa97f).contains(&u)
}

fn is_latin(c: char) -> bool {
    let u = c as u32;
    c.is_ascii_alphabetic()
        || (c.is_alphabetic()
            && ((0x00c0..=0x024f).contains(&u)
                || (0x1e00..=0x1eff).contains(&u)
                || (0xff21..=0xff3a).contains(&u)
                || (0xff41..=0xff5a).contains(&u)))
}

/// Script of one OCR string; None when it has no letters (`…`, `!`, a barcode number).
pub fn script(text: &str) -> Option<Script> {
    let (mut kana, mut han, mut hangul, mut latin, mut other) = (0, 0, 0, 0, 0);
    for c in text.chars() {
        let u = c as u32;
        if is_kana(u) {
            kana += 1;
        } else if is_han(u) {
            han += 1;
        } else if is_hangul(u) {
            hangul += 1;
        } else if is_latin(c) {
            latin += 1;
        } else if c.is_alphabetic() {
            other += 1;
        }
    }
    let (ja, zh) = if kana > 0 { (kana + han, 0) } else { (0, han) };
    best([ja, zh, hangul, latin, other])
}

/// OCR noise that only looks Japanese: at most one kana/kanji, or more ASCII letters and digits
/// than half its kana/kanji. Charspot reads Korean, Latin and Cyrillic lettering as stray kana
/// mixed with letters and digits; real Japanese rarely mixes them (one-letter Japanese blocks like
/// え are real, so callers judge a page by its majority, never one block).
pub fn stray_kana(text: &str) -> bool {
    let (mut cjk, mut ascii) = (0usize, 0usize);
    for c in text.chars() {
        let u = c as u32;
        if is_kana(u) || is_han(u) {
            cjk += 1;
        } else if c.is_ascii_alphanumeric() {
            ascii += 1;
        }
    }
    cjk <= 1 || ascii * 2 > cjk
}

/// The page language: the script with the most blocks, ties ja > zh > ko > the rest; None when
/// nothing voted.
pub fn page_script(blocks: impl IntoIterator<Item = Script>) -> Option<Script> {
    let mut n = [0usize; 5];
    for s in blocks {
        n[s as usize] += 1;
    }
    best(n)
}

/// The first script (in tie-break order) with the highest non-zero count.
fn best(n: [usize; 5]) -> Option<Script> {
    let max = *n.iter().max().expect("non-empty");
    (max > 0).then(|| ALL[n.iter().position(|&c| c == max).expect("max is present")])
}

#[cfg(test)]
mod tests {
    use super::Script::*;
    use super::*;

    #[test]
    fn block_scripts() {
        assert_eq!(script("よつば"), Some(Ja));
        assert_eq!(script("ゴミ箱"), Some(Ja));
        assert_eq!(script("最終兵器登場!"), Some(Zh)); // Han only: the page vote decides
        assert_eq!(script("第101話"), Some(Zh));
        assert_eq!(script("안녕하세요"), Some(Ko));
        assert_eq!(script("Привет"), Some(Other));
        // T1 corpus: OCR of Latin packaging stays Latin even with stray kana
        assert_eq!(script("9dIHSScaSiTE(AN7)"), Some(Latin)); // ch102_p013 HI-LAC label
        assert_eq!(script("ッシャaebaッi"), Some(Latin)); // ch103_p011 bread label
        assert_eq!(script("ISBN978-4-04-913597-8C9979¥700E"), Some(Latin));
        for s in ["", "…", "!", "♪", "¥", "1929979007003"] {
            assert_eq!(script(s), None, "{s:?}");
        }
    }

    #[test]
    fn stray_kana_blocks() {
        for s in [
            "と?",
            "ッ!!",
            "2t,01ラテのI11スレoト7Hスコ01…",
            "P王アス12ト!",
        ] {
            assert!(stray_kana(s), "{s:?}");
        }
        for s in [
            "よつば",
            "12色でいいか?",
            "俺は多めを推すな15色か24色",
            "0とう",
        ] {
            assert!(!stray_kana(s), "{s:?}");
        }
    }

    #[test]
    fn page_vote_and_tie_break() {
        assert_eq!(page_script([Ja, Ja, Latin]), Some(Ja));
        assert_eq!(page_script([Zh, Zh, Ja]), Some(Zh));
        assert_eq!(page_script([Zh, Ja]), Some(Ja));
        assert_eq!(page_script([Ko, Zh]), Some(Zh));
        assert_eq!(page_script([Other, Ko]), Some(Ko));
        assert_eq!(page_script([Latin, Other]), Some(Latin));
        assert_eq!(page_script([]), None);
    }

    #[test]
    fn language_codes() {
        assert_eq!(Script::of_lang("ja"), Some(Ja));
        assert_eq!(Script::of_lang("zh-Hant"), Some(Zh));
        assert_eq!(Script::of_lang("en"), Some(Latin));
        assert_eq!(Script::of_lang("auto"), None);
    }
}
