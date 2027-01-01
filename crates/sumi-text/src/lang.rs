//! Script of OCR'd text by Unicode range, and the page language vote. No model, O(chars).
//!
//! A block's script: kana (with or without kanji) -> Japanese; Han without kana -> Chinese;
//! Hangul -> Korean; Latin letters -> Latin; Cyrillic -> Cyrillic; any other letters -> Other. Mixed text takes the
//! script with the most characters (Japanese counts its kana and kanji), ties in [`Script`]
//! order. Digits, punctuation and symbols have no script.

/// Writing systems, in tie-break order (ja > zh > ko > the rest).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Script {
    Ja,
    Zh,
    Ko,
    Latin,
    Cyrillic,
    Other,
}

const ALL: [Script; 6] = [
    Script::Ja,
    Script::Zh,
    Script::Ko,
    Script::Latin,
    Script::Cyrillic,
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
            "ru" | "uk" | "bg" | "be" => Some(Self::Cyrillic),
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

fn is_cyrillic(u: u32) -> bool {
    (0x0400..=0x052f).contains(&u)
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
    let (mut kana, mut han, mut hangul, mut latin, mut cyr, mut other) = (0, 0, 0, 0, 0, 0);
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
        } else if is_cyrillic(u) {
            cyr += 1;
        } else if c.is_alphabetic() {
            other += 1;
        }
    }
    let (ja, zh) = if kana > 0 { (kana + han, 0) } else { (0, han) };
    best([ja, zh, hangul, latin, cyr, other])
}

/// Source languages Sumi reads (D7/D49). English is the target, never a source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lang {
    Ja,
    Zh,
    Ko,
    Es,
    Fr,
    Pt,
    Ru,
}

impl Lang {
    pub const ALL: [Lang; 7] = [
        Lang::Ja,
        Lang::Zh,
        Lang::Ko,
        Lang::Es,
        Lang::Fr,
        Lang::Pt,
        Lang::Ru,
    ];
    /// A language code (BCP-47, primary subtag decides: `pt-BR` = pt); None for `auto`, `en`
    /// and anything unsupported.
    pub fn parse(code: &str) -> Option<Self> {
        let p = code.split(['-', '_']).next().unwrap_or("");
        Self::ALL.into_iter().find(|l| l.code() == p)
    }
    pub fn code(self) -> &'static str {
        match self {
            Self::Ja => "ja",
            Self::Zh => "zh",
            Self::Ko => "ko",
            Self::Es => "es",
            Self::Fr => "fr",
            Self::Pt => "pt",
            Self::Ru => "ru",
        }
    }
    /// English name, for prompts and logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::Ja => "Japanese",
            Self::Zh => "Chinese",
            Self::Ko => "Korean",
            Self::Es => "Spanish",
            Self::Fr => "French",
            Self::Pt => "Portuguese",
            Self::Ru => "Russian",
        }
    }
    pub fn script(self) -> Script {
        match self {
            Self::Ja => Script::Ja,
            Self::Zh => Script::Zh,
            Self::Ko => Script::Ko,
            Self::Es | Self::Fr | Self::Pt => Script::Latin,
            Self::Ru => Script::Cyrillic,
        }
    }
    /// The language a script vote stands for; Latin (es/fr/pt/en) and other scripts need a
    /// language check ([`latin_lang`]) or are unsupported.
    pub fn of_script(s: Script) -> Option<Self> {
        match s {
            Script::Ja => Some(Self::Ja),
            Script::Zh => Some(Self::Zh),
            Script::Ko => Some(Self::Ko),
            Script::Cyrillic => Some(Self::Ru),
            Script::Latin | Script::Other => None,
        }
    }
}

/// Language of Latin-script page text (D49): es, fr or pt by a trigram check (whatlang);
/// None for English (already the target), other languages, and text too short to judge (fewer
/// than 3 words of 3+ letters: labels, ISBNs, SFX).
pub fn latin_lang(text: &str) -> Option<Lang> {
    let words = text
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| w.chars().count() >= 3)
        .count();
    if words < 3 {
        return None;
    }
    match whatlang::detect_lang(text)? {
        whatlang::Lang::Spa => Some(Lang::Es),
        whatlang::Lang::Fra => Some(Lang::Fr),
        whatlang::Lang::Por => Some(Lang::Pt),
        _ => None,
    }
}

/// Kana/kanji mixed with more than half as many ASCII letters and digits: what charspot makes of
/// Hangul (LS1: 8 of 10 Korean pages have such a block; real Japanese rarely mixes them).
pub fn mixed_kana(text: &str) -> bool {
    let (mut kana, mut cjk, mut ascii) = (0usize, 0usize, 0usize);
    for c in text.chars() {
        let u = c as u32;
        if is_kana(u) {
            kana += 1;
            cjk += 1;
        } else if is_han(u) {
            cjk += 1;
        } else if c.is_ascii_alphanumeric() {
            ascii += 1;
        }
    }
    kana > 0 && cjk >= 2 && ascii >= 1 && ascii * 2 > cjk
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
    let mut n = [0usize; 6];
    for s in blocks {
        n[s as usize] += 1;
    }
    best(n)
}

/// The first script (in tie-break order) with the highest non-zero count.
fn best(n: [usize; 6]) -> Option<Script> {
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
        assert_eq!(script("Привет"), Some(Cyrillic));
        assert_eq!(script("ภาษาไทย"), Some(Other));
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
    fn languages() {
        assert_eq!(Lang::parse("pt-BR"), Some(Lang::Pt));
        assert_eq!(Lang::parse("ru"), Some(Lang::Ru));
        assert_eq!(Lang::parse("en"), None);
        assert_eq!(Lang::parse("auto"), None);
        assert_eq!(Lang::of_script(Cyrillic), Some(Lang::Ru));
        assert_eq!(Lang::of_script(Latin), None);
        for l in Lang::ALL {
            assert_eq!(Lang::parse(l.code()), Some(l));
        }
    }

    #[test]
    fn latin_language_check() {
        let es = "iDibs! No, mami! iSe puede saber que estas haciendo aqui? Hemos estado meses buscandote.";
        assert_eq!(latin_lang(es), Some(Lang::Es));
        assert_eq!(
            latin_lang("D'abord, il me faut quelques perles de brume de ces nuages noirs."),
            Some(Lang::Fr)
        );
        assert_eq!(
            latin_lang("Primeiro, preciso de algumas perolas de nevoa dessas nuvens negras."),
            Some(Lang::Pt)
        );
        assert_eq!(
            latin_lang("Oh, you're here already? Come on, let's go get some lunch."),
            None
        );
        // labels and SFX are too short to judge
        for s in [
            "9dIHSScaSiTE(AN7)",
            "YOTSUBA&!KIYOHIKOAZUMA ISBN978-4-04-913597-8C9979",
            "GlouGlouGlou",
            "Bueno",
        ] {
            assert_eq!(latin_lang(s), None, "{s}");
        }
    }

    #[test]
    fn mixed_kana_blocks() {
        for s in [
            "2t,01ラテのI11スレoト7Hスコ01…",
            "P王アス12ト!",
            "ッシャaebaッi",
        ] {
            assert!(mixed_kana(s), "{s}");
        }
        for s in ["よつば", "12色でいいか?", "0とう", "モフト", "ISBN 978"] {
            assert!(!mixed_kana(s), "{s}");
        }
    }

    #[test]
    fn language_codes() {
        assert_eq!(Script::of_lang("ja"), Some(Ja));
        assert_eq!(Script::of_lang("zh-Hant"), Some(Zh));
        assert_eq!(Script::of_lang("en"), Some(Latin));
        assert_eq!(Script::of_lang("ru"), Some(Cyrillic));
        assert_eq!(Script::of_lang("auto"), None);
    }
}
