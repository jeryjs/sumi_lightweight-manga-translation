//! SFX fallback when the curated lexicon misses: kana -> Hepburn romaji, the usual
//! scanlation convention for untranslatable onomatopoeia (e.g. にぃ -> NII, えー -> EE).
//! Input goes through `sumi_sfx::normalise` (NFKC, katakana folded to hiragana, symbols
//! dropped). Anything with kanji returns None: no reading, so the block stays untouched.

fn base(c: char) -> Option<&'static str> {
    Some(match c {
        'あ' => "a",
        'い' => "i",
        'う' => "u",
        'え' => "e",
        'お' => "o",
        'か' => "ka",
        'き' => "ki",
        'く' => "ku",
        'け' => "ke",
        'こ' => "ko",
        'が' => "ga",
        'ぎ' => "gi",
        'ぐ' => "gu",
        'げ' => "ge",
        'ご' => "go",
        'さ' => "sa",
        'し' => "shi",
        'す' => "su",
        'せ' => "se",
        'そ' => "so",
        'ざ' => "za",
        'じ' => "ji",
        'ず' => "zu",
        'ぜ' => "ze",
        'ぞ' => "zo",
        'た' => "ta",
        'ち' => "chi",
        'つ' => "tsu",
        'て' => "te",
        'と' => "to",
        'だ' => "da",
        'ぢ' => "ji",
        'づ' => "zu",
        'で' => "de",
        'ど' => "do",
        'な' => "na",
        'に' => "ni",
        'ぬ' => "nu",
        'ね' => "ne",
        'の' => "no",
        'は' => "ha",
        'ひ' => "hi",
        'ふ' => "fu",
        'へ' => "he",
        'ほ' => "ho",
        'ば' => "ba",
        'び' => "bi",
        'ぶ' => "bu",
        'べ' => "be",
        'ぼ' => "bo",
        'ぱ' => "pa",
        'ぴ' => "pi",
        'ぷ' => "pu",
        'ぺ' => "pe",
        'ぽ' => "po",
        'ま' => "ma",
        'み' => "mi",
        'む' => "mu",
        'め' => "me",
        'も' => "mo",
        'や' => "ya",
        'ゆ' => "yu",
        'よ' => "yo",
        'ら' => "ra",
        'り' => "ri",
        'る' => "ru",
        'れ' => "re",
        'ろ' => "ro",
        'わ' => "wa",
        'ゐ' => "wi",
        'ゑ' => "we",
        'を' => "wo",
        'ん' => "n",
        'ゔ' => "vu",
        _ => return None,
    })
}

fn small_vowel(c: char) -> Option<char> {
    Some(match c {
        'ぁ' => 'a',
        'ぃ' => 'i',
        'ぅ' => 'u',
        'ぇ' => 'e',
        'ぉ' => 'o',
        _ => return None,
    })
}

fn small_y(c: char) -> Option<&'static str> {
    Some(match c {
        'ゃ' => "ya",
        'ゅ' => "yu",
        'ょ' => "yo",
        'ゎ' => "wa",
        _ => return None,
    })
}

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'i' | 'u' | 'e' | 'o')
}

/// Romaji syllables of normalised hiragana; None if any char has no kana reading.
fn syllables(n: &str) -> Option<Vec<String>> {
    let mut out: Vec<String> = Vec::new();
    let mut double = false;
    for c in n.chars() {
        if c == 'っ' {
            double = true;
            continue;
        }
        if c == 'ー' {
            // long mark repeats the previous vowel
            if let Some(v) = out
                .last()
                .and_then(|s| s.chars().last())
                .filter(|&v| is_vowel(v))
            {
                out.push(v.to_string());
            }
            continue;
        }
        if let Some(y) = small_y(c) {
            match out.last_mut() {
                Some(prev) if prev.len() > 1 && prev.ends_with('i') => {
                    prev.pop();
                    // shi/chi/ji + ya -> sha/cha/ja; ki + ya -> kya
                    if prev.ends_with("sh") || prev.ends_with("ch") || prev.ends_with('j') {
                        prev.push_str(&y[1..]);
                    } else {
                        prev.push_str(y);
                    }
                }
                _ => out.push(y.to_string()),
            }
            continue;
        }
        if let Some(v) = small_vowel(c) {
            match out.last_mut() {
                Some(prev) if prev.ends_with(v) => prev.push(v), // はぁ -> haa
                Some(prev)
                    if [
                        "fu", "vu", "tsu", "te", "de", "u", "chi", "shi", "ji", "ku", "gu",
                    ]
                    .contains(&prev.as_str()) =>
                {
                    prev.pop(); // ふぁ -> fa, てぃ -> ti, うぇ -> we
                    prev.push(v);
                }
                Some(prev) => prev.push(v),
                None => out.push(v.to_string()),
            }
            continue;
        }
        let mut s = base(c)?.to_string();
        if double {
            let first = s.chars().next()?;
            if s.starts_with("ch") {
                s.insert(0, 't');
            } else if !is_vowel(first) && first != 'n' {
                s.insert(0, first);
            }
            double = false;
        }
        out.push(s);
    }
    Some(out)
}

/// Uppercase romaji for an SFX the lexicon does not know; None if unreadable/empty.
pub fn sfx_romaji(text: &str) -> Option<String> {
    let n = sumi_sfx::normalise(text);
    if n.is_empty() {
        return None;
    }
    let s: String = syllables(&n)?.concat();
    (!s.is_empty()).then(|| s.to_uppercase())
}

/// Romaji worth lettering: None for OCR noise (latin/digits mixed in), vowel-only grunts of
/// at most two letters (う, えー) and single-mora sounds; those keep the original art.
pub fn sfx_fallback(text: &str) -> Option<String> {
    if text.chars().any(|c| c.is_ascii_alphanumeric()) {
        return None;
    }
    let r = sfx_romaji(text)?;
    let consonant = r.chars().any(|c| !"AEIOU".contains(c));
    (r.chars().count() >= 3 || (consonant && r.chars().count() >= 2)).then_some(r)
}

#[cfg(test)]
mod tests {
    use super::{sfx_fallback, sfx_romaji};

    #[test]
    fn fallback_skips_noise() {
        assert_eq!(sfx_fallback("…う"), None);
        assert_eq!(sfx_fallback("えー"), None);
        assert_eq!(sfx_fallback("ッシャaebaッi"), None);
        assert_eq!(sfx_fallback("にぃ").as_deref(), Some("NII"));
        assert_eq!(sfx_fallback("♡こたえ♡ー").as_deref(), Some("KOTAEE"));
        assert_eq!(sfx_fallback("ガチャ").as_deref(), Some("GACHA"));
    }

    #[test]
    fn hepburn_basics() {
        assert_eq!(sfx_romaji("にぃ").as_deref(), Some("NII"));
        assert_eq!(sfx_romaji("えー").as_deref(), Some("EE"));
        assert_eq!(sfx_romaji("…う").as_deref(), Some("U"));
        assert_eq!(sfx_romaji("シャッ").as_deref(), Some("SHA"));
        assert_eq!(sfx_romaji("ガチャ").as_deref(), Some("GACHA"));
        assert_eq!(sfx_romaji("キュッ").as_deref(), Some("KYU"));
        assert_eq!(sfx_romaji("バッタン").as_deref(), Some("BATTAN"));
        assert_eq!(sfx_romaji("ボッチャン").as_deref(), Some("BOTCHAN"));
        assert_eq!(sfx_romaji("はぁ").as_deref(), Some("HAA"));
        assert_eq!(sfx_romaji("ファ").as_deref(), Some("FA"));
        assert_eq!(sfx_romaji("ゴゴゴ").as_deref(), Some("GOGOGO"));
    }

    #[test]
    fn unreadable_is_none() {
        assert_eq!(sfx_romaji("♪"), None);
        assert_eq!(sfx_romaji("ISBN"), None);
        assert_eq!(sfx_romaji("音"), None); // kanji: no reading
        assert_eq!(sfx_romaji("ッ"), None);
    }
}
