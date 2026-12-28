//! Page-dialogue and SFX translation prompts (no HTTP).
//!
//! The user message is the JSON array of input lines; the CLI's OpenAI-compatible backend
//! sends `[system, user]` chat messages built from [`Prompt`].

/// System prompt for translating one page's dialogue blocks, in reading order, into English.
pub const PAGE_SYSTEM_PROMPT: &str = "\
You are a professional manga translator (Japanese or Chinese to English). \
You get every dialogue block of ONE manga page in reading order, as a JSON array of strings. \
Translate each block into natural, idiomatic English that keeps the speaker's voice, register and humor. \
Keep the same array length and order. Reply with ONLY a JSON array of strings, no commentary.";

/// System prompt for translating SFX/onomatopoeia into short ALL-CAPS English lettering.
pub const SFX_SYSTEM_PROMPT: &str = "\
You are a professional manga letterer. Input: a JSON array of Japanese or Chinese manga sound \
effects / onomatopoeia (possibly slightly garbled OCR). Translate each into the short, \
punchy English sound effect a scanlation would letter, in ALL CAPS \
(e.g. ドキッ -> THUMP!, ビクッ -> FLINCH!, はぁ -> SIGH..., ザワザワ -> MURMUR, \
ぴゅーん -> WHOOSH, スクラップ -> SCRAP). Keep the same array length and order. \
If an item is not readable as a sound effect, return an empty string for it. \
Reply with ONLY a JSON array of strings, no commentary.";

/// System prompt for one page with the previous page's source text as context (D19 depth 1).
pub const PAGE_CONTEXT_SYSTEM_PROMPT: &str = "\
You are a professional manga translator (Japanese or Chinese to English). \
You get a JSON object: \"previous_page\" holds the source text of the page before, for context only; \
\"page\" holds every dialogue block of the CURRENT page in reading order. \
Translate each \"page\" block into natural, idiomatic English that keeps the speaker's voice, register and humor, \
using the previous page only to resolve names, referents and tone. Do not translate the previous page. \
Reply with ONLY a JSON array of strings with the same length and order as \"page\", no commentary.";

/// A system + user chat prompt. `user` is the JSON array of input lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    pub system: &'static str,
    pub user: String,
}

fn build(system: &'static str, lines: &[String]) -> Result<Prompt, serde_json::Error> {
    Ok(Prompt {
        system,
        user: serde_json::to_string(lines)?,
    })
}

/// Build the page-dialogue prompt for `lines`.
pub fn page_prompt(lines: &[String]) -> Result<Prompt, serde_json::Error> {
    build(PAGE_SYSTEM_PROMPT, lines)
}

/// Page prompt with the previous page's source lines as context. With no context this is
/// exactly [`page_prompt`].
pub fn page_prompt_with_context(
    lines: &[String],
    previous: &[String],
) -> Result<Prompt, serde_json::Error> {
    if previous.is_empty() {
        return page_prompt(lines);
    }
    Ok(Prompt {
        system: PAGE_CONTEXT_SYSTEM_PROMPT,
        user: serde_json::to_string(
            &serde_json::json!({ "previous_page": previous, "page": lines }),
        )?,
    })
}

/// Build the SFX prompt for `lines`.
pub fn sfx_prompt(lines: &[String]) -> Result<Prompt, serde_json::Error> {
    build(SFX_SYSTEM_PROMPT, lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_message_is_json_array() {
        let lines = vec!["おはよう".to_string(), "a \"quote\"".to_string()];
        let p = page_prompt(&lines).unwrap();
        assert_eq!(p.system, PAGE_SYSTEM_PROMPT);
        assert_eq!(p.user, r#"["おはよう","a \"quote\""]"#);
        let s = sfx_prompt(&["ドキッ".to_string()]).unwrap();
        assert_eq!(s.system, SFX_SYSTEM_PROMPT);
        assert_eq!(s.user, r#"["ドキッ"]"#);
    }

    #[test]
    fn context_prompt_falls_back_and_wraps() {
        let lines = vec!["おはよう".to_string()];
        assert_eq!(
            page_prompt_with_context(&lines, &[]).unwrap(),
            page_prompt(&lines).unwrap()
        );
        let p = page_prompt_with_context(&lines, &["よつば".to_string()]).unwrap();
        assert_eq!(p.system, PAGE_CONTEXT_SYSTEM_PROMPT);
        assert_eq!(
            p.user,
            r#"{"page":["おはよう"],"previous_page":["よつば"]}"#
        );
    }
}
