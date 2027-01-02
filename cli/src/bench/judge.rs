//! Pairwise LLM judge of two runs' translations (`sumi bench score A --vs B --judge PROFILE`),
//! with the B1a controls: (a) both orders, a line counts only when both orders agree (else tie,
//! reported as inconsistency); (b) A-vs-A self-checks on >= 10% of pages must be ties; (c)
//! neutral labels X/Y and shuffled line order; (d) per-line verdicts on a closed rubric; (e) a
//! calibration set with injected errors the judge must catch >= 90% in both orders; (f) never a
//! judge from a translator's model family (override: --allow-same-family), borderline results
//! flagged for a second family; (g) n, consistent wins, ties, inconsistency, Wilson 95% CI.
//! Keys come from the profile and are never printed; the bench never writes the config.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use serde_json::{Value, json};

use super::metrics::{self as m, Rect};
use super::score::blocks;
use super::{ScoreArgs, read_json, read_pages, round4};
use crate::agent::{self, exit};
use crate::config;

/// Self-check share of judged pages.
const SELF_SHARE: f64 = 0.10;
const CALIB_MIN: f64 = 0.90;
const SELF_MIN: f64 = 0.90;
const MAX_LINES: usize = 40;

#[derive(Debug, Clone, Deserialize)]
pub struct Calib {
    pub source: String,
    pub clean: String,
    pub broken: String,
}

/// Built-in calibration: wrong name/term (1-10), dropped clause (11-20), flipped negation (21-30).
const CALIBRATION: [(&str, &str, &str); 30] = [
    (
        "田中さんが明日来るって。",
        "Tanaka says he's coming tomorrow.",
        "Suzuki says he's coming tomorrow.",
    ),
    (
        "ミカ、早く逃げて！",
        "Mika, run! Hurry!",
        "Yuki, run! Hurry!",
    ),
    (
        "佐藤先生に怒られた。",
        "I got scolded by Mr. Sato.",
        "I got scolded by Mr. Kato.",
    ),
    (
        "これはハルトの剣だ。",
        "This is Haruto's sword.",
        "This is Kaito's sword.",
    ),
    (
        "東京まで三時間かかる。",
        "It takes three hours to get to Tokyo.",
        "It takes three hours to get to Osaka.",
    ),
    (
        "リナのお母さんは医者なの。",
        "Rina's mother is a doctor.",
        "Rina's sister is a doctor.",
    ),
    (
        "魔王城はあの山の向こうだ。",
        "The Demon King's castle is beyond that mountain.",
        "The Dragon King's castle is beyond that mountain.",
    ),
    (
        "ケンジ君、宿題見せて。",
        "Kenji, let me see your homework.",
        "Kenta, let me see your homework.",
    ),
    (
        "火曜日に試合がある。",
        "There's a match on Tuesday.",
        "There's a match on Thursday.",
    ),
    (
        "僕の名前はソラです。",
        "My name is Sora.",
        "My name is Riku.",
    ),
    (
        "雨が降ってたけど、傘を持ってなかった。",
        "It was raining, but I didn't have an umbrella.",
        "It was raining.",
    ),
    (
        "お腹すいたから、何か食べに行こう。",
        "I'm hungry, so let's go eat something.",
        "Let's go eat something.",
    ),
    (
        "彼は強いし、頭もいい。",
        "He's strong, and smart too.",
        "He's strong.",
    ),
    (
        "走ったけど、電車に間に合わなかった。",
        "I ran, but I still missed the train.",
        "I ran for the train.",
    ),
    (
        "鍵をかけて、窓も閉めて。",
        "Lock the door, and close the window too.",
        "Lock the door.",
    ),
    (
        "明日は早いから、もう寝るね。",
        "I have an early day tomorrow, so I'm going to bed.",
        "I'm going to bed.",
    ),
    (
        "猫が好きだけど、アレルギーなんだ。",
        "I love cats, but I'm allergic.",
        "I love cats.",
    ),
    (
        "手紙を読んで、泣いてしまった。",
        "I read the letter and ended up crying.",
        "I read the letter.",
    ),
    (
        "約束したのに、来なかった。",
        "He promised, but he didn't come.",
        "He didn't come.",
    ),
    (
        "ここで待ってて、すぐ戻るから。",
        "Wait here, I'll be right back.",
        "Wait here.",
    ),
    ("私は行かない。", "I'm not going.", "I'm going."),
    ("それは嘘じゃない。", "That's not a lie.", "That's a lie."),
    (
        "もう怖くないよ。",
        "I'm not scared anymore.",
        "I'm still scared.",
    ),
    (
        "彼女は怒ってなかった。",
        "She wasn't angry.",
        "She was angry.",
    ),
    (
        "全然痛くない。",
        "It doesn't hurt at all.",
        "It really hurts.",
    ),
    (
        "君のせいじゃない。",
        "It's not your fault.",
        "It's your fault.",
    ),
    ("まだ終わってない！", "It's not over yet!", "It's over!"),
    (
        "彼を信じてる。",
        "I believe in him.",
        "I don't believe in him.",
    ),
    (
        "この店は高くない。",
        "This shop isn't expensive.",
        "This shop is expensive.",
    ),
    ("絶対に諦めない！", "I'll never give up!", "I'll give up!"),
];

const SYSTEM: &str = "You are a strict evaluator of manga translations into English. For each \
line you get the source text and two candidate translations, X and Y. Judge each line on its own \
with this rubric only: meaning accuracy; omissions or additions; names and terms; speaker and \
register; naturalness. Pick the better candidate, or \"tie\" when they are equally good or say the \
same thing. Identical candidates are always \"tie\". The labels X and Y carry no meaning and their \
order is random. Answer with JSON only: {\"verdicts\":[{\"line\":1,\"better\":\"X\"|\"Y\"|\"tie\",\
\"why\":\"meaning|omission|names|register|naturalness|same\"}]}";

/// Deterministic xorshift64 for label sides and line order.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

/// Model family: leading letters of the model name without an org prefix (qwen, gemini, gpt).
pub fn family(model: &str) -> String {
    let base = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    base.chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect()
}

/// Model families of the translator profiles a run routed to (from run.json; local = none).
fn run_families(run: &Path) -> Result<Vec<String>> {
    let r = read_json(&run.join("run.json"))?;
    let t = &r["identity"]["translators"];
    let mut names: Vec<String> = t["route"]
        .as_object()
        .map(|o| {
            o.values()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    names.push("default".into());
    Ok(names
        .iter()
        .filter_map(|n| t["profiles"][n]["model"].as_str())
        .map(family)
        .filter(|f| !f.is_empty())
        .collect())
}

/// One line to judge: source and the two candidates (a = run A).
#[derive(Debug, Clone)]
pub struct Item {
    pub key: String,
    pub source: String,
    pub a: String,
    pub b: String,
}

/// Which run won a line in one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Win {
    A,
    B,
    Tie,
}

/// Outcome of both orders of one line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    A,
    B,
    Tie,
    Inconsistent,
    Missing,
}

pub fn combine(o1: Option<Win>, o2: Option<Win>) -> Outcome {
    match (o1, o2) {
        (Some(x), Some(y)) if x == y => match x {
            Win::A => Outcome::A,
            Win::B => Outcome::B,
            Win::Tie => Outcome::Tie,
        },
        (Some(_), Some(_)) => Outcome::Inconsistent,
        _ => Outcome::Missing,
    }
}

fn snip(s: &str) -> String {
    s.chars().take(160).collect()
}

/// Verdicts by 0-based line from the judge's text: (line, 'X' | 'Y' | 'T'). None when the JSON is
/// missing or covers no line.
pub fn parse(text: &str, n: usize) -> Option<Vec<(usize, char)>> {
    let (i, j) = (text.find('{')?, text.rfind('}')?);
    let v: Value = serde_json::from_str(text.get(i..=j)?).ok()?;
    let out: Vec<(usize, char)> = v["verdicts"]
        .as_array()?
        .iter()
        .filter_map(|x| {
            let line = x["line"].as_u64()? as usize;
            let w = match x["better"].as_str()?.trim().to_ascii_uppercase().as_str() {
                "X" => 'X',
                "Y" => 'Y',
                "TIE" => 'T',
                _ => return None,
            };
            (1..=n).contains(&line).then_some((line - 1, w))
        })
        .collect();
    (!out.is_empty()).then_some(out)
}

struct Judge {
    settings: sumi_translate::OpenAiSettings,
    rng: Rng,
    requests: usize,
}

impl Judge {
    /// One request; `a_is_x` puts candidate a under label X. Returns a verdict per item key.
    fn ask(&mut self, items: &[Item], a_is_x: bool) -> Result<HashMap<String, Win>> {
        let mut order: Vec<usize> = (0..items.len()).collect();
        self.rng.shuffle(&mut order);
        let lines: Vec<Value> = order
            .iter()
            .enumerate()
            .map(|(n, &i)| {
                let it = &items[i];
                let (x, y) = if a_is_x {
                    (&it.a, &it.b)
                } else {
                    (&it.b, &it.a)
                };
                json!({ "line": n + 1, "source": it.source, "X": x, "Y": y })
            })
            .collect();
        let user = format!(
            "Judge these {} lines.\n{}",
            lines.len(),
            serde_json::to_string_pretty(&lines)?
        );
        let mut last = anyhow!("no answer");
        for _ in 0..2 {
            match self.call(&user) {
                Ok(text) => match parse(&text, lines.len()) {
                    Some(v) => {
                        let mut out = HashMap::new();
                        for (n, w) in v {
                            let win = match (w, a_is_x) {
                                ('X', true) | ('Y', false) => Win::A,
                                ('Y', true) | ('X', false) => Win::B,
                                _ => Win::Tie,
                            };
                            out.insert(items[order[n]].key.clone(), win);
                        }
                        return Ok(out);
                    }
                    None => last = anyhow!("unparseable verdicts: {}", snip(&text)),
                },
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    fn call(&mut self, user: &str) -> Result<String> {
        self.requests += 1;
        let s = &self.settings;
        let mut payload = json!({
            "model": s.model_name(),
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
        });
        let neg = s.negotiated.for_endpoint(&s.base_url, s.model_name());
        if let Some(e) = sumi_translate::caps::plan(s.reasoning, &s.caps.reasoning, &neg).value() {
            payload["reasoning_effort"] = json!(e);
        }
        let agent = sumi_runtime::http::agent(Some(s.timeout), None, None);
        let url = format!("{}/chat/completions", s.base_url.trim_end_matches('/'));
        let mut req = agent
            .post(&url)
            .config()
            .http_status_as_error(false)
            .build()
            .header("Content-Type", "application/json");
        if let Some(k) = s.api_key.as_deref().filter(|k| !k.is_empty()) {
            req = req.header("Authorization", &format!("Bearer {k}"));
        }
        let mut resp = req
            .send(payload.to_string().as_bytes())
            .map_err(|e| anyhow!("judge request failed: {e}"))?;
        let status = resp.status().as_u16();
        let body = resp.body_mut().read_to_string().unwrap_or_default();
        anyhow::ensure!(
            (200..300).contains(&status),
            "judge HTTP {status}: {}",
            snip(&body)
        );
        let v: Value = serde_json::from_str(&body).context("judge reply is not JSON")?;
        Ok(v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .to_string())
    }
}

/// Lines of one page both runs translated, matched by box (IoU >= 0.5), SFX excluded.
fn page_items(a: &Path, b: &Path, id: &str) -> Result<Vec<Item>> {
    let (ba, bb) = (blocks(a, id)?, blocks(b, id)?);
    let ra: Vec<Rect> = ba.iter().map(|x| x.rect).collect();
    let rb: Vec<Rect> = bb.iter().map(|x| x.rect).collect();
    Ok(m::match_greedy(&ra, &rb, 0.5)
        .into_iter()
        .filter(|(i, j)| {
            let (x, y) = (&ba[*i], &bb[*j]);
            x.kind != "sfx"
                && !x.text.trim().is_empty()
                && !x.translation.trim().is_empty()
                && !y.translation.trim().is_empty()
        })
        .take(MAX_LINES)
        .map(|(i, j)| Item {
            key: format!("{id}#{i}"),
            source: ba[i].text.clone(),
            a: ba[i].translation.clone(),
            b: bb[j].translation.clone(),
        })
        .collect())
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Tally {
    pub a: usize,
    pub b: usize,
    pub tie: usize,
    pub inconsistent: usize,
    pub missing: usize,
}

impl Tally {
    pub fn add(&mut self, o: Outcome) {
        match o {
            Outcome::A => self.a += 1,
            Outcome::B => self.b += 1,
            Outcome::Tie => self.tie += 1,
            Outcome::Inconsistent => self.inconsistent += 1,
            Outcome::Missing => self.missing += 1,
        }
    }
    pub fn merge(&mut self, o: &Tally) {
        self.a += o.a;
        self.b += o.b;
        self.tie += o.tie;
        self.inconsistent += o.inconsistent;
        self.missing += o.missing;
    }
    /// Judged lines (both orders answered).
    pub fn n(&self) -> usize {
        self.a + self.b + self.tie + self.inconsistent
    }
}

pub fn run(
    a: &ScoreArgs,
    profile: &str,
    run_a: &Path,
    run_b: &Path,
    recs: &[Value],
) -> Result<Value> {
    let t = config::translate_cfg();
    let p = t.profiles.get(profile).ok_or_else(|| {
        agent::usage(format!(
            "no translator profile {profile:?} in [translate.profiles] (sumi doctor --json lists them)"
        ))
    })?;
    let mut settings = config::profile_settings(profile, p)?;
    settings.sink = None;
    let jf = family(settings.model_name());
    let mut fams = run_families(run_a)?;
    fams.extend(run_families(run_b)?);
    if fams.contains(&jf) && !a.allow_same_family {
        return Err(agent::coded(
            exit::USAGE,
            "judge_same_family",
            format!(
                "judge model family {jf:?} also translated one of the runs; pick another profile or pass --allow-same-family"
            ),
        ));
    }
    let mut j = Judge {
        settings,
        rng: Rng::new(a.seed),
        requests: 0,
    };
    let progress = |what: &str, done: usize, of: usize| {
        if a.json {
            agent::emit(&json!({ "event": "judge", "step": what, "done": done, "of": of }));
        } else {
            eprintln!("judge {what}: {done}/{of}");
        }
    };

    // (e) calibration: clean (a) vs broken (b), both orders, 10 lines per request
    let calib: Vec<Calib> = match &a.calibration {
        Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?)
            .with_context(|| format!("calibration {}", p.display()))?,
        None => CALIBRATION
            .iter()
            .map(|(s, c, b)| Calib {
                source: s.to_string(),
                clean: c.to_string(),
                broken: b.to_string(),
            })
            .collect(),
    };
    let citems: Vec<Item> = calib
        .iter()
        .enumerate()
        .map(|(i, c)| Item {
            key: format!("cal#{i}"),
            source: c.source.clone(),
            a: c.clean.clone(),
            b: c.broken.clone(),
        })
        .collect();
    let (mut clean1, mut clean2) = (0usize, 0usize);
    for (k, chunk) in citems.chunks(10).enumerate() {
        let v1 = j.ask(chunk, true)?;
        let v2 = j.ask(chunk, false)?;
        clean1 += v1.values().filter(|w| **w == Win::A).count();
        clean2 += v2.values().filter(|w| **w == Win::A).count();
        progress(
            "calibration",
            ((k + 1) * 10).min(citems.len()),
            citems.len(),
        );
    }
    let n_cal = citems.len().max(1) as f64;
    let (r1, r2) = (clean1 as f64 / n_cal, clean2 as f64 / n_cal);
    let calib_ok = r1 >= CALIB_MIN && r2 >= CALIB_MIN;

    // pages both runs produced, negatives excluded
    let b_ok: HashMap<String, bool> = read_pages(run_b)?
        .iter()
        .map(|r| {
            (
                r["id"].as_str().unwrap_or_default().to_string(),
                r["ok"] == true,
            )
        })
        .collect();
    let mut ids: Vec<String> = recs
        .iter()
        .filter(|r| r["ok"] == true && r["split"] != "negative")
        .filter_map(|r| r["id"].as_str().map(str::to_string))
        .filter(|id| b_ok.get(id) == Some(&true))
        .collect();
    if let Some(n) = a.judge_pages {
        ids.truncate(n);
    }
    let n_self = ((ids.len() as f64 * SELF_SHARE).ceil() as usize).min(ids.len());
    let mut pairs = Tally::default();
    let mut selfc = Tally::default();
    let mut per_page = serde_json::Map::new();
    let mut errors = Vec::new();
    for (k, id) in ids.iter().enumerate() {
        let items = page_items(run_a, run_b, id)?;
        if items.is_empty() {
            progress("pages", k + 1, ids.len());
            continue;
        }
        let res = (|| -> Result<Tally> {
            let v1 = j.ask(&items, true)?;
            let v2 = j.ask(&items, false)?;
            let mut t = Tally::default();
            for it in &items {
                t.add(combine(v1.get(&it.key).copied(), v2.get(&it.key).copied()));
            }
            Ok(t)
        })();
        match res {
            Ok(t) => {
                pairs.merge(&t);
                per_page.insert(
                    id.clone(),
                    json!({ "a": t.a, "b": t.b, "tie": t.tie, "inconsistent": t.inconsistent, "missing": t.missing }),
                );
            }
            Err(e) => errors.push(format!("{id}: {e:#}")),
        }
        // (b) A-vs-A on the first pages: both candidates are run A's text
        if k < n_self {
            let same: Vec<Item> = items
                .iter()
                .map(|it| Item {
                    b: it.a.clone(),
                    ..it.clone()
                })
                .collect();
            match j.ask(&same, true) {
                Ok(v) => {
                    for it in &same {
                        selfc.add(match v.get(&it.key) {
                            Some(Win::Tie) => Outcome::Tie,
                            Some(_) => Outcome::Inconsistent,
                            None => Outcome::Missing,
                        });
                    }
                }
                Err(e) => errors.push(format!("{id} self-check: {e:#}")),
            }
        }
        progress("pages", k + 1, ids.len());
    }
    let self_n = selfc.tie + selfc.inconsistent;
    let self_rate = (self_n > 0).then_some(selfc.tie as f64 / self_n as f64);
    let self_ok = self_rate.is_some_and(|r| r >= SELF_MIN);
    let n = pairs.n();
    let a_rate = (n > 0).then_some(pairs.a as f64 / n as f64);
    let b_rate = (n > 0).then_some(pairs.b as f64 / n as f64);
    let ci = m::wilson(pairs.b, n);
    let decided = pairs.a + pairs.b;
    let share_b = (decided > 0).then_some(pairs.b as f64 / decided as f64);
    let borderline =
        share_b.is_some_and(|s| (0.40..=0.45).contains(&s) || (0.55..=0.60).contains(&s));
    let valid = calib_ok && self_ok && errors.is_empty();
    let pct = |r: Option<f64>| r.map_or("-".to_string(), |r| format!("{:.1}%", r * 100.0));
    let summary = format!(
        "{n} lines: B {} / A {} / tie {} / inconsistent {}; B consistent-win {} CI {}; \
         calibration {:.0}%/{:.0}% {}; self-check {} {}{}",
        pairs.b,
        pairs.a,
        pairs.tie,
        pairs.inconsistent,
        pct(b_rate),
        ci.map_or("-".into(), |(l, h)| format!(
            "[{:.1}%, {:.1}%]",
            l * 100.0,
            h * 100.0
        )),
        r1 * 100.0,
        r2 * 100.0,
        if calib_ok { "ok" } else { "REJECTED" },
        pct(self_rate),
        if self_ok { "ok" } else { "INVALID" },
        if borderline {
            "; borderline: confirm with a second model family"
        } else {
            ""
        },
    );
    Ok(json!({
        "profile": profile,
        "model": j.settings.model_name(),
        "family": jf,
        "seed": a.seed,
        "requests": j.requests,
        "valid": valid,
        "calibration": {
            "n": citems.len(), "clean_rate_order1": round4(r1), "clean_rate_order2": round4(r2),
            "min": CALIB_MIN, "passed": calib_ok,
        },
        "self_check": {
            "pages": n_self, "lines": self_n, "ties": selfc.tie,
            "tie_rate": self_rate.map(round4), "min": SELF_MIN, "passed": self_ok,
        },
        "pairs": {
            "pages": per_page.len(), "n": n, "a_wins": pairs.a, "b_wins": pairs.b,
            "ties": pairs.tie, "inconsistent": pairs.inconsistent, "missing": pairs.missing,
            "inconsistency_rate": (n > 0).then(|| round4(pairs.inconsistent as f64 / n as f64)),
            "a_win_rate": a_rate.map(round4), "b_win_rate": b_rate.map(round4),
            "b_win_ci95": ci.map(|(l, h)| [round4(l), round4(h)]),
            "b_share_of_decided": share_b.map(round4),
        },
        "borderline": borderline,
        "errors": errors,
        "per_page": per_page,
        "summary": summary,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families() {
        assert_eq!(family("Qwen4-35B-A3B-STQ"), "qwen");
        assert_eq!(family("google/gemini-3.5-flash"), "gemini");
        assert_eq!(family("gpt-5-mini"), "gpt");
    }

    #[test]
    fn both_orders_must_agree() {
        assert_eq!(combine(Some(Win::A), Some(Win::A)), Outcome::A);
        assert_eq!(combine(Some(Win::A), Some(Win::B)), Outcome::Inconsistent);
        assert_eq!(combine(Some(Win::Tie), Some(Win::Tie)), Outcome::Tie);
        assert_eq!(combine(None, Some(Win::B)), Outcome::Missing);
    }

    #[test]
    fn parses_verdicts_in_prose() {
        let t = "Sure.\n```json\n{\"verdicts\":[{\"line\":2,\"better\":\"y\"},{\"line\":1,\"better\":\"tie\"},{\"line\":9,\"better\":\"X\"}]}\n```";
        assert_eq!(parse(t, 2), Some(vec![(1, 'Y'), (0, 'T')]));
        assert_eq!(parse("no json", 2), None);
    }

    #[test]
    fn shuffle_is_seeded_permutation() {
        let mut v: Vec<u32> = (0..20).collect();
        Rng::new(7).shuffle(&mut v);
        let mut w: Vec<u32> = (0..20).collect();
        Rng::new(7).shuffle(&mut w);
        assert_eq!(v, w);
        let mut s = v.clone();
        s.sort();
        assert_eq!(s, (0..20).collect::<Vec<_>>());
        assert_ne!(v, (0..20).collect::<Vec<_>>());
    }
}
