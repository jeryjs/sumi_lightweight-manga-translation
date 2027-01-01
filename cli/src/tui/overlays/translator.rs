//! Translator overlay (`T`; D40/U6). On top: the route of each page language (Japanese, Chinese,
//! other scripts) to the local catalogue translator or a named endpoint profile. Two tabs:
//! Local (the catalogue translate models per language) and Endpoints (profiles: preset, base URL,
//! model with Fetch models, key source: OS keyring by default, env var, plaintext only by explicit
//! choice). Test runs the real sumi-translate client on a fixed 2-line Japanese sample. Network,
//! keyring and file work run on threads and report as [`ProbeMsg`]; nothing blocks the UI.

use super::super::toast::Kind;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::time::Duration;

use anyhow::Context;
use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::Line;

use sumi::config::{KeySource, Profile, Translate};
use sumi::secrets;
use sumi_engine::catalog::Stage;
use sumi_translate::profile::{self as prof, PRESETS, SAMPLE};

use super::super::commands::{Cmd, Scope, labeled};
use super::super::shell::{Effect, Layer, Msg, centered, overlay_box};
use super::super::state::State;
use super::super::theme as t;
use super::super::widgets::text_input::{Edit, TextInput};
use super::super::widgets::{Btn, Flow, Scroll, ScrollOp, Ui, clip, line, row_bg};

/// Route rows: (config key, label).
const LANGS: [(&str, &str); 3] = [("ja", "Japanese"), ("zh", "Chinese"), ("default", "Other")];
const SOURCES: [&str; 4] = ["OS keyring", "Env var", "Plaintext", "No key"];
const REASONING: [&str; 3] = ["lowest", "off", "provider"];
const VISION: [&str; 3] = ["auto", "yes", "no"];
/// Label column width.
const XV: u16 = 13;
/// Fetched model rows shown at once (type to narrow).
const PICKS: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq)]
enum F {
    Name,
    Url,
    Model,
    Key,
    Env,
    /// global custom instructions (on the Translator, not a profile)
    Instructions,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum A {
    Tab(usize),
    /// (route row, 0 = local else profile index + 1)
    Route(usize, usize),
    Profile(usize),
    New,
    Preset(usize),
    Field(F),
    Fetch,
    Pick(usize),
    Src(usize),
    Reveal,
    /// per profile: index into REASONING
    Reasoning(usize),
    /// per profile: index into VISION
    PVision(usize),
    /// global: send the page image
    SendImage(bool),
    Test,
    Delete,
    Save,
    Close,
    Body,
}

/// Results of the overlay's background work.
#[derive(Debug)]
pub enum ProbeMsg {
    Test {
        uid: u64,
        name: String,
        print: u64,
        r: Result<Box<prof::Probe>, String>,
    },
    Models {
        uid: u64,
        r: Result<Vec<String>, String>,
    },
    Stored {
        uid: u64,
        r: Result<bool, String>,
    },
    Saved(Result<String, String>),
}

/// Identity of what a test checked (endpoint, model, key source); a change makes it untested.
fn print(p: &Profile) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (
        &p.base_url,
        &p.model,
        &p.api_key_ref,
        &p.api_key_env,
        &p.api_key,
    )
        .hash(&mut h);
    h.finish()
}

/// Test state of a profile this session: Some(true) passed, Some(false) failed, None untested.
pub fn tested(st: &State, name: &str, p: &Profile) -> Option<bool> {
    st.tested
        .get(name)
        .filter(|(f, _)| *f == print(p))
        .map(|(_, ok)| *ok)
}

/// The part of a [`ProbeMsg`] that outlives the overlay (test results, a finished save).
pub fn record(st: &mut State, m: &ProbeMsg) {
    match m {
        ProbeMsg::Test { name, print, r, .. } => {
            st.tested.insert(
                name.clone(),
                (*print, r.as_ref().is_ok_and(|p| p.missing == 0)),
            );
        }
        ProbeMsg::Saved(Ok(msg)) => {
            st.refresh_models();
            st.say(Kind::Ok, msg.clone());
        }
        _ => {}
    }
}

/// One-line description of the translator in effect for the session's source language, and
/// whether a routed endpoint is untested or failed its test.
pub fn summary(st: &State) -> (String, bool) {
    if st.opts.backend == "local" {
        return (
            "Local · offline for every language (--backend local)".into(),
            false,
        );
    }
    let cfg = sumi::config::translate_cfg();
    let mut warn = false;
    let parts: Vec<(&str, String)> = sumi_translate::reachable(&st.opts.lang)
        .into_iter()
        .filter(|l| sumi_translate::ROUTED.contains(l))
        .map(|l| {
            let target = cfg.target(l);
            let d = match cfg.profiles.get(&target) {
                // a local route follows the engine language (sumi_translate::slot)
                None if sumi_translate::primary(&st.opts.lang) == "zh" => {
                    "Local · Opus-MT".to_string()
                }
                None => "Local · FumetoTranslate".to_string(),
                Some(p) => {
                    let badge = match tested(st, &target, p) {
                        Some(true) => "",
                        Some(false) => "✗ test failed · ",
                        None => "⚠ untested · ",
                    };
                    warn |= !badge.is_empty();
                    let m = if p.model.is_empty() {
                        "<no model>"
                    } else {
                        p.model.as_str()
                    };
                    // the badge leads so a narrow line never clips it away
                    format!("{badge}Endpoint · {target} · {m}")
                }
            };
            (l, d)
        })
        .collect();
    let s = if parts.iter().all(|p| p.1 == parts[0].1) {
        parts[0].1.clone()
    } else {
        parts
            .iter()
            .map(|(l, d)| format!("{l}: {d}"))
            .collect::<Vec<_>>()
            .join("   ")
    };
    (s, warn)
}

/// A profile being edited.
struct PEdit {
    uid: u64,
    /// (name, profile) as loaded from sumi.toml; None = new
    orig: Option<(String, Profile)>,
    name: TextInput,
    preset: usize,
    url: TextInput,
    model: TextInput,
    /// index into [`SOURCES`]
    src: usize,
    /// keyring: a new key to store (empty = keep the stored one); plaintext: the key
    key: TextInput,
    env: TextInput,
    /// keyring entry exists (checked on a thread); None = checking
    stored: Option<Result<bool, String>>,
    fetched: Option<Result<Vec<String>, String>>,
    fetching: bool,
    test: Option<Result<Box<prof::Probe>, String>>,
    testing: bool,
    /// index into REASONING / VISION
    reasoning: usize,
    vision: usize,
}

impl PEdit {
    fn new(uid: u64, orig: Option<(String, Profile)>, name: &str, p: &Profile) -> Self {
        let src = match p.key_source() {
            KeySource::Keyring(_) => 0,
            KeySource::Env(_) => 1,
            KeySource::Plain(_) => 2,
            KeySource::None => 3,
        };
        Self {
            uid,
            orig,
            name: TextInput::new(name),
            preset: PRESETS
                .iter()
                .position(|q| q.0 == p.preset)
                .unwrap_or(PRESETS.len() - 1),
            url: TextInput::new(&p.base_url),
            model: TextInput::new(&p.model),
            src,
            key: TextInput::secret(p.api_key.as_deref().unwrap_or("")),
            env: TextInput::new(p.api_key_env.as_deref().unwrap_or("")),
            stored: None,
            fetched: None,
            fetching: false,
            test: None,
            testing: false,
            reasoning: REASONING
                .iter()
                .position(|r| *r == p.reasoning)
                .unwrap_or(0),
            vision: VISION.iter().position(|v| *v == p.vision).unwrap_or(0),
        }
    }

    fn label(&self) -> String {
        let n = self.name.value();
        let n = n.trim();
        if n.is_empty() {
            "(unnamed)".into()
        } else {
            n.to_string()
        }
    }

    /// The profile as Save writes it (a keyring key is never in it).
    fn profile(&self) -> Profile {
        let name = self.label();
        Profile {
            preset: PRESETS[self.preset].0.to_string(),
            base_url: self.url.value().trim().to_string(),
            model: self.model.value().trim().to_string(),
            api_key_ref: (self.src == 0).then(|| secrets::reference(&name)),
            api_key_env: (self.src == 1).then(|| self.env.value().trim().to_string()),
            api_key: (self.src == 2).then(|| self.key.value()),
            // defaults stay out of the file
            reasoning: if self.reasoning == 0 {
                String::new()
            } else {
                REASONING[self.reasoning].into()
            },
            vision: if self.vision == 0 {
                String::new()
            } else {
                VISION[self.vision].into()
            },
            // sumi's own record of rejected call shapes is kept (it resets itself on url/model change)
            negotiated: self.orig.as_ref().and_then(|(_, p)| p.negotiated.clone()),
        }
    }

    /// Keyring reference of the loaded profile, if it used the keyring.
    fn old_ref(&self) -> Option<String> {
        self.orig.as_ref().and_then(|(_, p)| p.api_key_ref.clone())
    }

    fn input(&mut self, f: F) -> &mut TextInput {
        match f {
            F::Name => &mut self.name,
            F::Url => &mut self.url,
            F::Model => &mut self.model,
            F::Key => &mut self.key,
            F::Env => &mut self.env,
            F::Instructions => unreachable!("instructions are not a profile field"),
        }
    }
}

/// The key a test / model fetch uses: a typed keyring key, else the stored one (under the
/// loaded name until Save moves it), else the profile's own source.
fn key_for(p: &Profile, typed: &str, old_ref: Option<String>) -> anyhow::Result<Option<String>> {
    if let Some(r) = &p.api_key_ref {
        if !typed.is_empty() {
            return Ok(Some(typed.to_string()));
        }
        let r = old_ref.unwrap_or_else(|| r.clone());
        return secrets::get(&r)?
            .map(Some)
            .with_context(|| format!("nothing stored in the OS keyring under {r}: paste the key"));
    }
    sumi::config::resolve_key(p)
}

enum KeyOp {
    Set(String, String),
    Move(String, String),
    Require(String),
    Delete(String),
}

pub struct Translator {
    tab: usize,
    /// global `[translate] instructions` / `vision` (server defaults, `sumi run`)
    instructions: TextInput,
    send_image: bool,
    /// per route row: None = local, else the uid of a profile
    route: [Option<u64>; 3],
    profs: Vec<PEdit>,
    sel: usize,
    /// loaded profiles deleted in this session (their keyring entries go on Save)
    removed: Vec<Profile>,
    next_uid: u64,
    /// catalogue translate models: (line, Some(installed)) or (notes, None)
    local: Vec<(String, Option<bool>)>,
    /// fetched model ids shown in the last draw ([`A::Pick`])
    shown: Vec<String>,
    dirty: bool,
    saving: bool,
    /// a Test / Fetch result arrived: scroll it into view on the next draw (1 test, 2 models)
    pending_reveal: u8,
    /// virtual rows (start, height) of the last Test result and model list
    test_at: (u16, u16),
    fetch_at: (u16, u16),
    status: String,
    scroll: Scroll,
    ui: Ui<A>,
    area: Rect,
}

impl Translator {
    pub fn open(st: &State) -> Self {
        let cfg = sumi::config::translate_cfg();
        let mut s = Self {
            tab: 0,
            instructions: TextInput::new(&cfg.instructions),
            send_image: cfg.vision,
            route: [None; 3],
            profs: Vec::new(),
            sel: 0,
            removed: Vec::new(),
            next_uid: 1,
            local: local_models(),
            shown: Vec::new(),
            dirty: false,
            saving: false,
            pending_reveal: 0,
            test_at: (0, 0),
            fetch_at: (0, 0),
            status: String::new(),
            scroll: Scroll::default(),
            ui: Ui::default(),
            area: Rect::default(),
        };
        for (name, p) in &cfg.profiles {
            let uid = s.uid();
            s.profs
                .push(PEdit::new(uid, Some((name.clone(), p.clone())), name, p));
        }
        let uid_of = |s: &Self, target: &str| {
            s.profs
                .iter()
                .find(|p| p.orig.as_ref().is_some_and(|o| o.0 == target))
                .map(|p| p.uid)
        };
        let targets = [
            cfg.target("ja"),
            cfg.target("zh"),
            cfg.route.default.clone().unwrap_or_else(|| "local".into()),
        ];
        for (i, tg) in targets.iter().enumerate() {
            s.route[i] = uid_of(&s, tg);
        }
        if let Some(i) = s.profs.iter().position(|p| s.route.contains(&Some(p.uid))) {
            s.tab = 1;
            s.sel = i;
        }
        for i in 0..s.profs.len() {
            s.check_stored(i, st);
        }
        s
    }

    fn by_uid(&mut self, uid: u64) -> Option<&mut PEdit> {
        self.profs.iter_mut().find(|p| p.uid == uid)
    }

    fn uid(&mut self) -> u64 {
        self.next_uid += 1;
        self.next_uid
    }

    fn cur(&mut self) -> Option<&mut PEdit> {
        self.profs.get_mut(self.sel)
    }

    /// Ask the keyring (on a thread) whether profile `i`'s loaded entry exists.
    fn check_stored(&mut self, i: usize, st: &State) {
        let Some(p) = self.profs.get_mut(i) else {
            return;
        };
        let Some(r) = p.old_ref() else {
            p.stored = Some(Ok(false));
            return;
        };
        p.stored = None;
        let (uid, w) = (p.uid, st.waker.clone());
        spawn("sumi-keyring", move || {
            let r = secrets::get(&r)
                .map(|k| k.is_some())
                .map_err(|e| format!("{e:#}"));
            w.send(Msg::Probe(ProbeMsg::Stored { uid, r }));
        });
    }

    fn unique(&self, base: &str) -> String {
        let taken = |n: &str| self.profs.iter().any(|p| p.label() == n);
        if !taken(base) {
            return base.to_string();
        }
        (2..)
            .map(|i| format!("{base}-{i}"))
            .find(|n| !taken(n))
            .expect("a free name")
    }

    fn new_profile(&mut self) {
        let (id, _, url, model) = PRESETS[0];
        let name = self.unique(id);
        let p = Profile {
            preset: id.into(),
            base_url: url.into(),
            model: model.into(),
            api_key_ref: Some(secrets::reference(&name)),
            ..Profile::default()
        };
        let uid = self.uid();
        let mut e = PEdit::new(uid, None, &name, &p);
        e.stored = Some(Ok(false));
        self.profs.push(e);
        self.sel = self.profs.len() - 1;
        self.tab = 1;
        self.dirty = true;
        self.status = "new profile: paste the key, then Test".into();
    }

    fn set_preset(&mut self, i: usize) {
        let (id, _, url, model) = PRESETS[i];
        let Some(p) = self.cur() else { return };
        let is_preset_url = |u: &str| {
            u.is_empty()
                || PRESETS
                    .iter()
                    .any(|q| !q.2.is_empty() && q.2 == u.trim_end_matches('/'))
        };
        if !url.is_empty() && is_preset_url(&p.url.value()) {
            p.url.set(url);
        }
        let is_preset_model =
            |m: &str| m.is_empty() || PRESETS.iter().any(|q| !q.3.is_empty() && q.3 == m);
        if is_preset_model(&p.model.value()) {
            p.model.set(model);
        }
        if id == "local" && p.src == 0 && p.key.is_empty() && p.old_ref().is_none() {
            p.src = 3;
        }
        p.preset = i;
        p.fetched = None;
        self.dirty = true;
    }

    fn delete(&mut self) {
        if self.sel >= self.profs.len() {
            return;
        }
        let p = self.profs.remove(self.sel);
        let mut rerouted = Vec::new();
        for (i, r) in self.route.iter_mut().enumerate() {
            if *r == Some(p.uid) {
                *r = None;
                rerouted.push(LANGS[i].1);
            }
        }
        if let Some((_, op)) = p.orig {
            self.removed.push(op);
        }
        self.sel = self.sel.min(self.profs.len().saturating_sub(1));
        self.dirty = true;
        self.status = if rerouted.is_empty() {
            format!("profile {} removed (Save applies it)", p.name.value())
        } else {
            format!(
                "profile {} removed; {} now route to local (Save applies it)",
                p.name.value(),
                rerouted.join(", ")
            )
        };
    }

    fn fetch(&mut self, st: &State) {
        let w = st.waker.clone();
        let Some(p) = self.cur() else { return };
        if p.fetching {
            return;
        }
        p.fetching = true;
        p.fetched = None;
        let (uid, pr, typed, old) = (p.uid, p.profile(), p.key.value(), p.old_ref());
        spawn("sumi-fetch-models", move || {
            let r = key_for(&pr, &typed, old)
                .and_then(|k| {
                    prof::list_models(&pr.base_url, k.as_deref(), Duration::from_secs(20))
                })
                .map_err(|e| format!("{e:#}"));
            w.send(Msg::Probe(ProbeMsg::Models { uid, r }));
        });
    }

    fn test(&mut self, st: &State) {
        let w = st.waker.clone();
        let Some(p) = self.cur() else { return };
        if p.testing {
            return;
        }
        p.testing = true;
        p.test = None;
        let (uid, name, pr, typed, old) =
            (p.uid, p.label(), p.profile(), p.key.value(), p.old_ref());
        let fp = print(&pr);
        spawn("sumi-test-endpoint", move || {
            let r = (|| {
                anyhow::ensure!(!pr.base_url.is_empty(), "set a base URL");
                anyhow::ensure!(
                    !pr.model.is_empty(),
                    "set a model (or Fetch models and pick one)"
                );
                // the real settings (reasoning, vision, persisted negotiation) with the typed key
                let mut s = sumi::config::profile_settings(
                    &name,
                    &Profile {
                        api_key_ref: None,
                        api_key_env: None,
                        api_key: None,
                        ..pr.clone()
                    },
                )?;
                s.api_key = key_for(&pr, &typed, old)?;
                s.timeout = Duration::from_secs(60);
                prof::probe(&s).map(Box::new)
            })()
            .map_err(|e| format!("{e:#}"));
            w.send(Msg::Probe(ProbeMsg::Test {
                uid,
                name,
                print: fp,
                r,
            }));
        });
    }

    /// Validate, then on a thread: keyring writes, sumi.toml, keyring clean-up.
    fn save(&mut self, st: &State) {
        if self.saving {
            return;
        }
        let names: Vec<String> = self.profs.iter().map(PEdit::label).collect();
        let mut sorted = names.clone();
        sorted.sort();
        sorted.dedup();
        if sorted.len() != names.len() {
            self.status = "two profiles have the same name".into();
            return;
        }
        let mut t: Translate = sumi::config::translate_cfg();
        t.instructions = self.instructions.value().trim().to_string();
        t.vision = self.send_image;
        t.profiles = self
            .profs
            .iter()
            .map(|p| (p.label(), p.profile()))
            .collect::<BTreeMap<_, _>>();
        let name_of = |uid: Option<u64>| {
            uid.and_then(|u| self.profs.iter().find(|p| p.uid == u))
                .map_or_else(|| "local".to_string(), PEdit::label)
        };
        t.route.ja = Some(name_of(self.route[0]));
        t.route.zh = Some(name_of(self.route[1]));
        t.route.default = Some(name_of(self.route[2]));
        if let Err(e) = sumi::config::check_translate(&t) {
            self.status = format!("{e:#}");
            return;
        }
        let mut ops = Vec::new();
        for p in &self.profs {
            let new = p.profile();
            let old = p.old_ref();
            match &new.api_key_ref {
                Some(r) if !p.key.is_empty() => {
                    ops.push(KeyOp::Set(r.clone(), p.key.value()));
                    if let Some(o) = old.filter(|o| o != r) {
                        ops.push(KeyOp::Delete(o));
                    }
                }
                Some(r) => match old.filter(|o| o != r) {
                    Some(o) => ops.push(KeyOp::Move(o, r.clone())),
                    None => ops.push(KeyOp::Require(r.clone())),
                },
                None => {
                    if let Some(o) = old {
                        ops.push(KeyOp::Delete(o));
                    }
                }
            }
        }
        for p in &self.removed {
            if let Some(r) = &p.api_key_ref {
                ops.push(KeyOp::Delete(r.clone()));
            }
        }
        self.saving = true;
        self.status = "saving…".into();
        let w = st.waker.clone();
        spawn("sumi-save-translator", move || {
            let r = (|| -> anyhow::Result<String> {
                let mut dels = Vec::new();
                for op in ops {
                    match op {
                        KeyOp::Set(r, k) => secrets::set(&r, &k)?,
                        KeyOp::Move(o, n) => {
                            let k = secrets::get(&o)?.with_context(|| {
                                format!("nothing stored under {o} to move to {n}")
                            })?;
                            secrets::set(&n, &k)?;
                            dels.push(o);
                        }
                        KeyOp::Require(r) => {
                            secrets::get(&r)?.with_context(|| {
                                format!("{r}: nothing stored in the OS keyring yet; paste the key")
                            })?;
                        }
                        KeyOp::Delete(r) => dels.push(r),
                    }
                }
                let used: Vec<String> = t
                    .profiles
                    .values()
                    .filter_map(|p| p.api_key_ref.clone())
                    .collect();
                let path = sumi::config::save_translate(t)?;
                for d in dels.iter().filter(|d| !used.contains(d)) {
                    secrets::delete(d)?;
                }
                Ok(format!("translator saved to {}", path.display()))
            })()
            .map_err(|e| format!("could not save: {e:#}"));
            w.send(Msg::Probe(ProbeMsg::Saved(r)));
        });
    }

    fn act(&mut self, a: A, st: &mut State) -> Option<Effect> {
        match a {
            A::Tab(i) => self.tab = i,
            A::Route(li, ti) => {
                self.route[li] = if ti == 0 {
                    None
                } else {
                    self.profs.get(ti - 1).map(|p| p.uid)
                };
                self.dirty = true;
            }
            A::Profile(i) => {
                self.sel = i.min(self.profs.len().saturating_sub(1));
                self.tab = 1;
            }
            A::New => self.new_profile(),
            A::Preset(i) => self.set_preset(i),
            A::Field(_) => {}
            A::Fetch => self.fetch(st),
            A::Pick(i) => {
                if let Some(id) = self.shown.get(i).cloned()
                    && let Some(p) = self.cur()
                {
                    p.model.set(&id);
                    self.dirty = true;
                }
            }
            A::Src(i) => {
                let st_ = &*st;
                if let Some(p) = self.cur() {
                    p.src = i;
                    if i == 0 && p.stored.is_none() {
                        let s = self.sel;
                        self.check_stored(s, st_);
                    }
                }
                self.dirty = true;
            }
            A::Reveal => {
                if let Some(p) = self.cur() {
                    p.key.reveal = !p.key.reveal;
                }
            }
            A::Reasoning(i) => {
                if let Some(p) = self.cur() {
                    p.reasoning = i;
                }
                self.dirty = true;
            }
            A::PVision(i) => {
                if let Some(p) = self.cur() {
                    p.vision = i;
                }
                self.dirty = true;
            }
            A::SendImage(b) => {
                self.send_image = b;
                self.dirty = true;
            }
            A::Test => self.test(st),
            A::Delete => self.delete(),
            A::Save => self.save(st),
            A::Close => return Some(Effect::Close),
            A::Body => return None,
        }
        Some(Effect::Redraw)
    }

    fn draw_body(&mut self, f: &mut Frame, fl: &mut Flow, st: &State) {
        btn_rows(
            f,
            &mut self.ui,
            fl,
            "View",
            &[
                ("Local".into(), A::Tab(0), self.tab == 0, true),
                (
                    format!("Endpoints ({})", self.profs.len()),
                    A::Tab(1),
                    self.tab == 1,
                    true,
                ),
            ],
        );
        if st.opts.backend == "local" {
            text(
                f,
                fl,
                "--backend local: this session translates offline; routes apply to later runs and sumi serve",
                Style::default().fg(t::warn()),
            );
        }
        fl.gap(1);
        text(
            f,
            fl,
            "Route · each page's language (given, else its majority script) picks the translator",
            t::title(),
        );
        for (li, (_, label)) in LANGS.iter().enumerate() {
            let mut items = vec![(
                "local".to_string(),
                A::Route(li, 0),
                self.route[li].is_none(),
                true,
            )];
            for (pi, p) in self.profs.iter().enumerate() {
                let badge = match tested(st, &p.label(), &p.profile()) {
                    Some(true) => "",
                    Some(false) => " ✗",
                    None => " ⚠",
                };
                items.push((
                    format!("{}{badge}", p.label()),
                    A::Route(li, pi + 1),
                    self.route[li] == Some(p.uid),
                    true,
                ));
            }
            btn_rows(f, &mut self.ui, fl, label, &items);
        }
        fl.gap(1);
        self.draw_instructions(f, fl);
        fl.gap(1);
        if self.tab == 0 {
            self.draw_local(f, fl);
        } else {
            self.draw_endpoints(f, fl, st);
        }
    }

    /// Global options for endpoint translators (server defaults; `sumi run` uses them too).
    fn draw_instructions(&mut self, f: &mut Frame, fl: &mut Flow) {
        text(
            f,
            fl,
            "Endpoint options · endpoint translators only (never the local ones); sumi serve's defaults",
            t::title(),
        );
        field(
            f,
            &mut self.ui,
            fl,
            "Instructions",
            &mut self.instructions,
            F::Instructions,
            "style and wording, e.g. keep -san/-chan honorifics",
            96,
        );
        let v = self.instructions.value();
        let n = v.trim().chars().count();
        let max = sumi_translate::MAX_INSTRUCTIONS;
        if !v.trim().is_empty() {
            wrap(
                f,
                fl,
                &format!("{:>w$}{}", "", v.trim(), w = XV as usize),
                t::faint(),
            );
        }
        text(
            f,
            fl,
            &format!(
                "{:>w$}{n} / {max} characters{}",
                "",
                if n > max {
                    " · too long: Save refuses it"
                } else {
                    " · added after the reply rules; cannot change ids, count, language or format"
                },
                w = XV as usize
            ),
            if n > max {
                Style::default().fg(t::warn())
            } else {
                t::muted()
            },
        );
        btn_rows(
            f,
            &mut self.ui,
            fl,
            "Page image",
            &[
                ("off".into(), A::SendImage(false), !self.send_image, true),
                ("send".into(), A::SendImage(true), self.send_image, true),
            ],
        );
        text(
            f,
            fl,
            &format!(
                "{:>w$}not recommended: tests found no quality gain, and it costs tokens and time; only for models that accept images",
                "",
                w = XV as usize
            ),
            Style::default().fg(t::warn()),
        );
    }

    fn draw_local(&mut self, f: &mut Frame, fl: &mut Flow) {
        text(
            f,
            fl,
            "Local · offline catalogue translators (the Models overlay downloads missing ones)",
            t::title(),
        );
        for (l, inst) in &self.local {
            let s = match inst {
                Some(true) => Style::default().fg(t::ok()),
                Some(false) => Style::default().fg(t::warn()),
                None => t::muted(),
            };
            text(f, fl, l, s);
        }
        let here: Vec<&str> = LANGS
            .iter()
            .zip(&self.route)
            .filter(|(_, r)| r.is_none())
            .map(|(l, _)| l.1)
            .collect();
        fl.gap(1);
        text(
            f,
            fl,
            &if here.is_empty() {
                "No language is routed to a local translator.".to_string()
            } else {
                format!("Routed here: {}", here.join(", "))
            },
            t::muted(),
        );
    }

    fn draw_endpoints(&mut self, f: &mut Frame, fl: &mut Flow, st: &State) {
        let mut items: Vec<(String, A, bool, bool)> = self
            .profs
            .iter()
            .enumerate()
            .map(|(i, p)| (p.label(), A::Profile(i), i == self.sel, true))
            .collect();
        items.push(("+ New".into(), A::New, false, true));
        btn_rows(f, &mut self.ui, fl, "Profiles", &items);
        if self.profs.is_empty() {
            text(
                f,
                fl,
                "No endpoint profiles. + New creates one; a preset prefills it.",
                t::muted(),
            );
            return;
        }
        fl.gap(1);
        let sel = self.sel.min(self.profs.len() - 1);
        let presets: Vec<_> = PRESETS
            .iter()
            .enumerate()
            .map(|(i, q)| {
                (
                    q.1.to_string(),
                    A::Preset(i),
                    self.profs[sel].preset == i,
                    true,
                )
            })
            .collect();
        btn_rows(f, &mut self.ui, fl, "Preset", &presets);
        let lw = fl.area.width;
        let p = &mut self.profs[sel];
        let ui = &mut self.ui;
        field(
            f,
            ui,
            fl,
            "Name",
            &mut p.name,
            F::Name,
            "letters, digits, - or _",
            40,
        );
        field(
            f,
            ui,
            fl,
            "Base URL",
            &mut p.url,
            F::Url,
            "https://…/v1",
            80,
        );
        let fetch = if p.fetching {
            "Fetching…".to_string()
        } else {
            labeled("⟳ Fetch models", Scope::Translator, Cmd::FetchModels)
        };
        let fw = Btn::new(&fetch, A::Fetch).width();
        let mw = lw.saturating_sub(XV + fw + 2).min(64);
        let (fr, vy) = field(
            f,
            ui,
            fl,
            "Model",
            &mut p.model,
            F::Model,
            "model id: type it, or Fetch models and pick",
            mw,
        );
        let b = Btn::new(&fetch, A::Fetch).enabled(!p.fetching).vy(vy);
        match fr {
            Some(r) => {
                b.draw(f, ui, r.right() + 2, r.y);
            }
            None => b.hidden(ui),
        }
        self.shown.clear();
        let fetch_vy = fl.vy();
        match &p.fetched {
            Some(Ok(ids)) => {
                let q = p.model.value().to_lowercase();
                let exact = ids.iter().any(|i| i.to_lowercase() == q);
                let hits: Vec<&String> = ids
                    .iter()
                    .filter(|i| exact || q.is_empty() || i.to_lowercase().contains(&q))
                    .collect();
                text(
                    f,
                    fl,
                    &format!(
                        "{:>w$}{} of {} models · click to use{}",
                        "",
                        hits.len(),
                        ids.len(),
                        if hits.len() > PICKS {
                            " · type in Model to narrow"
                        } else {
                            ""
                        },
                        w = XV as usize
                    ),
                    t::faint(),
                );
                let cur = p.model.value();
                for (k, id) in hits.iter().take(PICKS).enumerate() {
                    let a = A::Pick(k);
                    let vy = fl.vy();
                    match fl.next(1) {
                        Some(r) => {
                            let rr = Rect::new(r.x + XV, r.y, r.width.saturating_sub(XV), 1);
                            row_bg(f, rr, ui.hovered(a) || ui.focused(a));
                            let on = **id == cur;
                            line(
                                f,
                                rr,
                                Line::styled(
                                    clip(
                                        &format!(" {} {id}", if on { "●" } else { "○" }),
                                        rr.width as usize,
                                    ),
                                    if on {
                                        t::accent()
                                    } else {
                                        Style::default().fg(t::text())
                                    },
                                ),
                            );
                            ui.focusable(Some(rr), a, Some(vy));
                        }
                        None => ui.focusable(None, a, Some(vy)),
                    }
                    self.shown.push((*id).clone());
                }
            }
            Some(Err(e)) => wrap(
                f,
                fl,
                &format!("✗ model list: {e}"),
                Style::default().fg(t::warn()),
            ),
            None => {}
        }
        let fetch_end = fl.vy();
        let srcs: Vec<_> = SOURCES
            .iter()
            .enumerate()
            .map(|(i, s)| (s.to_string(), A::Src(i), p.src == i, true))
            .collect();
        btn_rows(f, ui, fl, "Key source", &srcs);
        let reveal = |p: &PEdit| if p.key.reveal { "◎ hide" } else { "◉ show" };
        match p.src {
            0 | 2 => {
                let ph = if p.src == 0 {
                    "paste a key; Save stores it in the OS keyring"
                } else {
                    "the key, stored in sumi.toml"
                };
                let rl = reveal(p);
                let (fr, vy) = field(f, ui, fl, "Key", &mut p.key, F::Key, ph, 48);
                let b = Btn::new(rl, A::Reveal).vy(vy);
                match fr {
                    Some(r) => {
                        b.draw(f, ui, r.right() + 2, r.y);
                    }
                    None => b.hidden(ui),
                }
                if p.src == 0 {
                    let at = p
                        .old_ref()
                        .unwrap_or_else(|| secrets::reference(&p.label()));
                    let (s, ok) = if !p.key.is_empty() {
                        (
                            "the typed key replaces the keyring entry on Save".to_string(),
                            true,
                        )
                    } else {
                        match &p.stored {
                            None => ("checking the OS keyring…".to_string(), true),
                            Some(Ok(true)) => (format!("✓ stored in the OS keyring as {at}"), true),
                            Some(Ok(false)) => (
                                "nothing in the OS keyring yet: paste the key above".to_string(),
                                false,
                            ),
                            Some(Err(e)) => (format!("keyring: {e}"), false),
                        }
                    };
                    text(
                        f,
                        fl,
                        &format!("{:>w$}{s}", "", w = XV as usize),
                        if ok {
                            t::muted()
                        } else {
                            Style::default().fg(t::warn())
                        },
                    );
                } else {
                    text(
                        f,
                        fl,
                        &format!(
                            "{:>w$}⚠ plaintext: Save writes this key into sumi.toml as is; the OS keyring is safer",
                            "",
                            w = XV as usize
                        ),
                        Style::default().fg(t::warn()),
                    );
                }
            }
            1 => {
                field(
                    f,
                    ui,
                    fl,
                    "Variable",
                    &mut p.env,
                    F::Env,
                    "e.g. GEMINI_API_KEY",
                    40,
                );
                let v = p.env.value();
                let set =
                    !v.trim().is_empty() && std::env::var(v.trim()).is_ok_and(|s| !s.is_empty());
                text(
                    f,
                    fl,
                    &format!(
                        "{:>w$}{}",
                        "",
                        if set {
                            format!(
                                "✓ ${} is set here (sumi serve needs it in its environment too)",
                                v.trim()
                            )
                        } else {
                            format!("⚠ ${} is not set in this environment", v.trim())
                        },
                        w = XV as usize
                    ),
                    if set {
                        t::muted()
                    } else {
                        Style::default().fg(t::warn())
                    },
                );
            }
            _ => text(
                f,
                fl,
                &format!(
                    "{:>w$}no key is sent{}",
                    "",
                    if PRESETS[p.preset].0 == "gemini" {
                        " (Gemini falls back to $GEMINI_API_KEY / $GOOGLE_API_KEY)"
                    } else {
                        " (local servers)"
                    },
                    w = XV as usize
                ),
                t::muted(),
            ),
        }
        let rs: Vec<_> = REASONING
            .iter()
            .enumerate()
            .map(|(i, s)| (s.to_string(), A::Reasoning(i), p.reasoning == i, true))
            .collect();
        btn_rows(f, ui, fl, "Reasoning", &rs);
        let vs: Vec<_> = VISION
            .iter()
            .enumerate()
            .map(|(i, s)| (s.to_string(), A::PVision(i), p.vision == i, true))
            .collect();
        btn_rows(f, ui, fl, "Images", &vs);
        text(
            f,
            fl,
            &format!(
                "{:>w$}reasoning: lowest level / none / provider default · images: auto = detected (Test probes it)",
                "",
                w = XV as usize
            ),
            t::faint(),
        );
        fl.gap(1);
        // test + delete, with the badge
        let test_vy = fl.vy();
        let test = if p.testing {
            "Testing…".to_string()
        } else {
            labeled("▶ Test", Scope::Translator, Cmd::TestEndpoint)
        };
        let vy = fl.vy();
        match fl.next(1) {
            Some(r) => {
                let mut x = r.x + XV;
                x += Btn::new(&test, A::Test)
                    .enabled(!p.testing)
                    .vy(vy)
                    .draw(f, ui, x, r.y)
                    + 1
                    + super::super::widgets::room();
                x += Btn::new("✕ Delete profile", A::Delete)
                    .vy(vy)
                    .draw(f, ui, x, r.y)
                    + 2;
                let (b, s) = match tested(st, &p.label(), &p.profile()) {
                    Some(true) => ("✓ test passed", Style::default().fg(t::ok())),
                    Some(false) => ("✗ last test failed", Style::default().fg(t::warn())),
                    None => ("⚠ untested", Style::default().fg(t::warn())),
                };
                line(
                    f,
                    Rect::new(x, r.y, r.right().saturating_sub(x), 1),
                    Line::styled(b, s),
                );
            }
            None => {
                Btn::new(&test, A::Test).vy(vy).hidden(ui);
                Btn::new("✕ Delete profile", A::Delete).vy(vy).hidden(ui);
            }
        }
        if p.testing {
            text(
                f,
                fl,
                "translating the 8-line Japanese sample page…",
                t::muted(),
            );
        }
        match &p.test {
            Some(Ok(pr)) => {
                let n = SAMPLE.len();
                let (mark, style) = if pr.missing > 0 {
                    ("✗", Style::default().fg(t::warn()))
                } else if pr.first < n {
                    ("⚠", Style::default().fg(t::warn()))
                } else {
                    ("✓", Style::default().fg(t::ok()))
                };
                text(
                    f,
                    fl,
                    &format!(
                        "{mark} {} ms · {} · first reply {}/{n} lines{}",
                        pr.latency.as_millis(),
                        pr.mode,
                        pr.first,
                        match (pr.missing, pr.calls) {
                            (0, 1) => String::new(),
                            (0, c) => format!(" · fixed by {} retries", c - 1),
                            (m, _) => format!(" · {m} lines lost: pages will be marked"),
                        }
                    ),
                    style,
                );
                let known = |k: &sumi_translate::Known| match k.value {
                    Some(true) => format!("yes ({})", k.source.as_str()),
                    Some(false) => format!("no ({})", k.source.as_str()),
                    None => "unknown".to_string(),
                };
                let via = if pr.caps.via.is_empty() {
                    "no endpoint metadata".to_string()
                } else {
                    format!("metadata: {}", pr.caps.via)
                };
                let caps = [
                    format!("images {}", known(&pr.caps.vision)),
                    format!("reasoning control {}", known(&pr.caps.reasoning.supported)),
                    format!("effective: {}", pr.reasoning),
                    via,
                ];
                for l in pack(&caps, usize::from(fl.area.width), "   ") {
                    text(f, fl, &l, t::muted());
                }
                if let Some(v) = &pr.vision_probe {
                    wrap(f, fl, &format!("   colour check: {}", v.detail), t::faint());
                }
                for (s, o) in SAMPLE.iter().zip(&pr.reply) {
                    text(
                        f,
                        fl,
                        &format!("   {s} → {o}"),
                        Style::default().fg(t::text()),
                    );
                }
            }
            Some(Err(e)) => wrap(f, fl, &format!("✗ {e}"), Style::default().fg(t::warn())),
            None => {}
        }
        self.test_at = (test_vy, fl.vy() - test_vy);
        self.fetch_at = (fetch_vy.saturating_sub(1), fetch_end + 1 - fetch_vy);
    }
}

/// Catalogue translate models per language, for the Local tab.
fn local_models() -> Vec<(String, Option<bool>)> {
    let (cat, _) = sumi::models::catalog();
    let dir = sumi::config::models_dir();
    let mut out = Vec::new();
    for (lang, label) in [("ja", "Japanese"), ("zh", "Chinese")] {
        for m in cat
            .models
            .iter()
            .filter(|m| m.stage == Stage::Translate && m.wired() && m.serves_lang(lang))
        {
            let inst = m.installed(&dir);
            out.push((
                format!(
                    "{label:<9} {}  {} MB · quality {}/10 · speed {}/10 · {}",
                    m.name,
                    m.size_mb,
                    m.quality,
                    m.speed,
                    if inst {
                        "✓ installed"
                    } else {
                        "⇩ not installed"
                    }
                ),
                Some(inst),
            ));
            out.push((format!("          {}", m.notes), None));
        }
    }
    out
}

fn spawn(name: &str, f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(f)
        .expect("spawn translator worker");
}

/// One line of text in the flow, clipped.
fn text(f: &mut Frame, fl: &mut Flow, s: &str, style: Style) {
    if let Some(r) = fl.next(1) {
        line(f, r, Line::styled(clip(s, r.width as usize), style));
    }
}

/// Rows of `indent` + segments joined by " · ", packed greedily into `w` cells; a segment wider
/// than a row is word-wrapped, so nothing is clipped (the Test result's capability line).
fn pack(segs: &[String], w: usize, indent: &str) -> Vec<String> {
    let room = w.saturating_sub(indent.chars().count()).max(10);
    let fits = |s: &str| usize::from(super::super::widgets::width(s)) <= room;
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for seg in segs {
        let cand = if cur.is_empty() {
            seg.clone()
        } else {
            format!("{cur} · {seg}")
        };
        if fits(&cand) {
            cur = cand;
            continue;
        }
        if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        // a segment alone too wide for a row: break it at spaces
        for word in seg.split(' ') {
            let cand = if cur.is_empty() {
                word.to_string()
            } else {
                format!("{cur} {word}")
            };
            if cur.is_empty() || fits(&cand) {
                cur = cand;
            } else {
                out.push(std::mem::replace(&mut cur, word.to_string()));
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out.into_iter().map(|l| format!("{indent}{l}")).collect()
}

/// Text wrapped over at most 4 lines (errors).
fn wrap(f: &mut Frame, fl: &mut Flow, s: &str, style: Style) {
    let w = usize::from(fl.area.width.max(10));
    let chars: Vec<char> = s.chars().collect();
    for (i, chunk) in chars.chunks(w).take(4).enumerate() {
        let mut l: String = chunk.iter().collect();
        if i == 3 && chars.len() > 4 * w {
            l = clip(&l, w.saturating_sub(1)) + "…";
        }
        text(f, fl, &l, style);
    }
}

/// A labelled row of buttons, wrapped onto more rows when narrow; (label, action, on, enabled).
fn btn_rows(
    f: &mut Frame,
    ui: &mut Ui<A>,
    fl: &mut Flow,
    label: &str,
    items: &[(String, A, bool, bool)],
) {
    let room = fl.area.width.saturating_sub(XV);
    let mut rows: Vec<Vec<usize>> = vec![Vec::new()];
    let mut used = 0u16;
    for (i, it) in items.iter().enumerate() {
        let w = Btn::new(&it.0, it.1).width() + 1;
        if used > 0 && used + w > room {
            rows.push(Vec::new());
            used = 0;
        }
        used += w;
        rows.last_mut().expect("a row").push(i);
    }
    for (k, row) in rows.iter().enumerate() {
        let vy = fl.vy();
        match fl.next(1) {
            Some(r) => {
                if k == 0 && !label.is_empty() {
                    line(
                        f,
                        Rect::new(r.x, r.y, XV, 1),
                        Line::styled(label.to_string(), t::muted()),
                    );
                }
                let mut x = r.x + XV;
                for &i in row {
                    let (l, a, on, en) = &items[i];
                    x += Btn::new(l, *a)
                        .primary(*on)
                        .enabled(*en)
                        .vy(vy)
                        .draw(f, ui, x, r.y)
                        + 1
                        + super::super::widgets::room();
                }
            }
            None => {
                for &i in row {
                    let (l, a, _, en) = &items[i];
                    Btn::new(l, *a).enabled(*en).vy(vy).hidden(ui);
                }
            }
        }
    }
}

/// A labelled text field; returns its rect (None when scrolled away) and virtual row.
#[allow(clippy::too_many_arguments)]
fn field(
    f: &mut Frame,
    ui: &mut Ui<A>,
    fl: &mut Flow,
    label: &str,
    ti: &mut TextInput,
    which: F,
    ph: &str,
    max: u16,
) -> (Option<Rect>, u16) {
    let a = A::Field(which);
    let vy = fl.vy();
    match fl.next(1) {
        Some(r) => {
            let focused = ui.focused(a);
            line(
                f,
                Rect::new(r.x, r.y, XV, 1),
                Line::styled(
                    label.to_string(),
                    if focused { t::accent() } else { t::muted() },
                ),
            );
            let fr = Rect::new(r.x + XV, r.y, r.width.saturating_sub(XV).min(max), 1);
            ti.draw(f, fr, focused, ph);
            ui.focusable(Some(fr), a, Some(vy));
            (Some(fr), vy)
        }
        None => {
            ui.focusable(None, a, Some(vy));
            (None, vy)
        }
    }
}

impl Layer for Translator {
    fn scope(&self) -> Scope {
        Scope::Translator
    }

    fn bounds(&self) -> Option<Rect> {
        Some(self.area)
    }

    fn editing(&self) -> bool {
        matches!(self.ui.focus, Some(A::Field(_))) && self.tab == 1 && !self.profs.is_empty()
    }

    fn draw(&mut self, f: &mut Frame, area: Rect, st: &State) {
        let w = area.width.saturating_sub(4).min(112);
        self.area = centered(area, w, area.height.saturating_sub(2));
        let sub = if self.dirty {
            "● unsaved changes"
        } else {
            "per-language routes · endpoint profiles"
        };
        let inner = overlay_box(f, self.area, "Translator", sub);
        let x0 = inner.x + 1;
        let iw = inner.width.saturating_sub(2);
        let by = inner.bottom().saturating_sub(1);
        let body = Rect::new(x0, inner.y, iw, inner.height.saturating_sub(3));
        // a fresh Test / Fetch result may sit below the fold: lay out, reveal it, lay out again
        for pass in 0..2 {
            if pass == 1 {
                f.render_widget(ratatui::widgets::Clear, body);
            }
            self.ui.begin();
            self.ui.scroll_region(body, A::Body);
            if let Some(vy) = self.ui.focused_vy() {
                self.scroll.reveal(vy, 1);
            }
            let mut scroll = self.scroll;
            {
                let mut fl = Flow::new(
                    Rect::new(body.x, body.y, body.width.saturating_sub(1), body.height),
                    &mut scroll,
                );
                self.draw_body(f, &mut fl, st);
                fl.finish();
            }
            self.scroll = scroll;
            let at = match std::mem::take(&mut self.pending_reveal) {
                1 => Some(self.test_at),
                2 => Some(self.fetch_at),
                _ => None,
            };
            match at {
                Some((vy, h)) if pass == 0 && self.scroll.reveal(vy, h.min(self.scroll.view)) => {}
                _ => break,
            }
        }
        self.ui.bar(f, body, &self.scroll, A::Body);
        if !self.status.is_empty() {
            line(
                f,
                Rect::new(x0, by.saturating_sub(1), iw, 1),
                Line::styled(clip(&self.status, iw as usize), t::accent()),
            );
        }
        let mut x = x0;
        let save = if self.saving {
            "Saving…".to_string()
        } else {
            labeled("✓ Save", Scope::Translator, Cmd::Save)
        };
        x += Btn::new(&save, A::Save)
            .primary(true)
            .enabled(!self.saving)
            .draw(f, &mut self.ui, x, by)
            + 2;
        x += Btn::new("Close  Esc", A::Close).draw(f, &mut self.ui, x, by) + 2;
        let room = (x0 + iw).saturating_sub(x);
        line(
            f,
            Rect::new(x, by, room, 1),
            Line::styled(
                clip(
                    "Tab next field · Ctrl+R show key · Ctrl+T test · Ctrl+F fetch models",
                    room as usize,
                ),
                t::faint(),
            ),
        );
        self.ui.end();
    }

    fn command(&mut self, c: Cmd, st: &mut State) -> Option<Effect> {
        match c {
            Cmd::Close => Some(Effect::Close),
            Cmd::Save => self.act(A::Save, st),
            Cmd::TestEndpoint if self.tab == 1 => self.act(A::Test, st),
            Cmd::FetchModels if self.tab == 1 => self.act(A::Fetch, st),
            _ => None,
        }
    }

    fn key(&mut self, k: KeyEvent, _st: &mut State) -> Option<Effect> {
        if self.ui.focus == Some(A::Field(F::Instructions)) {
            return match k.code {
                KeyCode::Esc | KeyCode::Enter => {
                    self.ui.focus = None;
                    Some(Effect::Redraw)
                }
                KeyCode::Tab | KeyCode::BackTab => None,
                _ => match self.instructions.key(k) {
                    Edit::Ignored => None,
                    Edit::Moved => Some(Effect::Redraw),
                    Edit::Changed => {
                        self.dirty = true;
                        Some(Effect::Redraw)
                    }
                },
            };
        }
        if let Some(A::Field(which)) = self.ui.focus
            && self.tab == 1
            && let Some(p) = self.profs.get_mut(self.sel)
        {
            return match k.code {
                KeyCode::Esc | KeyCode::Enter => {
                    self.ui.focus = None;
                    Some(Effect::Redraw)
                }
                KeyCode::Tab | KeyCode::BackTab => None,
                _ => match p.input(which).key(k) {
                    Edit::Ignored => None,
                    Edit::Moved => Some(Effect::Redraw),
                    Edit::Changed => {
                        self.dirty = true;
                        Some(Effect::Redraw)
                    }
                },
            };
        }
        match k.code {
            KeyCode::PageUp => self.scroll.by(-5).then_some(Effect::Redraw),
            KeyCode::PageDown => self.scroll.by(5).then_some(Effect::Redraw),
            _ => None,
        }
    }

    fn mouse(&mut self, m: MouseEvent, st: &mut State) -> Option<Effect> {
        // scrollbar press / drag / release (the wheel scrolls the body anywhere, below)
        if let Some(op) = self
            .ui
            .scroll_op(&m)
            .filter(|o| !matches!(o, ScrollOp::Wheel(..)))
        {
            return op.apply(&mut self.scroll, 2).then_some(Effect::Redraw);
        }
        match m.kind {
            MouseEventKind::Moved => self.ui.hover_at(m.column, m.row).then_some(Effect::Redraw),
            MouseEventKind::ScrollUp => self.scroll.by(-2).then_some(Effect::Redraw),
            MouseEventKind::ScrollDown => self.scroll.by(2).then_some(Effect::Redraw),
            MouseEventKind::Down(MouseButton::Left) => {
                let a = self.ui.at(m.column, m.row)?;
                match a {
                    A::Field(which) => {
                        self.ui.focus = Some(a);
                        let r = self
                            .ui
                            .rect_of(a)
                            .unwrap_or(Rect::new(m.column, m.row, 1, 1));
                        if which == F::Instructions {
                            self.instructions.click(r, m.column);
                        } else if let Some(p) = self.profs.get_mut(self.sel) {
                            p.input(which).click(r, m.column);
                        }
                        Some(Effect::Redraw)
                    }
                    A::Body => None,
                    _ => {
                        self.ui.focus = Some(a);
                        self.act(a, st)
                    }
                }
            }
            _ => None,
        }
    }

    fn paste(&mut self, s: &str, _st: &mut State) -> Option<Effect> {
        if self.ui.focus == Some(A::Field(F::Instructions)) {
            // one line: pasted line breaks become spaces
            self.instructions
                .insert(&s.split_whitespace().collect::<Vec<_>>().join(" "));
            self.dirty = true;
            return Some(Effect::Redraw);
        }
        match (self.ui.focus, self.profs.get_mut(self.sel)) {
            (Some(A::Field(which)), Some(p)) if self.tab == 1 => {
                p.input(which).insert(s);
                self.dirty = true;
            }
            _ => self.status = "click a field (or Tab to it) to paste".into(),
        }
        Some(Effect::Redraw)
    }

    fn focus(&mut self, back: bool) -> bool {
        self.ui.cycle(back)
    }

    fn activate(&mut self, st: &mut State) -> Option<Effect> {
        match self.ui.focus {
            None | Some(A::Field(_) | A::Body) => None,
            Some(a) => self.act(a, st),
        }
    }

    fn on_probe(&mut self, m: ProbeMsg, st: &mut State) {
        match m {
            ProbeMsg::Test { uid, r, .. } => {
                if let Some(p) = self.by_uid(uid) {
                    p.testing = false;
                    p.test = Some(r);
                    self.pending_reveal = 1;
                }
            }
            ProbeMsg::Models { uid, r } => {
                if let Some(p) = self.by_uid(uid) {
                    p.fetching = false;
                    p.fetched = Some(r);
                    self.pending_reveal = 2;
                }
            }
            ProbeMsg::Stored { uid, r } => {
                if let Some(p) = self.by_uid(uid) {
                    p.stored = Some(r);
                }
            }
            ProbeMsg::Saved(Ok(msg)) => {
                let (tab, sel) = (self.tab, self.sel);
                *self = Self::open(st);
                self.tab = tab;
                self.sel = sel.min(self.profs.len().saturating_sub(1));
                self.status = msg;
            }
            ProbeMsg::Saved(Err(e)) => {
                self.saving = false;
                self.status = e;
            }
        }
    }
}
