//! Choose-models overlay (`M`): preset first, then one model per stage (detect, OCR, inpaint,
//! translate) from the catalogue, listing only models safe on the preset and weaker ones
//! ("manual" lists every model). Each row shows size, weight (RAM/VRAM), quality, speed and
//! notes; below the list the estimated total and notes for the combination. Confirm saves
//! [models] (and the translator endpoint) to sumi.toml and opens the Models overlay to download
//! whatever is missing. The endpoint fields are real text inputs; the content scrolls.

use std::collections::BTreeMap;

use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use sumi::models::{self, PRESETS};
use sumi_engine::Tier;
use sumi_engine::catalog::{self, Catalog, Model, Overrides, Resolved, Stage};

use super::super::commands::{Cmd, Scope, labeled};
use super::super::shell::{Effect, Layer, Msg, centered, overlay_box};
use super::super::state::State;
use super::super::theme as t;
use super::super::widgets::text_input::{Edit, TextInput};
use super::super::widgets::{Btn, Flow, Scroll, Ui, clip, line, row_bg, scrollbar, tail};
use super::models::Models;

pub const STAGES: [Stage; 4] = [Stage::Detect, Stage::Ocr, Stage::Inpaint, Stage::Translate];
/// Row id of the OpenAI-compatible translator.
pub const API: &str = "openai-compatible endpoint";
const FIELDS: [&str; 3] = ["url", "model", "key"];

#[derive(Debug, Clone, Copy, PartialEq)]
enum A {
    Preset(usize),
    Row(usize),
    Field(usize),
    Confirm,
    Refresh,
    Close,
    Body,
}

pub struct Select {
    cat: Catalog,
    src: String,
    preset: usize,
    picks: BTreeMap<Stage, String>,
    /// keyboard row in [`Select::rows`]
    cur: usize,
    /// OpenAI-compatible endpoint: url, model, key
    api: [TextInput; 3],
    lang: String,
    status: String,
    refreshing: bool,
    scroll: Scroll,
    /// virtual row of each model row (last draw), to keep the cursor visible
    row_vy: Vec<u16>,
    ui: Ui<A>,
    area: Rect,
}

impl Select {
    pub fn open(st: &State) -> Self {
        let (cat, src) = models::catalog();
        let tr = sumi::config::translate_cfg();
        let mut s = Self {
            cat,
            src,
            preset: PRESETS.iter().position(|p| *p == st.opts.tier).unwrap_or(0),
            picks: BTreeMap::new(),
            cur: 0,
            api: [
                TextInput::new(&tr.base_url),
                TextInput::new(&tr.model),
                TextInput::secret(&tr.api_key),
            ],
            lang: st.opts.lang.clone(),
            status: String::new(),
            refreshing: false,
            scroll: Scroll::default(),
            row_vy: Vec::new(),
            ui: Ui::default(),
            area: Rect::default(),
        };
        s.reset(&sumi::config::models_settings().overrides());
        if st.opts.backend == "openai" {
            s.picks.insert(Stage::Translate, API.into());
        }
        s
    }

    /// The preset recommendations are made for (auto/manual: the automatic pick).
    fn tier(&self) -> Tier {
        models::preset_tier(PRESETS[self.preset])
            .ok()
            .flatten()
            .unwrap_or_else(|| models::auto_pick().0)
    }

    fn manual(&self) -> bool {
        PRESETS[self.preset] == "manual"
    }

    fn recommended(&self, st: Stage) -> Option<String> {
        self.cat
            .recommended(self.tier(), st, &self.lang)
            .map(|m| m.id.clone())
    }

    /// Models offered for a stage: safe on the preset and weaker ones (manual: all).
    fn options(&self, st: Stage) -> Vec<String> {
        let filter = (!self.manual()).then(|| self.tier());
        let mut v: Vec<String> = self
            .cat
            .choices(st, filter, &self.lang)
            .into_iter()
            .filter(|m| m.wired())
            .map(|m| m.id.clone())
            .collect();
        if st == Stage::Translate {
            v.push(API.into());
        }
        v
    }

    fn rows(&self) -> Vec<(Stage, String)> {
        STAGES
            .iter()
            .flat_map(|&st| self.options(st).into_iter().map(move |id| (st, id)))
            .collect()
    }

    /// Recommended model per stage, then the overrides in `ov` that are still offered.
    fn reset(&mut self, ov: &Overrides) {
        let api = self.api_selected();
        self.picks.clear();
        for st in STAGES {
            let opts = self.options(st);
            let id = ov
                .get(&st)
                .filter(|id| opts.contains(id))
                .cloned()
                .or_else(|| self.recommended(st));
            if let Some(id) = id {
                self.picks.insert(st, id);
            }
        }
        if api {
            self.picks.insert(Stage::Translate, API.into());
        }
        self.cur = self.cur.min(self.rows().len().saturating_sub(1));
    }

    fn api_selected(&self) -> bool {
        self.picks.get(&Stage::Translate).is_some_and(|p| p == API)
    }

    /// Stages that differ from the preset recommendation (what [models] stores).
    fn overrides(&self) -> Overrides {
        STAGES
            .iter()
            .filter_map(|&st| {
                let p = self.picks.get(&st)?;
                (p != API && Some(p) != self.recommended(st).as_ref()).then(|| (st, p.clone()))
            })
            .collect()
    }

    fn resolved(&self) -> Option<Resolved> {
        catalog::resolve(&self.cat, self.tier(), &self.overrides(), &self.lang).ok()
    }

    fn pick(&mut self, i: usize) {
        if let Some((st, id)) = self.rows().get(i).cloned() {
            self.cur = i;
            self.picks.insert(st, id);
        }
    }

    fn set_preset(&mut self, i: usize) {
        self.preset = i.min(PRESETS.len() - 1);
        let keep = if self.manual() {
            self.overrides()
        } else {
            Overrides::new()
        };
        self.reset(&keep);
    }

    fn field(&self) -> Option<usize> {
        match self.ui.focus {
            Some(A::Field(i)) if self.api_selected() => Some(i),
            _ => None,
        }
    }

    /// Estimate + notes for the current combination.
    fn notes(&self) -> Vec<(String, Style)> {
        let mdir = sumi::config::models_dir();
        let Some(r) = self.resolved() else {
            return vec![("selection does not resolve".into(), t::accent())];
        };
        let local = !self.api_selected();
        let (mb, ram, vram) = catalog::estimate(&self.cat, &r, local);
        let missing: Vec<&Model> = r
            .models
            .iter()
            .filter(|(st, _)| local || **st != Stage::Translate)
            .filter_map(|(_, id)| self.cat.get(id))
            .filter(|m| !m.installed(&mdir))
            .collect();
        let miss_mb: u32 = missing.iter().map(|m| m.size_mb).sum();
        let gb = |m: u64| format!("{:.1} GB", m as f64 / 1024.0);
        let mut out = vec![(
            format!(
                "Estimated total: {mb} MB on disk ({}) · peak RAM ~{} · VRAM ~{}  (sum of measured per-model peaks)",
                if missing.is_empty() {
                    "all installed".to_string()
                } else {
                    format!("{miss_mb} MB to download")
                },
                gb(ram),
                gb(vram)
            ),
            Style::default().fg(t::text()),
        )];
        if let Some(b) = r
            .id(Stage::Detect)
            .and_then(|id| self.cat.get(id))
            .and_then(|m| m.budget.first())
        {
            out.push((
                format!(
                    "Detect model measured on {}: {:.1} s/page, peak {} MiB",
                    b.device,
                    b.page_ms as f64 / 1000.0,
                    b.peak_mib
                ),
                t::muted(),
            ));
        }
        for m in &missing {
            if m.urls.is_empty() {
                out.push((
                    format!("{} is not downloadable: {}", m.id, models::export_hint(m)),
                    Style::default().fg(t::warn()),
                ));
            }
        }
        if self.manual() {
            let p = self.tier();
            for id in r.models.values() {
                if let Some(m) = self.cat.get(id).filter(|m| !m.safe_on(p)) {
                    out.push((
                        format!(
                            "{} is meant for {} or stronger; this machine picks {}",
                            m.id,
                            m.min_tier,
                            p.as_str()
                        ),
                        Style::default().fg(t::warn()),
                    ));
                }
            }
        }
        if !local {
            out.push((
                format!(
                    "Translation via {} · model {} · key {}",
                    self.api[0].value(),
                    self.api[1].value(),
                    if self.api[2].is_empty() {
                        "from $GEMINI_API_KEY / $GOOGLE_API_KEY"
                    } else {
                        "set"
                    }
                ),
                t::muted(),
            ));
        }
        out
    }

    fn refresh(&mut self, st: &State) {
        if self.refreshing {
            return;
        }
        self.refreshing = true;
        self.status = "downloading the model list of the latest release…".into();
        let w = st.waker.clone();
        std::thread::Builder::new()
            .name("sumi-catalog".into())
            .spawn(move || {
                w.send(Msg::Catalog(
                    models::refresh_catalog().map_err(|e| format!("{e:#}")),
                ))
            })
            .expect("spawn catalogue refresh");
    }

    /// Save the selection and download whatever it needs.
    fn confirm(&mut self, st: &mut State) -> Option<Effect> {
        let ov = self.overrides();
        let get = |s: Stage| ov.get(&s).cloned();
        let mcfg = sumi::config::Models {
            preset: PRESETS[self.preset].to_string(),
            detect: get(Stage::Detect),
            ocr: get(Stage::Ocr),
            inpaint: get(Stage::Inpaint),
            translate: get(Stage::Translate),
        };
        let mut tr = sumi::config::translate_cfg();
        tr.backend = if self.api_selected() {
            "openai"
        } else {
            "local"
        }
        .into();
        if self.api_selected() {
            tr.base_url = self.api[0].value();
            tr.model = self.api[1].value();
            tr.api_key = self.api[2].value();
        }
        let backend = tr.backend.clone();
        match sumi::config::save_selection(mcfg, tr) {
            Ok(p) => {
                st.opts.tier = PRESETS[self.preset].to_string();
                st.opts.backend = backend;
                st.refresh_models();
                st.status = format!("model selection saved to {}", p.display());
                let missing = st.missing(true);
                if missing.is_empty() {
                    Some(Effect::Close)
                } else {
                    let m = Models::open(st);
                    st.download(missing);
                    Some(Effect::Replace(Box::new(m)))
                }
            }
            Err(e) => {
                self.status = format!("could not save: {e:#}");
                Some(Effect::Redraw)
            }
        }
    }

    fn act(&mut self, a: A, st: &mut State) -> Option<Effect> {
        match a {
            A::Preset(i) => self.set_preset(i),
            A::Row(i) => self.pick(i),
            A::Field(_) => {}
            A::Refresh => self.refresh(st),
            A::Confirm => return self.confirm(st),
            A::Close => return Some(Effect::Close),
            A::Body => return None,
        }
        Some(Effect::Redraw)
    }
}

fn mib(v: u64) -> String {
    if v == 0 {
        "  -  ".into()
    } else {
        format!("{:>4.1}G", v as f64 / 1024.0)
    }
}

impl Layer for Select {
    fn scope(&self) -> Scope {
        Scope::Select
    }

    fn bounds(&self) -> Option<Rect> {
        Some(self.area)
    }

    fn editing(&self) -> bool {
        self.field().is_some()
    }

    fn draw(&mut self, f: &mut Frame, area: Rect, _st: &State) {
        let w = area.width.saturating_sub(4).min(124);
        self.area = Rect::new(
            area.x + (area.width.saturating_sub(w)) / 2,
            area.y + 1,
            w,
            area.height.saturating_sub(2),
        );
        self.area = centered(area, self.area.width, self.area.height);
        let inner = overlay_box(
            f,
            self.area,
            "Choose models",
            &format!("list: {}", tail(&self.src, 48)),
        );
        self.ui.begin();
        let x0 = inner.x + 1;
        let iw = inner.width.saturating_sub(2);
        let mdir = sumi::config::models_dir();
        let by = inner.bottom().saturating_sub(1);
        let body = Rect::new(x0, inner.y, iw, inner.height.saturating_sub(3));
        self.ui.scroll_region(body, A::Body);
        if let Some(vy) = self.ui.focused_vy() {
            self.scroll.reveal(vy, 1);
        }
        let mut scroll = self.scroll;
        let mut fl = Flow::new(
            Rect::new(body.x, body.y, body.width.saturating_sub(1), body.height),
            &mut scroll,
        );
        let lw = fl.area.width;

        // preset
        let vy = fl.vy();
        match fl.next(1) {
            Some(r) => {
                line(f, r, Line::styled("Preset", t::title()));
                let mut x = r.x + 9;
                for (i, p) in PRESETS.iter().enumerate() {
                    x += Btn::new(p, A::Preset(i))
                        .primary(self.preset == i)
                        .vy(vy)
                        .draw(f, &mut self.ui, x, r.y)
                        + 1;
                }
            }
            None => {
                for (i, p) in PRESETS.iter().enumerate() {
                    Btn::new(p, A::Preset(i)).vy(vy).hidden(&mut self.ui);
                }
            }
        }
        if let Some(r) = fl.next(1) {
            let (tier, why) = models::auto_pick();
            let hint = match PRESETS[self.preset] {
                "auto" => format!(
                    "auto: this machine gets {} ({why}) · ←/→ change preset",
                    tier.as_str()
                ),
                "manual" => format!(
                    "manual: every catalogued model is listed; recommendations follow {}",
                    tier.as_str()
                ),
                p => format!("{p}: models safe for {p} and lighter presets · ←/→ change preset"),
            };
            line(f, r, Line::styled(clip(&hint, lw as usize), t::muted()));
        }
        fl.gap(1);
        if let Some(r) = fl.next(1) {
            let header = format!(
                "     {:<28}{:>7}  {:>5} {:>5}  {:>4} {:>4}  notes",
                "model", "size", "RAM", "VRAM", "qual", "spd"
            );
            line(f, r, Line::styled(header, t::faint()));
        }

        // per stage lists
        let rows = self.rows();
        self.row_vy.clear();
        let mut i = 0usize;
        for stg in STAGES {
            if let Some(r) = fl.next(1) {
                line(
                    f,
                    r,
                    Line::styled(stg.as_str().to_uppercase(), t::secondary_style()),
                );
            }
            let rec = self.recommended(stg);
            while i < rows.len() && rows[i].0 == stg {
                self.row_vy.push(fl.vy());
                let Some(row) = fl.next(1) else {
                    i += 1;
                    continue;
                };
                let id = &rows[i].1;
                let on = self.picks.get(&stg) == Some(id);
                row_bg(f, row, self.cur == i || self.ui.hovered(A::Row(i)));
                let mark = Span::styled(
                    if on { " ● " } else { " ○ " },
                    if on { t::accent() } else { t::faint() },
                );
                let name_st = if on {
                    t::title()
                } else {
                    Style::default().fg(t::text())
                };
                let l = match self.cat.get(id) {
                    Some(m) => {
                        let inst = m.installed(&mdir);
                        let star = if rec.as_deref() == Some(id.as_str()) {
                            "★"
                        } else {
                            " "
                        };
                        Line::from(vec![
                            mark,
                            Span::styled(star, Style::default().fg(t::warn())),
                            Span::styled(format!("{:<27}", tail(id, 27)), name_st),
                            Span::styled(format!("{:>5} MB", m.size_mb), t::muted()),
                            Span::styled(
                                format!("  {} {}", mib(m.ram_mib), mib(m.vram_mib)),
                                t::muted(),
                            ),
                            Span::styled(
                                format!("  {:>2}/10 {:>2}/10  ", m.quality, m.speed),
                                Style::default().fg(t::text()),
                            ),
                            Span::styled(
                                if inst {
                                    "✓ "
                                } else if m.urls.is_empty() {
                                    "⚙ "
                                } else {
                                    "⇩ "
                                },
                                Style::default().fg(if inst { t::ok() } else { t::warn() }),
                            ),
                            Span::styled(m.notes.clone(), t::muted()),
                        ])
                    }
                    None => Line::from(vec![
                        mark,
                        Span::raw(" "),
                        Span::styled(format!("{API:<27}"), name_st),
                        Span::styled(
                            "   remote  no local RAM/VRAM; quality depends on the model you set",
                            t::muted(),
                        ),
                    ]),
                };
                line(f, row, l);
                self.ui.hit(row, A::Row(i));
                i += 1;
            }
            // endpoint fields under the API row
            if stg == Stage::Translate && self.api_selected() {
                for (fi, name) in FIELDS.iter().enumerate() {
                    let vy = fl.vy();
                    let Some(r) = fl.next(1) else {
                        self.ui.focusable(None, A::Field(fi), Some(vy));
                        continue;
                    };
                    let focused = self.ui.focused(A::Field(fi));
                    line(
                        f,
                        Rect::new(r.x + 6, r.y, 7, 1),
                        Line::styled(
                            format!("{name:<6}"),
                            if focused { t::accent() } else { t::muted() },
                        ),
                    );
                    let fr = Rect::new(r.x + 13, r.y, r.width.saturating_sub(13).min(80), 1);
                    let ph = match fi {
                        0 => "https://…/v1",
                        1 => "model name",
                        _ => "empty: $GEMINI_API_KEY / $GOOGLE_API_KEY · Ctrl+R reveal",
                    };
                    self.api[fi].draw(f, fr, focused, ph);
                    self.ui.focusable(Some(fr), A::Field(fi), Some(vy));
                }
            }
        }

        // focused model details
        if let Some(m) = rows.get(self.cur).and_then(|(_, id)| self.cat.get(id)) {
            fl.gap(1);
            if let Some(r) = fl.next(1) {
                line(
                    f,
                    r,
                    Line::from(vec![
                        Span::styled(format!("{}  ", m.name), t::title()),
                        Span::styled(m.description.clone(), Style::default().fg(t::text())),
                    ]),
                );
            }
        }
        // estimate + notes for the combination
        fl.gap(1);
        for (n, s) in self.notes() {
            if let Some(r) = fl.next(1) {
                line(f, r, Line::styled(clip(&n, lw as usize), s));
            }
        }
        fl.finish();
        self.scroll = scroll;
        scrollbar(f, body, &self.scroll);

        // pinned: status + actions
        if !self.status.is_empty() {
            line(
                f,
                Rect::new(x0, by.saturating_sub(1), iw, 1),
                Line::styled(clip(&self.status, iw as usize), t::accent()),
            );
        }
        let mut x = x0;
        let c = labeled("✓ Confirm", Scope::Select, Cmd::Confirm);
        x += Btn::new(&c, A::Confirm)
            .primary(true)
            .draw(f, &mut self.ui, x, by)
            + 2;
        let r = if self.refreshing {
            "Refreshing…".to_string()
        } else {
            labeled("⟳ Refresh model list", Scope::Select, Cmd::RefreshList)
        };
        x += Btn::new(&r, A::Refresh)
            .enabled(!self.refreshing)
            .draw(f, &mut self.ui, x, by)
            + 2;
        x += Btn::new("Close  Esc", A::Close).draw(f, &mut self.ui, x, by) + 2;
        let hint = "↑/↓ move · Enter pick · Tab fields · ★ recommended · ✓ installed ⇩ download ⚙ export script";
        line(
            f,
            Rect::new(x, by, (x0 + iw).saturating_sub(x), 1),
            Line::styled(clip(hint, (x0 + iw).saturating_sub(x) as usize), t::faint()),
        );
        self.ui.end();
    }

    fn command(&mut self, c: Cmd, st: &mut State) -> Option<Effect> {
        match c {
            Cmd::Close => Some(Effect::Close),
            Cmd::Confirm => self.confirm(st),
            Cmd::RefreshList => self.act(A::Refresh, st),
            Cmd::PrevPreset => {
                self.set_preset(self.preset.saturating_sub(1));
                Some(Effect::Redraw)
            }
            Cmd::NextPreset => {
                self.set_preset(self.preset + 1);
                Some(Effect::Redraw)
            }
            Cmd::EditEndpoint if self.api_selected() => {
                self.ui.focus = Some(A::Field(0));
                Some(Effect::Redraw)
            }
            _ => None,
        }
    }

    fn key(&mut self, k: KeyEvent, _st: &mut State) -> Option<Effect> {
        if let Some(fi) = self.field() {
            return match k.code {
                KeyCode::Esc | KeyCode::Enter => {
                    self.ui.focus = None;
                    Some(Effect::Redraw)
                }
                KeyCode::Tab | KeyCode::BackTab => None,
                _ => match self.api[fi].key(k) {
                    Edit::Ignored => None,
                    _ => Some(Effect::Redraw),
                },
            };
        }
        let n = self.rows().len();
        match k.code {
            KeyCode::Up => self.cur = self.cur.saturating_sub(1),
            KeyCode::Down => self.cur = (self.cur + 1).min(n.saturating_sub(1)),
            KeyCode::PageUp => {
                self.scroll.by(-5);
                return Some(Effect::Redraw);
            }
            KeyCode::PageDown => {
                self.scroll.by(5);
                return Some(Effect::Redraw);
            }
            _ => return None,
        }
        self.ui.focus = None;
        if let Some(&vy) = self.row_vy.get(self.cur) {
            self.scroll.reveal(vy, 1);
        }
        Some(Effect::Redraw)
    }

    fn mouse(&mut self, m: MouseEvent, st: &mut State) -> Option<Effect> {
        match m.kind {
            MouseEventKind::Moved => self.ui.hover_at(m.column, m.row).then_some(Effect::Redraw),
            MouseEventKind::ScrollUp => self.scroll.by(-2).then_some(Effect::Redraw),
            MouseEventKind::ScrollDown => self.scroll.by(2).then_some(Effect::Redraw),
            MouseEventKind::Down(MouseButton::Left) => {
                let a = self.ui.at(m.column, m.row)?;
                match a {
                    A::Field(fi) => {
                        self.ui.focus = Some(a);
                        // the field rect: column offset inside the field positions the cursor
                        let r = self
                            .ui_field_rect(fi)
                            .unwrap_or(Rect::new(m.column, m.row, 1, 1));
                        self.api[fi].click(r, m.column);
                        Some(Effect::Redraw)
                    }
                    A::Row(_) => {
                        self.ui.focus = None;
                        self.act(a, st)
                    }
                    _ => {
                        self.ui.focus = Some(a);
                        self.act(a, st)
                    }
                }
            }
            _ => None,
        }
    }

    fn paste(&mut self, text: &str, _st: &mut State) -> Option<Effect> {
        match self.field() {
            Some(fi) => {
                self.api[fi].insert(text);
                Some(Effect::Redraw)
            }
            None => {
                self.status = "click a field (or Tab to it) to paste".into();
                Some(Effect::Redraw)
            }
        }
    }

    fn focus(&mut self, back: bool) -> bool {
        self.ui.cycle(back)
    }

    fn activate(&mut self, st: &mut State) -> Option<Effect> {
        match self.ui.focus {
            Some(a @ (A::Preset(_) | A::Confirm | A::Refresh | A::Close)) => self.act(a, st),
            _ => {
                let c = self.cur;
                self.pick(c);
                Some(Effect::Redraw)
            }
        }
    }

    fn on_catalog(&mut self, r: &Result<String, String>, _st: &mut State) {
        self.refreshing = false;
        match r {
            Ok(msg) => {
                let ov = self.overrides();
                (self.cat, self.src) = models::catalog();
                self.reset(&ov);
                self.status = msg.clone();
            }
            Err(e) => self.status = format!("refresh failed, current list kept: {e}"),
        }
    }
}

impl Select {
    /// Screen rect of an endpoint field in the last draw.
    fn ui_field_rect(&self, fi: usize) -> Option<Rect> {
        self.ui.rect_of(A::Field(fi))
    }
}
