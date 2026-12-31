//! Choose-models overlay (`M`): preset first, then one model per stage (detect, OCR, inpaint,
//! translate) from the catalogue, listing only models safe on the preset and weaker ones
//! ("manual" lists every model). Each row shows size, weight (RAM/VRAM), quality, speed and
//! notes; below the list the estimated total and notes for the combination. Confirm saves
//! [models] to sumi.toml and opens the Models overlay to download whatever is missing. The list
//! holds catalogue models only; the Translator field under TRANSLATE opens the Translator overlay
//! (routes, endpoint profiles, keys). The content scrolls.

use super::super::toast::Kind;
use std::collections::BTreeMap;

use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use sumi::models::{self, Need, PRESETS};
use sumi_engine::Tier;
use sumi_engine::catalog::{self, Catalog, Model, Overrides, Resolved, Stage};

use super::super::commands::{Cmd, Scope, labeled};
use super::super::shell::{Effect, Layer, Msg, centered, overlay_box};
use super::super::state::State;
use super::super::theme as t;
use super::super::widgets::{Btn, Flow, Scroll, ScrollOp, Ui, clip, line, row_bg, tail};
use super::models::Models;
use super::translator::{self, Translator};

pub const STAGES: [Stage; 4] = [Stage::Detect, Stage::Ocr, Stage::Inpaint, Stage::Translate];

#[derive(Debug, Clone, Copy, PartialEq)]
enum A {
    /// 0 Choose, 1 Manage (downloads and status)
    Tab(usize),
    Preset(usize),
    Row(usize),
    Translator,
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
    lang: String,
    status: String,
    refreshing: bool,
    /// 0 Choose, 1 Manage
    tab: usize,
    manage: Models,
    scroll: Scroll,
    /// virtual row of each model row (last draw), to keep the cursor visible
    row_vy: Vec<u16>,
    ui: Ui<A>,
    area: Rect,
}

impl Select {
    pub fn open(st: &State) -> Self {
        let (cat, src) = models::catalog();
        let mut s = Self {
            cat,
            src,
            preset: PRESETS.iter().position(|p| *p == st.opts.tier).unwrap_or(0),
            picks: BTreeMap::new(),
            cur: 0,
            lang: st.opts.lang.clone(),
            status: String::new(),
            refreshing: false,
            tab: 0,
            manage: Models::default(),
            scroll: Scroll::default(),
            row_vy: Vec::new(),
            ui: Ui::default(),
            area: Rect::default(),
        };
        s.reset(&sumi::config::models_settings().overrides());
        s
    }

    /// Open on the Manage tab (downloads, status, models folder).
    pub fn manage(st: &mut State) -> Self {
        st.refresh_models();
        let mut s = Self::open(st);
        s.tab = 1;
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
        let v: Vec<String> = self
            .cat
            .choices(st, filter, &self.lang)
            .into_iter()
            .filter(|m| m.wired())
            .map(|m| m.id.clone())
            .collect();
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
        self.cur = self.cur.min(self.rows().len().saturating_sub(1));
    }

    /// Stages that differ from the preset recommendation (what [models] stores).
    fn overrides(&self) -> Overrides {
        STAGES
            .iter()
            .filter_map(|&st| {
                let p = self.picks.get(&st)?;
                (Some(p) != self.recommended(st).as_ref()).then(|| (st, p.clone()))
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

    /// Estimate + notes for the current combination.
    fn notes(&self, st: &State) -> Vec<(String, Style)> {
        let mdir = sumi::config::models_dir();
        let Some(r) = self.resolved() else {
            return vec![("selection does not resolve".into(), t::accent())];
        };
        let local = sumi::engine::local_translate(&st.opts);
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
        match sumi::config::save_models(mcfg) {
            Ok(p) => {
                st.opts.tier = PRESETS[self.preset].to_string();
                st.refresh_models();
                st.say(
                    Kind::Ok,
                    format!("model selection saved to {}", p.display()),
                );
                let missing = st.missing(true);
                if missing.is_empty() {
                    Some(Effect::Close)
                } else {
                    st.download(missing);
                    self.tab = 1;
                    Some(Effect::Redraw)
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
            A::Translator => return Some(Effect::Open(Box::new(Translator::open(st)))),
            A::Refresh => self.refresh(st),
            A::Confirm => return self.confirm(st),
            A::Close => return Some(Effect::Close),
            A::Tab(i) => {
                if i == 1 {
                    st.refresh_models();
                }
                self.tab = i;
            }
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
        // the Manage tab has its own bindings (a, r, p, x)
        if self.tab == 1 {
            Scope::Models
        } else {
            Scope::Select
        }
    }

    fn bounds(&self) -> Option<Rect> {
        Some(self.area)
    }

    fn draw(&mut self, f: &mut Frame, area: Rect, st: &State) {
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
        // tabs: Choose | Manage
        let miss = st
            .models
            .iter()
            .filter(|m| !m.present && m.need != Need::Unused)
            .count();
        let tabs = [
            labeled("Choose", Scope::Models, Cmd::ChooseModels),
            if miss > 0 {
                labeled(
                    &format!("Manage · {miss} missing"),
                    Scope::Select,
                    Cmd::Models,
                )
            } else {
                labeled("Manage · downloads", Scope::Select, Cmd::Models)
            },
        ];
        let mut tx = inner.x + 1;
        for (i, l) in tabs.iter().enumerate() {
            tx += Btn::new(l, A::Tab(i))
                .primary(self.tab == i)
                .draw(f, &mut self.ui, tx, inner.y)
                + 1
                + super::super::widgets::room();
        }
        let inner = Rect::new(
            inner.x,
            inner.y + 2,
            inner.width,
            inner.height.saturating_sub(2),
        );
        if self.tab == 1 {
            self.manage.draw(f, inner, st);
            self.ui.end();
            return;
        }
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

        // preset: the buttons wrap onto a second row when the box is narrow (80 columns)
        let mut vy = fl.vy();
        let mut row = fl.next(1);
        if let Some(r) = row {
            line(f, r, Line::styled("Preset", t::title()));
        }
        let mut x = 9u16;
        for (i, p) in PRESETS.iter().enumerate() {
            let b = Btn::new(p, A::Preset(i)).primary(self.preset == i);
            if x > 9 && x + b.width() > lw {
                vy = fl.vy();
                row = fl.next(1);
                x = 9;
            }
            let b = b.vy(vy);
            match row {
                Some(r) => {
                    x += b.draw(f, &mut self.ui, r.x + x, r.y) + 1 + super::super::widgets::room();
                }
                None => {
                    x += b.width() + 1 + super::super::widgets::room();
                    b.hidden(&mut self.ui);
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
                    None => Line::from(vec![mark, Span::styled(id.clone(), name_st)]),
                };
                line(f, row, l);
                self.ui.hit(row, A::Row(i));
                i += 1;
            }
            // the translator in effect: opens the Translator overlay (endpoints, routes, keys)
            if stg == Stage::Translate {
                let (desc, warn) = translator::summary(st);
                let label = labeled("Translator", Scope::Select, Cmd::Translator);
                let vy = fl.vy();
                match fl.next(1) {
                    Some(r) => {
                        let w = Btn::new(&label, A::Translator).vy(vy).draw(
                            f,
                            &mut self.ui,
                            r.x + 3,
                            r.y,
                        );
                        let x = r.x + 3 + w + 1;
                        line(
                            f,
                            Rect::new(x, r.y, r.right().saturating_sub(x), 1),
                            Line::styled(
                                clip(&desc, r.right().saturating_sub(x) as usize),
                                if warn {
                                    Style::default().fg(t::warn())
                                } else {
                                    t::muted()
                                },
                            ),
                        );
                    }
                    None => Btn::new(&label, A::Translator).vy(vy).hidden(&mut self.ui),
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
        for (n, s) in self.notes(st) {
            if let Some(r) = fl.next(1) {
                line(f, r, Line::styled(clip(&n, lw as usize), s));
            }
        }
        fl.finish();
        self.scroll = scroll;
        self.ui.bar(f, body, &self.scroll, A::Body);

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
        let hint = "↑/↓ move · Enter pick · T translator · ★ recommended · ✓ installed ⇩ download ⚙ export script";
        line(
            f,
            Rect::new(x, by, (x0 + iw).saturating_sub(x), 1),
            Line::styled(clip(hint, (x0 + iw).saturating_sub(x) as usize), t::faint()),
        );
        self.ui.end();
    }

    fn command(&mut self, c: Cmd, st: &mut State) -> Option<Effect> {
        if self.tab == 1 {
            return match c {
                Cmd::Close => Some(Effect::Close),
                Cmd::ChooseModels => self.act(A::Tab(0), st),
                c => self.manage.command(c, st),
            };
        }
        match c {
            Cmd::Close => Some(Effect::Close),
            Cmd::Models => self.act(A::Tab(1), st),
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
            Cmd::Translator => self.act(A::Translator, st),
            _ => None,
        }
    }

    fn key(&mut self, k: KeyEvent, st: &mut State) -> Option<Effect> {
        if self.tab == 1 {
            return self.manage.key(k, st);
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
        if m.kind == MouseEventKind::Down(MouseButton::Left)
            && let Some(a @ A::Tab(_)) = self.ui.at(m.column, m.row)
        {
            return self.act(a, st);
        }
        if self.tab == 1 {
            let hov = m.kind == MouseEventKind::Moved && self.ui.hover_at(m.column, m.row);
            return self.manage.mouse(m, st).or(hov.then_some(Effect::Redraw));
        }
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
                    A::Row(_) => {
                        self.ui.focus = None;
                        // double-click: pick and confirm
                        if self.ui.click(a) {
                            self.act(a, st);
                            return self.confirm(st);
                        }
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

    fn focus(&mut self, back: bool) -> bool {
        if self.tab == 1 {
            return self.manage.focus(back);
        }
        self.ui.cycle(back)
    }

    fn activate(&mut self, st: &mut State) -> Option<Effect> {
        if self.tab == 1 {
            return self.manage.activate(st);
        }
        match self.ui.focus {
            Some(
                a @ (A::Tab(_) | A::Preset(_) | A::Translator | A::Confirm | A::Refresh | A::Close),
            ) => self.act(a, st),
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
