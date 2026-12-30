//! Model selection: preset first, then one model per stage (detect, OCR, inpaint, translate)
//! from the catalogue, listing only models safe on the preset and weaker ones ("manual" lists
//! every model). Each row shows size, weight (RAM/VRAM), quality, speed and notes; below the
//! list the estimated total and notes for the combination. Confirm saves [models] (and the
//! translator endpoint) to sumi.toml and opens the download dialog for whatever is missing.

use std::collections::BTreeMap;
use std::sync::mpsc::{Receiver, channel};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph};

use sumi::models::{self, PRESETS};
use sumi_engine::Tier;
use sumi_engine::catalog::{self, Catalog, Model, Overrides, Resolved, Stage};

use super::app::{App, BACKENDS, Hit};
use super::models_dialog::tail;
use super::theme as t;
use super::ui::button;

pub const STAGES: [Stage; 4] = [Stage::Detect, Stage::Ocr, Stage::Inpaint, Stage::Translate];
/// Row id of the OpenAI-compatible translator.
pub const API: &str = "openai-compatible endpoint";
const FIELDS: [&str; 3] = ["url", "model", "key"];

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SHit {
    Open,
    Preset(usize),
    Row(usize),
    Field(usize),
    Confirm,
    Refresh,
    Close,
}

pub struct Select {
    pub cat: Catalog,
    pub src: String,
    pub preset: usize,
    pub picks: BTreeMap<Stage, String>,
    /// focused row in [`Select::rows`]
    pub cur: usize,
    /// OpenAI-compatible endpoint: url, model, key
    pub api: [String; 3],
    pub editing: Option<usize>,
    pub lang: String,
    pub status: String,
    refresh: Option<Receiver<Result<String, String>>>,
}

impl Select {
    pub fn new(app: &App) -> Self {
        let (cat, src) = models::catalog();
        let tr = sumi::config::translate_cfg();
        let mut s = Select {
            cat,
            src,
            preset: PRESETS
                .iter()
                .position(|p| *p == app.opts.tier)
                .unwrap_or(0),
            picks: BTreeMap::new(),
            cur: 0,
            api: [tr.base_url, tr.model, tr.api_key],
            editing: None,
            lang: app.opts.lang.clone(),
            status: String::new(),
            refresh: None,
        };
        s.reset(&sumi::config::models_settings().overrides());
        if app.opts.backend == "openai" {
            s.picks.insert(Stage::Translate, API.into());
        }
        s
    }

    /// The preset recommendations are made for (auto/manual: the automatic pick).
    pub fn tier(&self) -> Tier {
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
    pub fn options(&self, st: Stage) -> Vec<String> {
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

    pub fn rows(&self) -> Vec<(Stage, String)> {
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

    pub fn api_selected(&self) -> bool {
        self.picks.get(&Stage::Translate).is_some_and(|p| p == API)
    }

    /// Stages that differ from the preset recommendation (what [models] stores).
    pub fn overrides(&self) -> Overrides {
        STAGES
            .iter()
            .filter_map(|&st| {
                let p = self.picks.get(&st)?;
                (p != API && Some(p) != self.recommended(st).as_ref()).then(|| (st, p.clone()))
            })
            .collect()
    }

    pub fn resolved(&self) -> Option<Resolved> {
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
    pub fn notes(&self) -> Vec<(String, Style)> {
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
                    self.api[0],
                    self.api[1],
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
}

impl App {
    pub fn open_select(&mut self) {
        if self.running() || self.dl.is_some() {
            return;
        }
        self.models_open = false;
        self.select = Some(Select::new(self));
    }

    pub fn select_click(&mut self, h: SHit) {
        if h == SHit::Open {
            return self.open_select();
        }
        let Some(s) = self.select.as_mut() else {
            return;
        };
        match h {
            SHit::Preset(i) => s.set_preset(i),
            SHit::Row(i) => {
                s.editing = None;
                s.pick(i)
            }
            SHit::Field(i) => s.editing = Some(i),
            SHit::Refresh if s.refresh.is_none() => {
                let (tx, rx) = channel();
                std::thread::spawn(move || {
                    let _ = tx.send(models::refresh_catalog().map_err(|e| format!("{e:#}")));
                });
                s.refresh = Some(rx);
                s.status = "downloading the model list of the latest release…".into();
            }
            SHit::Confirm => self.select_confirm(),
            SHit::Close => self.select = None,
            _ => {}
        }
    }

    pub fn select_key(&mut self, k: KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let Some(s) = self.select.as_mut() else {
            return;
        };
        if let Some(f) = s.editing {
            match k.code {
                KeyCode::Enter | KeyCode::Esc | KeyCode::Tab => s.editing = None,
                KeyCode::Backspace => {
                    s.api[f].pop();
                }
                KeyCode::Char(c) if !ctrl => s.api[f].push(c),
                _ => {}
            }
            return;
        }
        let n = s.rows().len();
        match k.code {
            KeyCode::Char('c') if ctrl => self.quit = true,
            KeyCode::Esc | KeyCode::Char('q') => self.select = None,
            KeyCode::Left => s.set_preset(s.preset.saturating_sub(1)),
            KeyCode::Right => s.set_preset(s.preset + 1),
            KeyCode::Up => s.cur = s.cur.saturating_sub(1),
            KeyCode::Down => s.cur = (s.cur + 1).min(n.saturating_sub(1)),
            KeyCode::Enter | KeyCode::Char(' ') => {
                let c = s.cur;
                s.pick(c)
            }
            KeyCode::Char('e') if s.api_selected() => s.editing = Some(0),
            KeyCode::Char('r') => self.select_click(SHit::Refresh),
            KeyCode::Char('s') => self.select_confirm(),
            _ => {}
        }
    }

    /// Poll a running refresh; call once per frame.
    pub fn tick_select(&mut self) {
        let Some(s) = self.select.as_mut() else {
            return;
        };
        let Some(rx) = &s.refresh else { return };
        let Ok(res) = rx.try_recv() else { return };
        s.refresh = None;
        match res {
            Ok(msg) => {
                let ov = s.overrides();
                (s.cat, s.src) = models::catalog();
                s.reset(&ov);
                s.status = msg;
            }
            Err(e) => s.status = format!("refresh failed, current list kept: {e}"),
        }
    }

    /// Save the selection and download whatever it needs.
    fn select_confirm(&mut self) {
        let Some(s) = self.select.as_ref() else {
            return;
        };
        let ov = s.overrides();
        let get = |st: Stage| ov.get(&st).cloned();
        let mcfg = sumi::config::Models {
            preset: PRESETS[s.preset].to_string(),
            detect: get(Stage::Detect),
            ocr: get(Stage::Ocr),
            inpaint: get(Stage::Inpaint),
            translate: get(Stage::Translate),
        };
        let mut tr = sumi::config::translate_cfg();
        tr.backend = if s.api_selected() { "openai" } else { "local" }.into();
        if s.api_selected() {
            [tr.base_url, tr.model, tr.api_key] = s.api.clone();
        }
        let backend = tr.backend.clone();
        match sumi::config::save_selection(mcfg, tr) {
            Ok(p) => {
                self.opts.tier = PRESETS[s.preset].to_string();
                self.opts.backend = backend.clone();
                self.backend = BACKENDS.iter().position(|b| *b == backend).unwrap_or(0);
                self.select = None;
                self.refresh_models();
                let missing: Vec<Model> = self
                    .models
                    .iter()
                    .filter(|m| !m.present && m.need == models::Need::Required)
                    .map(|m| m.model.clone())
                    .collect();
                self.status = format!("model selection saved to {}", p.display());
                if !missing.is_empty() {
                    self.models_open = true;
                    self.download(missing);
                }
            }
            Err(e) => {
                if let Some(s) = self.select.as_mut() {
                    s.status = format!("could not save: {e:#}");
                }
            }
        }
    }
}

fn mib(v: u64) -> String {
    if v == 0 {
        "  -  ".into()
    } else {
        format!("{:>4.1}G", v as f64 / 1024.0)
    }
}

pub fn draw(f: &mut Frame, app: &mut App, area: Rect) {
    let Some(s) = app.select.take() else {
        return;
    };
    let w = area.width.saturating_sub(4).min(124);
    let h = area.height.saturating_sub(2);
    let r = Rect::new(area.x + (area.width - w) / 2, area.y + 1, w, h);
    f.render_widget(Clear, r);
    let blk = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(t::border(true))
        .title(Line::from(vec![
            Span::styled(" ", t::muted()),
            Span::styled("Choose models", t::title()),
            Span::styled(format!(" · list: {} ", tail(&s.src, 48)), t::faint()),
        ]))
        .style(t::panel());
    let inner = blk.inner(r);
    f.render_widget(blk, r);
    let (x0, iw) = (inner.x + 1, inner.width.saturating_sub(2));
    let bottom = inner.bottom();
    let mdir = sumi::config::models_dir();
    let line = |f: &mut Frame, y: u16, l: Line| {
        f.render_widget(Paragraph::new(l), Rect::new(x0, y, iw, 1))
    };
    let mut y = inner.y;

    // preset
    let mut x = x0 + 9;
    line(f, y, Line::from(Span::styled("Preset", t::title())));
    for (i, p) in PRESETS.iter().enumerate() {
        x += button(
            f,
            app,
            (x, y),
            p,
            Hit::Select(SHit::Preset(i)),
            true,
            s.preset == i,
        ) + 1;
    }
    y += 1;
    let (tier, why) = models::auto_pick();
    let hint = match PRESETS[s.preset] {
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
    line(f, y, Line::from(Span::styled(hint, t::muted())));
    y += 2;

    // per stage lists
    let header = format!(
        "     {:<28}{:>7}  {:>5} {:>5}  {:>4} {:>4}  notes",
        "model", "size", "RAM", "VRAM", "qual", "spd"
    );
    line(f, y, Line::from(Span::styled(header, t::faint())));
    y += 1;
    let rows = s.rows();
    let mut i = 0usize;
    for st in STAGES {
        if y + 6 >= bottom {
            break;
        }
        line(
            f,
            y,
            Line::from(Span::styled(
                st.as_str().to_uppercase(),
                t::secondary_style(),
            )),
        );
        y += 1;
        let rec = s.recommended(st);
        while i < rows.len() && rows[i].0 == st {
            if y + 6 >= bottom {
                break;
            }
            let id = &rows[i].1;
            let row = Rect::new(x0, y, iw, 1);
            let on = s.picks.get(&st) == Some(id);
            if s.cur == i || app.hover == Some(Hit::Select(SHit::Row(i))) {
                f.render_widget(
                    Paragraph::new("").style(Style::default().bg(t::faint_c())),
                    row,
                );
            }
            let mark = Span::styled(
                if on { " ● " } else { " ○ " },
                if on { t::accent() } else { t::faint() },
            );
            let l = match s.cat.get(id) {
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
                        Span::styled(
                            format!("{:<27}", tail(id, 27)),
                            if on {
                                t::title()
                            } else {
                                Style::default().fg(t::text())
                            },
                        ),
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
                    Span::styled(
                        format!("{API:<27}"),
                        if on {
                            t::title()
                        } else {
                            Style::default().fg(t::text())
                        },
                    ),
                    Span::styled(
                        "   remote  no local RAM/VRAM; quality depends on the model you set",
                        t::muted(),
                    ),
                ]),
            };
            f.render_widget(Paragraph::new(l), row);
            app.hits.push((row, Hit::Select(SHit::Row(i))));
            y += 1;
            i += 1;
        }
        // endpoint fields under the API row
        if st == Stage::Translate && s.api_selected() {
            for (fi, name) in FIELDS.iter().enumerate() {
                if y + 5 >= bottom {
                    break;
                }
                let editing = s.editing == Some(fi);
                let mut v = s.api[fi].clone();
                if fi == 2 && !editing && !v.is_empty() {
                    v = "•".repeat(v.chars().count().min(24));
                }
                let row = Rect::new(x0 + 6, y, iw.saturating_sub(6), 1);
                f.render_widget(
                    Paragraph::new(Line::from(vec![
                        Span::styled(format!("{name:<6}"), t::muted()),
                        Span::styled(
                            format!(
                                "{}{}",
                                tail(&v, iw.saturating_sub(16) as usize),
                                if editing { "▏" } else { "" }
                            ),
                            if editing {
                                t::accent()
                            } else {
                                Style::default().fg(t::text())
                            },
                        ),
                    ])),
                    row,
                );
                app.hits.push((row, Hit::Select(SHit::Field(fi))));
                y += 1;
            }
        }
    }

    // focused model details
    if let Some(m) = rows.get(s.cur).and_then(|(_, id)| s.cat.get(id))
        && y + 4 < bottom
    {
        y += 1;
        line(
            f,
            y,
            Line::from(vec![
                Span::styled(format!("{}  ", m.name), t::title()),
                Span::styled(m.description.clone(), Style::default().fg(t::text())),
            ]),
        );
        y += 1;
    }

    // estimate + notes for the combination
    let notes = s.notes();
    let room = bottom.saturating_sub(y + 3) as usize;
    y += 1;
    for (n, st) in notes.into_iter().take(room) {
        line(f, y, Line::from(Span::styled(n, st)));
        y += 1;
    }

    // actions
    let by = bottom.saturating_sub(1);
    if !s.status.is_empty() {
        line(
            f,
            by.saturating_sub(1),
            Line::from(Span::styled(s.status.clone(), t::accent())),
        );
    }
    let mut x = x0;
    x += button(
        f,
        app,
        (x, by),
        "✓ Confirm  s",
        Hit::Select(SHit::Confirm),
        true,
        true,
    ) + 2;
    x += button(
        f,
        app,
        (x, by),
        if s.refresh.is_some() {
            "Refreshing…"
        } else {
            "⟳ Refresh model list  r"
        },
        Hit::Select(SHit::Refresh),
        s.refresh.is_none(),
        false,
    ) + 2;
    x += button(
        f,
        app,
        (x, by),
        "Close  Esc",
        Hit::Select(SHit::Close),
        true,
        false,
    ) + 2;
    f.render_widget(
        Paragraph::new(Span::styled(
            "↑/↓ move · Enter pick · e edit endpoint · ★ recommended · ✓ installed ⇩ download ⚙ export script",
            t::faint(),
        )),
        Rect::new(x, by, (x0 + iw).saturating_sub(x), 1),
    );
    app.select = Some(s);
}
