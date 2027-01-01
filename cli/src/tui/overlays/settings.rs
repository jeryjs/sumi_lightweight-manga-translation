//! Settings overlay (`,` in the TUI; `sumi config` opens it alone): edits sumi.toml. Choice
//! fields cycle on click / Enter or pick a chip directly; text fields are real text inputs
//! (cursor, selection, paste); secrets use a fixed-width mask with Ctrl+R reveal. Ctrl+S saves.
//! Translator endpoints and keys live in the Translator overlay (`T`), not here.

use std::path::{Path, PathBuf};

use anyhow::Context;
use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};

use sumi::config::Config;

use super::super::commands::{Cmd, Scope, labeled};
use super::super::shell::{Effect, Layer, centered, overlay_box};
use super::super::state::State;
use super::super::theme as t;
use super::super::widgets::text_input::{Edit, TextInput};
use super::super::widgets::{Btn, Flow, Scroll, ScrollOp, Ui, clip, line, row_bg, width};

#[derive(Clone, Copy, PartialEq)]
enum Field {
    Root,
    OrtDylib,
    CudnnBin,
    HfToken,
    Device,
    GpuMem,
    Source,
    OutDebug,
    OutMeta,
    Theme,
    LogLevel,
    ServeHost,
    ServePort,
    ServeShowToken,
}

const FIELDS: &[(Field, &str, &str)] = &[
    (Field::Root, "paths", "root"),
    (Field::OrtDylib, "paths", "ort_dylib"),
    (Field::CudnnBin, "paths", "cudnn_bin"),
    (Field::HfToken, "paths", "hf_token"),
    (Field::Device, "runtime", "device"),
    (Field::GpuMem, "runtime", "gpu_mem_mb"),
    (Field::Source, "translate", "source"),
    (Field::OutDebug, "output", "debug"),
    (Field::OutMeta, "output", "meta"),
    (Field::Theme, "ui", "theme"),
    (Field::LogLevel, "log", "level"),
    (Field::ServeHost, "serve", "host"),
    (Field::ServePort, "serve", "port"),
    (Field::ServeShowToken, "serve", "show_token"),
];

#[derive(Debug, Clone, Copy, PartialEq)]
enum A {
    Row(usize),
    Choice(usize, usize),
    Step(usize, i32),
    Save,
    Close,
    Body,
}

fn opt_path(p: &Option<PathBuf>) -> String {
    p.as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_default()
}

fn choices(f: Field) -> Option<&'static [&'static str]> {
    match f {
        Field::Device => Some(&["auto", "cuda", "cpu"]),
        Field::Source => Some(&["auto", "ja", "zh"]),
        Field::Theme => Some(super::super::theme::THEME_NAMES),
        Field::OutDebug | Field::OutMeta => Some(&["false", "true"]),
        Field::ServeShowToken => Some(&["true", "false"]),
        Field::LogLevel => Some(&["error", "warn", "info", "debug", "trace"]),
        _ => None,
    }
}

fn secret(f: Field) -> bool {
    matches!(f, Field::HfToken)
}

pub struct Settings {
    cfg: Config,
    /// the config as last loaded or saved: save writes only the keys that differ from it
    orig: Config,
    path: PathBuf,
    /// text inputs of the text fields, by FIELDS index
    inputs: Vec<Option<TextInput>>,
    dirty: bool,
    status: String,
    scroll: Scroll,
    ui: Ui<A>,
    area: Rect,
    /// `sumi config`: the whole screen, a different close label
    standalone: bool,
}

impl Settings {
    pub fn open(path: &Path, standalone: bool) -> Self {
        let cfg = if path.is_file() {
            Config::load(path).unwrap_or_else(|_| sumi::config::get().clone())
        } else {
            sumi::config::get().clone()
        };
        let mut s = Self {
            orig: cfg.clone(),
            cfg,
            path: path.to_path_buf(),
            inputs: Vec::new(),
            dirty: !path.exists(),
            status: String::new(),
            scroll: Scroll::default(),
            ui: Ui::default(),
            area: Rect::default(),
            standalone,
        };
        s.inputs = FIELDS
            .iter()
            .map(|(f, _, _)| {
                choices(*f).is_none().then(|| {
                    let v = s.text(*f);
                    if secret(*f) {
                        TextInput::secret(&v)
                    } else {
                        TextInput::new(&v)
                    }
                })
            })
            .collect();
        s
    }

    fn text(&self, f: Field) -> String {
        text_of(&self.cfg, f)
    }
}

fn text_of(c: &Config, f: Field) -> String {
    {
        match f {
            Field::Root => opt_path(&c.paths.root),
            Field::OrtDylib => opt_path(&c.paths.ort_dylib),
            Field::CudnnBin => opt_path(&c.paths.cudnn_bin),
            Field::HfToken => c.paths.hf_token.clone().unwrap_or_default(),
            Field::Device => c.runtime.device.clone(),
            Field::GpuMem => format!("{}", c.runtime.gpu_mem_mb),
            Field::LogLevel => c.log.level.clone().unwrap_or_else(|| "info".into()),
            Field::Source => c.translate.source.clone(),
            Field::OutDebug => c.output.debug.to_string(),
            Field::OutMeta => c.output.meta.to_string(),
            Field::Theme => c.ui.theme.clone(),
            Field::ServeHost => c.serve.host.clone().unwrap_or_default(),
            Field::ServePort => c.serve.port.map(|p| p.to_string()).unwrap_or_default(),
            Field::ServeShowToken => c.serve.show_token.unwrap_or(true).to_string(),
        }
    }
}

/// The TOML value of a field in `c` (None = the key is absent: the default applies).
fn value_of(c: &Config, f: Field) -> Option<toml_edit::Value> {
    let s = |v: &str| Some(toml_edit::Value::from(v));
    let path = |p: &Option<PathBuf>| p.as_ref().and_then(|p| s(&p.display().to_string()));
    match f {
        Field::Root => path(&c.paths.root),
        Field::OrtDylib => path(&c.paths.ort_dylib),
        Field::CudnnBin => path(&c.paths.cudnn_bin),
        Field::HfToken => c.paths.hf_token.as_deref().and_then(s),
        Field::Device => s(&c.runtime.device),
        Field::GpuMem => {
            let v = c.runtime.gpu_mem_mb;
            Some(if v.fract() == 0.0 && v.abs() < 1e15 {
                toml_edit::Value::from(v as i64)
            } else {
                toml_edit::Value::from(v)
            })
        }
        Field::Source => s(&c.translate.source),
        Field::OutDebug => Some(c.output.debug.into()),
        Field::OutMeta => Some(c.output.meta.into()),
        Field::Theme => s(&c.ui.theme),
        Field::LogLevel => c.log.level.as_deref().and_then(s),
        Field::ServeHost => c.serve.host.as_deref().and_then(s),
        Field::ServePort => c.serve.port.map(|p| i64::from(p).into()),
        Field::ServeShowToken => c.serve.show_token.map(Into::into),
    }
}

/// Set `[sec] key` to `v` (keeping the old value's comment) or remove it; an emptied table goes.
fn put(doc: &mut toml_edit::DocumentMut, sec: &str, key: &str, v: Option<toml_edit::Value>) {
    match v {
        Some(mut v) => {
            let item = doc.entry(sec).or_insert(toml_edit::table());
            if let Some(t) = item.as_table_like_mut() {
                if let Some(old) = t.get(key).and_then(|i| i.as_value()) {
                    *v.decor_mut() = old.decor().clone();
                }
                t.insert(key, toml_edit::Item::Value(v));
            }
        }
        None => {
            let empty = match doc.get_mut(sec).and_then(|i| i.as_table_like_mut()) {
                Some(t) => {
                    t.remove(key);
                    t.is_empty()
                }
                None => false,
            };
            if empty {
                doc.remove(sec);
            }
        }
    }
}

/// The keys that differ between `old` and `new`, as (section, key, value).
fn changes(
    old: &Config,
    new: &Config,
) -> Vec<(&'static str, &'static str, Option<toml_edit::Value>)> {
    let txt = |v: &Option<toml_edit::Value>| v.as_ref().map(|v| v.to_string().trim().to_string());
    FIELDS
        .iter()
        .filter_map(|(f, sec, key)| {
            let (a, b) = (value_of(old, *f), value_of(new, *f));
            (txt(&a) != txt(&b)).then_some((*sec, *key, b))
        })
        .collect()
}

impl Settings {
    fn set(&mut self, f: Field, v: String) {
        let c = &mut self.cfg;
        let p = |v: &String| (!v.trim().is_empty()).then(|| PathBuf::from(v.trim()));
        match f {
            Field::Root => c.paths.root = p(&v),
            Field::OrtDylib => c.paths.ort_dylib = p(&v),
            Field::CudnnBin => c.paths.cudnn_bin = p(&v),
            Field::HfToken => c.paths.hf_token = (!v.is_empty()).then_some(v),
            Field::Device => c.runtime.device = v,
            Field::GpuMem => c.runtime.gpu_mem_mb = v.trim().parse::<f64>().unwrap_or(0.0).max(0.0),
            Field::LogLevel => c.log.level = Some(v),
            Field::Source => c.translate.source = v,
            Field::OutDebug => c.output.debug = v == "true",
            Field::OutMeta => c.output.meta = v == "true",
            Field::Theme => {
                super::super::theme::set(&v);
                c.ui.theme = v
            }
            Field::ServeHost => c.serve.host = (!v.trim().is_empty()).then(|| v.trim().to_string()),
            Field::ServePort => c.serve.port = v.trim().parse().ok(),
            Field::ServeShowToken => c.serve.show_token = Some(v == "true"),
        }
        self.dirty = true;
    }

    /// Copy the text inputs into the config.
    fn commit(&mut self) {
        for i in 0..FIELDS.len() {
            if let Some(v) = self.inputs[i].as_ref().map(TextInput::value)
                && v != self.text(FIELDS[i].0)
            {
                self.set(FIELDS[i].0, v);
            }
        }
    }

    /// Write the changed keys through [`sumi::config::edit_file`] (file lock, comments and
    /// formatting kept, validated before an atomic replace).
    fn save(&mut self) {
        if let Some(i) = FIELDS.iter().position(|(f, _, _)| *f == Field::ServePort)
            && let Some(v) = self.inputs[i].as_ref().map(TextInput::value)
            && !v.trim().is_empty()
            && let Err(e) = sumi_runtime::bind::parse_port(v.trim())
        {
            self.status = format!("error: serve.port {:?}: {e}", v.trim());
            return;
        }
        self.commit();
        let list = changes(&self.orig, &self.cfg);
        let res = sumi::config::edit_file(&self.path, |doc| {
            for (sec, key, v) in &list {
                put(doc, sec, key, v.clone());
            }
            Ok(!list.is_empty())
        })
        .with_context(|| format!("saving {}", self.path.display()));
        self.status = match res {
            Ok(_) => {
                self.dirty = false;
                self.orig = self.cfg.clone();
                format!(
                    "saved {} · [serve] applies at the next Serve API; restart sumi for runtime and path changes",
                    self.path.display()
                )
            }
            Err(e) => format!("error: {e:#}"),
        };
    }

    fn cycle(&mut self, i: usize, d: i32) {
        let f = FIELDS[i].0;
        if let Some(ch) = choices(f) {
            let cur = ch.iter().position(|c| *c == self.text(f)).unwrap_or(0) as i32;
            let n = ch.len() as i32;
            self.set(f, ch[((cur + d).rem_euclid(n)) as usize].to_string());
        }
    }

    fn editing_field(&self) -> Option<usize> {
        match self.ui.focus {
            Some(A::Row(i)) if self.inputs.get(i).is_some_and(Option::is_some) => Some(i),
            _ => None,
        }
    }

    fn act(&mut self, a: A) -> Option<Effect> {
        match a {
            A::Row(i) => {
                self.ui.focus = Some(a);
                if choices(FIELDS[i].0).is_some() {
                    self.cycle(i, 1);
                }
            }
            A::Choice(i, c) => {
                if let Some(ch) = choices(FIELDS[i].0) {
                    self.set(FIELDS[i].0, ch[c].to_string());
                }
            }
            A::Step(i, d) => {
                self.commit();
                let v = (self.cfg.runtime.gpu_mem_mb + f64::from(d) * 1024.0).max(0.0);
                self.set(Field::GpuMem, v.to_string());
                if let Some(ti) = self.inputs[i].as_mut() {
                    ti.set(&v.to_string());
                }
            }
            A::Save => self.save(),
            A::Close => return Some(Effect::Close),
            A::Body => return None,
        }
        Some(Effect::Redraw)
    }
}

impl Layer for Settings {
    fn scope(&self) -> Scope {
        Scope::Settings
    }

    fn bounds(&self) -> Option<Rect> {
        Some(self.area)
    }

    fn editing(&self) -> bool {
        self.editing_field().is_some()
    }

    fn draw(&mut self, f: &mut Frame, area: Rect, _st: &State) {
        self.area = if self.standalone {
            area
        } else {
            centered(area, 96, FIELDS.len() as u16 + 14)
        };
        let sub = format!(
            "{}{}",
            self.path.display(),
            if self.dirty { " · unsaved" } else { "" }
        );
        let inner = overlay_box(f, self.area, "Settings · sumi.toml", &clip(&sub, 60));
        self.ui.begin();
        let x0 = inner.x + 1;
        let iw = inner.width.saturating_sub(2);
        let by = inner.bottom().saturating_sub(1);
        let body = Rect::new(x0, inner.y, iw, inner.height.saturating_sub(2));
        self.ui.scroll_region(body, A::Body);
        if let Some(vy) = self.ui.focused_vy() {
            self.scroll.reveal(vy.saturating_sub(1), 2);
        }
        let mut scroll = self.scroll;
        let mut fl = Flow::new(
            Rect::new(body.x, body.y, body.width.saturating_sub(1), body.height),
            &mut scroll,
        );
        let w = fl.area.width;
        let mut sec = "";
        for (i, (field, s, key)) in FIELDS.iter().enumerate() {
            if *s != sec {
                sec = s;
                if i > 0 {
                    fl.gap(1);
                }
                if let Some(r) = fl.next(1) {
                    line(f, r, Line::styled(format!("[{s}]"), t::accent()));
                }
            }
            let vy = fl.vy();
            let Some(row) = fl.next(1) else {
                self.ui.focusable(None, A::Row(i), Some(vy));
                continue;
            };
            let focused = self.ui.focused(A::Row(i));
            row_bg(f, row, focused || self.ui.hovered(A::Row(i)));
            line(
                f,
                Rect::new(row.x, row.y, 17, 1),
                Line::styled(
                    format!("{} {key}", if focused { "›" } else { " " }),
                    if focused { t::title() } else { t::muted() },
                ),
            );
            self.ui
                .focusable(Some(Rect::new(row.x, row.y, 17, 1)), A::Row(i), Some(vy));
            let vx = row.x + 17;
            let vw = w.saturating_sub(18);
            if let Some(ch) = choices(*field) {
                let cur = self.text(*field);
                let mut x = vx;
                for (c, name) in ch.iter().enumerate() {
                    let txt = format!(" {name} ");
                    let cw = width(&txt);
                    if x + cw > row.right() {
                        break;
                    }
                    let r = Rect::new(x, row.y, cw, 1);
                    let a = A::Choice(i, c);
                    f.render_widget(
                        ratatui::widgets::Paragraph::new(txt).style(t::button(
                            true,
                            self.ui.hovered(a),
                            cur == *name,
                        )),
                        r,
                    );
                    self.ui.hit(r, a);
                    x += cw;
                }
            } else {
                let mut tw = vw.min(72);
                if *field == Field::GpuMem {
                    tw = tw.saturating_sub(9);
                    for (k, (lab, d)) in [("−", -1), ("+", 1)].into_iter().enumerate() {
                        Btn::new(lab, A::Step(i, d)).draw(
                            f,
                            &mut self.ui,
                            vx + tw + 1 + k as u16 * 4,
                            row.y,
                        );
                    }
                }
                let fr = Rect::new(vx, row.y, tw, 1);
                if let Some(ti) = self.inputs[i].as_mut() {
                    ti.draw(
                        f,
                        fr,
                        focused,
                        if secret(*field) {
                            "(not set) · Ctrl+R reveal"
                        } else {
                            "(default)"
                        },
                    );
                }
                self.ui.hit(fr, A::Row(i));
            }
        }
        fl.finish();
        self.scroll = scroll;
        self.ui.bar(f, body, &self.scroll, A::Body);

        let mut x = x0;
        let s = labeled("✓ Save", Scope::Settings, Cmd::Save);
        x += Btn::new(&s, A::Save)
            .primary(true)
            .draw(f, &mut self.ui, x, by)
            + 2;
        let c = if self.standalone {
            "Quit  Esc"
        } else {
            "Close  Esc"
        };
        x += Btn::new(c, A::Close).draw(f, &mut self.ui, x, by) + 2;
        let hint =
            "Tab move · click / Enter cycles a choice · ←/→ choice · paste works in text fields";
        let msg = if self.status.is_empty() {
            hint.to_string()
        } else {
            self.status.clone()
        };
        let rw = (x0 + iw).saturating_sub(x);
        line(
            f,
            Rect::new(x, by, rw, 1),
            Line::from(Span::styled(
                clip(&msg, rw as usize),
                if self.status.is_empty() {
                    t::faint()
                } else {
                    t::accent()
                },
            )),
        );
        self.ui.end();
    }

    fn command(&mut self, c: Cmd, _st: &mut State) -> Option<Effect> {
        match c {
            Cmd::Save => {
                self.save();
                Some(Effect::Redraw)
            }
            Cmd::Close => Some(Effect::Close),
            _ => None,
        }
    }

    fn key(&mut self, k: KeyEvent, _st: &mut State) -> Option<Effect> {
        if let Some(i) = self.editing_field() {
            return match k.code {
                KeyCode::Esc => {
                    // leave the field (keeps the edit; Ctrl+S saves)
                    self.ui.focus = None;
                    Some(Effect::Redraw)
                }
                KeyCode::Enter | KeyCode::Down => {
                    self.ui.cycle(false);
                    Some(Effect::Redraw)
                }
                KeyCode::Up => {
                    self.ui.cycle(true);
                    Some(Effect::Redraw)
                }
                KeyCode::Tab | KeyCode::BackTab => None,
                _ => match self.inputs[i].as_mut().map(|ti| ti.key(k)) {
                    Some(Edit::Changed) => {
                        self.dirty = true;
                        Some(Effect::Redraw)
                    }
                    Some(Edit::Moved) => Some(Effect::Redraw),
                    _ => None,
                },
            };
        }
        match k.code {
            KeyCode::Down => self.ui.cycle(false),
            KeyCode::Up => self.ui.cycle(true),
            KeyCode::Left | KeyCode::Right => match self.ui.focus {
                Some(A::Row(i)) => {
                    self.cycle(i, if k.code == KeyCode::Left { -1 } else { 1 });
                    true
                }
                _ => false,
            },
            KeyCode::PageUp => self.scroll.by(-5),
            KeyCode::PageDown => self.scroll.by(5),
            _ => return None,
        };
        Some(Effect::Redraw)
    }

    fn mouse(&mut self, m: MouseEvent, _st: &mut State) -> Option<Effect> {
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
                if let A::Row(i) = a
                    && let Some(ti) = self.inputs[i].as_mut()
                {
                    self.ui.focus = Some(a);
                    if let Some(r) = self.ui.rect_of(a) {
                        ti.click(r, m.column);
                    }
                    return Some(Effect::Redraw);
                }
                self.act(a)
            }
            _ => None,
        }
    }

    fn paste(&mut self, text: &str, _st: &mut State) -> Option<Effect> {
        match self.editing_field() {
            Some(i) => {
                if let Some(ti) = self.inputs[i].as_mut() {
                    ti.insert(text);
                    self.dirty = true;
                }
            }
            None => self.status = "focus a text field to paste".into(),
        }
        Some(Effect::Redraw)
    }

    fn focus(&mut self, back: bool) -> bool {
        self.ui.cycle(back)
    }

    fn activate(&mut self, _st: &mut State) -> Option<Effect> {
        let a = self.ui.focus?;
        self.act(a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("sumi-u8-settings-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d.join("sumi.toml")
    }

    fn field(s: &mut Settings, f: Field, v: &str) {
        let i = FIELDS.iter().position(|(x, _, _)| *x == f).unwrap();
        match s.inputs[i].as_mut() {
            Some(ti) => ti.set(v),
            None => s.set(f, v.to_string()),
        }
    }

    /// The Serve section writes [serve] through edit_file: comments and other keys stay, only the
    /// changed keys are written, a cleared field removes its key.
    #[test]
    fn serve_section_saves_only_changes_and_keeps_comments() {
        let p = scratch("serve");
        let before = "# my notes\n[runtime]\ndevice = \"cpu\" # keep me\n\n[serve]\nport = 5031 # phone port\n";
        std::fs::write(&p, before).unwrap();
        let mut s = Settings::open(&p, true);
        assert_eq!(s.text(Field::ServePort), "5031");
        assert_eq!(s.text(Field::ServeShowToken), "true");
        field(&mut s, Field::ServeHost, "0.0.0.0");
        field(&mut s, Field::ServePort, "6001");
        field(&mut s, Field::ServeShowToken, "false");
        s.save();
        assert!(!s.status.starts_with("error"), "{}", s.status);
        let after = std::fs::read_to_string(&p).unwrap();
        assert!(
            after.starts_with("# my notes\n[runtime]\ndevice = \"cpu\" # keep me\n"),
            "{after}"
        );
        assert!(after.contains("port = 6001 # phone port"), "{after}");
        let c = Config::parse(&after).unwrap();
        assert_eq!(
            (c.serve.host.as_deref(), c.serve.port, c.serve.show_token),
            (Some("0.0.0.0"), Some(6001), Some(false))
        );
        assert!(
            !after.contains("[paths]") && !after.contains("[ui]"),
            "untouched sections not written: {after}"
        );
        // cleared port: the key goes, the default applies again
        field(&mut s, Field::ServePort, "");
        s.save();
        let c = Config::load(&p).unwrap();
        assert_eq!(c.serve.port, None);
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }

    #[test]
    fn bad_port_is_refused_and_the_file_untouched() {
        let p = scratch("badport");
        std::fs::write(&p, "[serve]\nport = 5031\n").unwrap();
        let mut s = Settings::open(&p, true);
        field(&mut s, Field::ServePort, "70000");
        s.save();
        assert!(s.status.starts_with("error: serve.port"), "{}", s.status);
        field(&mut s, Field::ServeHost, "bad host");
        field(&mut s, Field::ServePort, "5031");
        s.save();
        assert!(s.status.starts_with("error"), "{}", s.status);
        assert_eq!(
            std::fs::read_to_string(&p).unwrap(),
            "[serve]\nport = 5031\n"
        );
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }
}
