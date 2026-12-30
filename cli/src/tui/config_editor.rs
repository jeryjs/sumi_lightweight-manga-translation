//! `sumi config`: mouse-first editor for sumi.toml.

use std::io::stdout;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use crossterm::event::{
    self, Event, KeyCode, KeyEventKind, KeyModifiers, MouseButton, MouseEventKind,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Alignment, Position, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Paragraph};

use sumi::config::Config;

use super::theme as t;

#[derive(Clone, Copy, PartialEq)]
enum Field {
    Root,
    OrtDylib,
    CudnnBin,
    HfToken,
    Device,
    GpuMem,
    Verbose,
    Backend,
    BaseUrl,
    ApiKey,
    Source,
    Model,
    OutDebug,
    OutMeta,
    Theme,
}

const FIELDS: &[(Field, &str, &str)] = &[
    (Field::Root, "paths", "root"),
    (Field::OrtDylib, "paths", "ort_dylib"),
    (Field::CudnnBin, "paths", "cudnn_bin"),
    (Field::HfToken, "paths", "hf_token"),
    (Field::Device, "runtime", "device"),
    (Field::GpuMem, "runtime", "gpu_mem_mb"),
    (Field::Verbose, "runtime", "verbose"),
    (Field::Backend, "translate", "backend"),
    (Field::Source, "translate", "source"),
    (Field::BaseUrl, "translate", "base_url"),
    (Field::ApiKey, "translate", "api_key"),
    (Field::Model, "translate", "model"),
    (Field::OutDebug, "output", "debug"),
    (Field::OutMeta, "output", "meta"),
    (Field::Theme, "ui", "theme"),
];

#[derive(Clone, Copy, PartialEq)]
enum Hit {
    Row(usize),
    Choice(usize, usize),
    Step(i32),
    Save,
    Quit,
}

struct Editor {
    cfg: Config,
    path: PathBuf,
    sel: usize,
    editing: Option<String>,
    hits: Vec<(Rect, Hit)>,
    hover: Option<Hit>,
    dirty: bool,
    status: String,
    quit: bool,
}

fn opt_path(p: &Option<PathBuf>) -> String {
    p.as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_default()
}

impl Editor {
    fn text(&self, f: Field) -> String {
        let c = &self.cfg;
        match f {
            Field::Root => opt_path(&c.paths.root),
            Field::OrtDylib => opt_path(&c.paths.ort_dylib),
            Field::CudnnBin => opt_path(&c.paths.cudnn_bin),
            Field::HfToken => c.paths.hf_token.clone().unwrap_or_default(),
            Field::Device => c.runtime.device.clone(),
            Field::GpuMem => format!("{}", c.runtime.gpu_mem_mb),
            Field::Verbose => c.runtime.verbose.to_string(),
            Field::Backend => c.translate.backend.clone(),
            Field::Source => c.translate.source.clone(),
            Field::BaseUrl => c.translate.base_url.clone(),
            Field::ApiKey => c.translate.api_key.clone(),
            Field::Model => c.translate.model.clone(),
            Field::OutDebug => c.output.debug.to_string(),
            Field::OutMeta => c.output.meta.to_string(),
            Field::Theme => c.ui.theme.clone(),
        }
    }

    fn choices(f: Field) -> Option<&'static [&'static str]> {
        match f {
            Field::Device => Some(&["auto", "cuda", "cpu"]),
            Field::Backend => Some(&["local", "openai"]),
            Field::Source => Some(&["auto", "ja", "zh"]),
            Field::Theme => Some(super::theme::THEME_NAMES),
            Field::Verbose | Field::OutDebug | Field::OutMeta => Some(&["false", "true"]),
            _ => None,
        }
    }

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
            Field::Verbose => c.runtime.verbose = v == "true",
            Field::Backend => c.translate.backend = v,
            Field::Source => c.translate.source = v,
            Field::BaseUrl => c.translate.base_url = v,
            Field::ApiKey => c.translate.api_key = v,
            Field::Model => c.translate.model = v,
            Field::OutDebug => c.output.debug = v == "true",
            Field::OutMeta => c.output.meta = v == "true",
            Field::Theme => {
                super::theme::set(&v);
                c.ui.theme = v
            }
        }
        self.dirty = true;
    }

    fn activate(&mut self, i: usize) {
        self.sel = i;
        let f = FIELDS[i].0;
        if let Some(ch) = Self::choices(f) {
            let cur = ch.iter().position(|c| *c == self.text(f)).unwrap_or(0);
            self.set(f, ch[(cur + 1) % ch.len()].to_string());
        } else {
            self.editing = Some(self.text(f));
        }
    }

    fn commit_edit(&mut self) {
        if let Some(v) = self.editing.take() {
            self.set(FIELDS[self.sel].0, v);
        }
    }

    fn save(&mut self) {
        self.commit_edit();
        let res = toml::to_string_pretty(&self.cfg)
            .context("serialising config")
            .and_then(|s| Config::parse(&s).map(|_| s))
            .and_then(|s| {
                let body = format!("# sumi configuration — edited with `sumi config`\n\n{s}");
                std::fs::write(&self.path, body)
                    .with_context(|| format!("writing {}", self.path.display()))
            });
        self.status = match res {
            Ok(()) => {
                self.dirty = false;
                format!("saved {}", self.path.display())
            }
            Err(e) => format!("error: {e:#}"),
        };
    }

    fn click(&mut self, h: Hit) {
        match h {
            Hit::Row(i) => {
                self.commit_edit();
                self.activate(i);
            }
            Hit::Choice(i, c) => {
                self.commit_edit();
                self.sel = i;
                let f = FIELDS[i].0;
                if let Some(ch) = Self::choices(f) {
                    self.set(f, ch[c].to_string());
                }
            }
            Hit::Step(d) => {
                let v = (self.cfg.runtime.gpu_mem_mb + d as f64 * 1024.0).max(0.0);
                self.set(Field::GpuMem, v.to_string());
            }
            Hit::Save => self.save(),
            Hit::Quit => self.quit = true,
        }
    }

    fn on_event(&mut self, ev: Event) {
        match ev {
            Event::Key(k) if k.kind != KeyEventKind::Release => {
                let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
                if ctrl && k.code == KeyCode::Char('s') {
                    return self.save();
                }
                if ctrl && k.code == KeyCode::Char('c') {
                    self.quit = true;
                    return;
                }
                if let Some(buf) = &mut self.editing {
                    match k.code {
                        KeyCode::Enter | KeyCode::Tab => self.commit_edit(),
                        KeyCode::Esc => self.editing = None,
                        KeyCode::Backspace => {
                            buf.pop();
                        }
                        KeyCode::Char(c) => buf.push(c),
                        _ => {}
                    }
                    return;
                }
                match k.code {
                    KeyCode::Esc | KeyCode::Char('q') => self.quit = true,
                    KeyCode::Up => self.sel = self.sel.saturating_sub(1),
                    KeyCode::Down | KeyCode::Tab => self.sel = (self.sel + 1).min(FIELDS.len() - 1),
                    KeyCode::Enter | KeyCode::Char(' ') => self.activate(self.sel),
                    _ => {}
                }
            }
            Event::Paste(s) => {
                if let Some(buf) = &mut self.editing {
                    buf.push_str(s.trim());
                }
            }
            Event::Mouse(m) => {
                let at = self
                    .hits
                    .iter()
                    .rev()
                    .find(|(r, _)| {
                        r.contains(Position {
                            x: m.column,
                            y: m.row,
                        })
                    })
                    .map(|(_, h)| *h);
                match m.kind {
                    MouseEventKind::Moved => self.hover = at,
                    MouseEventKind::Down(MouseButton::Left) => {
                        if let Some(h) = at {
                            self.click(h)
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn draw(&mut self, f: &mut ratatui::Frame) {
        self.hits.clear();
        let area = f.area();
        f.render_widget(Block::default().style(t::base()), area);
        let title = Line::from(vec![
            Span::styled(" 墨 ", t::badge()),
            Span::styled(" sumi config ", t::title()),
            Span::styled(self.path.display().to_string(), t::muted()),
            Span::styled(
                if self.dirty { "  ● unsaved" } else { "" },
                Style::default().fg(t::warn()),
            ),
        ]);
        f.render_widget(
            Paragraph::new(title),
            Rect::new(area.x + 1, area.y + 1, area.width.saturating_sub(2), 1),
        );

        let w = area.width.min(96).saturating_sub(4);
        let x0 = area.x + (area.width - w) / 2;
        let mut y = area.y + 3;
        let mut section = "";
        for (i, (field, sec, key)) in FIELDS.iter().enumerate() {
            if *sec != section {
                if !section.is_empty() {
                    y += 1;
                }
                section = sec;
                let blk = Block::default()
                    .borders(Borders::TOP)
                    .border_type(BorderType::Rounded)
                    .border_style(t::faint())
                    .title(Span::styled(format!(" [{sec}] "), t::accent()));
                f.render_widget(blk, Rect::new(x0, y, w, 1));
                y += 1;
            }
            if y >= area.bottom().saturating_sub(3) {
                break;
            }
            let row = Rect::new(x0, y, w, 1);
            let sel = self.sel == i;
            let hov = self.hover == Some(Hit::Row(i));
            let bg = if sel {
                Style::default().bg(t::panel_bg())
            } else if hov {
                Style::default().bg(t::faint_c())
            } else {
                Style::default()
            };
            f.render_widget(Paragraph::new("").style(bg), row);
            f.render_widget(
                Paragraph::new(Span::styled(
                    format!("{} {key}", if sel { "›" } else { " " }),
                    if sel { t::title() } else { t::muted() },
                )),
                Rect::new(x0, y, 16, 1),
            );
            self.hits.push((row, Hit::Row(i)));
            let vx = x0 + 17;
            let vw = w.saturating_sub(18);
            if let Some(ch) = Editor::choices(*field) {
                let cur = self.text(*field);
                let mut x = vx;
                for (c, name) in ch.iter().enumerate() {
                    let txt = format!(" {name} ");
                    let cw = txt.len() as u16;
                    let r = Rect::new(x, y, cw, 1);
                    let h = Hit::Choice(i, c);
                    f.render_widget(
                        Paragraph::new(txt).style(t::button(
                            true,
                            self.hover == Some(h),
                            cur == *name,
                        )),
                        r,
                    );
                    self.hits.push((r, h));
                    x += cw;
                }
            } else {
                let editing = sel && self.editing.is_some();
                let mut v = if editing {
                    self.editing.clone().unwrap_or_default()
                } else {
                    self.text(*field)
                };
                let secret = matches!(field, Field::ApiKey | Field::HfToken);
                if secret && !editing && !v.is_empty() {
                    v = "•".repeat(v.chars().count().min(24));
                }
                let (txt, st) = if editing {
                    (
                        format!("{v}▏"),
                        Style::default().fg(t::text()).bg(t::faint_c()),
                    )
                } else if v.is_empty() {
                    ("(default)".to_string(), t::faint())
                } else {
                    (v, Style::default().fg(t::secondary()))
                };
                let mut tw = vw;
                if *field == Field::GpuMem {
                    tw = vw.saturating_sub(8);
                    for (k, (lab, d)) in [("−", -1), ("+", 1)].into_iter().enumerate() {
                        let r = Rect::new(vx + tw + 1 + k as u16 * 4, y, 3, 1);
                        let h = Hit::Step(d);
                        f.render_widget(
                            Paragraph::new(format!(" {lab} ")).style(t::button(
                                true,
                                self.hover == Some(h),
                                false,
                            )),
                            r,
                        );
                        self.hits.push((r, h));
                    }
                }
                f.render_widget(
                    Paragraph::new(Span::styled(txt, st)),
                    Rect::new(vx, y, tw, 1),
                );
            }
            y += 1;
        }

        let fy = area.bottom().saturating_sub(2);
        let mut x = area.x + 2;
        for (label, h, primary) in [
            ("✓ Save  Ctrl+S", Hit::Save, true),
            ("Quit  Esc", Hit::Quit, false),
        ] {
            let txt = format!(" {label} ");
            let bw = txt.chars().count() as u16;
            let r = Rect::new(x, fy, bw, 1);
            f.render_widget(
                Paragraph::new(txt).style(t::button(true, self.hover == Some(h), primary)),
                r,
            );
            self.hits.push((r, h));
            x += bw + 2;
        }
        let hint = "click a value to cycle / edit · Enter commit · paste works in text fields";
        f.render_widget(
            Paragraph::new(Span::styled(
                if self.status.is_empty() {
                    hint.to_string()
                } else {
                    self.status.clone()
                },
                t::muted(),
            ))
            .alignment(Alignment::Right),
            Rect::new(x, fy, area.right().saturating_sub(x + 2), 1),
        );
    }
}

pub fn run(path: &Path, cfg: Config) -> Result<()> {
    let mut ed = Editor {
        cfg,
        path: path.to_path_buf(),
        sel: 0,
        editing: None,
        hits: Vec::new(),
        hover: None,
        dirty: !path.exists(),
        status: String::new(),
        quit: false,
    };
    super::enter()?;
    let mut term = Terminal::new(CrosstermBackend::new(stdout()))?;
    let res = (|| -> Result<()> {
        while !ed.quit {
            term.draw(|f| ed.draw(f))?;
            if event::poll(Duration::from_millis(100))? {
                loop {
                    ed.on_event(event::read()?);
                    if !event::poll(Duration::ZERO)? {
                        break;
                    }
                }
            }
        }
        Ok(())
    })();
    super::restore();
    res
}
