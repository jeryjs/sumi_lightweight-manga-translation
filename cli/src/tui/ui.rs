//! Rendering. Every clickable element registers its Rect in `app.hits`.

use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Gauge, Paragraph, Wrap};

use super::app::{App, DEVICES, Hit, Num, Opt};
use super::models_dialog::MHit;
use super::theme as t;
use sumi::models::Need;

const STAGES: &[&str] = &[
    "detect",
    "ocr",
    "translate",
    "mask_model",
    "sfx",
    "inpaint",
    "typeset",
];

pub fn draw(f: &mut Frame, app: &mut App) {
    app.hits.clear();
    let area = f.area();
    f.render_widget(Block::default().style(t::base()), area);

    let [header, body, footer] = Layout::vertical([
        Constraint::Length(3),
        Constraint::Min(10),
        Constraint::Length(3),
    ])
    .areas(area);
    draw_header(f, app, header);

    let [left, right] =
        Layout::horizontal([Constraint::Percentage(55), Constraint::Percentage(45)]).areas(body);
    draw_inputs(f, app, left);

    let [out, cfg] = Layout::vertical([Constraint::Length(5), Constraint::Min(8)]).areas(right);
    draw_output(f, app, out);
    draw_config(f, app, cfg);
    draw_footer(f, app, footer);
    if app.models_open {
        // modal: only the dialog's controls are clickable
        app.hits.clear();
        super::models_dialog::draw(f, app, area);
    }
}

fn pane<'a>(title: &'a str, active: bool) -> Block<'a> {
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(t::border(active))
        .title(Line::from(vec![
            Span::styled(" ", t::muted()),
            Span::styled(title, t::title()),
            Span::raw(" "),
        ]))
        .style(t::panel())
}

/// Draw a button and register it. Returns its width.
pub fn button(
    f: &mut Frame,
    app: &mut App,
    (x, y): (u16, u16),
    label: &str,
    hit: Hit,
    enabled: bool,
    primary: bool,
) -> u16 {
    let text = format!(" {label} ");
    let w = text.chars().count() as u16;
    let r = Rect::new(x, y, w, 1);
    let hovered = app.hover == Some(hit);
    f.render_widget(
        Paragraph::new(text).style(t::button(enabled, hovered, primary)),
        r,
    );
    if enabled {
        app.hits.push((r, hit));
    }
    w
}

fn chip(f: &mut Frame, app: &mut App, x: u16, y: u16, label: &str, on: bool, hit: Hit) -> u16 {
    let text = format!(" {} {label} ", if on { "●" } else { "○" });
    let w = text.chars().count() as u16;
    let r = Rect::new(x, y, w, 1);
    f.render_widget(
        Paragraph::new(text).style(t::chip(on, app.hover == Some(hit))),
        r,
    );
    app.hits.push((r, hit));
    w
}

fn draw_header(f: &mut Frame, app: &App, r: Rect) {
    let pages = app.inputs.pages().len();
    let line = Line::from(vec![
        Span::styled(" 墨 ", t::badge()),
        Span::styled(" sumi ", t::title()),
        Span::styled("· manga translation, light as ink", t::muted()),
    ]);
    let right = Line::from(vec![
        Span::styled(format!("{pages} page(s) "), t::muted()),
        match &app.server {
            Some((_, url)) => {
                Span::styled(format!("● serving {url} "), Style::default().fg(t::ok()))
            }
            None => Span::styled("○ server off ", t::faint()),
        },
    ]);
    let inner = Rect::new(r.x, r.y + 1, r.width, 1);
    f.render_widget(Paragraph::new(line), inner);
    f.render_widget(Paragraph::new(right).alignment(Alignment::Right), inner);
}

fn draw_inputs(f: &mut Frame, app: &mut App, r: Rect) {
    let active = matches!(
        app.hover,
        Some(Hit::DropZone | Hit::TreeRow(_) | Hit::RemoveRoot(_))
    );
    let blk = pane("Pages", active);
    let inner = blk.inner(r);
    f.render_widget(blk, r);

    let show_progress = !app.pages.is_empty();
    let [toolbar, list, progress] = Layout::vertical([
        Constraint::Length(2),
        Constraint::Min(3),
        Constraint::Length(if show_progress {
            (app.pages.len() as u16 + 3).min(inner.height / 2)
        } else {
            0
        }),
    ])
    .areas(inner);

    let busy = app.running();
    let mut x = toolbar.x + 1;
    x += button(
        f,
        app,
        (x, toolbar.y),
        "+ Files  o",
        Hit::PickFiles,
        !busy,
        false,
    ) + 1;
    x += button(
        f,
        app,
        (x, toolbar.y),
        "+ Folder  f",
        Hit::PickFolder,
        !busy,
        false,
    ) + 1;
    button(
        f,
        app,
        (x, toolbar.y),
        "Clear  x",
        Hit::ClearInputs,
        !busy && !app.inputs.is_empty(),
        false,
    );

    if app.inputs.is_empty() {
        draw_drop_zone(f, app, list);
    } else {
        draw_tree(f, app, list);
    }
    if show_progress {
        draw_progress(f, app, progress);
    }
}

fn draw_drop_zone(f: &mut Frame, app: &mut App, r: Rect) {
    let hovered = app.hover == Some(Hit::DropZone);
    let zone = Rect::new(r.x + 1, r.y, r.width.saturating_sub(2), r.height);
    let blk = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Double)
        .border_style(if hovered {
            Style::default().fg(t::warn())
        } else {
            t::faint()
        });
    let inner = blk.inner(zone);
    f.render_widget(blk, zone);
    let pad = inner.height.saturating_sub(5) / 2;
    let mut lines: Vec<Line> = (0..pad).map(|_| Line::raw("")).collect();
    lines.extend([
        Line::styled("⇩", t::accent()),
        Line::raw(""),
        Line::styled("Drop pages or a chapter folder here", t::title()),
        Line::styled("or click to browse · jpg png webp bmp", t::muted()),
    ]);
    f.render_widget(Paragraph::new(lines).alignment(Alignment::Center), inner);
    app.hits.push((zone, Hit::DropZone));
}

fn draw_tree(f: &mut Frame, app: &mut App, r: Rect) {
    let rows = app.inputs.rows();
    let h = r.height as usize;
    app.tree_scroll = app.tree_scroll.min(rows.len().saturating_sub(h));
    for (i, row) in rows.iter().enumerate().skip(app.tree_scroll).take(h) {
        let y = r.y + (i - app.tree_scroll) as u16;
        let line_r = Rect::new(r.x, y, r.width, 1);
        let hit = if row.depth == 0 {
            Hit::TreeRow(row.root)
        } else {
            Hit::TreeRow(usize::MAX)
        };
        let hovered = row.depth == 0 && app.hover == Some(hit);
        let (icon, style) = if row.is_dir {
            (
                if row.expanded { "▾ ▤" } else { "▸ ▤" },
                Style::default()
                    .fg(t::secondary())
                    .add_modifier(Modifier::BOLD),
            )
        } else if row.depth == 0 {
            ("  ◫", t::title())
        } else {
            ("  ├", t::faint())
        };
        // depth-0 labels: keep the tail of long paths so the page count stays visible
        let budget = (r.width as usize).saturating_sub(row.depth * 2 + 22);
        let label = if row.depth == 0 && row.label.chars().count() > budget {
            let n = row.label.chars().count();
            let tail: String = row.label.chars().skip(n + 1 - budget.max(1)).collect();
            format!("…{tail}")
        } else {
            row.label.clone()
        };
        let mut spans = vec![
            Span::raw("  ".repeat(row.depth)),
            Span::styled(format!(" {icon} "), style),
            Span::styled(
                label,
                if row.depth == 0 {
                    style
                } else {
                    Style::default().fg(t::text())
                },
            ),
        ];
        if row.is_dir {
            spans.push(Span::styled(format!("  {} pages", row.count), t::muted()));
        }
        let bg = if hovered {
            Style::default().bg(t::faint_c())
        } else {
            Style::default()
        };
        f.render_widget(Paragraph::new("").style(bg), line_r);
        f.render_widget(
            Paragraph::new(Line::from(spans)).style(bg),
            Rect::new(r.x, y, r.width.saturating_sub(5), 1),
        );
        if row.depth == 0 {
            app.hits.push((line_r, hit));
            if !app.running() {
                let xr = Rect::new(r.x + r.width.saturating_sub(4), y, 3, 1);
                let hov = app.hover == Some(Hit::RemoveRoot(row.root));
                f.render_widget(
                    Paragraph::new(" ✕ ").style(if hov { t::accent() } else { t::faint() }),
                    xr,
                );
                app.hits.push((xr, Hit::RemoveRoot(row.root)));
            }
        }
    }
}

fn draw_progress(f: &mut Frame, app: &App, r: Rect) {
    let total = app.pages.len().max(1);
    let done = app
        .pages
        .iter()
        .filter(|p| p.done.is_some() || p.error.is_some())
        .count();
    let [gauge, list] = Layout::vertical([Constraint::Length(2), Constraint::Min(0)]).areas(r);
    let elapsed = app
        .started
        .map(|s| s.elapsed().as_secs_f64())
        .unwrap_or(0.0);
    f.render_widget(
        Gauge::default()
            .ratio(done as f64 / total as f64)
            .label(format!("{done}/{total} · {elapsed:.0}s"))
            .gauge_style(Style::default().fg(t::accent_c()).bg(t::faint_c())),
        Rect::new(gauge.x + 1, gauge.y + 1, gauge.width.saturating_sub(2), 1),
    );
    let lines: Vec<Line> = app
        .pages
        .iter()
        .rev()
        .filter(|p| p.stage.is_some())
        .take(list.height as usize)
        .map(|p| {
            let (mark, info) = if let Some(e) = &p.error {
                (
                    Span::styled(" ✗ ", t::accent()),
                    Span::styled(e.clone(), t::muted()),
                )
            } else if let Some(s) = p.done {
                (
                    Span::styled(" ✓ ", Style::default().fg(t::ok())),
                    Span::styled(format!("{s:.1}s · {} blocks", p.blocks), t::muted()),
                )
            } else {
                let s = p.stage.unwrap_or("");
                let k = STAGES.iter().position(|x| *x == s).map_or(0, |i| i + 1);
                let bar: String = (0..STAGES.len())
                    .map(|i| if i < k { '▰' } else { '▱' })
                    .collect();
                (
                    Span::styled(" ◌ ", Style::default().fg(t::warn())),
                    Span::styled(format!("{bar} {s}"), Style::default().fg(t::warn())),
                )
            };
            Line::from(vec![
                mark,
                Span::styled(format!("{:<28} ", p.name), t::title()),
                info,
            ])
        })
        .collect();
    f.render_widget(Paragraph::new(lines), list);
}

fn draw_output(f: &mut Frame, app: &mut App, r: Rect) {
    let active = matches!(app.hover, Some(Hit::PickOutput | Hit::OpenOutput));
    let blk = pane("Output", active);
    let inner = blk.inner(r);
    f.render_widget(blk, r);
    let path = app.out_dir.display().to_string();
    f.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(" ▤ ", Style::default().fg(t::secondary())),
            Span::styled(path, t::title()),
        ])),
        Rect::new(inner.x, inner.y, inner.width, 1),
    );
    let busy = app.running();
    let y = inner.y + 2;
    let mut x = inner.x + 1;
    x += button(f, app, (x, y), "Change…  d", Hit::PickOutput, !busy, false) + 1;
    button(f, app, (x, y), "Open ↗", Hit::OpenOutput, true, false);
}

fn label(f: &mut Frame, x: u16, y: u16, text: &str) {
    f.render_widget(
        Paragraph::new(Span::styled(text.to_string(), t::muted())),
        Rect::new(x, y, 10, 1),
    );
}

fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let t: String = s.chars().take(max.saturating_sub(1)).collect();
    format!("{t}…")
}

fn status_line(app: &App) -> Span<'static> {
    match app.blocker() {
        Some(b) if !app.running() && app.dl.is_none() => Span::styled(b, t::accent()),
        _ => Span::styled(app.status.clone(), t::muted()),
    }
}

fn draw_config(f: &mut Frame, app: &mut App, r: Rect) {
    let blk = pane("Configuration", matches!(app.hover, Some(Hit::Models(_))));
    let inner = blk.inner(r);
    f.render_widget(blk, r);
    let x0 = inner.x + 1;
    let xv = x0 + 11;
    let right = inner.right().saturating_sub(1);
    let vw = right.saturating_sub(xv);
    let bottom = inner.bottom();
    let busy = app.running();
    let mut y = inner.y;
    // short panes drop the blank line between sections
    let gap = if inner.height < 24 { 1 } else { 2 };

    label(f, x0, y, "Runtime");
    let mut x = xv;
    for (i, d) in DEVICES.iter().enumerate() {
        let on = app.device == i;
        x += button(f, app, (x, y), d, Hit::Device(i), true, on);
    }
    y += 1;
    let (gpu, gst) = if app.gpus.is_empty() {
        ("no CUDA GPU detected · CPU only".to_string(), t::muted())
    } else if !app.cuda {
        (
            format!("◆ {} · no CUDA runtime, CPU", app.gpus.join("  ◆ ")),
            Style::default().fg(t::warn()),
        )
    } else {
        (
            format!("◆ {}", app.gpus.join("  ◆ ")),
            Style::default().fg(t::ok()),
        )
    };
    f.render_widget(
        Paragraph::new(Span::styled(clip(&gpu, vw as usize), gst)),
        Rect::new(xv, y, vw, 1),
    );
    y += gap;

    label(f, x0, y, "Source");
    let mut x = xv;
    for (i, name) in ["Japanese", "Chinese"].iter().enumerate() {
        let on = app.opts.lang == super::app::LANGS[i];
        x += button(f, app, (x, y), name, Hit::Lang(i), !busy, on);
    }
    y += gap;

    label(f, x0, y, "Translate");
    let local_name = if app.opts.lang == "zh" {
        "offline · Opus"
    } else {
        "offline · Fume"
    };
    let mut x = xv;
    for (i, name) in [local_name, "online API"].iter().enumerate() {
        let on = app.backend == i;
        x += button(f, app, (x, y), name, Hit::Backend(i), !busy, on);
    }
    y += gap;

    label(f, x0, y, "Stages");
    let chips = [
        ("SFX", app.opts.sfx, Opt::Sfx),
        ("glyph mask", app.opts.layout_mask, Opt::LayoutMask),
        ("CAPS", app.opts.uppercase, Opt::Uppercase),
        ("debug files", app.opts.debug, Opt::Debug),
        ("meta json", app.opts.meta, Opt::Meta),
    ];
    let mut x = xv;
    for (name, on, o) in chips {
        let w = name.chars().count() as u16 + 4;
        if x > xv && x + w > right {
            y += 1;
            x = xv;
        }
        if y >= bottom {
            break;
        }
        x += chip(f, app, x, y, name, on, Hit::Toggle(o)) + 1;
    }
    y += gap;

    if y < bottom {
        label(f, x0, y, "Thresholds");
    }
    let mut x = xv;
    for (n, name, v) in [
        (Num::Conf, "det", app.opts.conf),
        (Num::SfxConf, "sfx", app.opts.sfx_conf),
        (Num::MinOcr, "ocr", app.opts.min_ocr_conf),
    ] {
        if x > xv && x + 15 > right {
            y += 1;
            x = xv;
        }
        if y >= bottom {
            break;
        }
        f.render_widget(
            Paragraph::new(Span::styled(format!("{name} "), t::muted())),
            Rect::new(x, y, 4, 1),
        );
        x += 4;
        x += button(f, app, (x, y), "−", Hit::Step(n, -1), true, false);
        f.render_widget(
            Paragraph::new(Span::styled(format!("{v:.2}"), t::title()))
                .alignment(Alignment::Center),
            Rect::new(x, y, 5, 1),
        );
        x += 5;
        x += button(f, app, (x, y), "+", Hit::Step(n, 1), true, false) + 1;
    }
    y += gap;

    if y < bottom {
        label(f, x0, y, "Models");
        let (spans, missing) = {
            let mut spans: Vec<Span<'static>> = Vec::new();
            let mut missing = 0usize;
            for m in app.models.iter().filter(|m| m.need != Need::Unused) {
                let (icon, st) = match (m.present, m.need) {
                    (true, _) => ("✓", Style::default().fg(t::ok())),
                    (false, Need::Required) => {
                        missing += 1;
                        ("✕", t::accent())
                    }
                    _ => ("○", Style::default().fg(t::warn())),
                };
                spans.push(Span::styled(format!("{icon} {}  ", m.spec.key), st));
            }
            (spans, missing)
        };
        let h = 2.min(bottom - y);
        let mr = Rect::new(xv, y, vw, h);
        f.render_widget(
            Paragraph::new(Line::from(spans)).wrap(Wrap { trim: true }),
            mr,
        );
        app.hits.push((mr, Hit::Models(MHit::Open)));
        y += h;
        if y < bottom {
            let alert = missing > 0 || app.ort.is_none();
            let txt = if app.ort.is_none() {
                "⚠ Runtime missing · details  m".to_string()
            } else if missing > 0 {
                format!("⇩ Get {missing} missing model(s)  m")
            } else {
                "Manage models  m".to_string()
            };
            button(f, app, (xv, y), &txt, Hit::Models(MHit::Open), true, alert);
            y += 1;
        }
    }
    if let Some(d) = app.loaded.clone()
        && y + 1 < bottom
    {
        f.render_widget(
            Paragraph::new(Span::styled(clip(&d, (right - x0) as usize), t::faint())),
            Rect::new(x0, y + 1, right - x0, 1),
        );
    }
}

fn draw_footer(f: &mut Frame, app: &mut App, r: Rect) {
    f.render_widget(Clear, r);
    f.render_widget(Block::default().style(t::panel()), r);
    let y = r.y + 1;
    let mut x = r.x + 2;
    if app.running() {
        x += button(f, app, (x, y), "■ Cancel  Esc", Hit::Cancel, true, true) + 2;
    } else {
        let can = app.can_start();
        x += button(
            f,
            app,
            (x, y),
            "▶ Translate  Ctrl+Enter",
            Hit::Start,
            can,
            true,
        ) + 2;
    }
    let serve = if app.server.is_some() {
        "■ Stop server  s"
    } else {
        "◎ Serve API  s"
    };
    x += button(f, app, (x, y), serve, Hit::Serve, true, false) + 2;
    let qw = 10;
    button(
        f,
        app,
        (r.right().saturating_sub(qw + 2), y),
        "Quit  q",
        Hit::Quit,
        true,
        false,
    );
    let status_w = r.right().saturating_sub(qw + 4).saturating_sub(x);
    f.render_widget(
        Paragraph::new(status_line(app)),
        Rect::new(x, y, status_w, 1),
    );
}
