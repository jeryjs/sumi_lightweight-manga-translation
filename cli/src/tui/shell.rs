//! The TUI shell: one message channel (terminal input, engine, downloads, pickers, clipboard),
//! a tab bar of views, an overlay stack on top, and routing. Keys go to a field being edited
//! first, then the top layer's bindings, then the global bindings (all from [`commands`]), then
//! the layer's own keys. The mouse goes to the top overlay (a click outside closes it) or to the
//! tab bar and the active view; the wheel scrolls whatever is under the pointer. The screen is
//! redrawn only when a message changed something, plus a slow tick while something animates.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::Duration;

use anyhow::Result;
use crossterm::event::{
    self, Event as CEvent, KeyEvent, KeyEventKind, MouseButton, MouseEvent, MouseEventKind,
};
use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph};

use super::commands::{self, Cmd, Scope};
use super::engine::EngineEvent;
use super::overlays::{palette::Palette, settings::Settings};
use super::state::{DlMsg, Pick, State};
use super::theme as t;
use super::widgets::{Btn, Ui, width};

/// Everything that can wake the UI.
#[derive(Debug)]
pub enum Msg {
    Term(CEvent),
    Engine(EngineEvent),
    Download(DlMsg),
    Picked(Pick, Option<Vec<PathBuf>>),
    Gpus(Vec<String>),
    Clipboard(Option<String>),
    Catalog(Result<String, String>),
    /// a clipboard write finished: chars copied or the error
    Copied(Result<usize, String>),
    /// new log records in the ring (sent only while a view follows the log)
    Log,
    /// the in-process API server (start/stop result, job feed)
    Server(super::server::ServerMsg),
    /// the Translator overlay's background work (test, model list, keyring, save)
    Probe(super::overlays::translator::ProbeMsg),
    Wake,
}

/// Cloneable handle that background threads use to report to (and wake) the UI.
#[derive(Clone, Debug)]
pub struct Waker(Sender<Msg>);

impl Waker {
    pub fn send(&self, m: Msg) {
        let _ = self.0.send(m);
    }
    pub fn wake(&self) {
        self.send(Msg::Wake);
    }
}

pub fn channel_pair() -> (Waker, Receiver<Msg>) {
    let (tx, rx) = channel();
    (Waker(tx), rx)
}

/// What a layer asks the shell to do.
pub enum Effect {
    Redraw,
    Close,
    Open(Box<dyn Layer>),
    /// close this overlay and open another
    Replace(Box<dyn Layer>),
    /// close the palette and run a command on the layer below
    Run(Cmd),
    Quit,
}

/// A view (tab) or an overlay. Every layer owns its hit map and focus ring.
pub trait Layer {
    fn scope(&self) -> Scope;
    /// tab label
    fn title(&self) -> &str {
        self.scope().label()
    }
    fn draw(&mut self, f: &mut Frame, area: Rect, st: &State);
    /// Overlays: the box last drawn (a click outside closes it). Views: None.
    fn bounds(&self) -> Option<Rect> {
        None
    }
    /// A text field has focus: raw keys reach [`Layer::key`] before any binding.
    fn editing(&self) -> bool {
        false
    }
    /// A command bound in this layer's scope (or run from the palette); None = not applicable.
    fn command(&mut self, c: Cmd, st: &mut State) -> Option<Effect>;
    /// Keys without a binding (arrows, typing).
    fn key(&mut self, _k: KeyEvent, _st: &mut State) -> Option<Effect> {
        None
    }
    fn mouse(&mut self, m: MouseEvent, st: &mut State) -> Option<Effect>;
    fn paste(&mut self, _text: &str, _st: &mut State) -> Option<Effect> {
        None
    }
    /// Tab / Shift+Tab.
    fn focus(&mut self, back: bool) -> bool;
    /// Enter / Space on the focused control.
    fn activate(&mut self, st: &mut State) -> Option<Effect>;
    fn on_catalog(&mut self, _r: &Result<String, String>, _st: &mut State) {}
    /// A Translator overlay result; the overlay that asked handles it.
    fn on_probe(&mut self, _m: super::overlays::translator::ProbeMsg, _st: &mut State) {}
    /// The view became the active tab (true) or stopped being it (false).
    fn shown(&mut self, _on: bool) {}
    /// New log records arrived ([`Msg::Log`]); true when the view must be redrawn.
    fn on_log(&mut self) -> bool {
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bar {
    Tab(usize),
    Palette,
    Settings,
}

pub struct Shell {
    /// the sumi.toml the Settings overlay edits
    config: PathBuf,
    views: Vec<Box<dyn Layer>>,
    active: usize,
    overlays: Vec<Box<dyn Layer>>,
    bar: Ui<Bar>,
    /// `sumi config`: closing the last overlay quits
    exit_with_overlays: bool,
}

impl Shell {
    pub fn new(views: Vec<Box<dyn Layer>>, config: PathBuf) -> Self {
        Self {
            config,
            views,
            active: 0,
            overlays: Vec::new(),
            bar: Ui::default(),
            exit_with_overlays: false,
        }
    }

    /// Open the Settings overlay; `standalone` (`sumi config`) fills the screen and closing it
    /// quits.
    pub fn open_settings(&mut self, standalone: bool) {
        self.exit_with_overlays = standalone;
        self.overlays
            .push(Box::new(Settings::open(&self.config, standalone)));
    }

    /// Make tab `i` the active one (out of range: ignored).
    pub fn switch(&mut self, i: usize) {
        if i >= self.views.len() || i == self.active {
            return;
        }
        self.views[self.active].shown(false);
        self.active = i;
        self.views[i].shown(true);
    }

    /// Append a tab (no-op if one with that scope exists); the active tab stays.
    pub fn add_view(&mut self, v: Box<dyn Layer>) {
        if self.views.iter().any(|x| x.scope() == v.scope()) {
            return;
        }
        self.views.push(v);
    }

    /// Remove the tab with `scope`; if it was active, tab 1 becomes active.
    pub fn remove_view(&mut self, scope: Scope) {
        let Some(i) = self.views.iter().position(|v| v.scope() == scope) else {
            return;
        };
        if i == self.active {
            self.switch(0);
        }
        self.views.remove(i);
        if self.active > i {
            self.active -= 1;
        }
    }

    fn top(&mut self) -> &mut Box<dyn Layer> {
        match self.overlays.last_mut() {
            Some(o) => o,
            None => &mut self.views[self.active],
        }
    }

    fn top_scope(&self) -> Scope {
        self.overlays
            .last()
            .unwrap_or(&self.views[self.active])
            .scope()
    }

    // ------------------------------------------------------------------ drawing

    pub fn draw(&mut self, f: &mut Frame, st: &State) {
        let area = f.area();
        f.render_widget(Block::default().style(t::base()), area);
        let [bar, body] = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).areas(area);
        self.draw_bar(f, bar, st);
        self.views[self.active].draw(f, body, st);
        for o in &mut self.overlays {
            o.draw(f, area, st);
        }
    }

    fn draw_bar(&mut self, f: &mut Frame, r: Rect, st: &State) {
        let ui = &mut self.bar;
        ui.begin();
        f.render_widget(Paragraph::new("").style(t::panel()), r);
        f.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(" 墨 ", t::badge()),
                Span::styled(" sumi ", t::title()),
            ])),
            r,
        );
        let mut x = r.x + 10;
        for (i, v) in self.views.iter().enumerate() {
            let label = format!(" {} {} ", i + 1, v.title());
            let w = width(&label);
            let on = i == self.active;
            let hov = ui.hovered(Bar::Tab(i));
            let st_ = if on {
                t::badge()
            } else if hov {
                t::button(true, true, false)
            } else {
                t::muted()
            };
            let tr = Rect::new(x, r.y, w, 1).intersection(r);
            f.render_widget(Paragraph::new(label).style(st_), tr);
            ui.hit(tr, Bar::Tab(i));
            x += w + 1;
        }
        // right: server state, palette, settings
        let pal = commands::labeled("⌘ Commands", Scope::Global, Cmd::Palette);
        let set = commands::labeled("⚙ Settings", Scope::Global, Cmd::Settings);
        let (srv, srv_st) = match st.server.as_ref() {
            Some(s) if s.running() => (
                format!("● serving {} ", s.url),
                Style::default().fg(t::ok()),
            ),
            Some(_) => ("◌ server … ".to_string(), t::muted()),
            None => ("○ server off ".to_string(), t::faint()),
        };
        let pw = Btn::new(&pal, Bar::Palette).width();
        let sw = Btn::new(&set, Bar::Settings).width();
        let need = width(&srv) + pw + sw + 2;
        let mut rx = r.right().saturating_sub(need);
        if rx > x {
            f.render_widget(
                Paragraph::new(Span::styled(srv.clone(), srv_st)),
                Rect::new(rx, r.y, width(&srv), 1),
            );
            rx += width(&srv);
            rx += Btn::new(&pal, Bar::Palette).draw(f, ui, rx, r.y) + 1;
            Btn::new(&set, Bar::Settings).draw(f, ui, rx, r.y);
        } else if r.right() > x + pw {
            Btn::new(&pal, Bar::Palette).draw(f, ui, r.right() - pw, r.y);
        }
        // the bar is not in any focus ring: keyboard reaches it through 1-5 / Ctrl+K / ,
        ui.focus = None;
    }

    // ------------------------------------------------------------------ messages

    /// Handle one message; true when the screen must be redrawn.
    pub fn handle(&mut self, m: Msg, st: &mut State) -> bool {
        match m {
            Msg::Term(ev) => self.on_term(ev, st),
            Msg::Engine(ev) => {
                st.on_engine(ev);
                true
            }
            Msg::Download(d) => {
                st.on_download(d);
                true
            }
            Msg::Picked(what, r) => {
                st.on_picked(what, r);
                true
            }
            Msg::Gpus(g) => {
                st.gpus = Some(g);
                true
            }
            Msg::Clipboard(Some(text)) => {
                if let Some(e) = self.top().paste(&text, st) {
                    self.apply(e, st);
                }
                true
            }
            Msg::Clipboard(None) => {
                st.status = "clipboard is empty or unavailable".into();
                true
            }
            Msg::Catalog(r) => {
                for o in &mut self.overlays {
                    o.on_catalog(&r, st);
                }
                true
            }
            Msg::Copied(r) => {
                st.status = match r {
                    Ok(n) => format!("copied {n} chars to the clipboard"),
                    Err(e) => format!("copy failed: {e}"),
                };
                true
            }
            Msg::Log => self.views.iter_mut().fold(false, |d, v| v.on_log() | d),
            Msg::Server(m) => {
                match st.on_server(m) {
                    Some(super::server::Tab::Show) => {
                        self.add_view(Box::new(super::views::requests::Requests::default()))
                    }
                    Some(super::server::Tab::Hide) => self.remove_view(Scope::Requests),
                    None => {}
                }
                true
            }
            Msg::Probe(m) => {
                super::overlays::translator::record(st, &m);
                if let Some(o) = self
                    .overlays
                    .iter_mut()
                    .find(|o| o.scope() == Scope::Translator)
                {
                    o.on_probe(m, st);
                }
                true
            }
            Msg::Wake => true,
        }
    }

    fn on_term(&mut self, ev: CEvent, st: &mut State) -> bool {
        match ev {
            CEvent::Key(k) if k.kind != KeyEventKind::Release => {
                self.on_key(k, st);
                true
            }
            CEvent::Mouse(m) => self.on_mouse(m, st),
            CEvent::Paste(text) => {
                if let Some(e) = self.top().paste(&text, st) {
                    self.apply(e, st);
                }
                true
            }
            CEvent::Resize(..) => true,
            _ => false,
        }
    }

    fn on_key(&mut self, k: KeyEvent, st: &mut State) {
        if self.top().editing()
            && let Some(e) = self.top().key(k, st)
        {
            return self.apply(e, st);
        }
        for b in commands::lookup(self.top_scope(), &k) {
            if let Some(e) = self.top().command(b.cmd, st) {
                return self.apply(e, st);
            }
        }
        for b in commands::lookup(Scope::Global, &k) {
            if self.global(b.cmd, st) {
                return;
            }
        }
        if !self.top().editing()
            && let Some(e) = self.top().key(k, st)
        {
            self.apply(e, st);
        }
    }

    fn on_mouse(&mut self, m: MouseEvent, st: &mut State) -> bool {
        if let Some(o) = self.overlays.last_mut() {
            let inside = o.bounds().is_none_or(|b| {
                b.contains(ratatui::layout::Position {
                    x: m.column,
                    y: m.row,
                })
            });
            if !inside && matches!(m.kind, MouseEventKind::Down(_)) {
                self.apply(Effect::Close, st);
                return true;
            }
            if !inside && matches!(m.kind, MouseEventKind::Moved) {
                return false;
            }
            return match o.mouse(m, st) {
                Some(e) => {
                    self.apply(e, st);
                    true
                }
                None => false,
            };
        }
        match m.kind {
            MouseEventKind::Moved => {
                let a = self.bar.hover_at(m.column, m.row);
                let b = self.views[self.active].mouse(m, st).is_some();
                a || b
            }
            MouseEventKind::Down(MouseButton::Left) => match self.bar.at(m.column, m.row) {
                Some(Bar::Tab(i)) => {
                    self.switch(i);
                    true
                }
                Some(Bar::Palette) => self.global(Cmd::Palette, st),
                Some(Bar::Settings) => self.global(Cmd::Settings, st),
                None => match self.views[self.active].mouse(m, st) {
                    Some(e) => {
                        self.apply(e, st);
                        true
                    }
                    None => false,
                },
            },
            _ => match self.views[self.active].mouse(m, st) {
                Some(e) => {
                    self.apply(e, st);
                    true
                }
                None => false,
            },
        }
    }

    /// Global commands; false when `c` is not one (or does not apply now).
    fn global(&mut self, c: Cmd, st: &mut State) -> bool {
        match c {
            Cmd::Palette => {
                if self.top_scope() != Scope::Palette {
                    let below = self.top_scope();
                    self.overlays.push(Box::new(Palette::new(below)));
                }
            }
            Cmd::Quit => st.quit = true,
            Cmd::NextTab | Cmd::PrevTab if self.overlays.is_empty() => {
                let n = self.views.len();
                self.switch(if c == Cmd::NextTab {
                    (self.active + 1) % n
                } else {
                    (self.active + n - 1) % n
                });
            }
            Cmd::Tab(i) if self.overlays.is_empty() && i < self.views.len() => self.switch(i),
            Cmd::Settings => {
                if !self.overlays.iter().any(|o| o.scope() == Scope::Settings) {
                    self.open_settings(false);
                }
            }
            Cmd::Theme => {
                st.status = format!(
                    "theme: {}  (Settings → ui.theme keeps it)",
                    super::theme::cycle()
                )
            }
            Cmd::FocusNext | Cmd::FocusPrev => {
                self.top().focus(c == Cmd::FocusPrev);
            }
            Cmd::Activate => {
                if let Some(e) = self.top().activate(st) {
                    self.apply(e, st);
                }
            }
            Cmd::Paste => st.request_clipboard(),
            _ => return false,
        }
        true
    }

    fn apply(&mut self, e: Effect, st: &mut State) {
        match e {
            Effect::Redraw => {}
            Effect::Close => {
                self.overlays.pop();
                if self.exit_with_overlays && self.overlays.is_empty() {
                    st.quit = true;
                }
            }
            Effect::Open(l) => self.overlays.push(l),
            Effect::Replace(l) => {
                self.overlays.pop();
                self.overlays.push(l);
            }
            Effect::Run(c) => {
                self.overlays.pop();
                match self.top().command(c, st) {
                    Some(e) => self.apply(e, st),
                    None => {
                        self.global(c, st);
                    }
                }
            }
            Effect::Quit => st.quit = true,
        }
    }
}

/// Centered box of at most `w` x `h` inside `area` (1-cell margin).
pub fn centered(area: Rect, w: u16, h: u16) -> Rect {
    let w = w.min(area.width.saturating_sub(2));
    let h = h.min(area.height.saturating_sub(2));
    Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    )
}

/// Clear and frame an overlay box; returns the inner area.
pub fn overlay_box(f: &mut Frame, r: Rect, title: &str, sub: &str) -> Rect {
    f.render_widget(Clear, r);
    // the subtitle gets what the title leaves (never overwrites it)
    let room = usize::from(r.width).saturating_sub(usize::from(width(title)) + 9);
    let mut blk = super::widgets::pane(title, true);
    if room > 6 {
        blk = blk.title(
            Line::from(Span::styled(
                format!(" {} ", super::widgets::clip(sub, room)),
                t::faint(),
            ))
            .alignment(Alignment::Right),
        );
    }
    let inner = blk.inner(r);
    f.render_widget(blk, r);
    inner
}

/// Run the shell until quit. Terminal input is read on its own thread into the channel.
pub fn run(
    term: &mut ratatui::Terminal<impl ratatui::backend::Backend>,
    shell: &mut Shell,
    st: &mut State,
    rx: Receiver<Msg>,
) -> Result<()> {
    let stop = Arc::new(AtomicBool::new(false));
    let input = {
        let (w, stop) = (st.waker.clone(), stop.clone());
        std::thread::Builder::new()
            .name("sumi-input".into())
            .spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    match event::poll(Duration::from_millis(100)) {
                        Ok(true) => match event::read() {
                            Ok(ev) => w.send(Msg::Term(ev)),
                            Err(_) => break,
                        },
                        Ok(false) => {}
                        Err(_) => break,
                    }
                }
            })?
    };
    let res = (|| -> Result<()> {
        let mut dirty = true;
        loop {
            if dirty {
                term.draw(|f| shell.draw(f, st))
                    .map_err(|e| anyhow::anyhow!("draw: {e}"))?;
                dirty = false;
            }
            if st.quit {
                return Ok(());
            }
            // slow tick: clocks and gauges while busy, server reaping otherwise
            let tick = if st.animating() { 250 } else { 1000 };
            match rx.recv_timeout(Duration::from_millis(tick)) {
                Ok(m) => {
                    dirty |= shell.handle(m, st);
                    // drain bursts (mouse moves, progress) before the next draw
                    while let Ok(m) = rx.try_recv() {
                        dirty |= shell.handle(m, st);
                    }
                }
                Err(RecvTimeoutError::Timeout) => dirty |= st.tick() || st.animating(),
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            }
        }
    })();
    stop.store(true, Ordering::Relaxed);
    let _ = input.join();
    res
}
