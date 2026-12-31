//! Every command of the TUI with its scope and keys: the single source of keybindings. The
//! shell resolves keys through this table and the command palette (Ctrl+K) lists it, so a
//! shortcut cannot exist without showing up in the palette.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmd {
    // shell
    Palette,
    Quit,
    NextTab,
    PrevTab,
    Tab(usize),
    Settings,
    Theme,
    FocusNext,
    FocusPrev,
    Activate,
    Paste,
    Close,
    // translate view
    Translate,
    CancelBatch,
    AddFiles,
    AddFolder,
    ClearPages,
    OutputDir,
    OpenOutput,
    Serve,
    Models,
    ChooseModels,
    Translator,
    // translator overlay
    TestEndpoint,
    FetchModels,
    // models overlay
    GetMissing,
    Rescan,
    ModelsDir,
    CancelDownload,
    // choose-models overlay
    Confirm,
    RefreshList,
    PrevPreset,
    NextPreset,
    // settings overlay
    Save,
    // logs view
    LogFollow,
    LogCopy,
    LogSearch,
    LogClear,
    LogMore,
    LogLess,
    LogJob,
    // requests view
    CopyUrl,
    CopyToken,
    Reveal,
    // status view
    StatusLive,
}

/// Where a binding applies: the shell (always) or one view / overlay (when it is on top).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    Global,
    Translate,
    Models,
    Select,
    Translator,
    Settings,
    Palette,
    Menu,
    Logs,
    Requests,
    Status,
}

impl Scope {
    pub fn label(self) -> &'static str {
        match self {
            Scope::Global => "general",
            Scope::Translate => "translate",
            Scope::Models => "models",
            Scope::Select => "choose models",
            Scope::Translator => "translator",
            Scope::Settings => "settings",
            Scope::Palette => "palette",
            Scope::Menu => "menu",
            Scope::Logs => "logs",
            Scope::Requests => "requests",
            Scope::Status => "status",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Key {
    pub code: KeyCode,
    pub mods: KeyModifiers,
}

const NONE: KeyModifiers = KeyModifiers::NONE;
const CTRL: KeyModifiers = KeyModifiers::CONTROL;

const fn ch(c: char) -> Key {
    Key {
        code: KeyCode::Char(c),
        mods: NONE,
    }
}
const fn ctrl(c: char) -> Key {
    Key {
        code: KeyCode::Char(c),
        mods: CTRL,
    }
}
const fn key(code: KeyCode) -> Key {
    Key { code, mods: NONE }
}
const fn ctrl_key(code: KeyCode) -> Key {
    Key { code, mods: CTRL }
}

impl Key {
    /// Shift is part of the character (`M`) or of the code (BackTab), so it is ignored unless
    /// the binding asks for it.
    pub fn matches(&self, e: &KeyEvent) -> bool {
        let mut m = e.modifiers;
        if !self.mods.contains(KeyModifiers::SHIFT) {
            m.remove(KeyModifiers::SHIFT);
        }
        // letters compare case-sensitively (m vs M), as typed
        e.code == self.code && m == self.mods
    }

    pub fn label(&self) -> String {
        let base = match self.code {
            KeyCode::Char(' ') => "Space".to_string(),
            KeyCode::Char(c) if self.mods.contains(CTRL) => c.to_ascii_uppercase().to_string(),
            KeyCode::Char(c) => c.to_string(),
            KeyCode::Enter => "Enter".into(),
            KeyCode::Esc => "Esc".into(),
            KeyCode::Tab => "Tab".into(),
            KeyCode::BackTab => "Shift+Tab".into(),
            KeyCode::Left => "←".into(),
            KeyCode::Right => "→".into(),
            KeyCode::Up => "↑".into(),
            KeyCode::Down => "↓".into(),
            other => format!("{other:?}"),
        };
        if self.mods.contains(CTRL) {
            format!("Ctrl+{base}")
        } else {
            base
        }
    }
}

pub struct Binding {
    pub cmd: Cmd,
    pub scope: Scope,
    pub title: &'static str,
    pub keys: &'static [Key],
}

impl Binding {
    /// Keys as shown in hints and the palette ("q / Esc").
    pub fn keys_label(&self) -> String {
        self.keys
            .iter()
            .map(Key::label)
            .collect::<Vec<_>>()
            .join(" / ")
    }
}

const fn b(scope: Scope, cmd: Cmd, title: &'static str, keys: &'static [Key]) -> Binding {
    Binding {
        cmd,
        scope,
        title,
        keys,
    }
}

use Scope::{
    Global as G, Logs as L, Menu as Me, Models as Mo, Palette as P, Requests as Rq, Select as Se,
    Settings as St, Status as Ss, Translate as T, Translator as Tr,
};

/// The table. Order matters inside a scope: the first enabled binding of a key wins
/// (Esc cancels a running batch before it quits).
pub const BINDINGS: &[Binding] = &[
    b(G, Cmd::Palette, "Command palette", &[ctrl('k'), ch(':')]),
    b(G, Cmd::FocusNext, "Next control", &[key(KeyCode::Tab)]),
    b(
        G,
        Cmd::FocusPrev,
        "Previous control",
        &[key(KeyCode::BackTab)],
    ),
    b(
        G,
        Cmd::Activate,
        "Press the focused control",
        &[key(KeyCode::Enter), ch(' ')],
    ),
    b(G, Cmd::NextTab, "Next tab", &[ctrl_key(KeyCode::Tab)]),
    b(
        G,
        Cmd::PrevTab,
        "Previous tab",
        &[ctrl_key(KeyCode::BackTab)],
    ),
    b(G, Cmd::Tab(0), "Tab 1", &[ch('1')]),
    b(G, Cmd::Tab(1), "Tab 2", &[ch('2')]),
    b(G, Cmd::Tab(2), "Tab 3", &[ch('3')]),
    b(G, Cmd::Tab(3), "Tab 4", &[ch('4')]),
    b(G, Cmd::Tab(4), "Tab 5", &[ch('5')]),
    b(G, Cmd::Settings, "Settings (sumi.toml)", &[ch(',')]),
    b(G, Cmd::Theme, "Cycle colour theme", &[ch('t')]),
    b(G, Cmd::Paste, "Paste into the focused field", &[ctrl('v')]),
    b(G, Cmd::Quit, "Quit sumi", &[ctrl('c')]),
    // translate view
    b(
        T,
        Cmd::Translate,
        "Translate the pages",
        &[ctrl_key(KeyCode::Enter), ctrl('j')],
    ),
    b(
        T,
        Cmd::CancelBatch,
        "Cancel the batch",
        &[key(KeyCode::Esc)],
    ),
    b(T, Cmd::Quit, "Quit", &[ch('q')]),
    b(T, Cmd::AddFiles, "Add page files…", &[ch('o')]),
    b(T, Cmd::AddFolder, "Add a chapter folder…", &[ch('f')]),
    b(T, Cmd::ClearPages, "Clear the page list", &[ch('x')]),
    b(T, Cmd::OutputDir, "Change the output folder…", &[ch('d')]),
    b(T, Cmd::OpenOutput, "Open the output folder", &[]),
    b(T, Cmd::Serve, "Start / stop the API server", &[ch('s')]),
    b(T, Cmd::Models, "Models and runtime", &[ch('m')]),
    b(T, Cmd::ChooseModels, "Choose models", &[ch('M')]),
    b(
        T,
        Cmd::Translator,
        "Translator (routes, endpoints, keys)",
        &[ch('T')],
    ),
    // models overlay
    b(Mo, Cmd::Close, "Close", &[key(KeyCode::Esc), ch('q')]),
    b(Mo, Cmd::GetMissing, "Download missing models", &[ch('a')]),
    b(
        Mo,
        Cmd::ChooseModels,
        "Choose tab (a model per stage)",
        &[ch('M')],
    ),
    b(Mo, Cmd::Rescan, "Rescan the models folder", &[ch('r')]),
    b(Mo, Cmd::ModelsDir, "Change the models folder…", &[ch('p')]),
    b(Mo, Cmd::CancelDownload, "Cancel the download", &[ch('x')]),
    // choose-models overlay
    b(Se, Cmd::Close, "Close", &[key(KeyCode::Esc), ch('q')]),
    b(
        Se,
        Cmd::Confirm,
        "Save the selection",
        &[ch('s'), ctrl('s')],
    ),
    b(
        Se,
        Cmd::Models,
        "Manage tab (downloads, status)",
        &[ch('m')],
    ),
    b(Se, Cmd::RefreshList, "Refresh the model list", &[ch('r')]),
    b(
        Se,
        Cmd::PrevPreset,
        "Previous preset",
        &[key(KeyCode::Left)],
    ),
    b(Se, Cmd::NextPreset, "Next preset", &[key(KeyCode::Right)]),
    b(
        Se,
        Cmd::Translator,
        "Translator (routes, endpoints, keys)",
        &[ch('T')],
    ),
    // translator overlay
    b(Tr, Cmd::Close, "Close", &[key(KeyCode::Esc)]),
    b(Tr, Cmd::Save, "Save routes and profiles", &[ctrl('s')]),
    b(Tr, Cmd::TestEndpoint, "Test the endpoint", &[ctrl('t')]),
    b(
        Tr,
        Cmd::FetchModels,
        "Fetch the endpoint's models",
        &[ctrl('f')],
    ),
    // settings overlay
    b(St, Cmd::Save, "Save sumi.toml", &[ctrl('s')]),
    b(St, Cmd::Close, "Close", &[key(KeyCode::Esc), ch('q')]),
    // palette
    b(P, Cmd::Close, "Close", &[key(KeyCode::Esc)]),
    b(Me, Cmd::Close, "Close", &[key(KeyCode::Esc)]),
    // logs view
    b(L, Cmd::LogFollow, "Follow new records", &[ch('f')]),
    b(L, Cmd::LogCopy, "Copy the selected record", &[ch('y')]),
    b(L, Cmd::LogSearch, "Search the log", &[ch('/')]),
    b(L, Cmd::LogClear, "Clear the filters", &[ch('x')]),
    b(L, Cmd::LogMore, "More detail (log level up)", &[ch('+')]),
    b(L, Cmd::LogLess, "Less detail (log level down)", &[ch('-')]),
    b(L, Cmd::LogJob, "Next job filter", &[ch('j')]),
    b(L, Cmd::Quit, "Quit", &[ch('q')]),
    // requests view
    b(Rq, Cmd::CopyUrl, "Copy the server URL", &[ch('u')]),
    b(Rq, Cmd::CopyToken, "Copy the bearer token", &[ch('y')]),
    b(Rq, Cmd::Reveal, "Show / hide the token", &[ctrl('r')]),
    b(Rq, Cmd::Serve, "Stop the API server", &[ch('s')]),
    b(Rq, Cmd::Quit, "Quit", &[ch('q')]),
    // status view
    b(Ss, Cmd::Models, "Models and runtime", &[ch('m')]),
    b(Ss, Cmd::ChooseModels, "Choose models", &[ch('M')]),
    b(
        Ss,
        Cmd::Translator,
        "Translator (routes, endpoints, keys)",
        &[ch('T')],
    ),
    b(Ss, Cmd::Serve, "Start / stop the API server", &[ch('s')]),
    b(
        Ss,
        Cmd::StatusLive,
        "Pause / resume the live gauges",
        &[ch('p')],
    ),
    b(Ss, Cmd::Quit, "Quit", &[ch('q')]),
];

/// Bindings of `scope` whose keys match `e`, in table order.
pub fn lookup(scope: Scope, e: &KeyEvent) -> impl Iterator<Item = &'static Binding> + '_ {
    BINDINGS
        .iter()
        .filter(move |b| b.scope == scope && b.keys.iter().any(|k| k.matches(e)))
}

/// First key label of a command in a scope ("" when it has none), for button hints.
pub fn hint(scope: Scope, cmd: Cmd) -> String {
    BINDINGS
        .iter()
        .find(|b| b.scope == scope && b.cmd == cmd)
        .and_then(|b| b.keys.first())
        .map(Key::label)
        .unwrap_or_default()
}

/// Button label with its shortcut from the table: "Translate  Ctrl+Enter".
pub fn labeled(text: &str, scope: Scope, cmd: Cmd) -> String {
    let k = hint(scope, cmd);
    if k.is_empty() {
        text.to_string()
    } else {
        format!("{text}  {k}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(code: KeyCode, m: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, m)
    }

    #[test]
    fn shift_letters_and_ctrl_keys() {
        let hit = |s, e| lookup(s, &e).map(|b| b.cmd).collect::<Vec<_>>();
        assert_eq!(
            hit(
                Scope::Translate,
                ev(KeyCode::Char('M'), KeyModifiers::SHIFT)
            ),
            [Cmd::ChooseModels]
        );
        assert_eq!(
            hit(Scope::Translate, ev(KeyCode::Char('m'), NONE)),
            [Cmd::Models]
        );
        assert_eq!(
            hit(Scope::Translate, ev(KeyCode::Enter, CTRL)),
            [Cmd::Translate]
        );
        assert_eq!(
            hit(Scope::Global, ev(KeyCode::Enter, NONE)),
            [Cmd::Activate]
        );
        assert_eq!(
            hit(Scope::Translate, ev(KeyCode::Esc, NONE)),
            [Cmd::CancelBatch]
        );
        assert_eq!(
            hit(Scope::Global, ev(KeyCode::BackTab, KeyModifiers::SHIFT)),
            [Cmd::FocusPrev]
        );
    }

    #[test]
    fn no_key_is_bound_twice_in_one_scope() {
        for (i, a) in BINDINGS.iter().enumerate() {
            for b in &BINDINGS[i + 1..] {
                if a.scope != b.scope {
                    continue;
                }
                for ka in a.keys {
                    for kb in b.keys {
                        let same = ka.code == kb.code && ka.mods == kb.mods;
                        let esc_fallback = (a.cmd, b.cmd) == (Cmd::CancelBatch, Cmd::Quit);
                        assert!(
                            !same || esc_fallback,
                            "{:?} and {:?} share {}",
                            a.cmd,
                            b.cmd,
                            ka.label()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn labels() {
        assert_eq!(ctrl('k').label(), "Ctrl+K");
        assert_eq!(
            labeled("Translate", Scope::Translate, Cmd::Translate),
            "Translate  Ctrl+Enter"
        );
        assert_eq!(
            labeled("Open ↗", Scope::Translate, Cmd::OpenOutput),
            "Open ↗"
        );
    }
}
