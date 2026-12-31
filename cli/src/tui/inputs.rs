//! Input set: files/folders picked or dropped, expanded into a page list + display tree.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

pub const IMAGE_EXTS: &[&str] = &["jpg", "jpeg", "png", "webp", "bmp"];

pub fn is_image(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| IMAGE_EXTS.iter().any(|x| x.eq_ignore_ascii_case(e)))
}

/// Recursively collect images under `p` (a file or directory), sorted naturally by path.
pub fn collect_images(p: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if p.is_file() {
        if is_image(p) {
            out.push(p.to_path_buf());
        }
    } else if p.is_dir() {
        let mut stack = vec![p.to_path_buf()];
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else {
                continue;
            };
            for e in rd.flatten() {
                let ep = e.path();
                if ep.is_dir() {
                    stack.push(ep);
                } else if is_image(&ep) {
                    out.push(ep);
                }
            }
        }
    }
    out.sort();
    out
}

/// Parse text pasted by a terminal drag-and-drop: quoted paths, space- or newline-separated.
pub fn parse_dropped(text: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let flush = |cur: &mut String, out: &mut Vec<PathBuf>| {
        let t = cur.trim();
        if !t.is_empty() {
            out.push(PathBuf::from(t));
        }
        cur.clear();
    };
    for c in text.chars() {
        match (quote, c) {
            (None, '"' | '\'') => quote = Some(c),
            (Some(q), c) if c == q => {
                quote = None;
                flush(&mut cur, &mut out);
            }
            (None, '\n' | '\r') => flush(&mut cur, &mut out),
            // unquoted spaces split only when the accumulated text is already an existing path
            (None, ' ') if Path::new(cur.trim()).exists() => flush(&mut cur, &mut out),
            _ => cur.push(c),
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// One visible tree row.
#[derive(Debug, Clone)]
pub struct Row {
    pub depth: usize,
    pub label: String,
    pub is_dir: bool,
    pub expanded: bool,
    /// Root this row belongs to (index into `roots`).
    pub root: usize,
    /// Page count for directory rows.
    pub count: usize,
}

#[derive(Debug, Clone)]
struct Root {
    path: PathBuf,
    pages: Vec<PathBuf>,
    expanded: bool,
}

#[derive(Debug, Default)]
pub struct InputSet {
    roots: Vec<Root>,
}

impl InputSet {
    /// Add files/folders; returns the number of new pages.
    pub fn add(&mut self, paths: impl IntoIterator<Item = PathBuf>) -> usize {
        let before = self.pages().len();
        for p in paths {
            let p = std::fs::canonicalize(&p).map(strip_unc).unwrap_or(p);
            if self.roots.iter().any(|r| r.path == p) {
                continue;
            }
            let pages = collect_images(&p);
            if !pages.is_empty() {
                self.roots.push(Root {
                    path: p,
                    pages,
                    expanded: true,
                });
            }
        }
        self.pages().len() - before
    }

    pub fn clear(&mut self) {
        self.roots.clear();
    }

    pub fn remove_root(&mut self, i: usize) {
        if i < self.roots.len() {
            self.roots.remove(i);
        }
    }

    pub fn toggle(&mut self, i: usize) {
        if let Some(r) = self.roots.get_mut(i) {
            r.expanded = !r.expanded;
        }
    }

    /// Path of root `i` (a file or a folder as added).
    pub fn root_path(&self, i: usize) -> Option<&Path> {
        self.roots.get(i).map(|r| r.path.as_path())
    }

    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }

    /// Deduplicated page list in display order.
    pub fn pages(&self) -> Vec<PathBuf> {
        let mut seen = BTreeSet::new();
        self.roots
            .iter()
            .flat_map(|r| r.pages.iter())
            .filter(|p| seen.insert((*p).clone()))
            .cloned()
            .collect()
    }

    /// Flattened tree rows: directory roots expand to their pages (relative paths).
    pub fn rows(&self) -> Vec<Row> {
        let mut rows = Vec::new();
        for (i, r) in self.roots.iter().enumerate() {
            let is_dir = r.path.is_dir();
            rows.push(Row {
                depth: 0,
                label: r.path.display().to_string(),
                is_dir,
                expanded: r.expanded,
                root: i,
                count: r.pages.len(),
            });
            if is_dir && r.expanded {
                for p in &r.pages {
                    let rel = p.strip_prefix(&r.path).unwrap_or(p);
                    rows.push(Row {
                        depth: 1,
                        label: rel.display().to_string(),
                        is_dir: false,
                        expanded: false,
                        root: i,
                        count: 1,
                    });
                }
            }
        }
        rows
    }
}

/// `\\?\C:\x` -> `C:\x` (canonicalize on Windows yields verbatim paths).
fn strip_unc(p: PathBuf) -> PathBuf {
    match p.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(s) if !s.starts_with("UNC") => PathBuf::from(s),
        _ => p,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropped_paths_parse() {
        let v = parse_dropped("\"C:/a b/x.jpg\" 'D:/y.png'\nE:/z.png");
        assert_eq!(
            v,
            vec![
                PathBuf::from("C:/a b/x.jpg"),
                PathBuf::from("D:/y.png"),
                PathBuf::from("E:/z.png"),
            ]
        );
    }

    #[test]
    fn image_exts() {
        assert!(is_image(Path::new("a.JPG")));
        assert!(!is_image(Path::new("a.json")));
    }
}
