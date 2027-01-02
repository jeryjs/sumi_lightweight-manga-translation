//! The bench corpus manifest (corpus.toml): pages with sha256, language, split and tags. The
//! images stay local; the manifest and its hashes are the contract.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

/// One corpus page.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Page {
    pub id: String,
    pub path: PathBuf,
    pub sha256: String,
    pub lang: String,
    /// main | context | negative (negatives must come out untouched)
    pub split: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub why: String,
}

#[derive(Deserialize)]
struct Manifest {
    version: u32,
    #[serde(default)]
    page: Vec<Page>,
}

/// Values of --split.
pub const SPLITS: [&str; 4] = ["all", "main", "context", "negative"];

pub struct Suite {
    pub path: PathBuf,
    pub sha256: String,
    pub pages: Vec<Page>,
}

impl Suite {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading suite {}", path.display()))?;
        let m: Manifest =
            toml::from_str(&text).with_context(|| format!("parsing suite {}", path.display()))?;
        Self::check(path, &m)?;
        let sha256 = sumi_runtime::models::sha256_file(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            sha256,
            pages: m.page,
        })
    }

    fn check(path: &Path, m: &Manifest) -> Result<()> {
        if m.version != 1 {
            bail!(
                "suite {}: version {} (expected 1)",
                path.display(),
                m.version
            );
        }
        let mut seen = BTreeSet::new();
        for p in &m.page {
            if !seen.insert(p.id.as_str()) {
                bail!("suite {}: duplicate page id {}", path.display(), p.id);
            }
            if !SPLITS[1..].contains(&p.split.as_str()) {
                bail!(
                    "suite {}: page {} has split {:?}",
                    path.display(),
                    p.id,
                    p.split
                );
            }
        }
        Ok(())
    }

    /// Pages of \`split\` (or all) that carry any of \`tags\` (none = every tag), limited to \`ids\`
    /// when given, in manifest order.
    pub fn select(
        &self,
        split: &str,
        tags: &[String],
        ids: &[String],
        limit: Option<usize>,
    ) -> Vec<Page> {
        let mut v: Vec<Page> = self
            .pages
            .iter()
            .filter(|p| split == "all" || p.split == split)
            .filter(|p| tags.is_empty() || p.tags.iter().any(|t| tags.contains(t)))
            .filter(|p| ids.is_empty() || ids.contains(&p.id))
            .cloned()
            .collect();
        if let Some(n) = limit {
            v.truncate(n);
        }
        v
    }
}

/// A manifest path: absolute as written, else relative to \`root\`.
pub fn resolve(root: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        root.join(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn suite(toml: &str) -> Result<Suite> {
        let m: Manifest = toml::from_str(toml)?;
        Suite::check(Path::new("t.toml"), &m)?;
        Ok(Suite {
            path: "t.toml".into(),
            sha256: String::new(),
            pages: m.page,
        })
    }

    const T: &str = r#"
version = 1
[[page]]
id = "a"
path = "a.jpg"
sha256 = "00"
lang = "ja"
split = "main"
tags = ["dense", "vertical"]
[[page]]
id = "b"
path = "b.jpg"
sha256 = "00"
lang = "zh"
split = "negative"
tags = ["blank"]
"#;

    #[test]
    fn select_by_split_tags_ids() {
        let s = suite(T).unwrap();
        assert_eq!(s.select("all", &[], &[], None).len(), 2);
        assert_eq!(s.select("negative", &[], &[], None)[0].id, "b");
        assert_eq!(s.select("all", &["dense".into()], &[], None)[0].id, "a");
        assert!(s.select("main", &["blank".into()], &[], None).is_empty());
        assert_eq!(s.select("all", &[], &["b".into()], None)[0].id, "b");
        assert_eq!(s.select("all", &[], &[], Some(1)).len(), 1);
    }

    #[test]
    fn rejects_duplicates_and_bad_split() {
        assert!(suite(&T.replace("id = \"b\"", "id = \"a\"")).is_err());
        assert!(suite(&T.replace("split = \"negative\"", "split = \"x\"")).is_err());
        assert!(suite(&T.replace("version = 1", "version = 2")).is_err());
    }
}
