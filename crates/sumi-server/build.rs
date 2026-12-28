//! Build identity for job ids: crate versions + a digest of the source of sumi-server and every
//! workspace crate it reaches through `path` dependencies (engine, translate, render crates).
//! Any code change that can alter a page's output therefore changes `engine_version`.
//! CRLF is normalised so a checkout's line-ending setting does not change the digest.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

fn package_version(manifest: &Path) -> String {
    let text = fs::read_to_string(manifest).expect("read manifest");
    let mut in_pkg = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            in_pkg = t == "[package]";
            continue;
        }
        if in_pkg && let Some(v) = t.strip_prefix("version") {
            return v
                .trim_start_matches([' ', '='])
                .trim()
                .trim_matches('"')
                .to_string();
        }
    }
    panic!("no [package] version in {}", manifest.display());
}

/// Workspace crates reached through `path = "..."` dependencies (normal, dev and build kinds
/// are all listed the same way in the manifest; only normal ones matter, but over-including
/// only costs an id change).
fn path_deps(crate_dir: &Path) -> Vec<PathBuf> {
    let text = fs::read_to_string(crate_dir.join("Cargo.toml")).expect("read manifest");
    let mut out = Vec::new();
    for line in text.lines() {
        if let Some(i) = line.find("path = \"") {
            let rest = &line[i + 8..];
            if let Some(end) = rest.find('"') {
                let p = crate_dir.join(&rest[..end]);
                if p.join("Cargo.toml").is_file() {
                    out.push(p.canonicalize().expect("canonical dep path"));
                }
            }
        }
    }
    out
}

fn walk(dir: &Path, files: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, files);
        } else {
            files.push(p);
        }
    }
}

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"))
        .canonicalize()
        .expect("canonical manifest dir");
    let ws = here
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf();

    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    let mut todo = vec![here.clone()];
    while let Some(c) = todo.pop() {
        if seen.insert(c.clone()) {
            todo.extend(path_deps(&c));
        }
    }

    let mut h = Sha256::new();
    for c in &seen {
        println!("cargo:rerun-if-changed={}", c.join("Cargo.toml").display());
        println!("cargo:rerun-if-changed={}", c.join("src").display());
        let mut files = vec![c.join("Cargo.toml")];
        walk(&c.join("src"), &mut files);
        files.sort();
        for f in files {
            let rel = f
                .strip_prefix(&ws)
                .unwrap_or(&f)
                .to_string_lossy()
                .replace('\\', "/");
            let mut data = fs::read(&f).expect("read source file");
            data.retain(|&b| b != b'\r');
            h.update(rel.as_bytes());
            h.update([0u8]);
            h.update((data.len() as u64).to_le_bytes());
            h.update(&data);
        }
    }
    let digest = format!("{:x}", h.finalize());
    println!("cargo:rustc-env=SUMI_SRC_DIGEST={digest}");
    println!(
        "cargo:rustc-env=SUMI_ENGINE_VERSION={}",
        package_version(&ws.join("crates/sumi-engine/Cargo.toml"))
    );
    println!(
        "cargo:rustc-env=SUMI_TRANSLATE_VERSION={}",
        package_version(&ws.join("crates/sumi-translate/Cargo.toml"))
    );
}
