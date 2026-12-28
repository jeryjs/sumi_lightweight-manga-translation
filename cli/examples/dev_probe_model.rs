//! Print a model's inputs, outputs and custom metadata: cargo run --release --example dev_probe_model -- MODEL...

use anyhow::Result;
use sumi::runtime::{self, DevicePref, Stage};

fn main() -> Result<()> {
    for path in std::env::args().skip(1) {
        let l = runtime::make_session(&path, Stage::Default, DevicePref::Cpu, 2)?;
        let s = &l.session;
        println!("=== {path}");
        for i in s.inputs() {
            println!("  in  {} {:?}", i.name(), i.dtype());
        }
        for o in s.outputs().iter().take(6) {
            println!("  out {} {:?}", o.name(), o.dtype());
        }
        if s.outputs().len() > 6 {
            println!("  ... {} outputs", s.outputs().len());
        }
        let m = s.metadata()?;
        for k in m.custom_keys()? {
            let v = m.custom(&k).unwrap_or_default();
            let head: String = v.chars().take(80).collect();
            println!(
                "  meta {k} ({} chars, {} lines): {head:?}",
                v.chars().count(),
                v.lines().count()
            );
        }
    }
    Ok(())
}
