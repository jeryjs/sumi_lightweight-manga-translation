use anyhow::Result;

fn main() -> Result<()> {
    println!("manga-rs {}", env!("CARGO_PKG_VERSION"));
    Ok(())
}
