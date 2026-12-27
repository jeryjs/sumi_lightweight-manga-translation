// Visual probe for the typesetting engine (dialogue + SFX, outline, vertical rotation).
use anyhow::Result;
use sumi::image_util::RgbImage;
use sumi::runtime;
use sumi::sfx::typeset_sfx;
use sumi::typeset::{BlockStyle, Font, typeset_block};

fn main() -> Result<()> {
    let root = runtime::project_root();
    let ace = Font::load(&root.join("assets/fonts/anime_ace.ttf"))?;
    let bangers = Font::load(&root.join("assets/fonts/Bangers-Regular.ttf"))?;
    let mut img = RgbImage::new(520, 320, vec![248u8; 520 * 320 * 3]);
    // light textured band to exercise the outline path
    for y in 20..140 {
        for x in 280..500 {
            let i = (y * 520 + x) * 3;
            let v = (90 + ((x * 7 + y * 13) % 80)) as u8;
            img.data[i] = v;
            img.data[i + 1] = v;
            img.data[i + 2] = v;
        }
    }
    let style = BlockStyle {
        max_size: 60,
        ..Default::default()
    };
    let f1 = typeset_block(
        &mut img,
        [15, 15, 260, 150],
        "She doesn't have to worry about it, and then taking down the bad guy would feel pretty refreshing...",
        &ace,
        &style,
    )?;
    println!("dialogue: {f1}");
    let f2 = typeset_sfx(
        &mut img,
        [285, 25, 495, 135],
        None,
        "WHOOSH WHOOSH",
        &bangers,
        true,
        1.15,
    )?;
    println!("sfx horizontal: {f2}");
    let f3 = typeset_sfx(
        &mut img,
        [420, 170, 452, 300],
        None,
        "PSST",
        &bangers,
        true,
        1.15,
    )?;
    println!("sfx vertical: {f3}");
    let f4 = typeset_block(
        &mut img,
        [20, 170, 200, 300],
        "WHOOSH",
        &bangers,
        &BlockStyle {
            max_size: 80,
            ..Default::default()
        },
    )?;
    println!("dialogue bangers: {f4}");
    img.save_png(&std::path::Path::new("C:/tmp").join("manga-sfx-exp/dev_typeset.png"))?;
    Ok(())
}
