//! Smoke test: init ONNX Runtime (GPU build from the venv), open a session on the
//! resolved device and confirm the model can run.

use anyhow::Result;
use manga_translate::runtime::{self, DevicePref, Stage};

fn main() -> Result<()> {
    let root = runtime::project_root();
    println!("root: {}", root.display());
    println!("cuda_ready: {}", runtime::cuda_ready());
    for (stage, pref) in [
        (Stage::Detect, DevicePref::Auto),
        (Stage::Inpaint, DevicePref::Auto),
        (Stage::Mask, DevicePref::Auto),
    ] {
        let model = match stage {
            Stage::Detect => root.join("models/detector/detector-v4-s_int8.onnx"),
            Stage::Inpaint => root.join("models/inpaint-lama/lama-manga-dynamic.onnx"),
            _ => root.join("models/koharu-layout/model.onnx"),
        };
        let t0 = std::time::Instant::now();
        let loaded = runtime::make_session(&model, stage, pref, 8)?;
        println!(
            "stage {:<10} -> {:<4} (load {:.2}s) inputs={} outputs={}",
            stage.as_str(),
            loaded.device,
            t0.elapsed().as_secs_f64(),
            loaded.session.inputs().len(),
            loaded.session.outputs().len()
        );
    }
    Ok(())
}
