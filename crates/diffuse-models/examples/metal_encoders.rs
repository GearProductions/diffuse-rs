//! Check Metal prompt states with resident and split weights, including Z-Image's shorter padding.
//! Run on a Mac with enough memory for the resident reference. Leave DIFFUSE_MEMORY unset.
//! cargo run --release -p diffuse-models --example metal_encoders -- models/native "a red fox"
use anyhow::{Context, Result, ensure};
use diffuse_models::{gemma4::Gemma4, klein, ltx_pipeline, qwen3::Qwen3};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    ensure!(cfg!(all(target_os = "macos", target_arch = "aarch64")), "requires Apple Silicon");
    ensure!(std::env::var_os("DIFFUSE_MEMORY").is_none(), "unset DIFFUSE_MEMORY for the resident reference");
    let mut args = std::env::args().skip(1);
    let root = PathBuf::from(args.next().context("give the imported model directory")?);
    let prompt = args.next().context("give a prompt")?;
    let qwen = WeightFile::open(root.join("qwen_3_4b.safetensors"))?;
    let gemma = WeightFile::open(root.join("ltx/gemma4-12b-ltx-q4.safetensors"))?;
    let ids = Gemma4::ids(&ltx_pipeline::tokenizer(&gemma)?, &prompt);
    for model in ["Klein", "Z-Image", "LTX"] {
        let run = |split: bool, full_padding: bool| -> Result<Vec<u8>> {
            let mut gpu = Gpu::open()?;
            // Exercise the same planner as DIFFUSE_MEMORY=3 without changing process-wide state.
            if split {
                gpu.caps.vram = gpu.caps.vram.min(3_000_000_000);
            }
            let start = Instant::now();
            let (parts, output) = match model {
                "Klein" => {
                    let e = klein::TextEncoder::load(&gpu, &qwen, 8)?;
                    (e.parts(), e.states(&[&prompt])?)
                }
                "Z-Image" => {
                    let e = if full_padding {
                        klein::TextEncoder::load_for(&gpu, &qwen, 8, Qwen3::Z_IMAGE)?
                    } else {
                        klein::TextEncoder::load_z_image(&gpu, &qwen, 8, &prompt)?
                    };
                    (e.parts(), e.z_image(&prompt)?)
                }
                _ => {
                    let e = ltx_pipeline::TextEncoder::load(&gpu, &gemma, ids.len() as u32, 8)?;
                    (e.parts(), e.states(&ids)?)
                }
            };
            let elapsed = start.elapsed();
            ensure!((parts > 1) == split, "{model} used {parts} parts, expected split={split}");
            let padding = if model == "Z-Image" && full_padding { " (512 rows)" } else { "" };
            println!("{model}{padding} parts={parts}, {} MB peak, {} ms", gpu.held().1 / 1_000_000, elapsed.as_millis());
            Ok(output)
        };
        let reference = run(false, true)?;
        for _ in 0..3 {
            ensure!(run(true, false)? == reference, "{model} split prompt states changed");
            ensure!(run(false, false)? == reference, "{model} resident prompt states changed");
            if model == "Z-Image" {
                ensure!(run(false, true)? == reference, "{model} padded prompt states changed");
            }
        }
    }
    Ok(())
}
