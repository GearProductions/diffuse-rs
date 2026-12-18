//! Qwen-Image-Edit on the card against diffusers (`scripts/reference/qwen_edit_ref.py`), part by part:
//!
//! `cargo run --release -p diffuse-models --example qwen_check -- pass <transformer folder> <pass.safetensors> [--group 128]`
//!     the modulation of the reference's timestep (and of timestep 0), then one pass of the transformer on the
//!     reference's inputs, against its vectors and its velocity; in 8 bits with a scale for each `group` numbers
//! `cargo run --release -p diffuse-models --example qwen_check -- vae <vae folder> <vae.safetensors>`
//!     the reference's picture encoded and its latents decoded, against its latents and its picture
//!
//! The transformer's weights are 41 GB in bf16: the 8-bit pass holds 14 GB of them on the card.

use anyhow::{Context as _, Result, ensure};
use diffuse_models::flux2::{from_bf16, to_bf16};
use diffuse_models::qwen_image::{Modulation, QwenImage, WIDTH};
use diffuse_models::qwen_image_pipeline::{Transformer, modulation};
use diffuse_models::qwen_vae;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

fn floats(file: &WeightFile, name: &str) -> Result<Vec<f32>> {
    let t = file.get(name).with_context(|| format!("the reference has no {name}"))?;
    let bytes = file.bytes(name)?;
    Ok(match t.dtype {
        diffuse_weights::Dtype::BF16 => bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect(),
        diffuse_weights::Dtype::I64 => bytes.as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b) as f32).collect(),
        _ => bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
    })
}

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect()
}

/// How far `a` is from `b`, as a part of `b`'s root mean square, and the largest difference.
fn apart(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut d, mut s, mut worst) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let e = (*x - *y) as f64;
        d += e * e;
        s += (*y as f64) * (*y as f64);
        worst = worst.max(e.abs());
    }
    ((d / s.max(1e-30)).sqrt(), worst)
}

/// Peak signal to noise, in decibels, of pictures from -1 to 1.
fn psnr(a: &[f32], b: &[f32]) -> f64 {
    let mse = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64;
    10.0 * (4.0 / mse.max(1e-20)).log10()
}

fn vae(args: &[String]) -> Result<()> {
    let folder = std::path::Path::new(&args[1]);
    let file = WeightFile::open(folder.join("diffusion_pytorch_model.safetensors"))?;
    let reference = WeightFile::open(&args[2])?;
    let picture = floats(&reference, "picture")?;
    let shape = &reference.get("picture").context("no picture")?.shape;
    let (height, width) = (shape[0] as u32, shape[1] as u32);
    let gpu = Gpu::open()?;
    println!("{} (driver {}); a picture of {width} x {height}", gpu.caps.name, gpu.caps.driver);

    let encoder = qwen_vae::Encoder { height, width };
    let held = gpu.load(encoder.plan())?;
    qwen_vae::weights(&gpu, &held, &file)?;
    gpu.fill(&held, "picture", &encoder.given(&picture))?;
    gpu.run_plan(&held, 0..held.plan.calls.len(), 1)?;
    let took = gpu.run_plan(&held, 0..held.plan.calls.len(), 1)?;
    let tokens = encoder.tokens(&gpu.read(&held, "latents")?);
    gpu.unload(held);
    let want = floats(&reference, "tokens")?;
    let (d, w) = apart(&tokens, &want);
    println!("encoded in {:.0} ms: the latents {d:.4} of rms from the reference's (worst {w:.3})", took.as_secs_f64() * 1e3);

    let decoder = qwen_vae::Decoder { rows: height / 16, cols: width / 16 };
    let held = gpu.load(decoder.plan())?;
    qwen_vae::weights(&gpu, &held, &file)?;
    let given: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
    gpu.fill(&held, "tokens", &given)?;
    gpu.run_plan(&held, 0..held.plan.calls.len(), 1)?;
    let took = gpu.run_plan(&held, 0..held.plan.calls.len(), 1)?;
    let decoded = decoder.numbers(&gpu.read(&held, "picture")?);
    gpu.unload(held);
    let want = floats(&reference, "decoded")?;
    println!(
        "decoded in {:.0} ms: {:.1} dB from the reference's picture (the reference {:.1} dB from the picture encoded)",
        took.as_secs_f64() * 1e3,
        psnr(&decoded, &want),
        psnr(&want, &picture)
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "vae") && args.len() >= 3 {
        return vae(&args);
    }
    ensure!(args.len() >= 3 && args[0] == "pass", "qwen_check pass <transformer folder> <pass.safetensors> [--group 128]");
    let group: u32 =
        args.iter().position(|a| a == "--group").and_then(|i| args.get(i + 1)).map(|v| v.parse()).transpose()?.unwrap_or(QwenImage::GROUP);
    let folder = std::path::Path::new(&args[1]);
    let files = diffuse_models::load::opened(folder)?;
    let config = std::fs::read_to_string(folder.join("config.json")).unwrap_or_default();
    let zero = config.contains("\"zero_cond_t\": true");
    let reference = WeightFile::open(&args[2])?;
    let shape = floats(&reference, "shape")?;
    let (rows, cols, text) = (shape[0] as u32, shape[1] as u32, shape[2] as u32);
    let sigma = floats(&reference, "sigma")?[0];
    let gpu = Gpu::open()?;
    println!(
        "{} (driver {}); {rows} x {cols} tokens and a picture's as many, {text} of text, sigma {sigma}, zero_cond_t {zero}",
        gpu.caps.name, gpu.caps.driver
    );

    let begun = Instant::now();
    let table = modulation(&gpu, &files, &[sigma, 0.0], 8)?;
    println!("the modulation of 2 levels in {:.1} s (its weights' load included)", begun.elapsed().as_secs_f64());
    let row = Modulation::ROW as usize;
    let table = bf16s(&table);
    let six = 6 * WIDTH as usize;
    let img = floats(&reference, "mod.0.img")?;
    let txt = floats(&reference, "mod.0.txt")?;
    let out = floats(&reference, "mod.out")?;
    let (d, w) = apart(&table[..six], &img[..six]);
    println!("block 0's image vectors at the step: {:.5} of rms (worst {w:.4})", d);
    if zero {
        let (d, w) = apart(&table[row..row + six], &img[six..2 * six]);
        println!("block 0's image vectors at timestep 0: {:.5} of rms (worst {w:.4})", d);
    }
    let (d, w) = apart(&table[six..2 * six], &txt[..six]);
    println!("block 0's text vectors: {:.5} of rms (worst {w:.4})", d);
    let at = 60 * 2 * six;
    let (d, w) = apart(&table[at..at + 2 * WIDTH as usize], &out[..2 * WIDTH as usize]);
    println!("the output's: {:.5} of rms (worst {w:.4})", d);

    let model = QwenImage { noise: (rows, cols), picture: (rows, cols), text: text.max(128), group, zero_picture: zero };
    let table: Vec<u8> = table.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect();
    let mods = QwenImage::mods(&table, 0, 1);
    let transformer = Transformer::load(&gpu, &files, model, 8)?;
    println!(
        "the transformer ready in {:.1} s ({:.1} GB on the card; packing {:.1} s)",
        transformer.loading.ready.as_secs_f64(),
        transformer.weights as f64 / 1e9,
        transformer.packed.packing.as_secs_f64()
    );
    let mut latents = reference.bytes("noise")?.to_vec();
    latents.extend_from_slice(reference.bytes("picture")?);
    let context = reference.bytes("context")?;
    let (velocity, first) = transformer.pass(&latents, context, &mods)?;
    let (_, took) = transformer.pass(&latents, context, &mods)?;
    let want = floats(&reference, "velocity")?;
    let (d, w) = apart(&bf16s(&velocity), &want);
    println!(
        "a pass: {:.0} ms ({:.0} the first time; {:.1} TFLOPS); the velocity {:.4} of rms from the reference's (worst {w:.3})",
        took.as_secs_f64() * 1e3,
        first.as_secs_f64() * 1e3,
        model.flops() / took.as_secs_f64() / 1e12,
        d
    );
    Ok(())
}
