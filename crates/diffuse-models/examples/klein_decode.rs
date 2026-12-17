//! FLUX.2's decoder on latents, or FLUX.1's (Z-Image's) when the reference file says `model: flux1`, against the
//! reference:
//! `cargo run --release -p diffuse-models --example klein_decode -- <flux2-vae.safetensors> <reference.safetensors>
//! [--reps 5] [--png picture.png]`.
//!
//! The reference file is written by PyTorch (`scripts/reference/klein_decode.py`): the latent tokens a sampling
//! ended with, the picture the published decoder makes of them in bf16, and the same in f32. This loads the
//! decoder's plan and weights, decodes the same tokens, says how far the picture is from the f32 one and how long
//! it took, and writes it as a PNG when asked. FLUX.1's reference (`scripts/reference/zimage_decode.py`) gives the
//! latents as pixels, which the decoder packs into its tokens. It loads the GPU for a few seconds and holds about 1.6 GB of its
//! memory: not for a machine whose GPU drives a display.

use anyhow::{Context, Result, ensure};
use diffuse_models::flux2_vae::{self, Decoder};
use diffuse_spirv::plan::Kind;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// The root mean square of `a - b`, and the largest difference.
fn apart(a: &[f32], b: &[f32]) -> (f64, f64) {
    let sq: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum();
    ((sq / a.len().max(1) as f64).sqrt(), a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let after = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let reps: u32 = after("--reps").and_then(|v| v.parse().ok()).unwrap_or(5);
    let paths: Vec<&String> = args.iter().skip(1).filter(|a| a.ends_with(".safetensors")).collect();
    ensure!(paths.len() == 2, "give the autoencoder's weight file, then the reference file");
    let (weights, reference) = (WeightFile::open(paths[0])?, WeightFile::open(paths[1])?);
    let meta = |name: &str| -> Result<u32> {
        Ok(reference.metadata().get(name).with_context(|| format!("the reference file does not say its {name}"))?.parse()?)
    };
    let flux1 = reference.metadata().get("model").is_some_and(|m| m == "flux1");
    let decoder = if flux1 { Decoder::flux1(meta("rows")?, meta("cols")?) } else { Decoder::flux2(meta("rows")?, meta("cols")?) };
    let tokens: Vec<u8> = match flux1 {
        true => decoder.tokens(&f32s(reference.bytes("latents")?)).iter().flat_map(|v| v.to_le_bytes()).collect(),
        false => reference.bytes("tokens")?.to_vec(),
    };
    let numbers = 4 * decoder.channels();
    ensure!(
        tokens.len() as u32 == decoder.rows * decoder.cols * numbers * 4,
        "the reference's tokens are not {} x {} of {numbers} floats",
        decoder.rows,
        decoder.cols
    );

    let whole = Instant::now();
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let plan = decoder.plan();
    let picture = decoder.picture();
    let (flops, held, written) = (plan.flops(), plan.bytes(Kind::Weight), plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output));
    println!(
        "FLUX.{}'s decoder, {} x {} tokens to {} x {} pixels: {} runs of {} kernels, {:.1} TFLOP",
        if flux1 { 1 } else { 2 },
        decoder.rows,
        decoder.cols,
        picture.height,
        picture.width,
        plan.calls.len(),
        plan.kernels.len(),
        flops / 1e12
    );
    let loaded = gpu.load(plan)?;
    let result = (|| -> Result<()> {
        let filling = flux2_vae::weights(&gpu, &loaded, &weights)?;
        println!(
            "ready in {:.2} s (kernels {:.2} s, weights {:.2} s); {} MB of weights, {} MB written by a decoding",
            whole.elapsed().as_secs_f64(),
            loaded.compiling.as_secs_f64(),
            filling.as_secs_f64(),
            held >> 20,
            written >> 20
        );
        gpu.fill(&loaded, "tokens", &tokens)?;
        let all = 0..loaded.plan.calls.len();
        let first = gpu.run_plan(&loaded, all.clone(), 1)?.as_secs_f64();
        let times: Vec<f64> = (0..reps).map(|_| gpu.run_plan(&loaded, all.clone(), 1).map(|t| t.as_secs_f64() * 1e3)).collect::<Result<_>>()?;
        let listed: Vec<String> = times.iter().map(|t| format!("{t:.1}")).collect();
        let best = times.iter().copied().fold(f64::MAX, f64::min);
        println!("decoding, ms: {:.1} the first time, then {} ({:.0} TFLOPS at the fastest)", first * 1e3, listed.join("; "), flops / best / 1e9);
        let bytes = gpu.read(&loaded, "picture")?;
        let ours = decoder.numbers(&bytes);
        let (theirs, exact) = (f32s(reference.bytes("out")?), f32s(reference.bytes("exact")?));
        ensure!(ours.len() == exact.len() && theirs.len() == exact.len(), "the reference's picture is not {} x {}", picture.height, picture.width);
        let size = (exact.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / exact.len() as f64).sqrt();
        let ((us, worst), (them, their_worst)) = (apart(&ours, &exact), apart(&theirs, &exact));
        println!("the picture's numbers (-1 black, 1 white; rms {size:.4}) against the decoding in f32:");
        println!("  diffuse-rs      error {us:.5}, worst {worst:.4}");
        println!("  PyTorch, bf16   error {them:.5}, worst {their_worst:.4}");
        if let Some(path) = after("--png") {
            let mut encoder = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(path)?), picture.width, picture.height);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.write_header()?.write_image_data(&decoder.rgb(&bytes))?;
            println!("written: {path}");
        }
        // Right: no further from the f32 picture than twice the reference's own bf16 is, and under 2 % of a number's size.
        println!("{}", if us.is_finite() && us <= (2.0 * them).max(0.005) && us < 0.02 * size { "right" } else { "WRONG" });
        Ok(())
    })();
    gpu.unload(loaded);
    result
}
