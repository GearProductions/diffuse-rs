//! A picture from a prompt with FLUX.2 Klein 4B (base):
//! `cargo run --release -p diffuse-models --example klein_image -- <qwen_3_4b.safetensors>
//! <flux-2-klein-base-4b.safetensors> <flux2-vae.safetensors> --prompt "..." --png picture.png
//! [--seed 1] [--steps 50] [--guidance 4] [--width 1024] [--height 1024] [--threads 8]`.
//! With `--distilled 1` the transformer's file is `flux-2-klein-4b.safetensors`, the model distilled to sample in
//! 4 steps without guidance.
//!
//! The text encoder, the guided sampling and the decoder, one after the other on the card
//! (`diffuse_models::klein`). The sides are multiples of 16. It loads the GPU for half a minute and holds up to 8 GB of its memory: not for a
//! machine whose GPU drives a display.

use anyhow::{Context, Result, ensure};
use diffuse_models::flux2::Klein;
use diffuse_models::klein;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let after = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let number = |name: &str, default: u32| after(name).and_then(|v| v.parse().ok()).unwrap_or(default);
    let paths: Vec<&String> = args.iter().skip(1).filter(|a| a.ends_with(".safetensors")).collect();
    ensure!(paths.len() == 3, "give the text encoder's weight file, the transformer's, then the autoencoder's");
    let (prompt, png_path) = (after("--prompt").context("give a --prompt")?, after("--png").context("give a --png to write")?);
    let distilled = number("--distilled", 0) == 1;
    let (width, height, threads) = (number("--width", 1024), number("--height", 1024), number("--threads", 8) as usize);
    let steps = number("--steps", if distilled { 4 } else { 50 });
    let guidance: Option<f32> = (!distilled).then(|| after("--guidance").and_then(|v| v.parse().ok()).unwrap_or(4.0));
    let seed: u64 = after("--seed").and_then(|v| v.parse().ok()).unwrap_or(1);
    ensure!(width.is_multiple_of(16) && height.is_multiple_of(16), "the sides are multiples of 16");
    let (rows, cols) = (height / 16, width / 16);
    ensure!(rows * cols >= 128, "{width} x {height} is too small: at least 128 squares of 16 pixels");
    let (encoder, transformer, autoencoder) = (WeightFile::open(paths[0])?, WeightFile::open(paths[1])?, WeightFile::open(paths[2])?);

    let whole = Instant::now();
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let how = guidance.map_or("without guidance".to_string(), |g| format!("at guidance {g}"));
    println!("\"{prompt}\", {width} x {height}, {steps} steps {how}, seed {seed}");
    let prompts: &[&str] = if distilled { &[prompt] } else { &["", prompt] };
    // Each model is freed before the next is loaded: the most held at once is the transformer.
    let context = {
        let text = klein::TextEncoder::load(&gpu, &encoder, threads)?;
        let encoding = Instant::now();
        let context = text.states(prompts)?;
        println!(
            "text encoder: ready in {:.2} s, the prompts' states in {:.0} ms",
            text.loading.ready.as_secs_f64(),
            encoding.elapsed().as_secs_f64() * 1e3
        );
        context
    };
    let noise = klein::noise(seed, (rows * cols * Klein::LATENT) as usize);
    let sampled = {
        let model =
            klein::Transformer::load(&gpu, &transformer, rows, cols, steps, guidance.is_some(), diffuse_models::flux2::Products::Bf16, threads)?;
        let sampled = model.sample(&context, &noise, &Klein::schedule(steps, rows * cols), guidance)?;
        let took = sampled.took.as_secs_f64();
        println!(
            "transformer: ready in {:.2} s (weights {:.2} s), {steps} steps in {took:.2} s ({:.0} ms a step)",
            model.loading.ready.as_secs_f64(),
            model.loading.weights.as_secs_f64(),
            took / steps as f64 * 1e3
        );
        if let Some(counted) = sampled.held_changes() {
            println!("the card's memory held, by the driver's count: {counted}");
        }
        sampled
    };
    let decoder = klein::Decoder::load(&gpu, &autoencoder, rows, cols)?;
    let decoded = decoder.decode(&sampled.latents)?;
    println!("decoder: ready in {:.2} s, the picture in {:.0} ms", decoder.loading.ready.as_secs_f64(), decoded.took.as_secs_f64() * 1e3);
    println!("from the command's start to the picture: {:.2} s", whole.elapsed().as_secs_f64());

    let mut encoder = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(png_path)?), decoded.width, decoded.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(&decoded.rgb)?;
    println!("written: {png_path}");
    Ok(())
}
