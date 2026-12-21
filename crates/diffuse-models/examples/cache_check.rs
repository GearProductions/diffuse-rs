//! What skipping steps costs and saves (`step_cache`), on FLUX.2 Klein's base model, guided:
//! `cargo run --release -p diffuse-models --example cache_check -- <the base transformer's weights> <qwen_3_4b.safetensors>
//! <flux2-vae.safetensors> [--threshold 0.05,0.1] [--steps 50] [--side 1024] [--prompts file] [--out folder] [--threads 8]`.
//!
//! Each prompt is sampled whole, then at each threshold, from the same noise. Said of each: the calls skipped, the time,
//! and how far the latents and the picture are from the whole sampling's. Beside them, how far the whole sampling itself is
//! from the model's own loop on the card, which rounds the latents elsewhere: a distance that says nothing of quality,
//! as two samplings equally right are that far apart. It loads the GPU: not for a machine whose GPU drives a display.

use anyhow::{Context, Result, ensure};
use diffuse_models::flux2::{Klein, Products};
use diffuse_models::klein;
use diffuse_models::sampler::Sampler;
use diffuse_models::step_cache::StepCache;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;

const PROMPTS: [&str; 2] = [
    "A red fox sitting on a mossy rock in a misty pine forest at dawn, golden light through the trees, 85 mm photo",
    "A cozy bookshop window on a rainy evening, a black cat asleep on a stack of books, a chalkboard that says \"OPEN LATE\"",
];

/// The root mean square of `a - b`, over `b`'s.
fn apart(a: &[f32], b: &[f32]) -> f64 {
    let (far, size) = a.iter().zip(b).fold((0.0, 0.0), |(far, size), (a, b)| (far + ((a - b) as f64).powi(2), size + (*b as f64).powi(2)));
    (far / size).sqrt()
}

/// The least PSNR a picture may have to the whole sampling's (of the prompts here, at the thresholds the suite asks for).
const NEAR: f64 = 30.0;

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let square = a.iter().zip(b).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>() / a.len() as f64;
    10.0 * (255f64.powi(2) / square.max(1e-12)).log10()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let paths: Vec<&String> = args.iter().take(3).collect();
    ensure!(
        paths.len() == 3 && paths.iter().all(|p| p.ends_with(".safetensors")),
        "the transformer's, the text encoder's and the autoencoder's file"
    );
    let thresholds = option("--threshold").map_or(Ok(vec![StepCache::THRESHOLD]), |v| v.split(',').map(str::parse).collect())?;
    let steps: u32 = option("--steps").map_or(Ok(50), |v| v.parse())?;
    let side: u32 = option("--side").map_or(Ok(1024), |v| v.parse())?;
    let threads: usize = option("--threads").map_or(Ok(8), |v| v.parse())?;
    let prompts: Vec<String> = match option("--prompts") {
        Some(file) => std::fs::read_to_string(file)?.lines().filter(|l| !l.is_empty()).map(String::from).collect(),
        None => PROMPTS.map(String::from).to_vec(),
    };
    let files = paths.iter().map(|p| WeightFile::open(p).with_context(|| format!("{p} cannot be opened"))).collect::<Result<Vec<_>>>()?;

    let (gpu, rows) = (Gpu::open()?, side / 16);
    println!("{} (driver {}), {steps} guided steps, {side} x {side}", gpu.caps.name, gpu.caps.driver);
    let contexts = {
        let encoder = klein::TextEncoder::load(&gpu, &files[1], threads)?;
        prompts.iter().map(|prompt| encoder.states(&["", prompt])).collect::<Result<Vec<_>>>()?
    };
    // (Per prompt: the model's own loop, the whole sampling, then one a threshold.)
    let mut made: Vec<Vec<(klein::Sampled, usize)>> = Vec::new();
    {
        let transformer = klein::Transformer::load(&gpu, &files[0], rows, rows, steps, true, Products::Bf16, threads)?;
        let schedule = Klein::schedule(steps, rows * rows);
        let moves = Sampler::Euler.moves(&schedule);
        // (Once for the kernels' first runs.)
        transformer
            .walk(&contexts[0], &klein::noise(0, (rows * rows * Klein::LATENT) as usize), &moves[..2], Some(4.0), None, None, |_| Vec::new())?;
        for (i, context) in contexts.iter().enumerate() {
            let noise = klein::noise(i as u64 + 1, (rows * rows * Klein::LATENT) as usize);
            let walk = |cache: Option<&mut StepCache>| transformer.walk(context, &noise, &moves, Some(4.0), None, cache, |_| Vec::new());
            let mut each = vec![(transformer.sample(context, &noise, &schedule, Some(4.0))?, 0), (walk(None)?, 0)];
            for &threshold in &thresholds {
                let mut cache = StepCache::of(threshold, &moves)?;
                let sampled = walk(Some(&mut cache))?;
                each.push((sampled, cache.skipped().len()));
                println!("prompt {}, threshold {threshold}: skipped {:?}", i + 1, cache.skipped());
            }
            made.push(each);
        }
    }
    let decoder = klein::Decoder::load(&gpu, &files[2], rows, rows)?;
    let count = made.len() as f64;
    let mut totals = vec![[0f64; 4]; thresholds.len() + 1];
    let (mut whole, mut right) = (0.0, true);
    for (i, each) in made.iter().enumerate() {
        let pictures = each.iter().map(|(sampled, _)| Ok(decoder.decode(&sampled.latents)?.rgb)).collect::<Result<Vec<_>>>()?;
        if let Some(folder) = option("--out") {
            for (k, picture) in pictures.iter().enumerate().skip(1) {
                let name = if k == 1 { "whole".to_string() } else { format!("{}", thresholds[k - 2]) };
                let header = format!("P6\n{side} {side}\n255\n");
                std::fs::write(format!("{folder}/{}-{name}.ppm", i + 1), [header.as_bytes(), picture].concat())?;
            }
        }
        whole += each[1].0.took.as_secs_f64() / count;
        for (total, k) in totals.iter_mut().zip([0].into_iter().chain(2..each.len())) {
            let (sampled, skipped) = &each[k];
            let numbers =
                [*skipped as f64, sampled.took.as_secs_f64(), apart(&sampled.latents, &each[1].0.latents), psnr(&pictures[k], &pictures[1])];
            total.iter_mut().zip(numbers).for_each(|(t, n)| *t += n / count);
            right &= sampled.latents.iter().all(|v| v.is_finite());
        }
    }
    println!("whole: {whole:.3} s, {:.1} ms a step", whole * 1e3 / steps as f64);
    println!("rounded elsewhere (the loop on the card): {:.3} s, latents {:.4} apart, PSNR {:.2} dB", totals[0][1], totals[0][2], totals[0][3]);
    for (threshold, [skipped, took, far, near]) in thresholds.iter().zip(&totals[1..]) {
        println!(
            "threshold {threshold}: {skipped} of {steps} calls skipped, {took:.3} s, {:.2} times as fast, latents {far:.4} apart, PSNR {near:.2} dB",
            whole / took
        );
        right &= *skipped >= 1.0 && *took < whole && *near >= NEAR;
    }
    println!("{}", if right { "right" } else { "WRONG" });
    Ok(())
}
