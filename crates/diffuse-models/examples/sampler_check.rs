//! FLUX.2 Klein 4B sampled by each sampler, against ComfyUI's own samplers on its own model from the same noises:
//! `cargo run --release -p diffuse-models --example sampler_check -- <the distilled transformer's weights>
//! <reference.safetensors> [--threads 8]`.
//!
//! The reference file is written by `scripts/reference/sampler_ref.py`: a prompt's states, the starting noise, the
//! noise levels, and for each sampler its fresh noises, ComfyUI's final latents in bf16 and the same in f32. It loads
//! the GPU for a few seconds: not for a machine whose GPU drives a display.
//!
//! What a difference means here: a sampling of few steps carries rounding a long way, so ComfyUI's own bf16 run is
//! 0.05 to 0.24 from its f32 one, by the noise, and an average over six noises tells two such errors apart to about
//! a third. Another sampler's result from the same noise is 0.46 away or more. A sampler is right when it is nearer
//! ComfyUI's exact result than half the way to any other sampler's, and within 1.5 times ComfyUI's bf16 error. The
//! samplers' arithmetic itself is held to 1e-6 by the unit tests of `sampler`.

use anyhow::{Context, Result, ensure};
use diffuse_models::flux2::{Products, from_bf16};
use diffuse_models::klein;
use diffuse_models::sampler::Sampler;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;

fn floats(file: &WeightFile, name: &str) -> Result<Vec<f32>> {
    Ok(file.bytes(name)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// The root mean square of `a - b`.
fn apart(a: &[f32], b: &[f32]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.len().max(1) as f64).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let paths: Vec<&String> = args.iter().skip(1).filter(|a| a.ends_with(".safetensors")).collect();
    ensure!(paths.len() == 2, "give the transformer's weight file, then the reference file");
    let threads = args.iter().position(|a| a == "--threads").and_then(|i| args.get(i + 1)).map_or(Ok(8), |v| v.parse())?;
    let (weights, reference) = (WeightFile::open(paths[0])?, WeightFile::open(paths[1])?);
    let meta = |name: &str| reference.metadata().get(name).with_context(|| format!("the reference file does not say its {name}"));
    let side: u32 = meta("side")?.parse()?;
    let levels: Vec<f64> = reference.bytes("sigmas")?.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b)).collect();
    let (seeds, context) = (meta("seeds")?.parse::<u32>()?, reference.bytes("context")?);
    let steps = levels.len() as u32 - 1;

    let gpu = Gpu::open()?;
    println!("{} (driver {}), {steps} steps, {side} x {side} tokens", gpu.caps.name, gpu.caps.driver);
    let transformer = klein::Transformer::load(&gpu, &weights, side, side, 2 * steps, false, Products::Bf16, threads)?;
    // (Once for the kernels' first run.)
    transformer.walk(context, &floats(&reference, "0.noise")?, &Sampler::Euler.moves(&levels), None, None, None, |_| Vec::new())?;
    let exact = |seed: u32, name: &str| floats(&reference, &format!("{seed}.{name}.exact"));
    let mut right = true;
    for (name, sampler) in Sampler::ALL {
        let moves = sampler.moves(&levels);
        let (mut us, mut them, mut took, mut on_card) = (0.0, 0.0, 0.0, 0.0);
        let (mut each, mut others) = (Vec::new(), [0.0; Sampler::ALL.len()]);
        for seed in 0..seeds {
            let noise = floats(&reference, &format!("{seed}.noise"))?;
            let drawn: Vec<Vec<f32>> = (0..moves.iter().filter(|m| m.noise != 0.0).count())
                .map(|i| floats(&reference, &format!("{seed}.{name}.noise.{i}")))
                .collect::<Result<_>>()?;
            let mut drawn = drawn.into_iter();
            let ours = transformer.walk(context, &noise, &moves, None, None, None, |_| drawn.next().unwrap_or_default())?;
            let theirs = reference.bytes(&format!("{seed}.{name}.out"))?;
            let theirs: Vec<f32> = theirs.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect();
            let wanted = exact(seed, name)?;
            ensure!(ours.latents.len() == wanted.len(), "the reference's latents are not the sampling's size");
            let (our, their) = (apart(&ours.latents, &wanted), apart(&theirs, &wanted));
            each.push(format!("{our:.3}/{their:.3}"));
            us += our / seeds as f64;
            them += their / seeds as f64;
            for (total, (other, _)) in others.iter_mut().zip(Sampler::ALL) {
                *total += if other == name { f64::INFINITY } else { apart(&exact(seed, other)?, &wanted) / seeds as f64 };
            }
            let calls = (seeds as usize * moves.len()) as f64 / 1e3;
            took += ours.took.as_secs_f64() / calls;
            on_card += ours.on_card.as_secs_f64() / calls;
        }
        println!("{name}: {} calls, {took:.1} ms a call ({on_card:.1} ms of it on the card)", moves.len());
        println!("  diffuse-rs      error {us:.5}");
        println!("  ComfyUI, bf16   error {them:.5}");
        let nearest = others.iter().copied().fold(f64::INFINITY, f64::min);
        println!("  each noise (ours/theirs) {}; the nearest other sampler is {nearest:.3} away", each.join(" "));
        right &= us.is_finite() && us <= 1.5 * them && us < nearest / 2.0;
    }
    println!("{}", if right { "right" } else { "WRONG" });
    Ok(())
}
