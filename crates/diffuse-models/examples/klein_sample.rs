//! A whole sampling of FLUX.2 Klein 4B (the base model, or the one distilled to four steps without guidance)
//! from a prompt to the final latents, against the reference:
//! `cargo run --release -p diffuse-models --example klein_sample -- <qwen_3_4b.safetensors>
//! <the transformer's weights> <reference.safetensors> [--threads 8] [--their-states] [--again]`.
//! The reference file says which sampling it is of (its `passes`: 2 with guidance, 1 without).
//!
//! The reference file is written by PyTorch (`scripts/reference/klein_sample.py`): a prompt, the noise, the
//! timesteps, the final latents of the published model's guided sampling in bf16, and the same sampling in f32.
//! This makes the prompt's and the empty prompt's states with the engine's text encoder, frees it, loads the
//! transformer and runs the same steps (`diffuse_models::klein`, what makes a picture), then says how far the
//! final latents are from the f32 ones and what each part took. `--their-states` samples from the reference's
//! states instead of the engine's own. It loads the GPU for half a minute and holds up to 8 GB of its memory: not
//! for a machine whose GPU drives a display.

use anyhow::{Context, Result, ensure};
use diffuse_models::flux2::Klein;
use diffuse_models::klein;
use diffuse_models::qwen3::Qwen3;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// The root mean square of `a - b`.
fn apart(a: &[f32], b: &[f32]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.len().max(1) as f64).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let number =
        |name: &str, default: u32| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default);
    let paths: Vec<&String> = args.iter().skip(1).filter(|a| a.ends_with(".safetensors")).collect();
    ensure!(paths.len() == 3, "give the text encoder's weight file, the transformer's, then the reference file");
    let (threads, their_states) = (number("--threads", 8) as usize, args.iter().any(|a| a == "--their-states"));
    let (encoder, weights, reference) = (WeightFile::open(paths[0])?, WeightFile::open(paths[1])?, WeightFile::open(paths[2])?);
    let meta = |name: &str| reference.metadata().get(name).with_context(|| format!("the reference file does not say its {name}"));
    let (prompt, side): (&String, u32) = (meta("prompt")?, meta("side")?.parse()?);
    // (A reference written before the distilled model was run says no `passes`: it is a guided one.)
    let guided = reference.metadata().get("passes").is_none_or(|passes| passes == "2");
    let guidance: Option<f32> = if guided { Some(meta("guidance")?.parse()?) } else { None };
    let timesteps: Vec<f64> = reference.bytes("timesteps")?.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b)).collect();
    let (steps, img) = (timesteps.len() as u32 - 1, side * side);
    let noise = f32s(reference.bytes("noise")?);
    // The schedule is the engine's own; the reference's says whether it is the same.
    let schedule = Klein::schedule(steps, img);
    let drift = schedule.iter().zip(&timesteps).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    ensure!(drift < 1e-6, "the engine's timesteps differ from the reference's by {drift}");

    let whole = Instant::now();
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let how = guidance.map_or("without guidance".to_string(), |g| format!("at guidance {g}"));
    println!("\"{prompt}\", {steps} steps {how}, {} text + {img} image tokens", klein::TEXT);
    let prompts: &[&str] = if guided { &["", prompt] } else { &[prompt] };
    // The empty prompt's states first, then the prompt's: a guided step's two passes.
    let context = if their_states {
        reference.bytes("ctx")?.to_vec()
    } else {
        // (Freed at the end of this block: the transformer is loaded on a card without it.)
        let text = klein::TextEncoder::load(&gpu, &encoder, threads)?;
        let encoding = Instant::now();
        let context = text.states(prompts)?;
        println!(
            "text encoder: ready in {:.2} s (kernels {:.2} s, weights {:.2} s); {} prompts' states in {:.0} ms",
            text.loading.ready.as_secs_f64(),
            text.loading.compiling.as_secs_f64(),
            text.loading.weights.as_secs_f64(),
            prompts.len(),
            encoding.elapsed().as_secs_f64() * 1e3
        );
        context
    };
    // The card's memory, measured: what the engine's buffers take (and the most they took at once, staging
    // areas included), and what the driver counts for the whole process.
    let card = |when: &str| {
        let (now, most) = gpu.held();
        let driver = gpu.on_card().map_or(String::new(), |bytes| format!("; {} MB by the driver's count", bytes >> 20));
        println!("on the card {when}: {} MB in the engine's buffers (the most at once so far: {} MB){driver}", now >> 20, most >> 20);
    };
    card("with the text encoder freed");
    let transformer = klein::Transformer::load(&gpu, &weights, side, side, steps, guided, diffuse_models::flux2::Products::Bf16, threads)?;
    card("with the transformer loaded");
    let loading = transformer.loading;
    println!(
        "transformer: ready in {:.2} s (kernels {:.2} s, weights {:.2} s); {} MB of weights, {} MB written by a step",
        loading.ready.as_secs_f64(),
        loading.compiling.as_secs_f64(),
        loading.weights.as_secs_f64(),
        transformer.weights >> 20,
        transformer.written >> 20
    );
    let sampled = transformer.sample(&context, &noise, &schedule, guidance)?;
    let (took, on_card) = (sampled.took.as_secs_f64(), sampled.on_card.as_secs_f64());
    println!(
        "the sampling: {took:.2} s, {:.1} ms a step ({:.1} ms of it the kernels, at {:.0} TFLOPS)",
        took / steps as f64 * 1e3,
        on_card / steps as f64 * 1e3,
        sampled.flops / on_card / 1e12
    );
    println!("from the command's start to the final latents: {:.2} s", whole.elapsed().as_secs_f64());
    card("after the sampling");
    println!("the steps: {}", sampled.slow_steps());
    if let Some(counted) = sampled.held_changes() {
        println!("by the driver's count: {counted}");
    }
    // `--again`: the transformer stays on the card, and a second sampling is what a picture more costs. It must
    // be the first's, number for number.
    let mut same = true;
    if args.iter().any(|a| a == "--again") {
        let again = transformer.sample(&context, &noise, &schedule, guidance)?;
        same = again.latents == sampled.latents;
        println!("a second sampling, nothing loaded: {:.2} s, {}", again.took.as_secs_f64(), if same { "the same latents" } else { "OTHER LATENTS" });
    }

    let (latents, theirs, exact) = (&sampled.latents, Qwen3::numbers(reference.bytes("out")?), f32s(reference.bytes("exact")?));
    ensure!(latents.len() == exact.len() && theirs.len() == exact.len(), "the reference's latents are not the sampling's size");
    let size = (exact.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / exact.len() as f64).sqrt();
    let (us, them, between) = (apart(latents, &exact), apart(&theirs, &exact), apart(latents, &theirs));
    println!("the final latents, of rms {size:.4}, against the same sampling in f32:");
    println!("  diffuse-rs      error {us:.5}");
    println!("  PyTorch, bf16   error {them:.5}");
    println!("  diffuse-rs against PyTorch: {between:.5}");
    // Guidance multiplies what rounding to bf16 does to a pass, in both engines: right is no further from the
    // f32 sampling than the reference's own bf16 is (a quarter more allowed), not a fixed distance.
    println!("{}", if us.is_finite() && us <= 1.25 * them && same { "right" } else { "WRONG" });
    Ok(())
}
