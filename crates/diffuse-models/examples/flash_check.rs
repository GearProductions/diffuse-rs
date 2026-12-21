//! Kandinsky ImageSR 2.0 Flash on the card against its makers' pipeline, over a whole picture:
//! `cargo run --release -p diffuse-models --example flash_check -- <transformer.safetensors> <vae.safetensors>
//! <reference.safetensors> [--parts]`, the reference written by `scripts/reference/ksr_ref.py flash`. The latents, the
//! velocity from the reference's latents and the result, each no further from the reference in f32 than its bf16 run by
//! much. `--parts` also times each kind of the transformer's calls alone.

use anyhow::{Context, Result, ensure};
use diffuse_models::kandinsky_flash::Upscaler;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::collections::BTreeMap;

fn apart(a: &[f32], b: &[f32]) -> f64 {
    let (d, s) = a.iter().zip(b).fold((0f64, 0f64), |(d, s), (x, y)| (d + (*x as f64 - *y as f64).powi(2), s + (*y as f64).powi(2)));
    (d / s.max(1e-30)).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(args.len() >= 3, "give the transformer's file, the autoencoder's, then the reference");
    let (model, vae, reference) = (WeightFile::open(&args[0])?, WeightFile::open(&args[1])?, WeightFile::open(&args[2])?);
    let meta = |name: &str| reference.metadata().get(name).with_context(|| format!("the reference does not say its {name}"));
    let (factor, t): (u32, f32) = (meta("factor")?.parse()?, meta("t")?.parse()?);
    let get = |name: &str| -> Result<Vec<f32>> { Ok(reference.bytes(name)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()) };
    let shape = &reference.get("low").context("no picture")?.shape;
    let (height, width) = (shape[0] as u32, shape[1] as u32);
    let low = reference.bytes("low")?;

    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let up = Upscaler::load(&gpu, &model, &vae, t, (width * factor, height * factor), 8)?;
    println!(
        "Flash, {width} x {height} x{factor}: {} MB of weights, {} MB written; ready in {:.2} s; scores under {:.1}",
        up.weights >> 20,
        up.written >> 20,
        up.loading.ready.as_secs_f64(),
        up.bound
    );
    let mut right = true;
    let mut judge = |part: &str, ours: &[f32], name: &str| -> Result<()> {
        let (theirs, exact) = (get(&format!("{name}.bf16"))?, get(&format!("{name}.exact"))?);
        ensure!(ours.len() == exact.len(), "{part}: {} numbers for {}", ours.len(), exact.len());
        let (us, them) = (apart(ours, &exact), apart(&theirs, &exact));
        right &= us.is_finite() && us <= 1.25 * them;
        println!("{part}\n  diffuse-rs      error {us:.5}\n  PyTorch, bf16   error {them:.5}");
        Ok(())
    };
    let latents = get("latents.bf16")?;
    let (velocity, _) = up.predict(&latents)?;
    judge("the velocity", &velocity, "velocity")?;
    let made = up.upscale(low, width, height, factor)?;
    let (n, numbers) = ((made.width * made.height) as usize, made.rgb);
    // (The result is in bytes, truncated: half a level is given back.)
    let planes: Vec<f32> = (0..3 * n).map(|i| (numbers[(i % n) * 3 + i / n] as f32 + 0.5) / 255.0).collect();
    judge("the picture", &planes, "picture")?;
    println!("{}", if right { "right" } else { "WRONG" });

    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    let mut runs = (0..7).map(|_| up.upscale(low, width, height, factor)).collect::<Result<Vec<_>>>()?;
    runs.sort_by_key(|r| r.took);
    let (all, card) = (runs[3].took, runs[3].on_card);
    println!(
        "a picture, settled: {:.1} ms (on the card: encoder {:.1} ms, transformer {:.1} ms at {:.0} TFLOPS, decoder {:.1} ms)",
        ms(all),
        ms(card.encoder),
        ms(card.transformer),
        up.flops / card.transformer.as_secs_f64() / 1e12,
        ms(card.decoder)
    );
    if args.iter().any(|a| a == "--parts") {
        let wall = |what: &str, f: &dyn Fn() -> Result<std::time::Duration>| -> Result<()> {
            f()?;
            let begun = std::time::Instant::now();
            let card = f()?;
            println!("  {what}: {:.1} ms, {:.1} of it on the card", ms(begun.elapsed()), ms(card));
            Ok(())
        };
        let [h, w] = up.padded();
        let (grey, latents) = (vec![0.5f32; (3 * h * w) as usize], get("latents.bf16")?);
        wall("the encoder", &|| Ok(up.encode(&grey)?.1))?;
        wall("the transformer", &|| Ok(up.predict(&latents)?.1))?;
        wall("the decoder", &|| Ok(up.decode(&latents)?.1))?;
        let loaded = up.transformer();
        let mut kinds: BTreeMap<String, f64> = BTreeMap::new();
        for (i, call) in loaded.plan.calls.iter().enumerate() {
            let least = (0..3).map(|_| gpu.run_plan(loaded, i..i + 1, 4).map(|d| ms(d) / 4.0)).collect::<Result<Vec<_>>>()?;
            let kind = call.label.split_once(": ").map_or(call.label.as_str(), |(_, kind)| kind);
            *kinds.entry(kind.to_string()).or_default() += least.into_iter().fold(f64::MAX, f64::min);
        }
        let mut kinds: Vec<_> = kinds.into_iter().collect();
        kinds.sort_by(|a, b| b.1.total_cmp(&a.1));
        kinds.iter().for_each(|(kind, took)| println!("  {took:8.2} ms  {kind}"));
    }
    Ok(())
}
