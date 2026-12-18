//! Kandinsky ImageSR 2.0 on the card against its makers' pipeline, a tile at a time and part by part:
//! `cargo run --release -p diffuse-models --example ksr_tile -- <transformer.safetensors> <vae.safetensors>
//! <reference.safetensors> [--threads 8]`.
//!
//! The reference file is written by `scripts/reference/ksr_ref.py tile`: a picture's first tile as the pipeline
//! enlarges it, then each part's result in bf16 as the pipeline computes it and in f32. Each part here starts from
//! the bf16 path's input to it (so that one part's error is not another's), then the whole tile from the pixels.
//! It holds 9 GB of the card's memory: not for a machine whose GPU drives a display.

use anyhow::{Context, Result, ensure};
use diffuse_models::kandinsky_sr::{KandinskySr, bicubic};
use diffuse_models::kandinsky_sr_pipeline::Upscaler;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// The root mean square of `a - b`, and the largest difference.
fn apart(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut sq, mut worst) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (*x as f64 - *y as f64).abs();
        sq += d * d;
        worst = worst.max(d);
    }
    ((sq / a.len() as f64).sqrt(), worst)
}

fn rms(a: &[f32]) -> f64 {
    (a.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let threads = args.iter().position(|a| a == "--threads").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(8usize);
    let paths: Vec<&String> = args.iter().skip(1).filter(|a| a.ends_with(".safetensors")).collect();
    ensure!(paths.len() == 3, "give the transformer's file, the autoencoder's, then the reference file");
    let (model, vae, reference) = (WeightFile::open(paths[0])?, WeightFile::open(paths[1])?, WeightFile::open(paths[2])?);
    let meta = |name: &str| -> Result<String> {
        Ok(reference.metadata().get(name).with_context(|| format!("the reference does not say its {name}"))?.clone())
    };
    let (factor, t): (u32, f32) = (meta("factor")?.parse()?, meta("t")?.parse()?);
    let get = |name: &str| -> Result<Vec<f32>> { Ok(f32s(reference.bytes(name)?)) };

    // Opened first: the products' walks are written for this card as the plans are made (`Gpu::rolled_walks`).
    let gpu = Gpu::open()?;
    println!("{} (driver {}; uneven walks rolled: {})", gpu.caps.name, gpu.caps.driver, gpu.caps.rolled_walks);
    let up = Upscaler::load(&gpu, &model, &vae, t, threads)?;
    println!(
        "Kandinsky ImageSR 2.0 at x{factor}, t = {t}: {} MB of weights, {} MB written; ready in {:.2} s ({:.2} s compiling, {:.2} s weights)",
        up.weights >> 20,
        up.written >> 20,
        up.loading.ready.as_secs_f64(),
        up.loading.compiling.as_secs_f64(),
        up.loading.weights.as_secs_f64()
    );
    println!("the attentions' scores are under {:.1}", up.bound);

    // The enlargement, on the CPU.
    let lq = KandinskySr::TILE / factor;
    let pixels = get("pixels")?;
    if factor != 1 {
        let ours: Vec<f32> = bicubic(&get("low")?, lq, lq, KandinskySr::TILE, KandinskySr::TILE).iter().map(|v| v.clamp(0.0, 1.0)).collect();
        let (_, worst) = apart(&ours, &pixels);
        println!("bicubic {lq} to 1024: at most {worst:.2e} from PyTorch's");
    }

    let mut right = true;
    let mut judge = |part: &str, ours: &[f32], theirs: &[f32], exact: &[f32]| {
        let ((us, us_worst), (them, them_worst), (between, _)) = (apart(ours, exact), apart(theirs, exact), apart(ours, theirs));
        let size = rms(exact);
        // (A part is judged against PyTorch's own error: its bf16 encoder's mean is 14 % off f32. The tile, the
        // result, must also be close to f32 itself.)
        let ok = us.is_finite() && us <= 1.5 * them.max(1e-6) && (!part.contains("whole") || us < 0.05 * size.max(1e-3));
        right &= ok;
        println!(
            "{part}, of rms {size:.4}, against f32: diffuse-rs {us:.5} (worst {us_worst:.4}), PyTorch bf16 {them:.5} (worst {them_worst:.4}); apart {between:.5}{}",
            if ok { "" } else { "  <- WRONG" }
        );
    };
    let (mean, encoder) = up.encode(&pixels)?;
    judge("the encoder's mean", &mean, &get("mean.bf16")?, &get("mean.exact")?);
    let (velocity, transformer) = up.predict(&get("latents")?)?;
    judge("the velocity", &velocity, &get("velocity.bf16")?, &get("velocity.exact")?);
    let (decoded, decoder) = up.decode(&get("corrected")?)?;
    judge("the decoded tile", &decoded, &get("decoded.bf16")?, &get("decoded.exact")?);
    let (tile, _) = up.tile(&pixels)?;
    judge("the whole tile", &tile, &get("tile.bf16")?, &get("tile.exact")?);
    println!("{}", if right { "right" } else { "WRONG" });
    println!(
        "first runs on the card: encoder {:.1} ms, transformer {:.1} ms, decoder {:.1} ms",
        encoder.as_secs_f64() * 1e3,
        transformer.as_secs_f64() * 1e3,
        decoder.as_secs_f64() * 1e3
    );

    // Settled: the median of five tiles after two seconds of the same work.
    let start = std::time::Instant::now();
    while start.elapsed().as_secs_f64() < 2.0 {
        up.tile(&pixels)?;
    }
    let mut runs = (0..5)
        .map(|_| {
            let begun = std::time::Instant::now();
            let (_, parts) = up.tile(&pixels)?;
            Ok((begun.elapsed().as_secs_f64() * 1e3, parts))
        })
        .collect::<Result<Vec<_>>>()?;
    runs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (all, parts) = runs[2];
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    println!(
        "a tile, settled: {all:.1} ms (on the card: encoder {:.1} ms, transformer {:.1} ms at {:.0} TFLOPS, decoder {:.1} ms; the rest on the CPU)",
        ms(parts.encoder),
        ms(parts.transformer),
        up.flops / parts.transformer.as_secs_f64() / 1e12,
        ms(parts.decoder)
    );

    // Each part's whole time (filling, running, reading) against its time on the card.
    let wall = |f: &dyn Fn() -> Result<std::time::Duration>| -> Result<(f64, f64)> {
        let begun = std::time::Instant::now();
        let card = f()?;
        Ok((begun.elapsed().as_secs_f64() * 1e3, card.as_secs_f64() * 1e3))
    };
    let (latents, corrected) = (get("latents")?, get("corrected")?);
    for (name, (all, card)) in [
        ("encoder", wall(&|| Ok(up.encode(&pixels)?.1))?),
        ("transformer", wall(&|| Ok(up.predict(&latents)?.1))?),
        ("decoder", wall(&|| Ok(up.decode(&corrected)?.1))?),
    ] {
        println!("the {name}: {all:.1} ms in all, {card:.1} ms of it on the card");
    }

    // `--parts`: every run alone (the least of three), summed over the runs of the same kernel at the same size.
    if args.iter().any(|a| a == "--parts") {
        for (part, loaded) in ["encoder", "transformer", "decoder"].iter().zip(up.plans()) {
            let mut sums: Vec<(String, f64, f64, u32)> = Vec::new();
            for i in 0..loaded.plan.calls.len() {
                let call = &loaded.plan.calls[i];
                let mut least = f64::MAX;
                for _ in 0..3 {
                    least = least.min(gpu.run_plan(loaded, i..i + 1, 3)?.as_secs_f64() * 1e3 / 3.0);
                }
                let name: String = call.label.chars().filter(|c| !c.is_ascii_digit()).collect();
                let name = name.rsplit(": ").next().unwrap_or(&name).to_string();
                let key = format!("{name} {:?}", call.groups);
                match sums.iter_mut().find(|s| s.0 == key) {
                    Some(sum) => (sum.1, sum.2, sum.3) = (sum.1 + least, sum.2 + call.flops, sum.3 + 1),
                    None => sums.push((key, least, call.flops, 1)),
                }
            }
            sums.sort_by(|a, b| b.1.total_cmp(&a.1));
            println!("the {part}'s runs alone, {:.1} ms in all:", sums.iter().map(|s| s.1).sum::<f64>());
            for (key, ms, flops, runs) in sums.iter().filter(|s| s.1 >= 2.0) {
                println!("  {ms:>8.2} ms {:>4.0} TFLOPS {runs:>3} runs  {key}", flops / (ms * 1e-3) / 1e12);
            }
        }
    }
    Ok(())
}
