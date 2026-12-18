//! ACE Music V1 Flash's audio decoder on the card against its makers' network ("ACE Music", https://acemusic.ai):
//! `cargo run --release -p diffuse-models --example ace_decode -- <decoder/weights.safetensors>
//! <reference.safetensors> [--threads 8] [--parts]`.
//!
//! The reference file is written by `scripts/reference/ace_decoder_ref.py`: latents, then the left and right spectra
//! and the stereo wave as the network computes them in f16 (as the makers' pipeline runs it on a GPU) and in f32.
//! Both sides are judged against f32, on the latents' first 128 frames (a chunk); with more, the whole song too,
//! decoded chunk by chunk (`--wav song.wav` writes it). Then the decoding is timed settled; `--parts` times each
//! run alone.
//! It loads the GPU fully for seconds: not for a machine whose GPU drives a display.

use anyhow::{Result, ensure};
use diffuse_models::ace_decoder::{self, AudioDecoder};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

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
    ensure!(paths.len() == 2, "give the decoder's weights, then the reference file");
    let (file, reference) = (WeightFile::open(paths[0])?, WeightFile::open(paths[1])?);
    let get = |name: &str| -> Result<Vec<f32>> { Ok(f32s(reference.bytes(name)?)) };
    let song = get("latents")?;
    let latents = song[..(AudioDecoder::CHUNK * AudioDecoder::LATENT) as usize].to_vec();
    let frames = AudioDecoder::CHUNK;

    // Opened first: the products' walks are written for this card as the plans are made.
    let gpu = Gpu::open()?;
    println!("{} (driver {}; uneven walks rolled: {})", gpu.caps.name, gpu.caps.driver, gpu.caps.rolled_walks);
    let decoder = AudioDecoder { frames };
    let begun = Instant::now();
    let loaded = gpu.load(decoder.plan())?;
    ace_decoder::weights(&gpu, &loaded, &decoder, &file)?;
    let flops: f64 = loaded.plan.calls.iter().map(|c| c.flops).sum();
    println!(
        "ACE Music V1 Flash's audio decoder, {frames} frames: ready in {:.2} s ({:.2} s compiling); {:.2} TFLOP",
        begun.elapsed().as_secs_f64(),
        loaded.compiling.as_secs_f64(),
        flops / 1e12
    );

    gpu.fill(&loaded, "latents", &AudioDecoder::given(&latents))?;
    let calls = 0..loaded.plan.calls.len();
    gpu.run_plan(&loaded, calls.clone(), 1)?;
    let spectra = decoder.spectra(&gpu.read(&loaded, "spectrum")?);
    // (The reference's spectra leave the Nyquist bin out: ours, 0, is left out to compare.)
    let (spec_frames, bins) = decoder.spectrum();
    let ours: Vec<f32> =
        spectra.iter().flat_map(|side| side.chunks(bins as usize + 1).flat_map(|f| f[..bins as usize].iter().flatten().copied())).collect();
    let (theirs, exact) = (get("spectrum.f16")?, get("spectrum.f32")?);
    ensure!(ours.len() == exact.len(), "{} numbers of spectrum here, {} in the reference", ours.len(), exact.len());

    let mut right = true;
    let mut judge = |part: &str, ours: &[f32], theirs: &[f32], exact: &[f32]| {
        let ((us, us_worst), (them, them_worst), (between, _)) = (apart(ours, exact), apart(theirs, exact), apart(ours, theirs));
        let size = rms(exact);
        let ok = us.is_finite() && us <= 1.5 * them.max(1e-6 * size);
        right &= ok;
        println!(
            "{part}, of rms {size:.4}, against f32: diffuse-rs {us:.6} (worst {us_worst:.4}), PyTorch f16 {them:.6} (worst {them_worst:.4}); apart {between:.6}{}",
            if ok { "" } else { "  <- WRONG" }
        );
    };
    judge("the spectra", &ours, &theirs, &exact);
    // Where the spectra's error is: by frame and by bin, the left side (`--where`).
    if args.iter().any(|a| a == "--where") {
        let (fr, bn) = (spec_frames as usize, bins as usize);
        let at = |f: usize, k: usize| (f * bn + k) * 2;
        let err = |fs: std::ops::Range<usize>, ks: std::ops::Range<usize>| {
            let (mut us, mut them, mut n) = (0.0f64, 0.0f64, 0usize);
            for f in fs {
                for k in ks.clone() {
                    for c in 0..2 {
                        let i = at(f, k) + c;
                        us += (ours[i] as f64 - exact[i] as f64).powi(2);
                        them += (theirs[i] as f64 - exact[i] as f64).powi(2);
                        n += 1;
                    }
                }
            }
            ((us / n as f64).sqrt(), (them / n as f64).sqrt())
        };
        for (label, fs) in [
            ("frames 0..4", 0..4),
            ("frames 4..16", 4..16),
            ("frames 16..496", 16..fr - 16),
            ("frames 496..508", fr - 16..fr - 4),
            ("last 4 frames", fr - 4..fr),
        ] {
            let (us, them) = err(fs, 0..bn);
            println!("  {label}: diffuse-rs {us:.5}, PyTorch {them:.5}");
        }
        for k0 in (0..bn).step_by(bn / 16) {
            let (us, them) = err(0..fr, k0..k0 + bn / 16);
            println!("  bins {k0}..{}: diffuse-rs {us:.5}, PyTorch {them:.5}", k0 + bn / 16);
        }
        for (label, ks) in [("bins 0..4", 0..4), ("last 4 bins", bn - 4..bn)] {
            let (us, them) = err(0..fr, ks);
            println!("  {label}: diffuse-rs {us:.5}, PyTorch {them:.5}");
        }
    }
    let length = frames as usize * AudioDecoder::SAMPLES;
    let begun = Instant::now();
    let waves = spectra.map(|side| ace_decoder::inverse_stft(&side, length, threads));
    let stft = begun.elapsed();
    let stereo: Vec<f32> = (0..length).flat_map(|i| [waves[0][i], waves[1][i]]).collect();
    judge("the wave", &stereo, &get("wave.f16")?, &get("wave.f32")?);
    // The whole song, chunk by chunk.
    if reference.get("song.f16").is_some() {
        let songs = ace_decoder::SongDecoder::load(&gpu, &file, threads)?;
        let begun = Instant::now();
        let decoded = songs.decode(&song)?;
        let took = begun.elapsed();
        judge("the song", &decoded.samples, &get("song.f16")?, &get("song.f32")?);
        let seconds = decoded.samples.len() as f64 / 2.0 / 48_000.0;
        println!(
            "the song, {seconds:.1} s in {} chunks: {:.1} ms ({:.1} on the card, {:.1} of inverse STFT)",
            decoded.chunks,
            took.as_secs_f64() * 1e3,
            decoded.on_card.as_secs_f64() * 1e3,
            decoded.stft.as_secs_f64() * 1e3
        );
        if let Some(path) = args.iter().position(|a| a == "--wav").and_then(|i| args.get(i + 1)) {
            std::fs::write(path, ace_decoder::wav(&decoded.samples))?;
        }
    }
    println!("{}", if right { "right" } else { "WRONG" });
    println!("the inverse STFT of {spec_frames} frames, two sides, on {threads} threads: {:.1} ms", stft.as_secs_f64() * 1e3);

    // Settled: 2 s of runs, then the median of five.
    let begun = Instant::now();
    while begun.elapsed().as_secs_f64() < 2.0 {
        gpu.run_plan(&loaded, calls.clone(), 1)?;
    }
    let mut times: Vec<f64> = (0..5).map(|_| gpu.run_plan(&loaded, calls.clone(), 1).map(|d| d.as_secs_f64() * 1e3)).collect::<Result<_>>()?;
    times.sort_by(f64::total_cmp);
    println!("the network, settled: {:.1} ms on the card ({:.0} TFLOPS)", times[2], flops / (times[2] * 1e-3) / 1e12);
    let begun = Instant::now();
    gpu.fill(&loaded, "latents", &AudioDecoder::given(&latents))?;
    gpu.run_plan(&loaded, calls.clone(), 1)?;
    let spectra = decoder.spectra(&gpu.read(&loaded, "spectrum")?);
    let _ = spectra.map(|side| ace_decoder::inverse_stft(&side, length, threads));
    println!("a chunk from latents to the wave: {:.1} ms", begun.elapsed().as_secs_f64() * 1e3);

    if args.iter().any(|a| a == "--parts") {
        let mut sums: Vec<(String, f64, f64, u32)> = Vec::new();
        for i in calls {
            let call = &loaded.plan.calls[i];
            let mut least = f64::MAX;
            for _ in 0..3 {
                least = least.min(gpu.run_plan(&loaded, i..i + 1, 3)?.as_secs_f64() * 1e3 / 3.0);
            }
            let key = call.label.split(": ").nth(1).unwrap_or(&call.label).split(',').next().unwrap_or("").to_string();
            let key = format!("{key} {:?}", call.groups);
            match sums.iter_mut().find(|s| s.0 == key) {
                Some(sum) => (sum.1, sum.2, sum.3) = (sum.1 + least, sum.2 + call.flops, sum.3 + 1),
                None => sums.push((key, least, call.flops, 1)),
            }
        }
        sums.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("runs alone, {:.1} ms in all:", sums.iter().map(|s| s.1).sum::<f64>());
        for (key, ms, flops, runs) in sums.iter().filter(|s| s.1 >= 0.5) {
            println!("  {ms:>8.2} ms {:>4.0} TFLOPS {runs:>3} runs  {key}", flops / (ms * 1e-3) / 1e12);
        }
    }
    Ok(())
}
