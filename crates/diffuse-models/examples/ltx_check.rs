//! LTX-2.5 on the card against its makers' code (`scripts/reference/ltx_ref.py`), part by part:
//!
//! `cargo run --release -p diffuse-models --example ltx_check -- states <text encoder .safetensors> <states.safetensors> [prompt file]`
//!     Gemma's 49 states of the reference's prompt ids against the reference's; with the prompt, whether this
//!     engine's tokenizer gives the reference's ids
//! `... -- prompt <text encoder> <transformer .safetensors> <states.safetensors>`
//!     the features and connectors on the reference's states, then on this engine's own, against the reference's
//!     context
//! `... -- pass <transformer> <video.safetensors> <step> [--group 128]`
//!     one pass of the transformer on the latents the reference gave it at that step (`ltx_ref.py video`), its
//!     prediction against the reference's; in 8 bits with a scale for each `group` numbers (0: bf16, which needs
//!     a card of 48 GB)
//! `... -- decoder-size <video vae> <video.safetensors> <frames> <rows> <cols>`,
//! `... -- upsampler-size <upscaler> <video vae> <video.safetensors> <frames> <rows> <cols>`
//!     the video decoder or the upsampler at a size (in latent cells) against itself on fewer rows, frame by frame:
//!     a size that goes wrong only when large shows here
//!
//! `... -- iclora <transformer> <lora .safetensors> <iclora.safetensors> <step> [--bare] [--context <file>]`
//!     one pass with an IC-LoRA and its guide's tokens (`ltx_ref.py iclora`: one stage at 768 x 512, 49 frames) on
//!     the latents the reference gave it at that step, its prediction of the video's tokens against the reference's;
//!     with `--bare`, the model without the LoRA and the guide, to show how far they move it
//! `... -- images <transformer> <video vae> <images.safetensors> <step>`
//!     the pictures of `ltx_ref.py images` as this engine scales and encodes them, their tokens' places and masks,
//!     and one pass with them on the latents the reference gave it at that step, each against the reference's
//! `... -- given <transformer> <reference.safetensors> <step> [--from S --to S] [--keep video|sound]`
//!     a retake (`ltx_ref.py retake`) or a sound without a video (`ltx_ref.py sound`): the tokens' places and masks as
//!     this engine lays them, and one pass on the latents the reference gave it at that step, against the reference's
//! `... -- dfr <transformer> <spatial upscaler> <temporal upscaler> <video vae> <detailing LoRA> <dfr.safetensors>`
//!     DFR's stages (`ltx_ref.py dfr`, 768 x 512, 49 frames, one round) walked over the reference's results: each
//!     stage's tokens, places, masks and marks as this engine lays them, the upscalers, and two passes a stage on the
//!     latents the reference gave them, against the reference's
//! `... -- progress <text encoder> <transformer> <spatial upscaler> <video vae> <audio vae>`
//!     a small clip made whole with its progress watched, stopped by the watcher after a step, stopped from another
//!     thread within a pass and within a load, then made again: the reports are whole, the card's memory is freed
//!     each time and the last clip is the first
//! `... -- floats <text encoder> <transformer> <spatial upscaler> <video vae> <audio vae> <IC-LoRA>`
//!     a small clip of a guide given as bytes, and of the same guide as floats, its frames floats: the same clip
//! `... -- listen <audio vae> <listen.safetensors>`
//!     a sound resampled, its spectrogram and its latent tokens, against `ltx_ref.py listen`'s
//! `... -- encode <video vae> <frames .rgb> <frames> <height> <width> <encode.safetensors>`
//!     the video encoder on raw frames (`ltx_ref.py encode`'s) against the reference's encodes in float32 and bf16
//! `... -- hdr-encode <video vae> <frames .rgb> <frames> <height> <width> <hdr.safetensors>`
//!     the source of `ltx_ref.py hdr` (its raw frames at its size) in ACEScct through the encoder, against the
//!     reference's tokens of it (the last half of its first step's video)
//! `... -- hdr-run <transformer> <video vae> <lora> <scene embedding> <frames .rgb> <frames> <height> <width> <hdr.safetensors> [--seed 10]`
//!     the whole HDR pipeline (`ltx_pipeline::make_hdr`, no seam keyframes) on that source, its ACEScct frames
//!     against the reference's: apart in codes and in stops of light, frame by frame
//!
//! The text encoder holds 22 GB of the card's memory and loads it for seconds: not for a machine whose GPU drives a
//! display.

use anyhow::{Context as _, Result, bail, ensure};
use diffuse_models::flux2::from_bf16;
use diffuse_models::gemma4::Gemma4;
use diffuse_models::ltx_pipeline::{
    Context, Decoder, Encoder, Guidance, LoraWeights, Prompt, SoundDecoder, Still, TextEncoder, Transformer, Upsampler, denoised, denoised_by,
    guided, tokenizer,
};
use diffuse_models::ltx_tokens::{Scene, Tokens};
use diffuse_models::ltx_transformer::{Lora, Pass, Transformer as Layout};
use diffuse_models::ltx_video::{VideoDecoder, VideoEncoder};
use diffuse_models::progress::{Cancelled, Progress, Stage, Watch};
use diffuse_models::tiles::Grid;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect()
}

/// Says how far bf16 numbers are from the reference's.
fn compare(label: &str, ours: &[u8], want: &[u8]) {
    near(label, &bf16s(ours), &bf16s(want));
}

/// The same of numbers.
fn near(label: &str, o: &[f32], w: &[f32]) {
    let same = o.iter().zip(w).filter(|(a, b)| a == b).count();
    let (d, worst) = apart(o, w);
    println!("  {label}: {:.4} of rms apart (worst {worst:.3}), {:.1} % the same", d / rms(w), 100.0 * same as f64 / w.len() as f64);
}

/// Whether a scene's tokens, in one tile, are at the places and masks that the reference gave its own at a step.
fn same_tokens(scene: &Scene, reference: &WeightFile, step: usize) -> Result<()> {
    let floats =
        |name: String| -> Result<Vec<f32>> { Ok(reference.bytes(&name)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()) };
    let (mask, places) = (floats(format!("step.{step}.mask"))?, floats(format!("step.{step}.positions"))?);
    let n = scene.video.len();
    ensure!(mask.len() == n && places.len() == 6 * n, "{n} tokens here, {} in the reference", mask.len());
    let masks = scene.video.mask.iter().zip(&mask).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    // (Their places are axes x tokens x (start, end); ours each token's middle, a share of the largest.)
    let theirs = |a: usize, t: usize| (places[(a * n + t) * 2] + places[(a * n + t) * 2 + 1]) / 2.0 / [20.0, 2048.0, 2048.0][a];
    let ours = &scene.windows[0].places;
    let far = (0..n).flat_map(|t| (0..3).map(move |a| (t, a))).map(|(t, a)| (ours[t][a] - theirs(a, t)).abs()).fold(0f32, f32::max);
    println!("{n} tokens: masks {masks:.1e} apart at most, places {far:.1e}");
    ensure!(masks < 1e-3 && far < 1e-6, "the tokens are not the reference's");
    Ok(())
}

/// Whether tokens are at the places and masks of the reference's `prefix` (`step.0.video`).
fn same_places(label: &str, tokens: &Tokens, reference: &WeightFile, prefix: &str) -> Result<()> {
    let floats = |name: &str| -> Result<Vec<f32>> {
        Ok(reference.bytes(&format!("{prefix}.{name}"))?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    };
    let (mask, places, n) = (floats("mask")?, floats("positions")?, tokens.len());
    let axes = places.len() / (2 * n);
    ensure!(mask.len() == n && places.len() == 2 * axes * n, "{n} tokens here, {} in the reference", mask.len());
    let masks = tokens.mask.iter().zip(&mask).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let theirs = |a: usize, t: usize| (places[(a * n + t) * 2] + places[(a * n + t) * 2 + 1]) / 2.0 / [20.0, 2048.0, 2048.0][a];
    let ours = &tokens.windows(&Grid::whole(tokens.grid))[0].places;
    let far = (0..n).flat_map(|t| (0..axes).map(move |a| (t, a))).map(|(t, a)| (ours[t][a] - theirs(a, t)).abs()).fold(0f32, f32::max);
    let made = mask.iter().filter(|m| **m > 0.0).count();
    println!("{label}: {n} tokens, {made} made; masks {masks:.1e} apart at most, places {far:.1e}");
    ensure!(masks < 1e-3 && far < 1e-6, "the tokens are not the reference's");
    Ok(())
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

fn ids_of(reference: &WeightFile) -> Result<Vec<u32>> {
    Ok(reference.bytes("ids")?.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b) as u32).collect())
}

/// The five files of a clip, in the order `ltx_pipeline::make` takes them.
fn five(paths: &[String]) -> Result<[WeightFile; 5]> {
    paths.iter().map(WeightFile::open).collect::<Result<Vec<_>>>()?.try_into().ok().context("five files")
}

/// A small clip, 384 x 256, 25 frames.
fn small() -> diffuse_models::ltx_pipeline::Request {
    diffuse_models::ltx_pipeline::Request {
        prompt: "A red fox trots over fresh snow, its steps crunching.".into(),
        width: 384,
        height: 256,
        frames: 25,
        fps: 24.0,
        seed: 1,
        group: Layout::GROUP,
        tiling: Default::default(),
        guide: None,
        images: Vec::new(),
        one_stage: false,
        chunk: 0,
        carry: 25,
        before: None,
        retake: None,
        heard: None,
        dev: None,
        diffusion: None,
        sparse: None,
    }
}

/// `floats` (see the top).
fn floats(paths: &[String]) -> Result<()> {
    use diffuse_models::ltx_pipeline::{Frames, Guide, Request, make, make_floats};
    let (files, lora) = (five(&paths[..5])?, paths.get(5).context("an IC-LoRA")?);
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let smaller = LoraWeights::open(lora.as_ref(), 1.0)?.smaller;
    let clip = small();
    let (width, height) = (clip.width / smaller, clip.height / smaller);
    // (A pattern that moves.)
    let bytes: Vec<u8> = (0..clip.frames)
        .flat_map(|t| (0..height).flat_map(move |y| (0..width).flat_map(move |x| [2 * x + 4 * t, 2 * y, 5 * (x / 16 + y / 16) * 8].map(|v| v as u8))))
        .collect();
    let request = |frames: Frames| -> Result<Request> {
        Ok(Request {
            one_stage: true,
            guide: Some(Guide { lora: LoraWeights::open(lora.as_ref(), 1.0)?, frames, half: None, strength: 1.0 }),
            ..small()
        })
    };
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let codes: Vec<f32> = bytes.iter().map(|&b| b as f32 / 255.0).collect();
    let whole = make(&gpu, &files, &request(bytes.into())?, threads, &mut Watch::none())?;
    let mut seen = vec![f32::NAN; whole.frames.len()];
    let per = (whole.width * whole.height * 3) as usize;
    let clip = make_floats(&gpu, &files, &request(Frames::Floats(codes))?, threads, &mut Watch::none(), &mut |t, values| {
        seen[t * per..][..per].copy_from_slice(values);
        Ok(())
    })?;
    ensure!(clip.frames.is_empty() && clip.sound == whole.sound, "the sound alone comes back, the same");
    let apart = |(byte, value): (&u8, &f32)| (*byte as f32 / 255.0 - value).abs();
    let worst = whole.frames.iter().zip(&seen).map(apart).fold(0.0, |a: f32, b| if b.is_nan() { f32::INFINITY } else { a.max(b) });
    println!("the frames as floats against the bytes: {:.4} of 255 apart at worst", 255.0 * worst);
    // (Half a byte, and the bf16 rounding the bytes go through.)
    ensure!(worst < 1.6 / 255.0, "other frames as floats");
    let finer = seen.iter().filter(|v| (*v * 255.0 - (*v * 255.0).round()).abs() > 0.01).count();
    println!("{:.1} % of them between two bytes", 100.0 * finer as f64 / seen.len() as f64);
    Ok(())
}

/// `progress` (see the top).
fn progress(paths: &[String]) -> Result<()> {
    use diffuse_models::ltx_pipeline::make_with_steps;
    let (files, request) = (five(paths)?, small());
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let before = gpu.held().0;
    let run =
        |tell: &mut dyn FnMut(Progress) -> ControlFlow<()>| make_with_steps(&gpu, &files, &request, threads, [8, 3], &mut Watch::progress(tell));
    // (After a stop: the error says so, and how much of the card's memory is still held.)
    let stopped = |what: &str, made: Result<diffuse_models::ltx_pipeline::Clip>, late: Duration| -> Result<()> {
        let error = made.err().context("a clip, though it was stopped")?;
        ensure!(error.is::<Cancelled>(), "stopped {what}, another error: {error:#}");
        let left = gpu.held().0 - before;
        println!("stopped {what}: ended {:.0} ms later, {left} bytes still held", late.as_secs_f64() * 1e3);
        ensure!(left == 0, "the card's memory is not freed");
        Ok(())
    };

    let mut told = Vec::new();
    let start = Instant::now();
    let whole = run(&mut |p| {
        told.push(p);
        ControlFlow::Continue(())
    })?;
    println!("the clip made in {:.1} s, {} reports", start.elapsed().as_secs_f64(), told.len());
    let mut stages: Vec<(Stage, Vec<u32>, u32)> = Vec::new();
    for p in told {
        match stages.last_mut() {
            Some((stage, done, _)) if *stage == p.stage => done.push(p.done),
            _ => stages.push((p.stage, vec![p.done], p.total)),
        }
    }
    let names: Vec<Stage> = stages.iter().map(|s| s.0).collect();
    ensure!(names == [Stage::EncodeText, Stage::Load, Stage::Sample, Stage::Decode], "the stages told: {names:?}");
    for (stage, done, total) in &stages {
        ensure!(done.iter().copied().eq(0..=*total), "{stage:?} told {done:?} of {total}");
    }
    println!("every stage told whole: {}", stages.iter().map(|(s, _, n)| format!("{s:?} {n}")).collect::<Vec<_>>().join(", "));

    let mut asked = Instant::now();
    let made = run(&mut |p| {
        if (p.stage, p.done) == (Stage::Sample, 3) {
            asked = Instant::now();
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    });
    stopped("by the watcher after step 3", made, asked.elapsed())?;

    // From another thread, a while after a report: the work after it is under way.
    for (what, stage, wait) in [("within the load", Stage::Load, 300), ("within a pass", Stage::Sample, 20)] {
        let (asked, stop) = (std::sync::Arc::new(std::sync::Mutex::new(None)), gpu.stop.clone());
        let made = run(&mut |p| {
            if (p.stage, p.done) == (stage, 0) {
                let (asked, stop) = (asked.clone(), stop.clone());
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(wait));
                    *asked.lock().expect("one thread") = Some(Instant::now());
                    stop.stop();
                });
            }
            ControlFlow::Continue(())
        });
        let late = asked.lock().expect("one thread").context("nobody stopped it")?.elapsed();
        stopped(what, made, late)?;
        gpu.stop.again();
    }

    let again = run(&mut |_| ControlFlow::Continue(()))?;
    ensure!(again.frames == whole.frames && again.sound == whole.sound, "another clip after the stops");
    println!("the clip made again: the same");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(
        args.len() >= 3,
        "states <text encoder> <reference.safetensors> [prompt file] | prompt <text encoder> <transformer> <reference.safetensors>"
    );
    let threads = 8;
    match args[0].as_str() {
        "states" => {
            let (file, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?);
            let theirs = ids_of(&reference)?;
            println!("{} prompt tokens", theirs.len());
            if let Some(path) = args.get(3) {
                let prompt = std::fs::read_to_string(path)?;
                let mine = Gemma4::ids(&tokenizer(&file)?, &prompt);
                println!(
                    "the tokenizer: {}",
                    if mine == theirs { "the same ids".to_string() } else { format!("OTHER ids: {mine:?} against {theirs:?}") }
                );
            }
            let gpu = Gpu::open()?;
            println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
            let encoder = TextEncoder::load(&gpu, &file, theirs.len() as u32, threads)?;
            let (layers, bytes) = encoder.streamed();
            println!(
                "the encoder ready in {:.2} s (weights {:.2} s; {layers} layers of {:.2} GB streamed from the machine's memory)",
                encoder.loading.ready.as_secs_f64(),
                encoder.loading.weights.as_secs_f64(),
                bytes as f64 / 1e9
            );
            let start = Instant::now();
            let states = encoder.states(&theirs)?;
            let first = start.elapsed();
            let start = Instant::now();
            for _ in 0..3 {
                encoder.states(&theirs)?;
            }
            println!(
                "the prompt read in {:.0} ms the first time, {:.0} ms after",
                first.as_secs_f64() * 1e3,
                start.elapsed().as_secs_f64() * 1e3 / 3.0
            );
            let (ours, want) = (bf16s(&states), bf16s(reference.bytes("states")?));
            ensure!(ours.len() == want.len(), "{} numbers here, {} in the reference", ours.len(), want.len());
            let (states_n, width) = (Gemma4::STATES as usize, Gemma4::WIDTH as usize);
            let tokens = ours.len() / (states_n * width);
            for n in 0..states_n {
                let pick = |all: &[f32]| -> Vec<f32> { (0..tokens).flat_map(|t| all[(t * states_n + n) * width..][..width].to_vec()).collect() };
                let (a, b) = (pick(&ours), pick(&want));
                let (d, worst) = apart(&a, &b);
                println!("state {n:2} (rms {:9.3}): {:.5} apart ({:.4} of rms), worst {:.3}", rms(&b), d, d / rms(&b), worst);
            }
        }
        "prompt" => {
            let files = vec![WeightFile::open(&args[1])?, WeightFile::open(&args[2])?];
            let reference = WeightFile::open(args.get(3).map(String::as_str).unwrap_or_default())?;
            let theirs = ids_of(&reference)?;
            let gpu = Gpu::open()?;
            println!("{} (driver {}); {} prompt tokens", gpu.caps.name, gpu.caps.driver, theirs.len());
            // This engine's states first, the text encoder freed before the connectors load.
            let ours = {
                let encoder = TextEncoder::load(&gpu, &files[0], theirs.len() as u32, threads)?;
                encoder.states(&theirs)?
            };
            let prompt = Prompt::load(&gpu, &files, theirs.len() as u32, threads)?;
            println!("the connectors ready in {:.2} s (weights {:.2} s)", prompt.loading.ready.as_secs_f64(), prompt.loading.weights.as_secs_f64());
            let (want_video, want_audio) = (bf16s(reference.bytes("video")?), bf16s(reference.bytes("audio")?));
            for (label, states) in [("the reference's states", reference.bytes("states")?.to_vec()), ("this engine's states", ours)] {
                let start = Instant::now();
                let context = prompt.context(&states)?;
                let took = start.elapsed();
                let (video, audio) = (bf16s(&context.video), bf16s(&context.audio));
                let ((v, vw), (a, aw)) = (apart(&video, &want_video), apart(&audio, &want_audio));
                println!(
                    "from {label} ({:.0} ms): video (rms {:.3}) {v:.5} apart ({:.4} of rms, worst {vw:.3}); audio (rms {:.3}) {a:.5} apart ({:.4} of rms, worst {aw:.3})",
                    took.as_secs_f64() * 1e3,
                    rms(&want_video),
                    v / rms(&want_video),
                    rms(&want_audio),
                    a / rms(&want_audio)
                );
                // The prompt's rows alone, where the registers do not dilute the difference.
                let n = theirs.len();
                let (vp, ap) = (apart(&video[..n * 4096], &want_video[..n * 4096]).0, apart(&audio[..n * 2048], &want_audio[..n * 2048]).0);
                println!(
                    "    the prompt's {n} rows: video {:.4} of rms, audio {:.4}",
                    vp / rms(&want_video[..n * 4096]),
                    ap / rms(&want_audio[..n * 2048])
                );
            }
        }
        "run" => {
            // The whole distilled pipeline against the reference's run, from its prompt's context and with its
            // noise: run <transformer> <upsampler> <video vae> <audio vae> <reference>.
            let files: Vec<WeightFile> = args[1..5].iter().map(WeightFile::open).collect::<Result<_>>()?;
            let reference = WeightFile::open(&args[5])?;
            let key = |name: String| -> Result<&[u8]> { reference.bytes(&name) };
            // The sampler's arithmetic alone, on the reference's own latents: each step's latent from the one
            // before, its denoised latent and its noise; the second stage's start from the first's result.
            let sigma = |i: usize| -> Result<f32> { Ok(f32::from_le_bytes(key(format!("step.{i}.sigma"))?.try_into()?)) };
            let mut draw = 2;
            let mut exact = (0usize, 0usize);
            for i in 0..10 {
                if i == 7 {
                    draw += 2;
                    continue;
                }
                let next = sigma(i + 1)?;
                for stream in ["video", "audio"] {
                    let (x, x0) = (key(format!("step.{i}.{stream}"))?, key(format!("step.{i}.{stream}_x0"))?);
                    let ours = diffuse_models::ltx_pipeline::ancestral(x, x0, sigma(i)?, next, 1.0, key(format!("noise.{draw}"))?);
                    let want = key(format!("step.{}.{stream}", i + 1))?;
                    exact.0 += ours.iter().zip(want).filter(|(a, b)| a == b).count() / 2;
                    exact.1 += want.len() / 2;
                    draw += 1;
                }
            }
            let audio_start = diffuse_models::ltx_pipeline::renoised(key("step.7.audio_x0".into())?, key("noise.17".into())?, sigma(8)?);
            println!("the sampler's steps from the reference's latents: {} of {} numbers the same", exact.0, exact.1);
            compare("the second stage's audio, noised again", &audio_start, key("step.8.audio".into())?);

            let gpu = Gpu::open()?;
            println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
            let start = Instant::now();
            let audio_tokens = (key("step.0.audio".into())?.len() / 256) as u32;
            let group: u32 =
                args.iter().position(|a| a == "--group").and_then(|i| args.get(i + 1)).map(|v| v.parse()).transpose()?.unwrap_or(Layout::GROUP);
            // `--tile f,r,c,sf,sr,sc`: the second stage sampled in tiles of f latent frames, r rows and c columns
            // sharing sf, sr and sc (the reference's run tiled the same: `ltx_ref.py video ... --tile`); the first
            // in tiles of its frames alone. `--decode-tile` the same for the decoder, against its whole decode.
            let tiling = |flag: &str| -> Result<Option<Vec<u32>>> {
                let Some(i) = args.iter().position(|a| a == flag) else { return Ok(None) };
                let v: Vec<u32> = args[i + 1].split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
                ensure!(v.len() == 6, "{flag} f,r,c,sf,sr,sc");
                Ok(Some(v))
            };
            let tiles_of = |flag: &str, shape: [u32; 3]| -> Result<Grid> {
                match tiling(flag)? {
                    None => Ok(Grid::whole(shape)),
                    Some(v) => Grid::new(shape, [v[0], v[1], v[2]], [v[3], v[4], v[5]]),
                }
            };
            let tiles2 = tiles_of("--tile", [7, 16, 24])?;
            let tiles1 = match tiling("--tile")? {
                None => Grid::whole([7, 8, 12]),
                Some(v) => Grid::new([7, 8, 12], [v[0], 8, 12], [v[3], 0, 0])?,
            };
            for (n, t) in [(1, &tiles1), (2, &tiles2)] {
                println!("stage {n}: {} tiles of {:?}", t.tiles().len(), t.tile());
            }
            let like = |steps: u32| Layout::of(steps, group);
            let scene = |t: &Grid| Scene::new(Tokens::video(t.shape, 24.0), Tokens::sound(audio_tokens), t.clone());
            let context = Context { video: key("context.video".into())?.to_vec(), audio: key("context.audio".into())?.to_vec() };
            let mut transformer = Transformer::load(&gpu, &files[0], scene(&tiles1)?, like(8), &context, threads)?;
            println!("the transformer ready in {:.2} s", transformer.loading.ready.as_secs_f64());
            // The reference's draws, one after another.
            struct Replay<'a>(&'a WeightFile, usize);
            impl diffuse_models::ltx_pipeline::Noise for Replay<'_> {
                fn draw(&mut self, numbers: usize) -> Vec<u8> {
                    let bytes = self.0.bytes(&format!("noise.{}", self.1)).expect("the reference's noise").to_vec();
                    assert_eq!(bytes.len(), numbers * 2, "noise.{} is not of the latent's size", self.1);
                    self.1 += 1;
                    bytes
                }
            }
            // Each step alone, from the reference's own latents: its denoised latents against the reference's.
            let teacher = |transformer: &Transformer, tiles: &Grid, steps: std::ops::Range<usize>| -> Result<()> {
                let sigmas: Vec<f32> = steps.clone().map(sigma).collect::<Result<_>>()?;
                transformer.prepare(&sigmas)?;
                for (j, i) in steps.enumerate() {
                    let (x, a) = (key(format!("step.{i}.video"))?, key(format!("step.{i}.audio"))?);
                    let (dv, da, _) = denoised(transformer, j, sigmas[j], x, a)?;
                    compare(&format!("step {i} alone, video"), &dv, key(format!("step.{i}.video_x0"))?);
                    if tiles.tiles().len() > 1 {
                        // Frame by frame: where tiles meet, and the tiles after the first in time.
                        let (o, w) = (bf16s(&dv), bf16s(key(format!("step.{i}.video_x0"))?));
                        let per = o.len() / 7;
                        let by: Vec<String> = (0..7)
                            .map(|f| {
                                format!("{:.3}", apart(&o[f * per..(f + 1) * per], &w[f * per..(f + 1) * per]).0 / rms(&w[f * per..(f + 1) * per]))
                            })
                            .collect();
                        println!("    by frame: {}", by.join(" "));
                    }
                    compare(&format!("step {i} alone, audio"), &da, key(format!("step.{i}.audio_x0"))?);
                }
                Ok(())
            };
            // `--race n`: whether whole passes give the same result every time, at both stages, and which of a
            // stage-2 pass's calls from the 160th to the nth do not when run alone again and again.
            if let Some(i) = args.iter().position(|a| a == "--race") {
                let n: usize = args[i + 1].parse()?;
                transformer.prepare(&STAGE1[..8])?;
                println!(
                    "stage 1, whole passes: {} different results in 8",
                    transformer.distinct_results(0, key("step.0.video".into())?, key("step.0.audio".into())?, usize::MAX, 8)?
                );
                transformer.restage(Scene::whole([7, 16, 24], audio_tokens, 24.0), like(3))?;
                transformer.prepare(&STAGE2[..3])?;
                let (v, a) = (key("step.8.video".into())?, key("step.8.audio".into())?);
                println!("stage 2, whole passes: {} different results in 8", transformer.distinct_results(0, v, a, usize::MAX, 8)?);
                // Calls 160 to n alone, 24 times each from the same state.
                for (label, d) in transformer.racing_calls(0, v, a, 160..n, 24)? {
                    println!("stage 2: {label}: {d} different results in 24");
                }
                println!("stage 2: calls 160 to {n} each tried");
                return Ok(());
            }
            if args.iter().any(|a| a == "--steps") {
                teacher(&transformer, &tiles1, 0..8)?;
                transformer.restage(scene(&tiles2)?, like(3))?;
                teacher(&transformer, &tiles2, 8..11)?;
                return Ok(());
            }
            // `--dump dir`: each part's result as a file, to compare two runs byte for byte.
            let dump_dir = args.iter().position(|a| a == "--dump").map(|i| args[i + 1].clone());
            let dump = |name: &str, bytes: &[u8]| -> Result<()> {
                if let Some(dir) = &dump_dir {
                    std::fs::create_dir_all(dir)?;
                    std::fs::write(format!("{dir}/{name}.bin"), bytes)?;
                }
                Ok(())
            };
            if dump_dir.is_some() {
                transformer.prepare(&STAGE1[..8])?;
                let (v, a, _) = transformer.pass(0, key("step.0.video".into())?, key("step.0.audio".into())?)?;
                dump("pass0_video", &v)?;
                dump("pass0_audio", &a)?;
                let (v, a, _) = transformer.pass(0, key("step.0.video".into())?, key("step.0.audio".into())?)?;
                dump("pass0_video_again", &v)?;
                dump("pass0_audio_again", &a)?;
            }
            let mut noise = Replay(&reference, 0);
            let mut log = |line: String| println!("  {line}");
            use diffuse_models::ltx_pipeline::{Noise as _, STAGE1, STAGE2, renoised, stage};
            let tiled = tiles1.tiles().len() > 1 || tiles2.tiles().len() > 1;
            if tiled {
                ensure!(dump_dir.is_none(), "--dump with whole passes only");
            }
            // The first stage starts from pure noise (level 1).
            let (v0, a0) = (noise.draw(672 * 128), noise.draw(audio_tokens as usize * 128));
            let (v0, a0) = (renoised(&vec![0; v0.len()], &v0, 1.0), renoised(&vec![0; a0.len()], &a0, 1.0));
            compare("stage 1's start, video", &v0, key("step.0.video".into())?);
            let (video, audio) = stage(&transformer, &STAGE1, v0, a0, &mut noise, &mut Watch::text(&mut log))?;
            dump("stage1_video", &video)?;
            dump("stage1_audio", &audio)?;
            compare("stage 1's video", &video, key("step.7.video_x0".into())?);
            compare("stage 1's audio", &audio, key("step.7.audio_x0".into())?);
            let upsampled = {
                let model = diffuse_models::ltx_video::Upsampler { frames: 7, rows: 8, cols: 12, time: false };
                let up = Upsampler::load(&gpu, &files[1], &files[2], model)?;
                up.upsample(&video)?.0
            };
            dump("upsampled", &upsampled)?;
            transformer.restage(scene(&tiles2)?, like(3))?;
            let (v8, a8) = (noise.draw(upsampled.len() / 2), noise.draw(audio.len() / 2));
            let (v8, a8) = (renoised(&upsampled, &v8, STAGE2[0]), renoised(&audio, &a8, STAGE2[0]));
            compare("stage 2's start, video", &v8, key("step.8.video".into())?);
            compare("stage 2's start, audio", &a8, key("step.8.audio".into())?);
            let (video, audio) = stage(&transformer, &STAGE2, v8, a8, &mut noise, &mut Watch::text(&mut log))?;
            dump("stage2_video", &video)?;
            dump("stage2_audio", &audio)?;
            compare("the video's latent", &video, key("step.10.video_x0".into())?);
            compare("the audio's latent", &audio, key("step.10.audio_x0".into())?);
            drop(transformer);
            println!("sampled in {:.1} s, transformer load included", start.elapsed().as_secs_f64());
            let (frames, took) = Decoder::load(&gpu, &files[2], VideoDecoder { frames: 7, rows: 16, cols: 24 })?.decode(&video)?;
            dump("frames", &frames)?;
            let want = bf16s(key("frames".into())?);
            let psnr = |frames: &[u8], want: &[f32]| {
                let ours: Vec<f32> = frames.iter().map(|v| *v as f32 / 255.0).collect();
                let d = apart(&ours, want).0;
                10.0 * (1.0 / (d * d)).log10()
            };
            println!("decoded in {:.0} ms: PSNR {:.1} dB against the reference's frames", took.as_secs_f64() * 1e3, psnr(&frames, &want));
            let decode_tiles = tiles_of("--decode-tile", [7, 16, 24])?;
            if decode_tiles.tiles().len() > 1 {
                let [f, r, c] = decode_tiles.tile();
                let (tiled, took) =
                    Decoder::load(&gpu, &files[2], VideoDecoder { frames: f, rows: r, cols: c })?.decode_tiled(&video, &decode_tiles)?;
                let whole: Vec<f32> = frames.iter().map(|v| *v as f32 / 255.0).collect();
                println!(
                    "decoded in {} tiles in {:.0} ms: PSNR {:.1} dB against the whole decode, {:.1} dB against the reference's frames",
                    decode_tiles.tiles().len(),
                    took.as_secs_f64() * 1e3,
                    psnr(&tiled, &whole),
                    psnr(&tiled, &want)
                );
                let size = 512 * 768 * 3;
                for frame in [0usize, 24, 40] {
                    let mut ppm = b"P6\n768 512\n255\n".to_vec();
                    ppm.extend_from_slice(&tiled[frame * size..(frame + 1) * size]);
                    std::fs::write(format!("ref/run_tiled_decode_{frame}.ppm"), ppm)?;
                }
            }
            let sound = SoundDecoder::load(&gpu, &files[3], diffuse_models::ltx_audio::AudioDecoder::new(audio_tokens), threads)?.decode(&audio)?;
            let want: Vec<f32> = key("waveform".into())?.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect();
            let ours: Vec<f32> = sound.samples.concat();
            dump("sound", &ours.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            ensure!(ours.len() == want.len(), "{} samples, the reference {}", ours.len(), want.len());
            let noise: f64 = ours.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let signal: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
            println!(
                "the sound in {:.0} ms: SNR {:.1} dB against the reference's",
                (sound.card + sound.cpu).as_secs_f64() * 1e3,
                10.0 * (signal / noise).log10()
            );
            // The first and the middle frame, to look at.
            let size = 512 * 768 * 3;
            for frame in [0usize, 24] {
                let mut ppm = b"P6\n768 512\n255\n".to_vec();
                ppm.extend_from_slice(&frames[frame * size..(frame + 1) * size]);
                std::fs::write(format!("ref/run{}_{frame}.ppm", if tiled { "_tiled" } else { "" }), ppm)?;
            }
        }
        "encode" => {
            let (file, rgb, reference) = (WeightFile::open(&args[1])?, std::fs::read(&args[2])?, WeightFile::open(&args[6])?);
            let [f, h, w]: [u32; 3] = [args[3].parse()?, args[4].parse()?, args[5].parse()?];
            ensure!((f - 1) % 8 == 0 && h % 32 == 0 && w % 32 == 0, "frames 8k + 1, sides multiples of 32");
            let model = VideoEncoder { frames: (f - 1) / 8 + 1, rows: h / 32, cols: w / 32 };
            let gpu = Gpu::open()?;
            let encoder = Encoder::load(&gpu, &file, model)?;
            println!("loaded in {:.1} s", encoder.loading.ready.as_secs_f64());
            let (latent, took) = encoder.encode(&rgb)?;
            println!("encoded in {:.3} s", took.as_secs_f64());
            let ours = bf16s(&latent);
            let floats =
                |name: &str| -> Result<Vec<f32>> { Ok(reference.bytes(name)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()) };
            let (exact, theirs) = (floats("latent.f32")?, floats("latent.bf16")?);
            ensure!(ours.len() == exact.len(), "{} numbers against the reference's {}", ours.len(), exact.len());
            let size = rms(&exact);
            for (name, of) in [("ours", &ours), ("theirs in bf16", &theirs)] {
                let (d, worst) = apart(of, &exact);
                println!("{name} against their float32: rms apart {:.4} of rms {size:.3} ({:.2} %), worst {worst:.3}", d, 100.0 * d / size);
            }
            let (d, worst) = apart(&ours, &theirs);
            println!("ours against their bf16: rms apart {d:.4} ({:.2} %), worst {worst:.3}", 100.0 * d / size);
            // By latent frame: where in time a difference starts.
            let per = (model.rows * model.cols * 128) as usize;
            let by: Vec<String> = (0..model.frames as usize)
                .map(|t| format!("{t}:{:.2}%", 100.0 * apart(&ours[t * per..][..per], &exact[t * per..][..per]).0 / size))
                .collect();
            println!("ours by frame: {}", by.join(" "));
            // Their tiled encode at 256 pixels sharing 128, ours over the same tiles (8 x 8 latent cells sharing 4:
            // a size their fixed stride and our pinned tiles lay out alike).
            let shape = [model.frames, model.rows, model.cols];
            let tiles = Grid::new(shape, [model.frames, 8, 8], [0, 4, 4])?;
            let one = VideoEncoder { frames: model.frames, rows: 8, cols: 8 };
            drop(encoder);
            let (tiled, took) = Encoder::load(&gpu, &file, one)?.encode_tiled(&rgb, &tiles)?;
            let (ours, theirs) = (bf16s(&tiled), floats("tiled.bf16")?);
            let (d, worst) = apart(&ours, &theirs);
            let (dw, _) = apart(&theirs, &exact);
            let (ow, _) = apart(&ours, &exact);
            println!(
                "tiled ({} tiles, {:.3} s): ours against theirs {:.2} %, worst {worst:.3}; against their whole float32: ours {:.2} %, theirs {:.2} %",
                tiles.tiles().len(),
                took.as_secs_f64(),
                100.0 * d / size,
                100.0 * ow / size,
                100.0 * dw / size
            );
        }
        "hdr-encode" => {
            let (file, rgb, reference) = (WeightFile::open(&args[1])?, std::fs::read(&args[2])?, WeightFile::open(&args[6])?);
            let [f, h, w]: [u32; 3] = [args[3].parse()?, args[4].parse()?, args[5].parse()?];
            let model = VideoEncoder { frames: (f - 1) / 8 + 1, rows: h / 32, cols: w / 32 };
            let gpu = Gpu::open()?;
            let encoder = Encoder::load(&gpu, &file, model)?;
            let tiles = Grid::new([model.frames, model.rows, model.cols], [model.frames, model.rows, model.cols], [0, 0, 0])?;
            let (latent, took) = encoder.encode_tiled_working(&rgb, &tiles, diffuse_models::hdr::Source::SrgbGamma)?;
            let ours = bf16s(&latent);
            let all = bf16s(reference.bytes("step.0.video")?);
            ensure!(all.len() == 2 * ours.len(), "the reference's first step is not the video's tokens and the source's");
            let theirs = &all[ours.len()..];
            let size = rms(theirs);
            let (d, worst) = apart(&ours, theirs);
            println!(
                "encoded in {:.3} s; ours against theirs (their float32 encode in bf16): {:.2} % of rms {size:.3}, worst {worst:.3}",
                took.as_secs_f64(),
                100.0 * d / size
            );
            // And as the SDR path would have it: how far the colour transform moves the tokens.
            let (plain, _) = encoder.encode(&rgb)?;
            println!("the bytes encoded as SDR are {:.1} % from theirs", 100.0 * apart(&bf16s(&plain), theirs).0 / size);
        }
        "hdr-run" => {
            let files = [WeightFile::open(&args[1])?, WeightFile::open(&args[2])?];
            let rgb = std::fs::read(&args[5])?;
            let [f, h, w]: [u32; 3] = [args[6].parse()?, args[7].parse()?, args[8].parse()?];
            let reference = WeightFile::open(&args[9])?;
            let seed: u64 = args.iter().position(|a| a == "--seed").and_then(|i| args.get(i + 1)).map(|v| v.parse()).transpose()?.unwrap_or(10);
            let theirs: Vec<f32> = reference.bytes("frames")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            let per = (w * h * 3) as usize;
            ensure!(theirs.len() == per * f as usize, "the reference's frames are not {f} of {w} x {h}");
            let request = diffuse_models::ltx_pipeline::HdrRequest {
                source: rgb,
                space: diffuse_models::hdr::Source::SrgbGamma,
                width: w,
                height: h,
                frames: f,
                fps: 24.0,
                seed,
                group: Layout::GROUP,
                tiling: diffuse_models::ltx_pipeline::Tiling::new(0, 0, 0),
                lora: args[3].clone().into(),
                embedding: args[4].clone().into(),
            };
            let gpu = Gpu::open()?;
            let start = Instant::now();
            let mut ours = vec![0f32; theirs.len()];
            diffuse_models::ltx_pipeline::make_hdr(
                &gpu,
                &files,
                &request,
                threads,
                &mut Watch::text(&mut |line| println!("{line}")),
                &mut |t, codes| {
                    ours[t * per..][..per].copy_from_slice(codes);
                    Ok(())
                },
            )?;
            println!("the pipeline in {:.1} s", start.elapsed().as_secs_f64());
            // In codes (ACEScct, [0, 1]): PSNR with a peak of 1; in light, the difference of log2 of the linear
            // values over the source's range (above 2^-10), in stops.
            let psnr = |a: &[f32], b: &[f32]| -10.0 * (a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64).log10();
            let stops = |a: &[f32], b: &[f32]| {
                let lin = |c: f32| diffuse_models::hdr::acescct_inverse(c).max(1.0 / 1024.0).log2() as f64;
                (a.iter().zip(b).map(|(x, y)| (lin(*x) - lin(*y)).abs()).sum::<f64>()) / a.len() as f64
            };
            let mean = |a: &[f32]| a.iter().map(|&x| x as f64).sum::<f64>() / a.len() as f64;
            println!(
                "ours against theirs: {:.2} dB in codes, {:.3} stops apart on average; mean code {:.4} against {:.4}; their largest {:.4}, ours {:.4}",
                psnr(&ours, &theirs),
                stops(&ours, &theirs),
                mean(&ours),
                mean(&theirs),
                theirs.iter().copied().fold(0.0, f32::max),
                ours.iter().copied().fold(0.0, f32::max)
            );
            let by: Vec<String> =
                (0..f as usize).step_by(4).map(|t| format!("{t}:{:.1}", psnr(&ours[t * per..][..per], &theirs[t * per..][..per]))).collect();
            println!("by frame (dB): {}", by.join(" "));
        }
        "decoder-size" => {
            // The decoder at a size against itself at a smaller one: decoder-size <video vae> <reference> f r c.
            // A latent of f x r x c made of the reference's last latent repeated, decoded whole, and its first
            // rows - 8 latent rows decoded alone; the frames' top rows (away from that crop's edge) should agree.
            let (file, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?);
            let [f, r, c]: [u32; 3] = [args[3].parse()?, args[4].parse()?, args[5].parse()?];
            let source = reference.bytes("step.10.video_x0")?;
            let token = |ff: u32, rr: u32, cc: u32| ((ff % 7) * 16 * 24 + (rr % 16) * 24 + cc % 24) as usize * 256;
            let make = |rows: u32| -> Vec<u8> {
                let mut v = Vec::new();
                for ff in 0..f {
                    for rr in 0..rows {
                        for cc in 0..c {
                            let t = token(ff, rr, cc);
                            v.extend_from_slice(&source[t..t + 256]);
                        }
                    }
                }
                v
            };
            let gpu = Gpu::open()?;
            let whole_model = VideoDecoder { frames: f, rows: r, cols: c };
            let crop_model = VideoDecoder { frames: f, rows: r - 8, cols: c };
            let (whole, _) = Decoder::load(&gpu, &file, whole_model)?.decode(&make(r))?;
            let (crop, _) = Decoder::load(&gpu, &file, crop_model)?.decode(&make(r - 8))?;
            let (count, _, width) = whole_model.pixels();
            let (hw, hc) = (whole_model.pixels().1 as usize, crop_model.pixels().1 as usize);
            let keep = hc - 64;
            let mut worst = Vec::new();
            for t in 0..count as usize {
                let mut d = 0f64;
                for y in 0..keep {
                    for x in 0..width as usize * 3 {
                        let (a, b) = (whole[(t * hw + y) * width as usize * 3 + x], crop[(t * hc + y) * width as usize * 3 + x]);
                        d += (a as f64 - b as f64).powi(2);
                    }
                }
                let rms = (d / (keep * width as usize * 3) as f64).sqrt();
                worst.push(format!("{t}:{rms:.1}"));
            }
            println!("{f} x {r} x {c} against {f} x {} x {c}, rms by frame: {}", r - 8, worst.join(" "));
        }
        "upsampler-size" => {
            // The upsampler at a size against itself on the top half: upsampler-size <upscaler> <video vae>
            // <reference> f r c. A latent of the reference's last latent repeated, upsampled whole and its top r/2
            // rows alone; the outputs' top rows (away from that crop's edge) should agree, frame by frame.
            let (file, vae, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?, WeightFile::open(&args[3])?);
            let [f, r, c]: [u32; 3] = [args[4].parse()?, args[5].parse()?, args[6].parse()?];
            let source = reference.bytes("step.10.video_x0")?;
            let make = |rows: u32| -> Vec<u8> {
                let mut v = Vec::new();
                for ff in 0..f {
                    for rr in 0..rows {
                        for cc in 0..c {
                            let t = ((ff % 7) * 16 * 24 + (rr % 16) * 24 + cc % 24) as usize * 256;
                            v.extend_from_slice(&source[t..t + 256]);
                        }
                    }
                }
                v
            };
            let gpu = Gpu::open()?;
            let half = r / 2;
            let up = |rows: u32| -> Result<Vec<f32>> {
                let model = diffuse_models::ltx_video::Upsampler { frames: f, rows, cols: c, time: false };
                let (out, _) = Upsampler::load(&gpu, &file, &vae, model)?.upsample(&make(rows))?;
                Ok(out.chunks(2).map(|b| from_bf16(u16::from_le_bytes([b[0], b[1]]))).collect())
            };
            let (whole, crop) = (up(r)?, up(half)?);
            let (row, keep) = (2 * c as usize * 128, (2 * half as usize).saturating_sub(8));
            let mut by_frame = Vec::new();
            for t in 0..f as usize {
                let (a, b) = (&whole[t * 2 * r as usize * row..][..keep * row], &crop[t * 2 * half as usize * row..][..keep * row]);
                let d = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64;
                let size = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / a.len() as f64;
                by_frame.push(format!("{t}:{:.3}", (d / size).sqrt()));
            }
            println!("{f} x {r} x {c} against {f} x {half} x {c}, rms apart of rms by frame: {}", by_frame.join(" "));
        }
        "iclora" => {
            let (file, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[3])?);
            let lora = LoraWeights::open(std::path::Path::new(&args[2]), 1.0)?;
            let step: usize = args[4].parse()?;
            let bare = args.iter().any(|a| a == "--bare");
            // (A video-only run, the HDR pipeline's, has no audio.)
            let (all, audio) = (reference.bytes(&format!("step.{step}.video"))?, reference.bytes(&format!("step.{step}.audio")).unwrap_or(&[]));
            let sigma = f32::from_le_bytes(reference.bytes(&format!("step.{step}.sigma"))?.try_into()?);
            const SHAPE: [u32; 3] = [7, 16, 24];
            let n = SHAPE.iter().product::<u32>() as usize;
            let guide = [SHAPE[0], SHAPE[1] / lora.smaller, SHAPE[2] / lora.smaller];
            let seen = all.len() / 256 - n;
            ensure!(seen == guide.iter().product::<u32>() as usize, "the reference is not one stage of 768 x 512 x 49 with its guide");
            let mut tokens = Tokens::video(SHAPE, 24.0);
            if !bare {
                tokens.reference(&all[n * 256..], guide, 1.0, (lora.smaller, 1), 24.0)?;
            }
            let scene = Scene::new(tokens, Tokens::sound((audio.len() / 256) as u32), Grid::whole(SHAPE))?;
            if !bare {
                same_tokens(&scene, &reference, step)?;
            }
            let like = Layout { lora: if bare { Lora::default() } else { lora.lora }, ..Layout::of(1, Layout::GROUP) };
            let model = scene.layout(like);
            let gpu = Gpu::open()?;
            println!(
                "{} (driver {}); {} video tokens and the guide's {}, {} audio, sigma {sigma}",
                gpu.caps.name, gpu.caps.driver, n, seen, model.audio
            );
            // `--context file`: the context from a file of it (the HDR LoRA's scene embedding) in place of the reference's.
            let context = match args.iter().position(|a| a == "--context") {
                Some(i) => Context::open(std::path::Path::new(&args[i + 1]))?,
                None => {
                    Context { video: reference.bytes("context.video")?.to_vec(), audio: reference.bytes("context.audio").unwrap_or(&[]).to_vec() }
                }
            };
            let transformer = Transformer::load(&gpu, &file, scene, like, &context, threads)?;
            if !bare {
                let begun = Instant::now();
                transformer.lora(&lora)?;
                println!(
                    "the LoRA ({} layers of rank {}) on the card in {:.2} s",
                    lora.lora.layers.len(),
                    lora.lora.rank,
                    begun.elapsed().as_secs_f64()
                );
            }
            transformer.prepare(&[sigma])?;
            let video = if bare { &all[..n * 256] } else { all };
            let (v, a, first) = transformer.pass(0, video, audio)?;
            let took = (0..2).map(|_| transformer.pass(0, video, audio).map(|r| r.2)).collect::<Result<Vec<_>>>()?.into_iter().min().unwrap_or(first);
            println!("a pass: {:.0} ms the first time, {:.0} ms after", first.as_secs_f64() * 1e3, took.as_secs_f64() * 1e3);
            for (label, latent, velocity, key, count) in
                [("video", &all[..n * 256], &v, "video_x0", n * 128), ("audio", audio, &a, "audio_x0", audio.len() / 2)]
                    .into_iter()
                    .filter(|x| !x.1.is_empty())
            {
                let ours = bf16s(&Layout::denoised(latent, velocity, |_| sigma));
                let want = bf16s(reference.bytes(&format!("step.{step}.{key}"))?);
                let want = &want[..count];
                let (d, worst) = apart(&ours, want);
                println!(
                    "{label} prediction (rms {:.4}): {d:.5} apart ({:.4} of rms, worst {worst:.3}); the input is {:.4} from it",
                    rms(want),
                    d / rms(want),
                    apart(&bf16s(latent), want).0
                );
                if label == "video" {
                    let per = (model.rows * model.cols * 128) as usize;
                    let frames: Vec<String> = (0..7)
                        .map(|f| format!("{:.3}", apart(&ours[f * per..][..per], &want[f * per..][..per]).0 / rms(&want[f * per..][..per])))
                        .collect();
                    println!("    by frame: {}", frames.join(" "));
                }
            }
        }
        "images" => {
            // `ltx_ref.py images`' run: its pictures scaled and encoded here against its latents, their tokens' places
            // and masks against its own, then the step from its latents.
            let (file, vae, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?, WeightFile::open(&args[3])?);
            let step: usize = args[4].parse()?;
            let floats =
                |name: &str| -> Result<Vec<f32>> { Ok(reference.bytes(name)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()) };
            let (all, audio) = (reference.bytes(&format!("step.{step}.video"))?, reference.bytes(&format!("step.{step}.audio"))?);
            let clean = reference.bytes(&format!("step.{step}.clean"))?;
            let sigma = floats(&format!("step.{step}.sigma"))?[0];
            let shape = if step < 8 { [7u32, 8, 12] } else { [7, 16, 24] };
            let gpu = Gpu::open()?;
            let mut tokens = Tokens::video(shape, 24.0);
            let encoder = Encoder::load(&gpu, &vae, VideoEncoder { frames: 1, rows: shape[1], cols: shape[2] })?;
            let mut after = tokens.own();
            for i in 0.. {
                let Some(picture) = reference.get(&format!("image.{i}")) else { break };
                let at = floats(&format!("image.{i}.at"))?;
                let (frame, strength, place) = (at[0] as i32, at[1], at[2] == 1.0);
                let still = Still {
                    rgb: reference.bytes(&format!("image.{i}"))?.to_vec(),
                    width: picture.shape[1] as u32,
                    height: picture.shape[0] as u32,
                    frame,
                    place,
                    strength,
                };
                let whole = Grid::whole([1, shape[1], shape[2]]);
                let latent = encoder.encode_tiled_values(&still.fitted(32 * shape[2], 32 * shape[1]), &whole)?.0;
                let per = (shape[1] * shape[2]) as usize;
                let first = if place { Still::latent_frame(frame).context("a frame a picture can take")? as usize * per } else { after };
                compare(
                    &format!("picture {i}, frame {frame} at {strength}{}", if place { ", in place" } else { "" }),
                    &latent,
                    &clean[first * 256..][..per * 256],
                );
                // (The reference's own latents from here on, to measure the pass alone.)
                still.put(&mut tokens, &clean[first * 256..][..per * 256], frame, 24.0)?;
                after += if place { 0 } else { per };
            }
            drop(encoder);
            ensure!(tokens.len() * 256 == all.len(), "{} tokens here, {} in the reference", tokens.len(), all.len() / 256);
            let scene = Scene::new(tokens, Tokens::sound((audio.len() / 256) as u32), Grid::whole(shape))?;
            same_tokens(&scene, &reference, step)?;
            let context = Context { video: reference.bytes("context.video")?.to_vec(), audio: reference.bytes("context.audio")?.to_vec() };
            let transformer = Transformer::load(&gpu, &file, scene, Layout::of(1, Layout::GROUP), &context, threads)?;
            transformer.prepare(&[sigma])?;
            let (v, a, first) = denoised(&transformer, 0, sigma, all, audio)?;
            let took = (0..2).map(|_| denoised(&transformer, 0, sigma, all, audio).map(|r| r.2)).collect::<Result<Vec<_>>>()?.into_iter().min();
            println!("a pass: {:.0} ms the first time, {:.0} ms after", first.as_secs_f64() * 1e3, took.unwrap_or(first).as_secs_f64() * 1e3);
            compare(
                "video prediction",
                &v[..transformer.scene.video.own() * 256],
                &reference.bytes(&format!("step.{step}.video_x0"))?[..transformer.scene.video.own() * 256],
            );
            compare("all its tokens' prediction", &v, reference.bytes(&format!("step.{step}.video_x0"))?);
            compare("audio prediction", &a, reference.bytes(&format!("step.{step}.audio_x0"))?);
        }
        "given" => {
            let (file, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?);
            let step: usize = args[3].parse()?;
            let word = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
            let seconds = |name: &str| -> Result<f32> { word(name).map_or(Ok(0.0), |v| Ok(v.parse()?)) };
            let (span, keep) = ([seconds("--from")?, seconds("--to")?], word("--keep").map(String::as_str));
            let bytes = |name: &str| reference.bytes(&format!("step.{step}.{name}"));
            let sigma = f32::from_le_bytes(bytes("sigma")?.try_into()?);
            let audio = bytes("audio")?;
            let mut sound = Tokens::sound((audio.len() / 256) as u32);
            let (scene, video, context) = if reference.get(&format!("step.{step}.video")).is_some() {
                // (The reference's run: 768 x 512, 49 frames at 24 a second.)
                let mut video = Tokens::video([7, 16, 24], 24.0);
                if keep == Some("video") {
                    video.freeze(bytes("video.clean")?)?
                } else {
                    video.retake(bytes("video.clean")?, span)?
                }
                if keep == Some("sound") {
                    sound.freeze(bytes("audio.clean")?)?
                } else {
                    sound.retake(bytes("audio.clean")?, span)?
                }
                same_places("video", &video, &reference, &format!("step.{step}.video"))?;
                let grid = Grid::whole(video.grid);
                (Scene::new(video, sound, grid)?, bytes("video")?, reference.bytes("context.video")?.to_vec())
            } else {
                (Scene::sound(sound), &[][..], vec![0; 1024 * 4096 * 2])
            };
            same_places("sound", &scene.sound, &reference, &format!("step.{step}.audio"))?;
            let gpu = Gpu::open()?;
            println!("{} (driver {}); sigma {sigma}", gpu.caps.name, gpu.caps.driver);
            let context = Context { video: context, audio: reference.bytes("context.audio")?.to_vec() };
            let transformer = Transformer::load(&gpu, &file, scene, Layout::of(1, Layout::GROUP), &context, threads)?;
            println!("{:.1} GB of weights in {:.1} s", transformer.weights as f64 / 1e9, transformer.loading.ready.as_secs_f64());
            transformer.prepare(&[sigma])?;
            let (v, a, first) = denoised(&transformer, 0, sigma, video, audio)?;
            let took = (0..2).map(|_| denoised(&transformer, 0, sigma, video, audio).map(|r| r.2)).collect::<Result<Vec<_>>>()?.into_iter().min();
            println!("a pass: {:.0} ms the first time, {:.0} ms after", first.as_secs_f64() * 1e3, took.unwrap_or(first).as_secs_f64() * 1e3);
            // (Of the tokens made: the others are kept as given.)
            let made = |tokens: &Tokens, latent: &[u8]| -> Vec<u8> {
                latent.chunks(256).zip(&tokens.mask).filter(|(_, m)| **m > 0.0).flat_map(|(t, _)| t.iter().copied()).collect()
            };
            for (label, tokens, ours, key) in
                [("video", &transformer.scene.video, &v, "video.x0"), ("audio", &transformer.scene.sound, &a, "audio.x0")]
            {
                let ours = made(tokens, ours);
                if !ours.is_empty() {
                    compare(&format!("{label} prediction"), &ours, &made(tokens, bytes(key)?));
                }
            }
        }
        "dfr" => {
            use diffuse_models::ltx_dfr::{DETAILING, Dfr, walk};
            let files = args[1..=4].iter().map(WeightFile::open).collect::<Result<Vec<_>>>()?;
            let detail = LoraWeights::open(std::path::Path::new(&args[5]), DETAILING)?;
            let reference = WeightFile::open(&args[6])?;
            let gpu = Gpu::open()?;
            println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
            let mut replay = Replay { gpu: &gpu, files: &files, detail: &detail, reference: &reference, transformer: None, stage: 0, threads };
            let request = Dfr {
                prompt: String::new(),
                width: 768,
                height: 512,
                frames: 49,
                fps: 24.0,
                seed: 10,
                group: 128,
                images: Vec::new(),
                rounds: 1,
                larger: false,
                diffusion: None,
                sparse: None,
            };
            let made = walk(&request, detail.smaller, &mut replay)?;
            ensure!(made.video == replay.latent("t1")?, "the parts do not add up to the reference's clip");
            let planes: Vec<u8> = made.planes.into_values().flatten().collect();
            ensure!(planes == replay.latent("t1.keyframes")?, "the keyframes are not the reference's");
            println!("the parts and the keyframes make up the reference's clip");
        }
        // A guided step of the dev model against `ltx_ref.py guided`'s: each pass, then the guidance.
        "guided" => {
            let (file, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?);
            let step: usize = args[3].parse()?;
            let mut files = [file];
            if let Some(lora) = args.iter().position(|a| a == "--lora").and_then(|i| args.get(i + 1)) {
                let merged = diffuse_models::lora::merge(&mut files, &[diffuse_models::lora::Lora::parse(lora)])?;
                println!("{lora}: {} layers merged, {} unknown", merged[0].layers, merged[0].unknown.len());
            }
            let bytes = |name: &str| reference.bytes(&format!("step.{step}.{name}"));
            let sigma = f32::from_le_bytes(bytes("sigma")?.try_into()?);
            let (video, audio) = (bytes("video")?, bytes("audio")?);
            let scene = Scene::whole([7, 16, 24], (audio.len() / 256) as u32, 24.0);
            let both = |name: &str| anyhow::Ok([reference.bytes(name)?, reference.bytes(&format!("{name}.negative"))?].concat());
            let context = Context { video: both("context.video")?, audio: both("context.audio")? };
            let gpu = Gpu::open()?;
            println!("{} (driver {}); sigma {sigma}", gpu.caps.name, gpu.caps.driver);
            let transformer = Transformer::load(&gpu, &files[0], scene, Layout { guided: true, ..Layout::of(1, Layout::GROUP) }, &context, threads)?;
            println!("{:.1} GB of weights in {:.1} s", transformer.weights as f64 / 1e9, transformer.loading.ready.as_secs_f64());
            transformer.prepare(&[sigma])?;
            let fine = bytes("video.ptb").is_err();
            let by = if fine { [Guidance::VIDEO_FINE, Guidance::SOUND_FINE] } else { [Guidance::VIDEO, Guidance::SOUND] };
            let passes = Guidance::passes(&by);
            let mut theirs = [Vec::new(), Vec::new()];
            for &pass in &passes {
                let name = match pass {
                    Pass::Prompt => "cond",
                    Pass::Negative => "uncond",
                    Pass::Values => "ptb",
                    Pass::Apart => "mod",
                };
                let (v, a, _) = denoised_by(&transformer, pass, 0, sigma, video, audio)?;
                compare(&format!("video, {name}"), &v, bytes(&format!("video.{name}"))?);
                compare(&format!("audio, {name}"), &a, bytes(&format!("audio.{name}"))?);
                theirs[0].push(bytes(&format!("video.{name}"))?.to_vec());
                theirs[1].push(bytes(&format!("audio.{name}"))?.to_vec());
            }
            let scene = &transformer.scene;
            compare("the guidance alone, video", &by[0].apply(&passes, &theirs[0], &scene.video.mask), bytes("video.x0")?);
            compare("the guidance alone, audio", &by[1].apply(&passes, &theirs[1], &scene.sound.mask), bytes("audio.x0")?);
            let (v, a, took) = (0..2).map(|_| guided(&transformer, &by, 0, sigma, video, audio)).last().context("two")??;
            println!("a guided step: {:.0} ms", took.as_secs_f64() * 1e3);
            compare("guided video", &v, bytes("video.x0")?);
            compare("guided audio", &a, bytes("audio.x0")?);
        }
        "pass" => {
            let (file, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?);
            let step: usize = args[3].parse()?;
            // `--group g`: a scale for each g numbers of a row (0: bf16).
            let group: u32 =
                args.iter().position(|a| a == "--group").and_then(|i| args.get(i + 1)).map(|v| v.parse()).transpose()?.unwrap_or(Layout::GROUP);
            let (video, audio) = (reference.bytes(&format!("step.{step}.video"))?, reference.bytes(&format!("step.{step}.audio"))?);
            let sigma = f32::from_le_bytes(reference.bytes(&format!("step.{step}.sigma"))?.try_into()?);
            // The sizes of the reference's run (768 x 512, 49 frames): stage 1 at half.
            let (rows, cols) = if video.len() / 256 == 7 * 8 * 12 { (8, 12) } else { (16, 24) };
            // `--exact a,b`: products whose name holds one of these stay in bf16.
            let exact: &'static [&'static str] = match args.iter().position(|a| a == "--exact") {
                Some(i) => {
                    Box::leak(args[i + 1].split(',').map(|e| &*Box::leak(e.to_string().into_boxed_str())).collect::<Vec<_>>().into_boxed_slice())
                }
                None => &[],
            };
            let scene = Scene::whole([7, rows, cols], (audio.len() / 256) as u32, 24.0);
            let like = Layout { exact, ..Layout::of(1, group) };
            let model = scene.layout(like);
            ensure!(model.video_tokens() as usize * 256 == video.len(), "the reference is not of the size this check knows");
            let gpu = Gpu::open()?;
            println!("{} (driver {}); {} video tokens, {} audio, sigma {sigma}", gpu.caps.name, gpu.caps.driver, model.video_tokens(), model.audio);
            let context = Context { video: reference.bytes("context.video")?.to_vec(), audio: reference.bytes("context.audio")?.to_vec() };
            let transformer = Transformer::load(&gpu, &file, scene, like, &context, threads)?;
            println!(
                "the transformer ready in {:.2} s (weights {:.2} s; {:.2} GB, {} blocks of {:.2} GB streamed from the machine's memory)",
                transformer.loading.ready.as_secs_f64(),
                transformer.loading.weights.as_secs_f64(),
                transformer.weights as f64 / 1e9,
                transformer.streamed().0,
                transformer.streamed().1 as f64 / 1e9
            );
            transformer.prepare(&[sigma])?;
            // `--deep file block`: the inputs of that block's video layers (`LTX_DEEP` of `ltx_ref.py`), token by token.
            if let Some(i) = args.iter().position(|a| a == "--deep") {
                let deep = WeightFile::open(&args[i + 1])?;
                let b: u32 = args[i + 2].parse()?;
                let t = model.video_tokens() as usize;
                let layers = [
                    ("deep.attn1.in", "video: norm", "normed.video", 4096),
                    ("deep.attn1.heads", "video: heads' gates", "attended.video", 4096),
                    ("deep.attn2.in", "video: text, norm", "normed.video", 4096),
                    ("deep.attn2.heads", "video: text, heads' gates", "qkv.video", 4096),
                    ("deep.a2v.in", "video: audio to video, norm", "normed.video", 4096),
                    ("deep.a2v.heads", "video: cross, heads' gates", "cross_out.video", 2048),
                    ("deep.ff.in", "video: feed-forward, norm", "normed.video", 4096),
                    ("deep.ff.hidden", "video: feed-forward", "hidden.video", 16384),
                ];
                // The step's modulation vectors, bit for bit.
                for (stream, w) in [("video", 4096usize), ("audio", 2048)] {
                    let ours =
                        bf16s(&transformer.after(&format!("{stream}: the output's modulation"), &format!("modulation.{stream}"), video, audio)?);
                    for (key, at, rows) in [("adaln", 0, 9), ("prompt", 9, 2), ("cross", 11, 4), ("gate", 15, 1), ("embedding", 16, 1)] {
                        let Ok(want) = deep.bytes(&format!("mod.{stream}.{key}")) else { continue };
                        let want = bf16s(want);
                        let ours = &ours[at * w..][..rows * w];
                        let same = ours.iter().zip(&want).filter(|(a, b)| a == b).count();
                        let (d, worst) = apart(ours, &want);
                        println!(
                            "mod.{stream}.{key:9} {same} of {} the same; {:.5} of rms {:.3} (worst {worst:.4})",
                            want.len(),
                            d / rms(&want),
                            rms(&want)
                        );
                    }
                }
                for (key, label, buffer, width) in layers {
                    let want = bf16s(deep.bytes(key)?);
                    let ours = bf16s(&transformer.after(&format!("{b} {label}"), buffer, video, audio)?);
                    let ours = &ours[..t * width];
                    let (d, worst) = apart(ours, &want);
                    // The token furthest from the reference, relative to its own size.
                    let (token, rel) = (0..t)
                        .map(|k| {
                            let (o, w) = (&ours[k * width..][..width], &want[k * width..][..width]);
                            (k, apart(o, w).0 / rms(w).max(1e-6))
                        })
                        .fold((0, 0.0), |best, x| if x.1 > best.1 { x } else { best });
                    let t538 = apart(&ours[538 * width..][..width], &want[538 * width..][..width]).0 / rms(&want[538 * width..][..width]);
                    println!(
                        "{key:18} {:.4} of rms {:.3} (worst {worst:.3}); token {token} the furthest at {rel:.4}; token 538 at {t538:.4}",
                        d / rms(&want),
                        rms(&want)
                    );
                }
                return Ok(());
            }
            // `--alone file`: each block the file holds the one before of, run alone from the reference's streams.
            if let Some(i) = args.iter().position(|a| a == "--alone") {
                let blocks = WeightFile::open(&args[i + 1])?;
                for b in 1..Layout::BLOCKS {
                    let (Ok(in_v), Ok(want_v)) = (blocks.bytes(&format!("block.{}.video", b - 1)), blocks.bytes(&format!("block.{b}.video"))) else {
                        continue;
                    };
                    let (in_a, want_a) = (blocks.bytes(&format!("block.{}.audio", b - 1))?, blocks.bytes(&format!("block.{b}.audio"))?);
                    let (v, a) = transformer.block_alone(b, in_v, in_a)?;
                    let (v, a, want_v, want_a, in_v) = (bf16s(&v), bf16s(&a), bf16s(want_v), bf16s(want_a), bf16s(in_v));
                    // What the block adds, ours against the reference's.
                    let added: Vec<f32> = v.iter().zip(&in_v).map(|(x, y)| x - y).collect();
                    let want_added: Vec<f32> = want_v.iter().zip(&in_v).map(|(x, y)| x - y).collect();
                    println!(
                        "block {b:2} alone: video {:.4} of rms {:.3}, what it adds {:.4} of rms {:.3}; audio {:.4}",
                        apart(&v, &want_v).0 / rms(&want_v),
                        rms(&want_v),
                        apart(&added, &want_added).0 / rms(&want_added),
                        rms(&want_added),
                        apart(&a, &want_a).0 / rms(&want_a)
                    );
                }
                return Ok(());
            }
            // `--blocks file`: the streams after each block the file holds (`LTX_BLOCKS` of `ltx_ref.py`).
            if let Some(i) = args.iter().position(|a| a == "--blocks") {
                let blocks = WeightFile::open(&args[i + 1])?;
                for b in 0..Layout::BLOCKS {
                    let Ok(want_v) = blocks.bytes(&format!("block.{b}.video")) else { continue };
                    let want_a = blocks.bytes(&format!("block.{b}.audio"))?;
                    let (v, a) = transformer.streams_after(b, video, audio)?;
                    let (v, a, want_v, want_a) = (bf16s(&v), bf16s(&a), bf16s(want_v), bf16s(want_a));
                    let (dv, wv) = apart(&v, &want_v);
                    let (da, wa) = apart(&a, &want_a);
                    println!(
                        "block {b:2}: video {:.4} of rms {:.3} (worst {wv:.3}), audio {:.4} of rms {:.3} (worst {wa:.3})",
                        dv / rms(&want_v),
                        rms(&want_v),
                        da / rms(&want_a),
                        rms(&want_a)
                    );
                    // Where the video is furthest, and the largest values there.
                    let (at, _) = v
                        .iter()
                        .zip(&want_v)
                        .enumerate()
                        .fold((0, 0.0f32), |best, (i, (x, y))| if (x - y).abs() > best.1 { (i, (x - y).abs()) } else { best });
                    let big = want_v.iter().filter(|x| x.abs() > 100.0).count();
                    let token_rms = |x: &[f32], t: usize| rms(&x[t * 4096..][..4096]);
                    let t = at / 4096;
                    println!(
                        "    furthest at token {t} channel {}: {} against {}; that token's rms {:.2} against {:.2}; {big} values over 100",
                        at % 4096,
                        v[at],
                        want_v[at],
                        token_rms(&v, t),
                        token_rms(&want_v, t)
                    );
                }
                return Ok(());
            }
            let (v, a, first) = transformer.pass(0, video, audio)?;
            let took = (0..2).map(|_| transformer.pass(0, video, audio).map(|r| r.2)).collect::<Result<Vec<_>>>()?.into_iter().min().unwrap_or(first);
            println!(
                "a pass: {:.0} ms the first time, {:.0} ms after ({:.1} TFLOPS)",
                first.as_secs_f64() * 1e3,
                took.as_secs_f64() * 1e3,
                model.flops() / took.as_secs_f64() / 1e12
            );
            for (label, latent, velocity, key) in [("video", video, &v, "video_x0"), ("audio", audio, &a, "audio_x0")] {
                let ours = bf16s(&Layout::denoised(latent, velocity, |_| sigma));
                let want = bf16s(reference.bytes(&format!("step.{step}.{key}"))?);
                let (d, worst) = apart(&ours, &want);
                // The prediction's own size, and how far the latents it was given are from it (what a step moves).
                let given = bf16s(latent);
                println!(
                    "{label} prediction (rms {:.4}): {d:.5} apart ({:.4} of rms, worst {worst:.3}); the input is {:.4} from it",
                    rms(&want),
                    d / rms(&want),
                    apart(&given, &want).0
                );
                // The video frame by frame: a part of the model that differs on some frames shows here.
                if label == "video" {
                    let per = (model.rows * model.cols * 128) as usize;
                    let frames: Vec<String> = (0..model.frames as usize)
                        .map(|f| format!("{:.3}", apart(&ours[f * per..][..per], &want[f * per..][..per]).0 / rms(&want[f * per..][..per])))
                        .collect();
                    println!("    by frame: {}", frames.join(" "));
                }
            }
        }
        // diffusion-time <vae> <frames> <rows> <cols> [keyframe ..]: the diffusion decoder's time on latents of so many
        // cells, whole and by kinds of call (`DIFFUSE_PROFILE=1`, each call run alone).
        "diffusion-time" => {
            use diffuse_models::flux2::to_bf16;
            use diffuse_models::ltx_diffusion_vae::Whole;
            let file = WeightFile::open(&args[1])?;
            let sizes: Vec<u32> = args[2..].iter().map(|v| v.parse()).collect::<Result<_, _>>()?;
            let (shape, places) = ([sizes[0], sizes[1], sizes[2]], &sizes[3..]);
            let gpu = Gpu::open()?;
            let decoder = Whole::load(&gpu, &file, shape, places, false)?;
            println!(
                "{}: {:?} pixels, {} keyframes; {:.2} GB, ready in {:.2} s",
                gpu.caps.name,
                decoder.model.pixels(),
                places.len(),
                decoder.bytes() as f64 / 1e9,
                decoder.loading.ready.as_secs_f64()
            );
            let mut state = 1u32;
            let mut numbers = |planes: u32| -> Vec<u8> {
                (0..planes * shape[1] * shape[2] * 128)
                    .flat_map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        to_bf16((state >> 8) as f32 / (1u32 << 23) as f32 - 1.0).to_le_bytes()
                    })
                    .collect()
            };
            let (latent, keys) = (numbers(shape[0]), numbers(places.len() as u32));
            decoder.give(&latent, &keys)?;
            decoder.seed(1)?;
            let calls = decoder.plan().calls.len();
            let times: Vec<f64> = (0..5).map(|_| decoder.run(0..calls).map(|t| t.as_secs_f64())).collect::<Result<_>>()?;
            println!("{calls} calls: {:.3?} s; {:.1} TFLOP", times, decoder.plan().flops() / 1e12);
            if std::env::var_os("DIFFUSE_PROFILE").is_some() {
                let mut kinds: std::collections::BTreeMap<String, (f64, f64, u32)> = Default::default();
                for i in 0..calls {
                    let call = &decoder.plan().calls[i];
                    let what = call.label.rsplit(": ").next().unwrap_or_default();
                    let place = call.label.split('.').take(3).collect::<Vec<_>>();
                    let place = if place.len() < 2 {
                        "".into()
                    } else if place[1] == "diff_blocks" {
                        "blocks".to_string()
                    } else {
                        place[1..].join(".")
                    };
                    let took = decoder.run(i..i + 1)?.min(decoder.run(i..i + 1)?).as_secs_f64();
                    let kind = kinds.entry(format!("{place} {what}")).or_default();
                    *kind = (kind.0 + took, kind.1 + call.flops, kind.2 + 1);
                }
                let mut kinds: Vec<_> = kinds.into_iter().collect();
                kinds.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                println!("each alone: {:.3} s", kinds.iter().map(|k| k.1.0).sum::<f64>());
                for (name, (took, flops, count)) in kinds.iter().take(30) {
                    println!("  {:7.1} ms {:5} calls {:6.1} TFLOPS  {name}", took * 1e3, count, flops / took / 1e12);
                }
            }
        }
        // decoders <diffusion vae> <conv vae> <reference> <folder>: the reference's clip by each decoder, the diffusion one
        // with and without its keyframes: the times, and the frames written to the folder (`name.rgb`).
        "decoders" => {
            use diffuse_models::flux2::to_bf16;
            use diffuse_models::ltx_pipeline::{DECODE_OVERLAP, DECODE_TILE};
            let (file, conv, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?, WeightFile::open(&args[3])?);
            let folder = std::path::Path::new(&args[4]);
            let numbers = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
                let t = reference.get(name).with_context(|| format!("no {name}"))?;
                Ok((diffuse_weights::to_floats(&t.dtype, reference.bytes(name)?)?, t.shape.iter().map(|&v| v as usize).collect()))
            };
            let tokens = |name: &str| -> Result<(Vec<u8>, [u32; 3])> {
                let (v, s) = numbers(name)?;
                let cells = s[1] * s[2] * s[3];
                let out = (0..cells).flat_map(|i| (0..s[0]).map(move |c| c * cells + i)).flat_map(|at| to_bf16(v[at]).to_le_bytes()).collect();
                Ok((out, [s[1] as u32, s[2] as u32, s[3] as u32]))
            };
            let ((latent, shape), (keys, _)) = (tokens("clip.latent")?, tokens("clip.keys")?);
            let places: Vec<u32> = numbers("clip.positions")?.0.iter().map(|&v| v as u32).collect();
            let gpu = Gpu::open()?;
            for (name, places, keys) in [("diffusion", &[][..], &[][..]), ("diffusion.with", &places, &keys)] {
                let decoder = diffuse_models::ltx_diffusion_vae::Decoder::load(&gpu, &file, shape, places)?;
                let (frames, took) = decoder.decode(&latent, keys, 7)?;
                println!("{name}: {:.3} s on the card", took.as_secs_f64());
                std::fs::write(folder.join(format!("{name}.rgb")), frames)?;
            }
            let tiles = Grid::new(shape, DECODE_TILE, DECODE_OVERLAP)?;
            let [frames, rows, cols] = tiles.tile();
            let (frames, took) = Decoder::load(&gpu, &conv, VideoDecoder { frames, rows, cols })?.decode_tiled(&latent, &tiles)?;
            println!("conv: {:.3} s on the card", took.as_secs_f64());
            std::fs::write(folder.join("conv.rgb"), frames)?;
        }
        // diffusion-tiles <vae> <reference> <case> <GB> [GB ..]: a clip decoded whole, then as a card of so many GB would
        // have to: each way's tiles, its time, and how far its frames are from the whole's and from the makers'.
        "diffusion-tiles" => {
            use diffuse_models::ltx_diffusion_vae::Decoder;
            let (file, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?);
            let case = &args[3];
            use diffuse_models::flux2::to_bf16;
            let numbers = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
                let t = reference.get(name).with_context(|| format!("no {name}"))?;
                Ok((diffuse_weights::to_floats(&t.dtype, reference.bytes(name)?)?, t.shape.iter().map(|&v| v as usize).collect()))
            };
            let tokens = |name: &str| -> Result<(Vec<u8>, [u32; 3])> {
                let (v, s) = numbers(name)?;
                let cells = s[1] * s[2] * s[3];
                let out = (0..cells).flat_map(|i| (0..s[0]).map(move |c| c * cells + i)).flat_map(|at| to_bf16(v[at]).to_le_bytes()).collect();
                Ok((out, [s[1] as u32, s[2] as u32, s[3] as u32]))
            };
            // (`9x20x30`: numbers without a picture, for the time alone.)
            let sizes: Vec<u32> = case.split('x').filter_map(|v| v.parse().ok()).collect();
            let (latent, shape, keys, places) = if let [f, r, c] = sizes[..] {
                let made = (0..f * r * c * 128).flat_map(|i| to_bf16((i as f32 * 12.9898).sin()).to_le_bytes()).collect();
                (made, [f, r, c], Vec::new(), Vec::new())
            } else {
                let base = case.trim_end_matches(".with");
                let (latent, shape) = tokens(&format!("{base}.latent"))?;
                let with = case.ends_with(".with");
                let keys = if with { tokens(&format!("{base}.keys"))?.0 } else { Vec::new() };
                let places = if with { numbers(&format!("{base}.positions"))?.0.iter().map(|&v| v as u32).collect() } else { Vec::new() };
                (latent, shape, keys, places)
            };
            println!("{case}: latent {shape:?}, keyframes {places:?}");
            let gpu = Gpu::open()?;
            let mut first: Option<Vec<u8>> = None;
            for gb in std::iter::once("1000").chain(args[4..].iter().map(String::as_str)) {
                // (Set before any thread of the decoder's own is started.)
                unsafe { std::env::set_var("DIFFUSE_MEMORY", gb) };
                let start = std::time::Instant::now();
                let decoder = Decoder::load(&gpu, &file, shape, &places)?;
                let loaded = start.elapsed();
                let begun = std::time::Instant::now();
                let (frames, card) = decoder.decode(&latent, &keys, 7)?;
                let (all, decoding) = (start.elapsed(), begun.elapsed());
                let near = first.as_ref().map_or(f64::INFINITY, |f| {
                    let off: f64 = f.iter().zip(&frames).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>() / f.len() as f64;
                    10.0 * (255.0f64.powi(2) / off).log10()
                });
                println!(
                    "  {gb} GB: tiles {:?}, {:.3} s on the card, {:.2} s to decode, {:.2} s in all (loading {:.2}); {near:.1} dB from the whole's",
                    decoder.tiles(),
                    card.as_secs_f64(),
                    decoding.as_secs_f64(),
                    all.as_secs_f64(),
                    loaded.as_secs_f64()
                );
                first.get_or_insert(frames);
            }
        }
        // diffusion <vae> <reference> [case ..]: the diffusion decoder layer by layer against `ltx_ref.py decode`'s.
        "diffusion" => {
            use diffuse_models::flux2::to_bf16;
            use diffuse_models::ltx_diffusion_vae::{Whole, noise_patches};
            let (file, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?);
            let gpu = Gpu::open()?;
            println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
            let all = ["large", "large.with", "small", "small.with", "clip", "clip.with"].map(String::from).to_vec();
            for case in if args.len() > 3 { args[3..].to_vec() } else { all } {
                let base = if case.starts_with("clip") { "clip" } else { case.as_str() };
                let with = case.ends_with(".with");
                let numbers = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
                    let t = reference.get(name).with_context(|| format!("no {name}"))?;
                    Ok((diffuse_weights::to_floats(&t.dtype, reference.bytes(name)?)?, t.shape.iter().map(|&v| v as usize).collect()))
                };
                // (Channels first there, tokens here.)
                let tokens = |name: &str| -> Result<(Vec<u8>, [u32; 3])> {
                    let (v, s) = numbers(name)?;
                    let cells = s[1] * s[2] * s[3];
                    let out = (0..cells).flat_map(|i| (0..s[0]).map(move |c| c * cells + i)).flat_map(|at| to_bf16(v[at]).to_le_bytes()).collect();
                    Ok((out, [s[1] as u32, s[2] as u32, s[3] as u32]))
                };
                let (latent, shape) = tokens(&format!("{base}.latent"))?;
                let (keys, places) = if with {
                    (tokens(&format!("{base}.keys"))?.0, numbers(&format!("{base}.positions"))?.0.iter().map(|&v| v as u32).collect())
                } else {
                    (Vec::new(), Vec::new())
                };
                let decoder = Whole::load(&gpu, &file, shape, &places, true)?;
                let patches = |name: &str| -> Result<Vec<u8>> {
                    let (v, s) = numbers(name)?;
                    Ok(noise_patches(&v, s[1], s[2], s[3]))
                };
                decoder.noise(&patches(&format!("{case}.noise"))?, &if with { patches(&format!("{case}.noise.keys"))? } else { Vec::new() })?;
                decoder.give(&latent, &keys)?;
                println!(
                    "{case}: {shape:?}, keyframes {places:?}; {} calls, {:.2} GB, ready in {:.2} s",
                    decoder.plan().calls.len(),
                    decoder.bytes() as f64 / 1e9,
                    decoder.loading.ready.as_secs_f64()
                );
                let mut at = 0;
                for mark in &decoder.marks {
                    let name = format!("{case}.{}", mark.name);
                    if reference.get(&name).is_none() {
                        continue;
                    }
                    let (want, shape) = numbers(&name)?;
                    // (The fourth stage's: with its last layer in the makers' `combined` way, without in the `chunked` one.)
                    if !shape.iter().map(|&v| v as u32).eq(mark.shape) {
                        println!("  {:14} is {shape:?} there, {:?} here", mark.name, mark.shape);
                        continue;
                    }
                    decoder.run(at..mark.calls)?;
                    at = mark.calls;
                    let ours = bf16s(&decoder.read(mark)?);
                    let (d, worst) = apart(&ours, &want);
                    println!("  {:14} {:.5} of rms, worst {worst:.3} (rms {:.3})", mark.name, d / rms(&want), rms(&want));
                    if let Some(folder) = std::env::var_os("DIFFUSE_DUMP") {
                        std::fs::write(std::path::Path::new(&folder).join(&name), decoder.read(mark)?)?;
                    }
                    // (`DIFFUSE_EXACT=1`: what comes next begins from their numbers, so that each stretch's own error shows.)
                    if std::env::var_os("DIFFUSE_EXACT").is_some() {
                        let bytes: Vec<u8> = want.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect();
                        decoder.write(mark, &bytes)?;
                    }
                }
                let end = decoder.plan().calls.len();
                decoder.run(at..end)?;
                let ours = decoder.frames()?;
                let bytes = |name: &str| -> Result<Vec<u8>> {
                    let t = reference.get(name).with_context(|| format!("no {name}"))?;
                    if t.dtype == diffuse_weights::Dtype::U8 {
                        return Ok(reference.bytes(name)?.to_vec());
                    }
                    let (v, s) = numbers(name)?;
                    let cells = s[1] * s[2] * s[3];
                    Ok((0..cells).flat_map(|i| (0..3).map(move |c| c * cells + i)).map(|at| diffuse_models::ltx_video::byte(v[at])).collect())
                };
                let psnr = |a: &[u8], b: &[u8]| {
                    let sum: f64 = a.iter().zip(b).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum();
                    10.0 * (255f64.powi(2) * a.len() as f64 / sum.max(1e-9)).log10()
                };
                let theirs = bytes(&format!("{case}.pixels"))?;
                ensure!(ours.len() == theirs.len(), "{} bytes here, {} there", ours.len(), theirs.len());
                print!("  the frames: {:.1} dB from theirs", psnr(&ours, &theirs));
                for other in ["pixels.bf16", "tiled"] {
                    if let Ok(other_bytes) = bytes(&format!("{case}.{other}")) {
                        print!("; their {other}: {:.1} dB", psnr(&other_bytes, &theirs));
                    }
                }
                let times: Vec<f64> = (0..3).map(|_| decoder.run(0..end).map(|t| t.as_secs_f64())).collect::<Result<_>>()?;
                println!("; {:.3} s on the card", times.into_iter().fold(f64::MAX, f64::min));
            }
        }
        "upsample" | "decode" => {
            // The reference's latents are channels first (`[128][frames][rows][cols]`); the plans take tokens.
            let tokens = |bytes: &[u8], shape: &[u64]| -> Vec<u8> {
                let (c, f, h, w) = (shape[0] as usize, shape[1] as usize, shape[2] as usize, shape[3] as usize);
                let mut out = vec![0u8; bytes.len()];
                for ch in 0..c {
                    for p in 0..f * h * w {
                        let (from, to) = (2 * (ch * f * h * w + p), 2 * (p * c + ch));
                        out[to..to + 2].copy_from_slice(&bytes[from..from + 2]);
                    }
                }
                out
            };
            let gpu = Gpu::open()?;
            println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
            if args[0] == "upsample" {
                let (file, vae, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?, WeightFile::open(&args[3])?);
                let shape = reference.get("upsampler.in").context("no upsampler.in")?.shape.clone();
                let model =
                    diffuse_models::ltx_video::Upsampler { frames: shape[1] as u32, rows: shape[2] as u32, cols: shape[3] as u32, time: false };
                let up = Upsampler::load(&gpu, &file, &vae, model)?;
                println!("the upsampler ready in {:.2} s", up.loading.ready.as_secs_f64());
                let input = tokens(reference.bytes("upsampler.in")?, &shape);
                let (ours, first) = up.upsample(&input)?;
                let (_, took) = up.upsample(&input)?;
                let want = tokens(reference.bytes("upsampler.out")?, &reference.get("upsampler.out").context("no upsampler.out")?.shape);
                let (ours, want) = (bf16s(&ours), bf16s(&want));
                let (d, worst) = apart(&ours, &want);
                println!(
                    "upsampled in {:.1} ms ({:.1} the first time): {:.4} of rms {:.3} apart (worst {worst:.3})",
                    took.as_secs_f64() * 1e3,
                    first.as_secs_f64() * 1e3,
                    d / rms(&want),
                    rms(&want)
                );
                // Against the exact numbers (`ltx_ref.py exact`), if given: ours, and the reference's own bf16 runs.
                if let Some(exact) = args.get(4) {
                    let exact = WeightFile::open(exact)?;
                    let shape = exact.get("upsampler.f32").context("no upsampler.f32")?.shape.clone();
                    let floats = |name: &str| -> Result<Vec<f32>> {
                        let b = exact.bytes(name)?;
                        let all: Vec<f32> = b.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect();
                        // channels first to tokens
                        let (c, n) = (shape[0] as usize, all.len() / shape[0] as usize);
                        Ok((0..n * c).map(|i| all[(i % c) * n + i / c]).collect())
                    };
                    let truth = floats("upsampler.f32")?;
                    let size = rms(&truth);
                    println!(
                        "  against f32: ours {:.4}, the reference's bf16 {:.4}, its saved run {:.4} (of rms)",
                        apart(&ours, &truth).0 / size,
                        apart(&floats("upsampler.bf16")?, &truth).0 / size,
                        apart(&want, &truth).0 / size
                    );
                }
            } else {
                let (vae, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?);
                let latent = reference.bytes("step.10.video_x0")?;
                let model = VideoDecoder { frames: 7, rows: 16, cols: 24 };
                ensure!(latent.len() == 7 * 16 * 24 * 256, "the reference's last latent is not 7 x 16 x 24");
                let decoder = Decoder::load(&gpu, &vae, model)?;
                println!(
                    "the decoder ready in {:.2} s (weights {:.2} s)",
                    decoder.loading.ready.as_secs_f64(),
                    decoder.loading.weights.as_secs_f64()
                );
                let (frames, first) = decoder.decode(latent)?;
                let (_, took) = decoder.decode(latent)?;
                // The reference's frames, 0 to 1 in bf16, against ours as bytes over 255.
                let want = bf16s(reference.bytes("frames")?);
                let ours: Vec<f32> = frames.iter().map(|v| *v as f32 / 255.0).collect();
                let (d, worst) = apart(&ours, &want);
                let (f, h, w) = model.pixels();
                let psnr = 10.0 * (1.0 / (d * d)).log10();
                println!(
                    "decoded {f} frames of {w} x {h} in {:.0} ms ({:.0} the first time): {d:.4} apart (worst {worst:.3}), PSNR {psnr:.1} dB",
                    took.as_secs_f64() * 1e3,
                    first.as_secs_f64() * 1e3
                );
                if let Some(exact) = args.get(3) {
                    let exact = WeightFile::open(exact)?;
                    let floats = |name: &str| -> Result<Vec<f32>> {
                        Ok(exact.bytes(name)?.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect())
                    };
                    let truth = floats("frames.f32")?;
                    let psnr = |a: &[f32]| 10.0 * (1.0 / apart(a, &truth).0.powi(2)).log10();
                    // (Ours are bytes: the truth's own truncation to bytes, for scale.)
                    let truncated: Vec<f32> = truth.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).floor() / 255.0).collect();
                    println!(
                        "  PSNR against f32: ours {:.1} dB, the reference's bf16 {:.1}, its saved run {:.1}; f32 truncated to bytes {:.1}",
                        psnr(&ours),
                        psnr(&floats("frames.bf16")?),
                        psnr(&want),
                        psnr(&truncated)
                    );
                    // The decoder's last numbers in floats (the HDR pipeline's), against the truth unrounded, and
                    // the same numbers rounded to bf16 as the SDR path rounds them.
                    let tiles = Grid::new([7, 16, 24], [7, 16, 24], [0, 0, 0])?;
                    let mut float = vec![0f32; truth.len()];
                    let per = (w * h * 3) as usize;
                    decoder.decode_tiled_with(latent, &tiles, true, &mut Watch::none(), &mut |t, values: &[f32]| {
                        for (o, v) in float[t * per..][..per].iter_mut().zip(values) {
                            *o = ((v + 1.0) / 2.0).clamp(0.0, 1.0);
                        }
                        Ok(())
                    })?;
                    let rounded: Vec<f32> =
                        float.iter().map(|v| ((diffuse_models::ltx_video::bf16(v * 2.0 - 1.0) + 1.0) / 2.0).clamp(0.0, 1.0)).collect();
                    println!("  in floats: ours {:.1} dB; rounded to bf16 {:.1}", psnr(&float), psnr(&rounded));
                }
                // The first and the middle frame as pictures, ours and the reference's, to look at.
                for (label, data) in [("ours", frames.clone()), ("reference", want.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect())] {
                    for frame in [0usize, (f / 2) as usize] {
                        let size = (h * w * 3) as usize;
                        let path = format!("ref/fox_{label}_{frame}.ppm");
                        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
                        ppm.extend_from_slice(&data[frame * size..(frame + 1) * size]);
                        std::fs::write(&path, ppm)?;
                    }
                }
            }
        }
        "progress" => progress(&args[1..])?,
        "floats" => floats(&args[1..])?,
        "listen" => {
            // listen <audio vae> <sound reference>: a sound resampled, its spectrogram, and its latent tokens, each against
            // the makers' (`ltx_ref.py listen`), each from the reference's step before and then from the sound itself.
            let (file, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?);
            let floats =
                |name: &str| -> Result<Vec<f32>> { Ok(reference.bytes(name)?.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect()) };
            let stereo = |v: Vec<f32>| -> [Vec<f32>; 2] { [v[..v.len() / 2].to_vec(), v[v.len() / 2..].to_vec()] };
            let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
            let rate = u32::from_le_bytes(reference.bytes("rate")?.try_into()?);
            let (sound, want16) = (stereo(floats("sound")?), floats("sound16")?);
            println!("{} samples a side at {rate} Hz", sound[0].len());
            let ours = [0, 1].map(|s| diffuse_models::ltx_listen::resampled(&sound[s], rate, 16000)).concat();
            near("at 16 kHz", &ours, &want16);
            // (Theirs is sides x rows x bins; ours a row's two sides.)
            let mel = floats("mel")?;
            let rows = mel.len() / 128;
            let theirs: Vec<f32> = (0..rows).flat_map(|r| [0, rows].map(|s| (s + r) * 64)).flat_map(|at| mel[at..at + 64].to_vec()).collect();
            let ours = diffuse_models::ltx_listen::log_mel(&stereo(want16), threads)?;
            near("the spectrogram", &ours, &theirs);
            let gpu = Gpu::open()?;
            println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
            let bf16 = |bytes: &[u8]| -> Vec<f32> {
                bytes.as_chunks::<2>().0.iter().map(|b| diffuse_models::flux2::from_bf16(u16::from_le_bytes(*b))).collect()
            };
            let (latent, exact) = (bf16(reference.bytes("latent")?), floats("latent.float")?);
            near("their bf16 encoder against their f32", &latent, &exact);
            near("the encoder", &bf16(&diffuse_models::ltx_listen::encode_mel(&gpu, &file, &theirs)?), &exact);
            let start = std::time::Instant::now();
            let ours = diffuse_models::ltx_listen::encode(&gpu, &file, &sound, rate, threads)?;
            println!("the sound to tokens in {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
            near("from the sound", &bf16(&ours), &exact);
        }
        "sound" => {
            // sound <audio vae> <video reference> [<audio reference>] [--snake-bf16] [--single]: the last audio latent decoded,
            // against the reference's waveform; with the audio reference (`ltx_ref.py audio`), stage by stage.
            let (file, reference) = (WeightFile::open(&args[1])?, WeightFile::open(&args[2])?);
            let gpu = Gpu::open()?;
            println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
            let latent = reference.bytes("step.10.audio_x0")?;
            let tokens = (latent.len() / 256) as u32;
            let mut model = diffuse_models::ltx_audio::AudioDecoder::new(tokens);
            model.snake_rounded = args.iter().any(|a| a == "--snake-bf16");
            model.split = !args.iter().any(|a| a == "--single");
            let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
            let decoder = SoundDecoder::load(&gpu, &file, model, threads)?;
            println!(
                "the sound decoder ready in {:.2} s (weights {:.2} s)",
                decoder.loading.ready.as_secs_f64(),
                decoder.loading.weights.as_secs_f64()
            );
            let _ = decoder.decode(latent)?;
            let sound = decoder.decode(latent)?;
            let floats = |f: &WeightFile, name: &str| -> Result<Vec<f32>> {
                Ok(f.bytes(name)?.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect())
            };
            // Signal to noise, in dB: the reference's power over the difference's.
            let snr = |ours: &[f32], want: &[f32]| {
                let (signal, noise): (f64, f64) =
                    ours.iter().zip(want).fold((0.0, 0.0), |(s, n), (a, b)| (s + (*b as f64).powi(2), n + ((a - b) as f64).powi(2)));
                10.0 * (signal / noise.max(1e-30)).log10()
            };
            let both = |s: &[Vec<f32>; 2]| -> Vec<f32> { s.concat() };
            let want = floats(&reference, "waveform")?;
            let ours = both(&sound.samples);
            let worst = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!(
                "{} tokens: {} samples at 48 kHz, card {:.1} ms, CPU {:.1} ms; against the reference: SNR {:.1} dB, worst {worst:.4}",
                tokens,
                sound.samples[0].len(),
                sound.card.as_secs_f64() * 1e3,
                sound.cpu.as_secs_f64() * 1e3,
                snr(&ours, &want)
            );
            if let Some(stages) = args.get(3).filter(|a| !a.starts_with("--")) {
                let stages = WeightFile::open(stages)?;
                // The decoder's spectrogram: [side][row][bin] in the reference, rows of [left, right] ours.
                let by_side =
                    |rows: &[[Vec<f32>; 2]]| -> Vec<f32> { [0, 1].iter().flat_map(|&s| rows.iter().flat_map(move |r| r[s].clone())).collect() };
                let t = tokens;
                for (name, frames, bins, channels) in [
                    ("conv_in", t, 16, 512),
                    ("mid.block_1.conv2", t, 16, 512),
                    ("mid.block_2.conv2", t, 16, 512),
                    ("up.2.block.0.conv2", t, 16, 512),
                    ("up.2.upsample.conv", 2 * t - 1, 32, 512),
                    ("up.1.block.0.conv2", 2 * t - 1, 32, 256),
                    ("up.1.upsample.conv", 4 * t - 3, 64, 256),
                    ("up.0.block.2.conv2", 4 * t - 3, 64, 128),
                    ("conv_out", 4 * t - 3, 64, 2),
                ] {
                    let key = format!("probe.audio_vae.decoder.{}", name.trim_end_matches(".conv2").trim_end_matches(".conv"));
                    let want = floats(&stages, &key)?;
                    // (conv_out's 16 channels on the card, the first two the file's.)
                    let wide = if channels == 2 { 16 } else { channels };
                    let ours = decoder.probe(latent, &format!("audio_vae.decoder.{name}"), frames, bins, wide)?;
                    let ours = &ours[..want.len()];
                    println!("  {name}: SNR {:.1} dB (rms {:.3})", snr(ours, &want), rms(&want));
                }
                println!("  spectrogram: SNR {:.1} dB", snr(&by_side(&decoder.spectrogram()?), &floats(&stages, "mel")?));
                use diffuse_spirv::Elem::{F16, F32};
                let r = 4 * tokens - 3;
                let v = "vocoder.vocoder";
                for (key, label, len, channels, elem, row) in [
                    ("conv_pre", format!("{v}.conv_pre: convolution"), r, 1536, F32, 32),
                    ("ups.0", format!("{v}.ups.0: transposed"), 5 * r, 768, F32, 32),
                    ("resblocks.0.acts1.0", format!("{v}.resblocks.0.acts1.0: Snake"), 5 * r, 768, F16, 32),
                    ("resblocks.0.convs1.0", format!("{v}.resblocks.0.convs1.0: convolution"), 5 * r, 768, F32, 32),
                    ("resblocks.0", format!("{v}.resblocks.0.convs2.2: convolution"), 5 * r, 768, F32, 32),
                    ("resblocks.1", format!("{v}.resblocks.1.convs2.2: convolution"), 5 * r, 768, F32, 32),
                    ("ups.1", format!("{v}.ups.1: transposed"), 10 * r, 384, F32, 32),
                    ("resblocks.17", format!("{v}.resblocks.17.convs2.2: convolution"), 160 * r, 32, F32, 32),
                    ("act_post", format!("{v}.act_post: Snake"), 160 * r, 32, F16, 32),
                    ("conv_post", format!("{v}.conv_post: convolution"), 160 * r, 16, F32, 0),
                ] {
                    let want = floats(&stages, &format!("probe.{v}.{key}"))?;
                    let ours = decoder.probe_line(latent, None, &label, len, channels, elem, row)?;
                    // (The card's channels past the file's are padding.)
                    let ours = &ours[..want.len()];
                    println!("  {key}: SNR {:.1} dB (rms {:.3}, ours {:.3})", snr(ours, &want), rms(&want), rms(ours));
                }
                println!("  16 kHz: SNR {:.1} dB", snr(&both(&sound.wave16), &floats(&stages, "wave16")?));
                // The vocoders alone, from the reference's own spectrograms ([side][row][bin] there).
                let rows_of = |flat: Vec<f32>, rows: usize| -> Vec<[Vec<f32>; 2]> {
                    (0..rows).map(|r| [0, 1].map(|s| flat[(s * rows + r) * 64..(s * rows + r + 1) * 64].to_vec())).collect()
                };
                let r16 = (4 * tokens - 3) as usize;
                let (wave16, residual) = decoder.vocode(&rows_of(floats(&stages, "mel")?, r16), &rows_of(floats(&stages, "bwe_mel")?, 2 * r16))?;
                println!(
                    "  from the reference's spectrograms: 16 kHz SNR {:.1} dB, residual SNR {:.1} dB",
                    snr(&both(&wave16), &floats(&stages, "wave16")?),
                    snr(&both(&residual), &floats(&stages, "residual")?)
                );
                let ref_mel = rows_of(floats(&stages, "mel")?, r16);
                let v = "vocoder.vocoder";
                let r = r16 as u32;
                for (key, label, len, channels) in [
                    ("ups.0", format!("{v}.ups.0: transposed"), 5 * r, 768),
                    ("resblocks.0", format!("{v}.resblocks.0.convs2.2: convolution"), 5 * r, 768),
                    ("resblocks.1", format!("{v}.resblocks.1.convs2.2: convolution"), 5 * r, 768),
                    ("ups.1", format!("{v}.ups.1: transposed"), 10 * r, 384),
                ] {
                    let want = floats(&stages, &format!("probe.{v}.{key}"))?;
                    let ours = decoder.probe_line(&[], Some(&ref_mel), &label, len, channels, F32, 32)?;
                    println!("  vocoder from theirs, {key}: SNR {:.1} dB", snr(&ours[..want.len()], &want));
                }
                let bwe_mel = rows_of(floats(&stages, "bwe_mel")?, 2 * r16);
                let e = "vocoder.bwe_generator";
                let r = 2 * r16 as u32;
                for (key, label, len, channels, elem, row) in [
                    ("conv_pre", format!("{e}.conv_pre: convolution"), r, 512, F32, 32),
                    ("ups.0", format!("{e}.ups.0: transposed"), 6 * r, 256, F32, 32),
                    ("resblocks.0", format!("{e}.resblocks.0.convs2.2: convolution"), 6 * r, 256, F32, 32),
                    ("resblocks.1", format!("{e}.resblocks.1.convs2.2: convolution"), 6 * r, 256, F32, 32),
                    ("resblocks.2", format!("{e}.resblocks.2.convs2.2: convolution"), 6 * r, 256, F32, 32),
                    ("ups.1", format!("{e}.ups.1: transposed"), 30 * r, 128, F32, 32),
                    ("ups.4", format!("{e}.ups.4: transposed"), 240 * r, 16, F32, 32),
                    ("conv_post", format!("{e}.conv_post: convolution"), 240 * r, 16, F32, 0),
                ] {
                    let want = floats(&stages, &format!("probe.{e}.{key}"))?;
                    let ours = decoder.probe_line(latent, Some(&bwe_mel), &label, len, channels, elem, row)?;
                    let ours = &ours[..want.len()];
                    println!("  extension {key}: SNR {:.1} dB (rms {:.4}, ours {:.4})", snr(ours, &want), rms(&want), rms(ours));
                    if key == "resblocks.1" {
                        // Where the error is: by tenths of the line, and the worst channels.
                        let (len, ch) = (len as usize, channels as usize);
                        let tenths: Vec<String> = (0..10)
                            .map(|t| {
                                let (a, b) = (t * len / 10, (t + 1) * len / 10);
                                let (o, w): (Vec<f32>, Vec<f32>) =
                                    (0..ch.min(want.len() / len)).flat_map(|c| (a..b).map(move |r| c * len + r)).map(|i| (ours[i], want[i])).unzip();
                                format!("{:.0}", snr(&o, &w))
                            })
                            .collect();
                        let mut by_channel: Vec<(f64, usize)> =
                            (0..ch).map(|c| (snr(&ours[c * len..(c + 1) * len], &want[c * len..(c + 1) * len]), c)).collect();
                        by_channel.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                        println!("    by tenths: {} dB; worst channels {:?}", tenths.join(" "), &by_channel[..6]);
                    }
                }
                println!("  extension's spectrogram: SNR {:.1} dB", snr(&by_side(&sound.mel), &floats(&stages, "bwe_mel")?));
                println!("  residual: SNR {:.1} dB", snr(&both(&sound.residual), &floats(&stages, "residual")?));
                println!(
                    "  48 kHz against the float vocoder: SNR {:.1} dB (the reference's own: {:.1} dB)",
                    snr(&ours, &floats(&stages, "waveform.float")?),
                    snr(&want, &floats(&stages, "waveform.float")?)
                );
                // Against their run with a float32 decoder: bf16's noise, ours and theirs.
                let exact = floats(&stages, "waveform.decoder_f32")?;
                println!("  against their float32 decoder: ours SNR {:.1} dB, their bf16 one {:.1} dB", snr(&ours, &exact), snr(&want, &exact));
                // What one hears: log-mel spectrograms of the 48 kHz sounds (the extension's filters), compared.
                let halves = |v: &[f32]| -> [Vec<f32>; 2] { [v[..v.len() / 2].to_vec(), v[v.len() / 2..].to_vec()] };
                let basis = WeightFile::open(&args[1])?;
                let get = |n: &str| -> Result<Vec<f32>> { Ok(bf16s(basis.bytes(n)?)) };
                let (b, f) = (get("vocoder.mel_stft.stft_fn.forward_basis")?, get("vocoder.mel_stft.mel_basis")?);
                let mels = |v: &[f32]| -> Vec<f32> { by_side(&diffuse_models::ltx_audio::spectrogram(&halves(v), &b, &f, threads)) };
                let (theirs_mel, exact_mel) = (mels(&want), mels(&exact));
                println!(
                    "  log-mel of the 48 kHz sound: ours against theirs SNR {:.1} dB; against their float32 decoder: ours {:.1} dB, theirs {:.1} dB",
                    snr(&mels(&ours), &theirs_mel),
                    snr(&mels(&ours), &exact_mel),
                    snr(&theirs_mel, &exact_mel)
                );
            }
            // The sound, to listen to: 16-bit stereo WAV.
            let mut wav = Vec::new();
            let n = sound.samples[0].len() as u32;
            for (tag, v) in [(b"RIFF", 36 + 4 * n), (b"WAVE", 0), (b"fmt ", 16)] {
                wav.extend_from_slice(tag);
                if tag != b"WAVE" {
                    wav.extend(v.to_le_bytes());
                }
            }
            wav.extend(1u16.to_le_bytes());
            wav.extend(2u16.to_le_bytes());
            wav.extend(48000u32.to_le_bytes());
            wav.extend((48000u32 * 4).to_le_bytes());
            wav.extend(4u16.to_le_bytes());
            wav.extend(16u16.to_le_bytes());
            wav.extend_from_slice(b"data");
            wav.extend((4 * n).to_le_bytes());
            for i in 0..n as usize {
                for s in &sound.samples {
                    wav.extend(((s[i].clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
                }
            }
            std::fs::write("ref/fox_ours.wav", wav)?;
        }
        other => bail!("{other}: states, prompt, pass, upsample, decode or sound"),
    }
    Ok(())
}

/// DFR's stages over the reference's results: what each is given is compared, and what the reference made of it goes
/// on to the next.
struct Replay<'a, 'g> {
    gpu: &'g Gpu,
    files: &'a [WeightFile],
    detail: &'a LoraWeights,
    reference: &'a WeightFile,
    transformer: Option<Transformer<'g>>,
    stage: usize,
    threads: usize,
}

impl Replay<'_, '_> {
    /// A latent of the reference's (channels first) as tokens.
    fn latent(&self, name: &str) -> Result<Vec<u8>> {
        let shape = &self.reference.get(name).with_context(|| format!("no {name}"))?.shape;
        let (channels, bytes) = (shape[0] as usize, self.reference.bytes(name)?);
        let tokens = bytes.len() / 2 / channels;
        Ok((0..tokens).flat_map(|t| (0..channels).flat_map(move |c| bytes[2 * (c * tokens + t)..][..2].iter().copied())).collect())
    }
}

impl diffuse_models::ltx_dfr::Models for Replay<'_, '_> {
    fn sample(&mut self, pass: diffuse_models::ltx_dfr::Pass) -> Result<(Vec<u8>, Vec<u8>)> {
        let steps = [[0, 6], [8, 10], [11, 12], [15, 16]][self.stage];
        println!("-- {}", pass.what);
        let (own, clean) = (pass.scene.video.own() * 256, pass.scene.video.clean.clone());
        let tokens = |scene: &Scene| scene.video.len();
        let at = |step: usize, name: &str| self.reference.bytes(&format!("step.{step}.{name}"));
        for (name, tokens) in [("video", &pass.scene.video), ("audio", &pass.scene.sound)] {
            same_places(name, tokens, self.reference, &format!("step.{}.{name}", steps[0]))?;
            // (Of what is given: the makers' clean latents of the rest are zeros or what they started from.)
            let kept = |latent: &[u8]| -> Vec<u8> {
                latent.chunks(256).zip(&tokens.mask).filter(|(_, m)| **m < 1.0).flat_map(|(t, _)| t.iter().copied()).collect()
            };
            let (ours, theirs) = (kept(&tokens.clean), kept(at(steps[0], &format!("{name}.clean"))?));
            if !ours.is_empty() {
                compare(&format!("{name}: what is given"), &ours, &theirs);
            }
        }
        let marked: Vec<bool> = at(steps[0], "video.marked")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b) != 0.0).collect();
        ensure!(marked == pass.scene.windows[0].marked, "other tokens are marked");
        let count = tokens(&pass.scene);
        let lora = if pass.detail { self.detail.lora } else { Default::default() };
        let like = Layout { lora, ..Layout::of(steps.len() as u32, Layout::GROUP) };
        let sound = pass.scene.sound.len();
        match &mut self.transformer {
            Some(transformer) => transformer.restage(pass.scene, like)?,
            None => {
                let context =
                    Context { video: self.reference.bytes("context.video")?.to_vec(), audio: self.reference.bytes("context.audio")?.to_vec() };
                // (The largest stages, for the memory to be planned for them.)
                let later = [
                    Layout { frames: 7, rows: 16, cols: 24, extra: 1440, masks: [2, 1], lora: self.detail.lora, ..like },
                    Layout { frames: 10, rows: 16, cols: 24, extra: 768, masks: [3, 1], ..like },
                ];
                self.transformer = Some(Transformer::load_staged(self.gpu, &self.files[0], pass.scene, like, &later, &context, self.threads)?);
            }
        }
        let transformer = self.transformer.as_ref().context("the transformer")?;
        if pass.detail {
            transformer.lora(self.detail)?;
        }
        let sigmas = steps.map(|step| at(step, "sigma").map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
        let sigmas = sigmas.into_iter().collect::<Result<Vec<_>>>()?;
        transformer.prepare(&sigmas)?;
        for (i, &step) in steps.iter().enumerate() {
            let (v, a, took) = denoised(transformer, i, sigmas[i], at(step, "video")?, at(step, "audio")?)?;
            println!("step {step}, sigma {}: {count} tokens in {:.0} ms", sigmas[i], took.as_secs_f64() * 1e3);
            let theirs = at(step, "video.x0")?;
            compare(&format!("step {step} video prediction"), &v[..own], &theirs[..own]);
            // (The keyframes made: the marked tokens past the clip's.)
            let slots = |latent: &[u8]| -> Vec<u8> {
                latent.chunks(256).zip(&marked).skip(own / 256).filter(|(_, m)| **m).flat_map(|(t, _)| t.iter().copied()).collect()
            };
            compare(&format!("step {step} keyframes prediction"), &slots(&v), &slots(theirs));
            // (Of a sound that is given, the makers' prediction is not used.)
            if transformer.scene.sound.mask[0] > 0.0 {
                compare(&format!("step {step} audio prediction"), &a, at(step, "audio.x0")?);
            }
        }
        // What the reference made: the clip's tokens, and the keyframes among those appended.
        let (clip, planes, audio) = match self.stage {
            0 => (self.latent("s1")?, self.latent("s1.keyframes")?, self.latent_sound()?),
            1 => (self.latent("s2")?, self.latent("s2.keyframes")?, vec![0; sound * 256]),
            part => {
                let (clip, planes, frame) = (self.latent("t1")?, self.latent("t1.keyframes")?, 384 * 256);
                let end = if part == 2 { 7 * frame } else { clip.len() };
                let held = clean[..4 * frame].to_vec();
                let clip = if part == 2 { clip[..end].to_vec() } else { [held, clip[7 * frame..].to_vec()].concat() };
                (clip, planes[(part - 2) * 2 * frame..][..frame].to_vec(), vec![0; sound * 256])
            }
        };
        ensure!(clip.len() == own, "the reference's clip is of another size");
        let mut out = [clip, vec![0; count * 256 - own]].concat();
        let slots = (own / 256..count).filter(|&t| marked[t]).collect::<Vec<_>>();
        for (t, plane) in slots.iter().zip(planes.chunks(256)) {
            out[t * 256..][..256].copy_from_slice(plane);
        }
        self.stage += 1;
        Ok((out, audio))
    }

    fn upscale(&mut self, latent: &[u8], [frames, rows, cols]: [u32; 3], time: bool) -> Result<Vec<u8>> {
        let model = diffuse_models::ltx_video::Upsampler { frames, rows, cols, time };
        let (made, took) = Upsampler::load(self.gpu, &self.files[1 + usize::from(time)], &self.files[3], model)?.upsample(latent)?;
        if !time {
            return Ok(made);
        }
        ensure!(latent == self.latent("temporal.in")?, "the temporal upscaler is given another latent than the reference's");
        let theirs = self.latent("temporal.out")?;
        compare(&format!("the temporal upscaler ({:.0} ms)", took.as_secs_f64() * 1e3), &made, &theirs);
        Ok(theirs)
    }

    fn redraw(&mut self, _: &[&[u8]], _: [u32; 2]) -> Result<Vec<Vec<u8>>> {
        anyhow::bail!("the reference has no last pass")
    }
}

impl Replay<'_, '_> {
    /// The first stage's sound (channels, frames, bins) as tokens.
    fn latent_sound(&self) -> Result<Vec<u8>> {
        let shape = &self.reference.get("s1.sound").context("no s1.sound")?.shape;
        let (channels, frames, bins) = (shape[0] as usize, shape[1] as usize, shape[2..].iter().product::<u64>() as usize);
        let bytes = self.reference.bytes("s1.sound")?;
        let mut out = Vec::with_capacity(bytes.len());
        for f in 0..frames {
            for c in 0..channels {
                out.extend_from_slice(&bytes[2 * (c * frames + f) * bins..][..2 * bins]);
            }
        }
        Ok(out)
    }
}
