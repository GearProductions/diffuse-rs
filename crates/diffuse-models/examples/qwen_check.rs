//! Qwen-Image-Edit on the card against diffusers (`scripts/reference/qwen_edit_ref.py`), part by part:
//!
//! `cargo run --release -p diffuse-models --example qwen_check -- pass <transformer folder> <pass.safetensors> [--group 128]`
//!     the modulation of the reference's timestep (and of timestep 0), then one pass of the transformer on the
//!     reference's inputs, against its vectors and its velocity; in 8 bits with a scale for each `group` numbers
//! `cargo run --release -p diffuse-models --example qwen_check -- vae <vae folder> <vae.safetensors>`
//!     the reference's picture encoded and its latents decoded, against its latents and its picture
//! `cargo run --release -p diffuse-models --example qwen_check -- text <model folder> <text.safetensors> "<prompt>"`
//!     the prompt's tokens, the picture as the vision tower reads it, the tower's merged patches and the language
//!     model's last states, each against the reference's, then all of it from the picture and the prompt alone
//! `cargo run --release -p diffuse-models --example qwen_check -- edit <model folder> <edit.safetensors> "<prompt>" [group]`
//!     the whole edit from the reference's picture and noise, against `QwenImageEditPlusPipeline`'s: the prompts'
//!     states, the noise levels, the latents the sampling ends with and the result
//!
//! The transformer's weights are 41 GB in bf16: the 8-bit pass holds 14 GB of them on the card.

use anyhow::{Context as _, Result, ensure};
use diffuse_models::flux2::{from_bf16, to_bf16};
use diffuse_models::qwen_image::{Modulation, QwenImage, WIDTH};
use diffuse_models::qwen_image_pipeline::DROPPED;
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
        diffuse_weights::Dtype::U8 => bytes.iter().map(|b| *b as f32).collect(),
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

fn text(args: &[String]) -> Result<()> {
    use diffuse_models::qwen_image_pipeline::{TextEncoder, prompt_ids, vision_picture};
    use diffuse_models::qwen25vl::{PATCH, Vision};
    let folder = std::path::Path::new(&args[1]);
    let reference = WeightFile::open(&args[2])?;
    let prompt = &args[3];
    let ints = |name: &str| -> Result<Vec<u32>> { Ok(floats(&reference, name)?.iter().map(|v| *v as u32).collect()) };
    let grid = ints("grid")?;
    let tower = Vision { rows: grid[1], cols: grid[2] };
    // The reference's picture (8-bit, uint8 in its file) and its patches as three planes.
    let rgb = reference.bytes("rgb")?.to_vec();
    let shape = &reference.get("rgb").context("no rgb")?.shape;
    let (height, width) = (shape[0] as u32, shape[1] as u32);
    let rows = floats(&reference, "pixel_values")?;
    let (h, w) = ((tower.rows * PATCH) as usize, (tower.cols * PATCH) as usize);
    let mut planes = vec![0f32; 3 * h * w];
    let (_, mw) = tower.merged();
    for (i, patch) in rows.as_chunks::<1176>().0.iter().enumerate() {
        let (m, q) = (i as u32 / 4, i as u32 % 4);
        let (py, px) = ((2 * (m / mw) + q / 2) as usize, (2 * (m % mw) + q % 2) as usize);
        for c in 0..3 {
            for y in 0..14 {
                for x in 0..14 {
                    planes[(c * h + py * 14 + y) * w + px * 14 + x] = patch[c * 392 + y * 14 + x];
                }
            }
        }
    }
    let gpu = Gpu::open()?;
    println!("{} (driver {}); a picture of {width} x {height} read as {} x {} patches", gpu.caps.name, gpu.caps.driver, tower.rows, tower.cols);

    let (ours, our_planes) = vision_picture(&rgb, height, width);
    let (d, worst) = apart(&our_planes, &planes);
    println!("the picture as the tower reads it: {} x {} patches, {d:.4} of rms from the processor's (worst {worst:.3})", ours.rows, ours.cols);
    let mut encoder = TextEncoder::load(&gpu, folder, tower, 8)?;
    println!("the text encoder ready in {:.1} s", encoder.loading.as_secs_f64());
    let want_ids = ints("input_ids")?;
    let ids = prompt_ids(&encoder.tokenizer, prompt, &[tower.merged()]);
    println!("the prompt's {} tokens {} the processor's {}", ids.len(), if ids == want_ids { "are" } else { "are NOT" }, want_ids.len());

    // The tower's numbers after its patches' layer and some blocks, against the reference's (in the tower's
    // order both; the reference's patch layer's output is in the processor's order).
    for (label, name) in [
        ("{0}: second layer and sum", "vision.block.0"),
        ("{1}: second layer and sum", "vision.block.1"),
        ("{6}: second layer and sum", "vision.block.6"),
        ("{7}: second layer and sum", "vision.block.7"),
        ("{8}: second layer and sum", "vision.block.8"),
        ("{31}: second layer and sum", "vision.block.31"),
    ] {
        let n: u32 = name.rsplit('.').next().unwrap().parse()?;
        let label = label.replace(&format!("{{{n}}}"), &n.to_string());
        let Some(end) = encoder.vision_calls().iter().position(|c| *c == label) else { continue };
        let x = encoder.picture_to(&planes, end + 1, "x")?;
        let (d, worst) = apart(&bf16s(&x), &floats(&reference, name)?);
        println!("  the tower after block {n}: {d:.4} of rms (worst {worst:.3})");
        if let Ok(exact) = floats(&reference, &format!("{name}.f32")) {
            let (ours, _) = apart(&bf16s(&x), &exact);
            let (theirs, _) = apart(&floats(&reference, name)?, &exact);
            println!("    from the tower in floats: ours {ours:.4}, the reference's {theirs:.4}");
        }
    }
    let begun = Instant::now();
    let merged = encoder.picture(&planes)?;
    let took = begun.elapsed();
    let (d, worst) = apart(&bf16s(&merged), &floats(&reference, "merged")?);
    println!("the vision tower in {:.0} ms: {d:.4} of rms from the reference's merged patches (worst {worst:.3})", took.as_secs_f64() * 1e3);
    if let Ok(exact) = floats(&reference, "merged.f32") {
        let (ours, _) = apart(&bf16s(&merged), &exact);
        let (theirs, _) = apart(&floats(&reference, "merged")?, &exact);
        println!("  from the tower in floats: ours {ours:.4}, the reference's {theirs:.4}");
    }
    let begun = Instant::now();
    let states = encoder.states(&want_ids, &merged)?;
    let took = begun.elapsed();
    let want = floats(&reference, "states")?;
    let (d, worst) = apart(&bf16s(&states), &want);
    println!("the language model in {:.0} ms: {d:.4} of rms from the reference's last states (worst {worst:.2})", took.as_secs_f64() * 1e3);
    let past = DROPPED * diffuse_models::qwen25vl::WIDTH as usize;
    let (d, _) = apart(&bf16s(&states)[past..], &want[past..]);
    println!("  past the template's first 64 tokens (what the transformer reads): {d:.4}");
    let (d, _) = apart(&floats(&reference, "states_1d")?[past..], &want[past..]);
    println!("  (the reference placing the picture's tokens on one axis, as diffusers with transformers 5 does: {d:.4} from it)");

    // The language model alone: the reference's merged patches in.
    let theirs: Vec<u8> = floats(&reference, "merged")?.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect();
    let alone = encoder.states(&want_ids, &theirs)?;
    let (d, worst) = apart(&bf16s(&alone)[past..], &want[past..]);
    println!("the language model on the reference's merged patches: {d:.4} of rms past the first 64 (worst {worst:.2})");
    let (one_d, _) = apart(&bf16s(&alone)[past..], &floats(&reference, "states_1d")?[past..]);
    println!("  (from the reference's one-axis states: {one_d:.4})");
    // Against the text encoder in floats, if a run of it is beside the reference (`text32`).
    let exact_path = std::path::Path::new(&args[2]).with_extension("f32.safetensors");
    if let Ok(exact_file) = WeightFile::open(&exact_path) {
        let exact = floats(&exact_file, "states")?;
        let (ours, _) = apart(&bf16s(&states)[past..], &exact[past..]);
        let (theirs, _) = apart(&want[past..], &exact[past..]);
        println!("from the text encoder in floats, past the first 64: ours {ours:.4}, the reference's {theirs:.4}");
    }
    let our_merged = encoder.picture(&our_planes)?;
    let context = encoder.context(prompt, &our_merged)?;
    let (d, _) = apart(&bf16s(&context), &want[past..]);
    println!("from the picture and the prompt alone: {d:.4} of rms from the reference's");
    Ok(())
}

fn edit(args: &[String]) -> Result<()> {
    use diffuse_models::qwen_image_pipeline::{EditRequest, edit, sigmas};
    let folder = std::path::Path::new(&args[1]);
    let reference = WeightFile::open(&args[2])?;
    let rgb = reference.bytes("rgb")?.to_vec();
    let shape = &reference.get("rgb").context("no rgb")?.shape;
    let (height, width) = (shape[0] as u32, shape[1] as u32);
    let result_shape = &reference.get("result").context("no result")?.shape;
    let (oh, ow) = (result_shape[0] as u32, result_shape[1] as u32);
    let want_sigmas = floats(&reference, "sigmas")?;
    let steps = want_sigmas.len() as u32 - 1;
    let ours = sigmas(steps, (oh / 16) * (ow / 16));
    let (d, worst) = apart(&ours, &want_sigmas);
    println!("{steps} noise levels and 0: {d:.2e} of rms from the scheduler's (worst {worst:.2e}): {ours:?}");
    let gpu = Gpu::open()?;
    println!("{} (driver {}); {width} x {height} to {ow} x {oh}", gpu.caps.name, gpu.caps.driver);
    let request = EditRequest {
        picture: &rgb,
        height,
        width,
        more: &[],
        mask: None,
        prompt: &args[3],
        negative: " ",
        steps,
        cfg: 4.0,
        seed: 0,
        size: Some((ow, oh)),
        group: args.get(4).map_or(Ok(QwenImage::GROUP), |g| g.parse())?,
        noise: Some(floats(&reference, "noise")?),
        contexts: None,
        loras: &[],
        shift: None,
        sampler: Default::default(),
        cache: None,
    };
    // First the sampling alone, on the pipeline's prompt states; then all of it.
    let theirs_context = |name: &str| -> Result<Vec<u8>> {
        Ok(floats(&reference, name)?.iter().flat_map(|v| diffuse_models::flux2::to_bf16(*v).to_le_bytes()).collect())
    };
    let alone = EditRequest { contexts: Some((theirs_context("context")?, Some(theirs_context("negative")?))), ..request };
    let sampled = edit(&gpu, folder, &folder.join("transformer"), &alone, 8)?;
    let (d, worst) = apart(&sampled.latents, &floats(&reference, "latents")?);
    println!("on the pipeline's prompt states, the latents the sampling ends with: {d:.4} of rms from the pipeline's (worst {worst:.3})");
    let mine: Vec<f32> = sampled.rgb.iter().map(|v| *v as f32 / 127.5 - 1.0).collect();
    let theirs: Vec<f32> = reference.bytes("result")?.iter().map(|v| *v as f32 / 127.5 - 1.0).collect();
    println!("  and the result: {:.1} dB from the pipeline's", psnr(&mine, &theirs));
    std::fs::write(std::path::Path::new(&args[2]).with_extension("sampled.rgb"), &sampled.rgb)?;
    // The same sampling with the other grouping of the 8-bit weights: how far two roundings of it end apart.
    let other = if alone.group == 32 { QwenImage::GROUP } else { 32 };
    let again = edit(&gpu, folder, &folder.join("transformer"), &EditRequest { group: other, ..alone.clone() }, 8)?;
    let (d, worst) = apart(&again.latents, &sampled.latents);
    let mine_again: Vec<f32> = again.rgb.iter().map(|v| *v as f32 / 127.5 - 1.0).collect();
    println!(
        "  in groups of {other} against {}: the latents {d:.4} of rms apart (worst {worst:.3}), the results {:.1} dB",
        alone.group,
        psnr(&mine_again, &mine)
    );
    let request = EditRequest { contexts: None, ..alone };
    let begun = Instant::now();
    let edited = edit(&gpu, folder, &folder.join("transformer"), &request, 8)?;
    for (stage, took) in &edited.stages {
        println!("  {stage}: {:.1} s", took.as_secs_f64());
    }
    println!("in all {:.1} s", begun.elapsed().as_secs_f64());
    let (d, _) = apart(&bf16s(&edited.contexts.0), &floats(&reference, "context")?);
    println!("the prompt's states: {d:.4} of rms from the pipeline's");
    if let Some(negative) = &edited.contexts.1 {
        let (d, _) = apart(&bf16s(negative), &floats(&reference, "negative")?);
        println!("the negative prompt's: {d:.4}");
    }
    let (d, worst) = apart(&edited.latents, &floats(&reference, "latents")?);
    println!("the latents the sampling ends with: {d:.4} of rms from the pipeline's (worst {worst:.3})");
    let theirs: Vec<f32> = reference.bytes("result")?.iter().map(|v| *v as f32 / 127.5 - 1.0).collect();
    let mine: Vec<f32> = edited.rgb.iter().map(|v| *v as f32 / 127.5 - 1.0).collect();
    println!("the result: {:.1} dB from the pipeline's", psnr(&mine, &theirs));
    let out = std::path::Path::new(&args[2]).with_extension("ours.rgb");
    std::fs::write(&out, &edited.rgb)?;
    Ok(())
}

/// An edit's two pictures: the prompt read with both, and a pass whose latents hold both, each no further from the
/// reference in float32 than its bf16 run by much.
fn pictures(args: &[String]) -> Result<()> {
    use diffuse_models::qwen_image_pipeline::{TextEncoder, prompt_ids, vision_picture};
    let (folder, reference, prompt) = (std::path::Path::new(&args[1]), WeightFile::open(&args[2])?, &args[3]);
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let mut right = true;
    let mut judged = |what: String, ours: &[f32], name: &str, most: f64| -> Result<()> {
        let (theirs, exact) = (floats(&reference, name)?, floats(&reference, &format!("{name}.exact"))?);
        ensure!(ours.len() == exact.len(), "{what}: {} numbers for {}", ours.len(), exact.len());
        let ((us, _), (them, _)) = (apart(ours, &exact), apart(&theirs, &exact));
        println!("{what}\n  diffuse-rs      error {us:.5}\n  PyTorch, bf16   error {them:.5}");
        right &= us.is_finite() && us <= most * them;
        Ok(())
    };
    let seen = (0..2)
        .map(|i| {
            let name = format!("rgb.{i}");
            let shape = &reference.get(&name).context("no picture")?.shape;
            Ok(vision_picture(reference.bytes(&name)?, shape[0] as u32, shape[1] as u32))
        })
        .collect::<Result<Vec<_>>>()?;
    {
        let mut encoder = TextEncoder::load(&gpu, folder, seen[0].0, 8)?;
        let merged: Vec<(u32, u32)> = seen.iter().map(|(tower, _)| tower.merged()).collect();
        let want: Vec<u32> = reference.bytes("input_ids")?.as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b) as u32).collect();
        ensure!(prompt_ids(&encoder.tokenizer, prompt, &merged) == want, "the prompt's tokens are not the processor's: WRONG");
        let begun = Instant::now();
        let rows = encoder.pictures(&seen)?;
        let states = encoder.context(prompt, &rows)?;
        let what = format!("the prompt read with two pictures ({merged:?} patches), {} tokens, {:.2} s", want.len(), begun.elapsed().as_secs_f64());
        judged(what, &bf16s(&states), "states", 1.25)?;
    }
    let files = diffuse_models::load::opened(&folder.join("transformer"))?;
    let table = modulation(&gpu, &files, &[floats(&reference, "sigma")?[0], 0.0], 8)?;
    for group in [0, QwenImage::GROUP] {
        let model = QwenImage { noise: (32, 32), pictures: [(20, 28), (36, 16), (0, 0)], text: 200, group, zero_picture: true };
        let transformer = Transformer::load(&gpu, &files, model, 8)?;
        let mods = QwenImage::mods(&table, 0, 1);
        let (velocity, took) = transformer.pass(reference.bytes("latents")?, reference.bytes("context")?, &mods)?;
        // (In 8 bits the engine's own weights are approximate: its pass is several times bf16's error.)
        let (kind, most) = if group == 0 { ("bf16".to_string(), 1.25) } else { (format!("8 bits, a scale for {group} numbers"), 12.0) };
        judged(format!("a pass with two pictures in {kind}, {:.0} ms", took.as_secs_f64() * 1e3), &bf16s(&velocity), "velocity", most)?;
    }
    println!("{}", if right { "right" } else { "WRONG" });
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "edit") && args.len() >= 4 {
        return edit(&args);
    }
    if args.first().is_some_and(|a| a == "text") && args.len() >= 4 {
        return text(&args);
    }
    if args.first().is_some_and(|a| a == "pictures") && args.len() >= 4 {
        return pictures(&args);
    }
    if args.first().is_some_and(|a| a == "vae") && args.len() >= 3 {
        return vae(&args);
    }
    ensure!(args.len() >= 3 && args[0] == "pass", "qwen_check pass <transformer folder> <pass.safetensors> [--group 128]");
    let group: u32 =
        args.iter().position(|a| a == "--group").and_then(|i| args.get(i + 1)).map(|v| v.parse()).transpose()?.unwrap_or(QwenImage::GROUP);
    let folder = std::path::Path::new(&args[1]);
    let files = diffuse_models::load::opened(folder)?;
    let config = std::fs::read_to_string(folder.join("config.json")).unwrap_or_default();
    let zero = config.split_whitespace().collect::<String>().contains("\"zero_cond_t\":true");
    let reference = WeightFile::open(&args[2])?;
    let shape = floats(&reference, "shape")?;
    let (rows, cols, text) = (shape[0] as u32, shape[1] as u32, shape[2] as u32);
    // (A step's file: the picture's own grid, and a negative prompt.)
    let picture = if shape.len() >= 5 { (shape[3] as u32, shape[4] as u32) } else { (rows, cols) };
    // (And a second picture's.)
    let pictures = [picture, if shape.len() >= 8 { (shape[6] as u32, shape[7] as u32) } else { (0, 0) }, (0, 0)];
    let text = if shape.len() >= 6 { text.max(shape[5] as u32) } else { text };
    let sigma = floats(&reference, "sigma")?[0];
    let gpu = Gpu::open()?;
    println!(
        "{} (driver {}); {rows} x {cols} tokens and the pictures' {pictures:?}, {text} of text, sigma {sigma}, zero_cond_t {zero}",
        gpu.caps.name, gpu.caps.driver
    );

    let begun = Instant::now();
    let table = modulation(&gpu, &files, &[sigma, 0.0], 8)?;
    println!("the modulation of 2 levels in {:.1} s (its weights' load included)", begun.elapsed().as_secs_f64());
    let row = Modulation::ROW as usize;
    let table = bf16s(&table);
    let six = 6 * WIDTH as usize;
    if reference.get("mod.0.img").is_some() {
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
    }

    let model = QwenImage { noise: (rows, cols), pictures, text: text.max(128), group, zero_picture: zero };
    let table: Vec<u8> = table.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect();
    let mods = QwenImage::mods(&table, 0, 1);
    let transformer = Transformer::load(&gpu, &files, model, 8)?;
    println!(
        "the transformer ready in {:.1} s ({:.1} GB of weights, {} blocks of {:.1} GB streamed from the machine's memory; packing {:.1} s)",
        transformer.loading.ready.as_secs_f64(),
        transformer.weights as f64 / 1e9,
        transformer.streamed().0,
        transformer.streamed().1 as f64 / 1e9,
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
    if reference.get("velocity.neg").is_some() {
        let (velocity, _) = transformer.pass(&latents, reference.bytes("context.neg")?, &mods)?;
        let (d, w) = apart(&bf16s(&velocity), &floats(&reference, "velocity.neg")?);
        println!("the negative prompt's velocity: {d:.4} of rms from the reference's (worst {w:.3})");
        // Against the same passes in float32, if they were made: ours and the reference's own bf16 ones.
        let exact = std::path::Path::new(&args[2]).with_extension("f32.safetensors");
        if exact.exists() {
            let exact = WeightFile::open(&exact)?;
            for (name, ours) in [("velocity", bf16s(&transformer.pass(&latents, context, &mods)?.0)), ("velocity.neg", bf16s(&velocity))] {
                let truth = floats(&exact, name)?;
                let (d, w) = apart(&ours, &truth);
                let (r, rw) = apart(&floats(&reference, name)?, &truth);
                println!("{name} against float32: ours {d:.4} of rms (worst {w:.3}), the reference's bf16 {r:.4} (worst {rw:.3})");
            }
        }
    }
    Ok(())
}
