//! The host's loop of a sampling (`walk`, what `--cache` goes through) against the loop on the card (`sample`), nothing
//! skipped, on the models whose own check does not have it:
//! `cargo run --release -p diffuse-models --example walk_check -- moss|krea2 <the transformer's weights> <the text encoder's>
//! [--steps 1,2,5,50] [--side 1024] [--threads 8]`.
//! MOSS also accepts the makers' `transformer` and `text_encoder` folders.
//!
//! Over the first steps of the 50-step schedule, so that a wrong step is told from rounding: the two round the latents
//! elsewhere, which is next to nothing after a step and grows with each. Beside it, the loop on the card from a noise one
//! part in a million larger: how far a sampling goes from itself for nothing. It loads the GPU: not for a machine whose GPU drives
//! a display.

use anyhow::{Context, Result, bail, ensure};
use diffuse_models::flux2::Products;
use diffuse_models::krea2::{Krea2, RAW_GUIDANCE};
use diffuse_models::moss::Moss;
use diffuse_models::sampler::Sampler;
use diffuse_models::{klein, krea2_pipeline, moss_pipeline};
use diffuse_vk::Gpu;

const PROMPT: &str = "A red fox sitting on a mossy rock in a misty pine forest at dawn, golden light through the trees, 85 mm photo";

/// The root mean square of `a - b`, over `b`'s.
fn apart(a: &[f32], b: &[f32]) -> f64 {
    let (far, size) = a.iter().zip(b).fold((0.0, 0.0), |(far, size), (a, b)| (far + ((a - b) as f64).powi(2), size + (*b as f64).powi(2)));
    (far / size).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    ensure!(args.len() >= 3, "moss|krea2, the transformer's file and the text encoder's");
    let counts: Vec<usize> = option("--steps").map_or("1,2,5,50", String::as_str).split(',').map(str::parse).collect::<Result<_, _>>()?;
    let side: u32 = option("--side").map_or(Ok(1024), |v| v.parse())?;
    let threads: usize = option("--threads").map_or(Ok(8), |v| v.parse())?;
    let open = |path: &str| diffuse_models::load::opened(path.as_ref()).with_context(|| format!("{path} cannot be opened"));
    let (transformer, encoder) = (open(&args[1])?, open(&args[2])?);
    let (gpu, rows) = (Gpu::open()?, side / 16);
    println!("{} (driver {}), {}, {side} x {side}", gpu.caps.name, gpu.caps.driver, args[0]);

    // (Per count: the loop on the card, the host's, and the loop on the card from the noise moved.)
    let moved = |noise: &[f32]| noise.iter().map(|v| v * (1.0 + 1e-6)).collect::<Vec<f32>>();
    let made: Vec<[Vec<f32>; 3]> = match args[0].as_str() {
        "moss" => {
            let ids = moss_pipeline::ids(&["", PROMPT])?;
            let states = {
                let encoder = moss_pipeline::TextEncoder::load(&gpu, &encoder, ids.iter().map(Vec::len).max().unwrap_or(0), threads)?;
                ids.iter().map(|ids| encoder.states(ids)).collect::<Result<Vec<_>>>()?
            };
            let states: Vec<&[u8]> = states.iter().map(Vec::as_slice).collect();
            let schedule = Moss::schedule(50, Moss::SHIFT);
            let noise = klein::noise(1, (rows * rows * Moss::LATENT) as usize);
            let made = |&count: &usize| {
                let sigmas = schedule[..=count].to_vec();
                let moves = Sampler::Euler.moves(&sigmas.iter().map(|s| *s as f64).collect::<Vec<_>>());
                let (negative, prompt) = (Some(ids[0].len() as u32), ids[1].len() as u32);
                let layout =
                    moss_pipeline::Layout { rows, cols: rows, negative, prompt, sigmas, skipped: Some(Moss::SKIPPED), products: Products::Bf16 };
                let model = moss_pipeline::Transformer::load(&gpu, &transformer, layout, threads)?;
                let walked = model.walk(&states, &noise, &moves, 3.0, None, None, |_| Vec::new())?.latents;
                Ok([model.sample(&states, &noise, 3.0)?.latents, walked, model.sample(&states, &moved(&noise), 3.0)?.latents])
            };
            counts.iter().map(made).collect::<Result<_>>()?
        }
        "krea2" => {
            ensure!(encoder.len() == 1, "Krea 2 needs a single text encoder file");
            let ids = ["", PROMPT].iter().map(|prompt| krea2_pipeline::ids(prompt)).collect::<Result<Vec<_>>>()?;
            let states = {
                let encoder = krea2_pipeline::text_encoder(&gpu, &encoder[0], ids.iter().map(Vec::len).max().unwrap_or(0), threads)?;
                ids.iter().map(|ids| krea2_pipeline::states(&encoder, ids)).collect::<Result<Vec<_>>>()?
            };
            let tokens: Vec<u32> = states.iter().map(|states| krea2_pipeline::tokens(states)).collect();
            let schedule = krea2_pipeline::Variant::Raw.times(50, rows * rows);
            let noise = klein::noise(1, (rows * rows * Krea2::LATENT) as usize);
            let made = |&count: &usize| {
                let times = &schedule[..=count];
                let moves = Sampler::Euler.moves(&times.iter().map(|t| *t as f64).collect::<Vec<_>>());
                let model = krea2_pipeline::Transformer::load(&gpu, &transformer, rows, rows, &tokens, times, Products::Bf16, threads)?;
                let walked = model.walk(&states, &noise, &moves, RAW_GUIDANCE, None, None, |_| Vec::new())?.latents;
                Ok([model.sample(&states, &noise, RAW_GUIDANCE)?.latents, walked, model.sample(&states, &moved(&noise), RAW_GUIDANCE)?.latents])
            };
            counts.iter().map(made).collect::<Result<_>>()?
        }
        other => bail!("moss or krea2, not {other}"),
    };
    let mut right = true;
    for (count, [card, host, moved]) in counts.iter().zip(&made) {
        let (far, nothing) = (apart(host, card), apart(moved, card));
        println!("after {count} of 50 steps: the host's loop {far:.6} from the card's, the card's from a moved noise {nothing:.6}");
        // (Later, both have grown to where they say nothing of each other.)
        right &= *count > 5 || far <= 2.0 * nothing;
    }
    println!("{}", if right { "right" } else { "WRONG" });
    Ok(())
}
