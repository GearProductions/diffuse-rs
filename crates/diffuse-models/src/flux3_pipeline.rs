//! FLUX 3 Image Klein from a prompt, and pictures to edit, to a picture: the text encoder (the text tower of Qwen3-VL-4B,
//! 8 of its states), FLUX.2's autoencoder for the references, the sampling (distilled: 16 jumps of one pass; base: 50
//! guided steps), FLUX.2's decoder (`klein::Decoder`). Each is put on the card once and freed when dropped; the joint
//! blocks a card cannot hold are streamed onto it as each pass comes to them (`stream`).
//!
//! The references are prepared as the makers' code does (`pipeline.py`): one alone is fitted under 4 megapixels and
//! padded to whole tokens by its own reflection, and the result has its size and is cut back; several are each fitted under
//! one megapixel and cut to whole tokens.

use crate::flux2::{self, Products, SingleBlock, from_bf16, to_bf16};
use crate::flux2_vae::Latents;
use crate::flux3::{Klein3, Laid, Times};
use crate::ideogram_pipeline::TextEncoder;
use crate::inputs::{Encoder, Picture};
use crate::klein::{Held, Loading, Sampled};
use crate::load;
use crate::qwen3::{Qwen3, Size};
use crate::resample::{Filter, resize};
use crate::sampler::{self, Kept, Move};
use anyhow::{Context, Result, ensure};
use diffuse_spirv::plan::Kind;
use diffuse_text::Tokenizer;
use diffuse_vk::Gpu;
use diffuse_weights::{Dtype, WeightFile};
use std::ops::Range;
use std::time::{Duration, Instant};

/// The token prompts are padded with (`<|endoftext|>`).
const PADDING: u32 = 151643;
/// Pixels a side of a latent token.
pub const TOKEN: u32 = 16;

/// The prompt's ids in Qwen3-VL's chat template (one user turn, the answer opened: Z-Image's too).
pub fn ids(prompt: &str) -> Result<Vec<u32>> {
    let ids = Tokenizer::qwen3()?.encode_z_image(prompt);
    ensure!(ids.len() <= Klein3::MAX_PROMPT as usize, "the prompt is {} tokens; FLUX 3 reads at most {}", ids.len(), Klein3::MAX_PROMPT);
    Ok(ids)
}

/// The text encoder on the card, for prompts of up to so many ids.
pub fn text_encoder<'a>(gpu: &'a Gpu, file: &'a WeightFile, ids: usize, threads: usize) -> Result<TextEncoder<'a>> {
    TextEncoder::load_as(gpu, file, Size::QWEN3_VL_4B, Qwen3::FLUX3, ids as u32 + 1, threads)
}

/// What the transformer reads of a prompt's ids: for each token its 8 states one after another (20480 numbers in bf16),
/// the prompt padded to a multiple of 80 tokens.
pub fn context(encoder: &TextEncoder, ids: &[u32]) -> Result<Vec<u8>> {
    let states = encoder.padded_states(ids, PADDING)?;
    let row = Size::QWEN3_VL_4B.width as usize * 2;
    let tokens = ids.len().next_multiple_of(Klein3::PADDED_TO as usize);
    let mut context = Vec::with_capacity(tokens * states.len() * row);
    for token in 0..tokens {
        // (Every padding token's states are those of the first.)
        let at = token.min(ids.len()) * row;
        states.iter().for_each(|state| context.extend_from_slice(&state[at..at + row]));
    }
    Ok(context)
}

/// The tokens of a prompt's context.
pub fn tokens(context: &[u8]) -> u32 {
    (context.len() / (Klein3::CONTEXT as usize * 2)) as u32
}

/// A box in a picture: its left, top, width and height.
pub type Inside = (u32, u32, u32, u32);

fn resized(picture: &Picture, width: u32, height: u32) -> Picture {
    if (width, height) == (picture.width, picture.height) {
        return picture.clone();
    }
    Picture { rgb: resize(&picture.rgb, picture.height, picture.width, 3, height, width, Filter::Lanczos), width, height }
}

/// The part of a picture inside a box.
pub fn cut(picture: &Picture, (left, top, width, height): Inside) -> Picture {
    let row = |y: u32| ((y * picture.width + left) * 3) as usize;
    let rgb = (top..top + height).flat_map(|y| &picture.rgb[row(y)..row(y) + width as usize * 3]).copied().collect();
    Picture { rgb, width, height }
}

/// The pictures given, as the transformer's references, and of one that was padded the box it lies in: what to cut a result of its size back to.
pub fn prepared(pictures: &[Picture]) -> Result<(Vec<Picture>, Option<Inside>)> {
    ensure!(pictures.len() <= Klein3::MAX_REFERENCES, "FLUX 3 takes at most {} pictures", Klein3::MAX_REFERENCES);
    ensure!(pictures.iter().all(|p| p.width > 0 && p.height > 0), "a picture without pixels");
    let (references, inside) = match pictures {
        [one] => {
            let (one, inside) = padded(one);
            (vec![one], inside)
        }
        several => (several.iter().map(gridded).collect::<Result<Vec<_>>>()?, None),
    };
    let tokens: u32 = references.iter().map(|r| r.width * r.height / (TOKEN * TOKEN)).sum();
    ensure!(pictures.is_empty() || tokens >= 128, "the pictures given are too small: together they must have the pixels of one of 182 x 182");
    Ok((references, inside))
}

/// The size one reference is fitted to and its canvas: the size rounded up to whole tokens, 4 megapixels at most and
/// sides of 64 to 4096.
fn canvas(width: u32, height: u32) -> ((u32, u32), (u32, u32)) {
    const MOST: u32 = 4 << 20;
    let (w, h) = (width as f64, height as f64);
    let mut scale = 1f64.min((MOST as f64 / (w * h)).sqrt()).min(4096.0 / w.max(h));
    loop {
        // (Python's `round`: halves to even.)
        let fit = [w, h].map(|side| ((side * scale).round_ties_even() as u32).max(1));
        let canvas = fit.map(|side| side.next_multiple_of(TOKEN).clamp(64, 4096));
        if canvas[0] * canvas[1] <= MOST {
            return ((fit[0], fit[1]), (canvas[0], canvas[1]));
        }
        scale *= 0.995;
    }
}

/// One reference alone: fitted, and padded to its canvas by its own reflection.
fn padded(picture: &Picture) -> (Picture, Option<Inside>) {
    let ((w, h), (width, height)) = canvas(picture.width, picture.height);
    let fitted = resized(picture, w, h);
    if (w, h) == (width, height) {
        return (fitted, None);
    }
    let (left, top) = ((width - w) / 2, (height - h) / 2);
    // numpy's "reflect", which does not repeat the edge, or its "symmetric", which does, for a side too short for that.
    let edge = if w.min(h) > TOKEN { 0 } else { 1 };
    let from = |at: u32, before: u32, side: u32| -> u32 {
        let (side, period) = (side as i64, (2 * (side as i64 - 1 + edge)).max(1));
        let at = (at as i64 - before as i64).rem_euclid(period);
        (if at < side { at } else { period - at - edge }) as u32
    };
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        let row = from(y, top, h) * w;
        for x in 0..width {
            let at = ((row + from(x, left, w)) * 3) as usize;
            rgb.extend_from_slice(&fitted.rgb[at..at + 3]);
        }
    }
    (Picture { rgb, width, height }, Some((left, top, w, h)))
}

/// One reference of several: fitted under a megapixel, its middle cut to whole tokens.
fn gridded(picture: &Picture) -> Result<Picture> {
    const MOST: u32 = 1 << 20;
    let (mut w, mut h) = (picture.width, picture.height);
    if w as u64 * h as u64 > MOST as u64 {
        let scale = (MOST as f64 / (w as f64 * h as f64)).sqrt();
        (w, h) = ((w as f64 * scale) as u32, (h as f64 * scale) as u32);
    }
    let (width, height) = (w / TOKEN * TOKEN, h / TOKEN * TOKEN);
    ensure!(width > 0 && height > 0, "a picture of {} x {} is too small or too narrow", picture.width, picture.height);
    Ok(cut(&resized(picture, w, h), ((w - width) / 2, (h - height) / 2, width, height)))
}

/// The references as the transformer reads them, a picture's tokens after another's: FLUX.2's encoder's means as Klein's
/// tokens. And the time it took.
pub fn encoded(gpu: &Gpu, file: &WeightFile, pictures: &[Picture]) -> Result<(Vec<f32>, Duration)> {
    let start = Instant::now();
    let (mut tokens, mut held): (_, Option<((u32, u32), Encoder)>) = (Vec::new(), None);
    for picture in pictures {
        // (The encoder is laid out for a size: pictures of the same one after another keep it.)
        let size = (picture.width, picture.height);
        if held.as_ref().is_none_or(|(of, _)| *of != size) {
            drop(held.take());
            held = Some((size, Encoder::load(gpu, file, Latents::Flux2, size.0, size.1)?));
        }
        tokens.extend(held.as_ref().expect("held above").1.klein(picture)?);
    }
    Ok((tokens, start.elapsed()))
}

/// What a transformer is laid out for: a picture's rows and columns of tokens (16 pixels a side), its references' rows and
/// columns, and the tokens of its prompts: one, or the empty prompt's and the prompt's for a guided sampling.
#[derive(Clone, Copy, Debug)]
pub struct Sizes<'a> {
    pub picture: (u32, u32),
    pub refs: &'a [(u32, u32)],
    pub prompts: &'a [u32],
}

/// The levels a transformer is loaded with for a sampler's calls: each call's, then the one the last lands on. (A model
/// distilled to jump is told where a call lands: on the next call's level, as ComfyUI tells it the schedule's next.)
pub fn called(moves: &[Move], schedule: &[f64]) -> Vec<f64> {
    moves.iter().map(|m| m.sigma).chain(schedule.last().copied()).collect()
}

/// FLUX 3's transformer on the card, laid out for pictures and prompts of some sizes and a sampling's times.
pub struct Transformer<'a> {
    held: Held<'a>,
    model: Klein3,
    parts: [Range<usize>; 6],
    schedule: Vec<f64>,
    jumps: bool,
    step_flops: f64,
    pub loading: Loading,
    /// Bytes on the card: the weights, and what a step writes.
    pub weights: u64,
    pub written: u64,
}

impl<'a> Transformer<'a> {
    /// From the transformer's file, for a sampling along `schedule` (`Klein3::schedule`), or for a `walk`, along its calls'
    /// levels (`called`). With 8-bit `products` the
    /// blocks' large products are in 8 bits, their weights packed on the card as they load.
    pub fn load(gpu: &'a Gpu, files: &[WeightFile], sizes: Sizes, schedule: &[f64], products: Products, threads: usize) -> Result<Self> {
        ensure!(schedule.len() >= 2, "a sampling is at least one step");
        ensure!(matches!(sizes.prompts.len(), 1 | 2), "a sampling has one prompt, or two");
        let start = Instant::now();
        let bytes = |name: &str| -> Result<&[u8]> {
            let file = files.iter().find(|f| f.get(name).is_some()).with_context(|| format!("the transformer's file has no {name}"))?;
            ensure!(file.get(name).expect("found in this file").dtype == Dtype::BF16, "{name} is not in bf16");
            file.bytes(name)
        };
        let layers =
            |name: &str| -> Result<[&[u8]; 2]> { Ok([bytes(&format!("{name}.in_layer.weight"))?, bytes(&format!("{name}.out_layer.weight"))?]) };
        let jump = files.iter().any(|f| f.get("ref_time_in.in_layer.weight").is_some());
        let times = Times::new(layers("time_in")?, if jump { Some(layers("ref_time_in")?) } else { None });
        ensure!(!jump || sizes.prompts.len() == 1, "the distilled model samples without guidance");
        let mut bounded = [None; Klein3::BLOCKS];
        for (shift, block) in bounded.iter_mut().zip(Klein3::blocks()) {
            let [queries, keys] = Klein3::scales(&block);
            *shift =
                SingleBlock::shift(SingleBlock::klein(128, false).score_bound(&Qwen3::numbers(bytes(&queries)?), &Qwen3::numbers(bytes(&keys)?)));
        }
        let (rows, cols) = sizes.picture;
        let longest = sizes.prompts.iter().copied().max().unwrap_or(0);
        let model = Klein3 {
            img: rows * cols,
            refs: sizes.refs.iter().map(|(rows, cols)| rows * cols).sum(),
            prompt: longest,
            limited: sizes.prompts.iter().any(|p| *p < longest),
            jumps: jump,
            passes: sizes.prompts.len() as u32,
            steps: schedule.len() as u32 - 1,
            bounded,
            products,
            second_layer: products,
        };
        ensure!(model.img >= 128, "a picture is 128 tokens of 16 x 16 pixels at least");
        let Laid { plan, mods, prompt, refs, image, joint, step } = model.plan();
        let flops = |calls: &Range<usize>| plan.calls[calls.clone()].iter().map(|c| c.flops).sum::<f64>();
        let once = flops(&prompt) * model.passes as f64 + flops(&refs);
        let step_flops = flops(&image) + flops(&joint) * model.passes as f64 + if jump { once } else { 0.0 };
        let weights = plan.bytes(Kind::Weight) + if products.f8() { plan.bytes(Kind::Input) } else { 0 };
        let written = plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output);
        let held = Held::streamed(gpu, plan, "single_blocks.")?;
        // (The steps' vectors are made on the CPU while the weights go to the card.)
        let (filled, vecs) = std::thread::scope(|scope| -> Result<_> {
            let vecs = scope.spawn(|| times.vecs(schedule, model.vec_rows()));
            let mut filled = load::weights_from(gpu, &held, files, threads)?;
            if products.f8() {
                let begun = Instant::now();
                load::packed_f8(gpu, &held, files, products.eight(), threads)?;
                filled.took += begun.elapsed();
            }
            Ok((filled, vecs.join().expect("the steps' vectors")))
        })?;
        let places = Klein3::places(sizes.picture, sizes.refs, model.txt());
        let turns: Vec<u8> = Klein3::turns(&places).iter().flat_map(|v| v.to_le_bytes()).collect();
        for (name, bytes) in [("vec", vecs), ("turns", turns), ("counts", model.counts(sizes.prompts))] {
            gpu.fill(&held, name, &bytes)?;
        }
        gpu.run_plan(&held, mods.clone(), 1)?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled.took };
        let parts = [mods, prompt, refs, image, joint, step];
        Ok(Transformer { held, model, parts, schedule: schedule.to_vec(), jumps: jump, step_flops, loading, weights, written })
    }

    /// How many blocks' attentions have bounded scores, and so skip the running largest score.
    pub fn bounded(&self) -> usize {
        self.model.bounded.iter().flatten().count()
    }

    /// Whether it is a model distilled to jump (one pass a step, no guidance).
    pub fn jumps(&self) -> bool {
        self.jumps
    }

    /// How many of its joint blocks are streamed from the machine's memory, and their bytes.
    pub fn streamed(&self) -> (usize, u64) {
        self.held.streamed()
    }

    /// The prompts' contexts and the references' tokens (as `encoded` makes them) onto the card, and for a model that does
    /// not jump, their first blocks: they are the same for every step.
    fn given(&self, contexts: &[Vec<u8>], refs: &[f32]) -> Result<Duration> {
        let (gpu, loaded, model) = (self.held.gpu, &*self.held, &self.model);
        ensure!(contexts.len() == model.passes as usize, "the plan takes {} prompts", model.passes);
        ensure!(refs.len() == (model.refs * Klein3::LATENT) as usize, "the references are not {} tokens of 128", model.refs);
        let part = model.context_part() as usize;
        let mut context = Vec::with_capacity(part * contexts.len());
        for one in contexts {
            ensure!(one.len() <= part, "a prompt longer than the plan's {} tokens", model.prompt);
            context.extend_from_slice(one);
            context.resize(context.len().next_multiple_of(part), 0);
        }
        gpu.fill(loaded, "context", &context)?;
        if model.refs > 0 {
            gpu.fill(loaded, "refs", &halves(refs))?;
        }
        let mut took = Duration::ZERO;
        if !self.jumps {
            let [_, prompt, refs, ..] = &self.parts;
            for pass in 0..model.passes as u64 {
                took += gpu.run_plan_shifted(loaded, prompt.clone(), 1, &self.shifts(pass, 0))?;
            }
            if !refs.is_empty() {
                took += gpu.run_plan_shifted(loaded, refs.clone(), 1, &self.shifts(0, 0))?;
            }
        }
        Ok(took)
    }

    /// Where a pass of a step is bound in the buffers that hold one part for each.
    fn shifts(&self, pass: u64, step: u64) -> Vec<(&'static str, u64)> {
        let of_pass = [
            ("context", self.model.context_part()),
            ("early.txt", self.model.prompt_part()),
            ("counts", Klein3::COUNTS),
            ("prediction", self.model.prediction_part()),
        ];
        let of_pass = of_pass.into_iter().map(|(name, part)| (name, pass * part));
        of_pass.chain(self.model.mods_shifts(step)).chain([("steps", step * Klein3::STEP_ROW)]).collect()
    }

    /// The calls of a step: the runs in order, each with its pass. The step's own call reads every pass's prediction, so
    /// it is the end of the only pass's run or, after two, a run bound as the first's.
    fn runs(&self, with_step: bool) -> Vec<(Range<usize>, u64)> {
        let [_, prompt, _, image, joint, step] = &self.parts;
        let first = if self.jumps { prompt.start } else { image.start };
        let step = if with_step { step.clone() } else { joint.end..joint.end };
        if self.model.passes == 1 {
            return vec![(first..step.end, 0)];
        }
        let mut runs = vec![(first..joint.end, 0), (joint.clone(), 1)];
        if with_step {
            runs.push((step, 0));
        }
        runs
    }

    /// A sampling from `noise` (the picture's tokens, 128 numbers each) with the prompts' contexts (the empty prompt's
    /// first when guided) and the references' tokens (none: empty). The latents it ends with, laid out as the noise.
    pub fn sample(&self, contexts: &[Vec<u8>], refs: &[f32], noise: &[f32], guidance: f32) -> Result<Sampled> {
        let (gpu, loaded, start) = (self.held.gpu, &*self.held, Instant::now());
        ensure!(noise.len() == (self.model.img * Klein3::LATENT) as usize, "the noise is not {} tokens of 128", self.model.img);
        gpu.fill(loaded, "steps", &flux2::Klein::steps(&self.schedule, guidance))?;
        gpu.fill(loaded, "state", &noise.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.fill(loaded, "latents", &halves(noise))?;
        let before = self.given(contexts, refs)?;
        let (mut each, mut held) = (Vec::new(), Vec::new());
        for step in 0..self.model.steps as u64 {
            let mut took = Duration::ZERO;
            for (calls, pass) in self.runs(true) {
                took += gpu.run_plan_shifted(loaded, calls, 1, &self.shifts(pass, step))?;
            }
            each.push(took);
            held.extend(gpu.on_card());
        }
        let on_card = before + each.iter().sum::<Duration>();
        let latents = gpu.read(loaded, "state")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let flops = self.step_flops * self.model.steps as f64;
        Ok(Sampled { latents, took: start.elapsed(), on_card, flops, held, steps: each })
    }

    /// The same by any sampler: `moves` (`Sampler::moves` of a schedule), the calls the transformer was loaded for
    /// (`called`). `fresh` draws a call's noise where the sampler asks for one, laid out as the noise; `kept` is what is
    /// kept of a picture, if any.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        contexts: &[Vec<u8>],
        refs: &[f32],
        x: &[f32],
        moves: &[Move],
        guidance: f32,
        kept: Option<&Kept>,
        fresh: impl FnMut(usize) -> Vec<f32>,
    ) -> Result<Sampled> {
        let (gpu, loaded, start) = (self.held.gpu, &*self.held, Instant::now());
        ensure!(x.len() == (self.model.img * Klein3::LATENT) as usize, "the noise is not {} tokens of 128", self.model.img);
        let levels = moves.iter().map(|m| m.sigma);
        ensure!(levels.eq(self.schedule[..self.schedule.len() - 1].iter().copied()), "the transformer is loaded for other calls than these");
        // (Every call is a step of the whole time from zeros, which leaves the velocity, guided where there are two passes.)
        let whole: Vec<f64> = (0..=moves.len()).map(|i| i as f64).collect();
        gpu.fill(loaded, "steps", &flux2::Klein::steps(&whole, guidance))?;
        let before = self.given(contexts, refs)?;
        let (mut each, mut held) = (Vec::new(), Vec::new());
        let mut velocity = |call: usize, x: &[f32]| -> Result<Vec<f32>> {
            gpu.fill(loaded, "latents", &halves(x))?;
            gpu.fill(loaded, "state", &vec![0u8; x.len() * 4])?;
            let mut took = Duration::ZERO;
            for (calls, pass) in self.runs(true) {
                took += gpu.run_plan_shifted(loaded, calls, 1, &self.shifts(pass, call as u64))?;
            }
            each.push(took);
            held.extend(gpu.on_card());
            Ok(gpu.read(loaded, "state")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
        };
        let one = |call: usize, x: &[f32]| match kept {
            Some(kept) => kept.velocity(moves[call].sigma, x, |x| velocity(call, x)),
            None => velocity(call, x),
        };
        let latents = sampler::walk(moves, x.to_vec(), one, fresh)?;
        let on_card = before + each.iter().sum::<Duration>();
        Ok(Sampled { latents, took: start.elapsed(), on_card, flops: self.step_flops * each.len() as f64, held, steps: each })
    }

    /// The first step's passes on the picture's tokens `x`: each pass's velocity (128 numbers a token) and what they took
    /// on the card. For checking against the reference.
    pub fn pass(&self, contexts: &[Vec<u8>], refs: &[f32], x: &[f32]) -> Result<(Vec<Vec<f32>>, Duration)> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        ensure!(x.len() == (self.model.img * Klein3::LATENT) as usize, "x is not {} tokens of 128", self.model.img);
        gpu.fill(loaded, "latents", &halves(x))?;
        self.given(contexts, refs)?;
        let mut took = Duration::ZERO;
        for (calls, pass) in self.runs(false) {
            took += gpu.run_plan_shifted(loaded, calls, 1, &self.shifts(pass, 0))?;
        }
        let numbers: Vec<f32> = gpu.read(loaded, "prediction")?.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect();
        Ok((numbers.chunks(x.len()).map(<[f32]>::to_vec).collect(), took))
    }

    /// A pass settled, and without the calls whose label holds `kind` (none for the whole pass): the calls run, and the
    /// least of a few runs' time. Run after `pass`, on what it left on the card. For measuring what each kind of call costs
    /// among the others.
    pub fn pass_without(&self, kind: Option<&str>) -> Result<(usize, Duration)> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let calls = self.runs(false)[0].0.clone();
        let listed: Vec<usize> = calls.filter(|&c| kind.is_none_or(|kind| !loaded.plan.calls[c].label.contains(kind))).collect();
        gpu.run_listed(loaded, &listed, 2)?;
        let runs = (0..3).map(|_| gpu.run_listed(loaded, &listed, 3).map(|d| d / 3)).collect::<Result<Vec<_>>>()?;
        Ok((listed.len(), runs.into_iter().min().unwrap_or_default()))
    }
}

/// Numbers as the bytes of bf16.
fn halves(numbers: &[f32]) -> Vec<u8> {
    numbers.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_lands_on_the_next_one_s_level() {
        use crate::sampler::Sampler;
        let schedule = [1.0, 0.64, 0.25, 0.0];
        assert_eq!(called(&Sampler::Euler.moves(&schedule), &schedule), schedule);
        // (Two calls a step, the second halfway in logarithm; the last step one.)
        let calls = called(&Sampler::Res2s.moves(&schedule), &schedule);
        assert!(calls.iter().zip([1.0, 0.8, 0.64, 0.4, 0.25, 0.0]).all(|(a, b)| (a - b).abs() < 1e-12) && calls.len() == 6, "{calls:?}");
    }

    fn picture(width: u32, height: u32) -> Picture {
        Picture { rgb: (0..height * width).flat_map(|i| [(i % width) as u8, (i / width) as u8, 7]).collect(), width, height }
    }

    #[test]
    fn a_prompt_is_one_turn_of_the_chat() {
        let empty = ids("").unwrap();
        assert_eq!(empty.len(), 8);
        assert_eq!(ids("a red fox").unwrap().len(), 11);
        assert!(ids(&"fox ".repeat(5000)).is_err());
    }

    #[test]
    fn one_reference_is_fitted_and_padded_by_its_reflection() {
        assert_eq!(canvas(1024, 1024), ((1024, 1024), (1024, 1024)));
        assert_eq!(canvas(1000, 700), ((1000, 700), (1008, 704)));
        // (Over 4 megapixels: fitted until its canvas is under.)
        let ((w, h), (cw, ch)) = canvas(6000, 4000);
        assert!(cw * ch <= 4 << 20 && w <= cw && h <= ch && cw * ch > 4_000_000, "{w} x {h} in {cw} x {ch}");
        let (out, inside) = prepared(&[picture(250, 200)]).unwrap();
        assert_eq!(((out[0].width, out[0].height), inside), ((256, 208), Some((3, 4, 250, 200))));
        let at = |x: u32, y: u32| &out[0].rgb[((y * 256 + x) * 3) as usize..][..2];
        // The columns go 3 2 1 | 0 1 2 ... 249 | 248 247 246, the rows 4 3 2 1 | 0 ... 199 | 198 ...
        assert_eq!((at(0, 4), at(3, 4), at(252, 4), at(253, 4)), (&[3, 0][..], &[0, 0][..], &[249, 0][..], &[248, 0][..]));
        assert_eq!((at(3, 0), at(3, 204)), (&[0, 4][..], &[0, 198][..]));
        assert_eq!(cut(&out[0], inside.unwrap()), picture(250, 200));
        // A picture of the grid is given as it is.
        assert_eq!(prepared(&[picture(256, 208)]).unwrap(), (vec![picture(256, 208)], None));
        assert!(prepared(&[picture(100, 100)]).is_err());
    }

    #[test]
    fn several_references_are_cut_to_the_grid() {
        let (out, inside) = prepared(&[picture(250, 200), picture(1600, 1200)]).unwrap();
        assert_eq!((out[0].width, out[0].height, inside), (240, 192, None));
        assert_eq!(out[0].rgb[..2], [5, 4]);
        // Under a megapixel: 1182 x 886, then 1168 x 880.
        assert_eq!((out[1].width, out[1].height), (1168, 880));
        assert!(prepared(&vec![picture(250, 200); 11]).is_err());
    }
}
