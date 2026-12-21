//! MOSS-Image from a prompt to a picture: the text encoder (Qwen3.5 9B's text tower, its last states), the guided
//! sampling, FLUX.2's decoder (`klein::Decoder`; the makers ship its small one). Each is a model put on the card once
//! and freed when dropped: the encoder (14 GB) and the transformer (10 GB) are never there together, and a card that
//! holds neither whole runs the encoder in parts (`parts`) and keeps the transformer's blocks it cannot hold in the
//! machine's memory (`stream`).

use crate::ace_dit::{self, Derived, Tower};
use crate::flux2::{Products, SingleBlock, from_bf16, to_bf16};
use crate::klein::{Held, Loading, Passes, Sampled};
use crate::load;
use crate::moss::Moss;
use crate::parts::{self, Parted};
use crate::sampler::{self, Kept, Move};
use crate::step_cache::StepCache;
use anyhow::{Context, Result, ensure};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_text::{Tokenizer, moss_prompt};
use diffuse_vk::Gpu;
use diffuse_weights::{Dtype, WeightFile};
use std::time::Instant;

/// The most tokens of a prompt the makers' pipeline reads (more are cut).
pub const MAX_PROMPT: usize = 4096;

/// Qwen3.5 9B's text tower.
pub const TOWER: Tower =
    Tower { width: 4096, inter: 12288, layers: 32, bidirectional: false, refiner_from: None, heads: 16, kv_heads: 4, values: 32 };

/// The prompts' ids as the model reads them: each a user's turn, the answer's thinking opened.
pub fn ids(prompts: &[&str]) -> Result<Vec<Vec<u32>>> {
    let tokenizer = Tokenizer::qwen35()?;
    let mut all: Vec<Vec<u32>> = prompts.iter().map(|prompt| tokenizer.encode(&moss_prompt(prompt))).collect();
    all.iter_mut().for_each(|ids| ids.truncate(MAX_PROMPT));
    Ok(all)
}

/// Where the text tower's weights are in its files: `model.language_model` (ComfyUI's file, Qwen's), or
/// `language_model` (the makers' folder).
fn prefix(files: &[WeightFile]) -> Result<&'static str> {
    let holds = |p: &&&str| files.iter().any(|f| f.get(&format!("{p}.norm.weight")).is_some());
    ["model.language_model", "language_model"].iter().find(holds).copied().context("the text encoder's files hold no Qwen3.5 text tower")
}

/// The tower's plan over so many tokens (a multiple of 128), and the weights made at load.
pub(crate) fn encoder_plan(prefix: &str, rows: u32) -> (Plan, Vec<(usize, Derived)>) {
    let b = ace_dit::text_encoder(TOWER, prefix, &format!("{prefix}.norm.weight"), rows);
    (b.p, b.derived)
}

/// The text encoder on the card, laid out for prompts of up to so many tokens. The tower reads forward only, so a
/// shorter prompt's states are the same in it.
pub struct TextEncoder<'a> {
    gpu: &'a Gpu,
    card: OnCard<'a>,
    files: &'a [WeightFile],
    threads: usize,
    turns: Vec<u8>,
    table: String,
    rows: u32,
    pub loading: Loading,
}

/// Whole, or in parts loaded, run and freed in turn for each prompt (its layers are of two kinds, which the streaming of
/// blocks into one slot does not take), with the weights made at load kept in the machine's memory.
enum OnCard<'a> {
    Whole(Held<'a>),
    Parts(Parted, Vec<(String, Vec<u8>)>),
}

impl<'a> TextEncoder<'a> {
    pub fn load(gpu: &'a Gpu, files: &'a [WeightFile], tokens: usize, threads: usize) -> Result<Self> {
        let start = Instant::now();
        let prefix = prefix(files)?;
        let rows = ace_dit::text_rows(tokens as u32);
        let (plan, derived) = encoder_plan(prefix, rows);
        let turns: Vec<u8> = Tower::turns(rows).iter().flat_map(|v| v.to_le_bytes()).collect();
        let (card, mut loading) = if parts::bytes(&plan) > parts::budget(gpu) {
            let mut made = Vec::new();
            ace_dit::each_derived(&plan, &derived, files, threads, &mut |name, bytes| {
                made.push((name.to_string(), bytes));
                Ok(())
            })?;
            (OnCard::Parts(Parted::new(plan, parts::budget(gpu))?, made), Loading::default())
        } else {
            let held = Held::new(gpu, plan)?;
            let weights = load::weights_from(gpu, &held, files, threads)?;
            ace_dit::fill_derived(gpu, &held, &derived, files, threads)?;
            gpu.fill(&held, "turns", &turns)?;
            let loading = Loading { compiling: held.compiling, weights: weights.took, ..Loading::default() };
            (OnCard::Whole(held), loading)
        };
        loading.ready = start.elapsed();
        Ok(TextEncoder { gpu, card, files, threads, turns, table: format!("{prefix}.embed_tokens.weight"), rows, loading })
    }

    /// The parts the encoder runs in for each prompt: 1 where the card holds it whole.
    pub fn parts(&self) -> usize {
        match &self.card {
            OnCard::Whole(_) => 1,
            OnCard::Parts(parted, _) => parted.parts.len(),
        }
    }

    /// The states of a prompt's ids: a row of 4096 bf16 a token.
    pub fn states(&self, ids: &[u32]) -> Result<Vec<u8>> {
        ensure!(!ids.is_empty() && ids.len() <= self.rows as usize, "the encoder is laid out for prompts of 1 to {} tokens", self.rows);
        let file = self.files.iter().find(|f| f.get(&self.table).is_some()).with_context(|| format!("no file holds {}", self.table))?;
        let row = TOWER.width as usize * 2;
        let mut embeddings = ace_dit::rows_of(file, &self.table, ids)?;
        embeddings.resize(self.rows as usize * row, 0);
        let mut states = match &self.card {
            OnCard::Whole(held) => {
                self.gpu.fill(held, "embeddings", &embeddings)?;
                self.gpu.run_plan(held, 0..held.plan.calls.len(), 1)?;
                self.gpu.read(held, "states")?
            }
            OnCard::Parts(parted, made) => {
                let mut inputs = vec![("embeddings", &embeddings[..]), ("turns", &self.turns[..])];
                inputs.extend(made.iter().map(|(name, bytes)| (name.as_str(), &bytes[..])));
                parted.run(self.gpu, self.files, self.threads, &inputs, &["states"])?.outputs.remove(0)
            }
        };
        states.truncate(ids.len() * row);
        Ok(states)
    }
}

/// How a transformer is laid out.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The picture in squares of 16 pixels.
    pub rows: u32,
    pub cols: u32,
    /// The negative prompt's tokens and the prompt's; `None` for a model that samples without guidance.
    pub negative: Option<u32>,
    pub prompt: u32,
    /// The noise levels, from 1 to 0 (`Moss::schedule`).
    pub sigmas: Vec<f32>,
    /// The block left out of the pass without the prompt (the makers': `Moss::SKIPPED`).
    pub skipped: Option<u32>,
    pub products: Products,
}

/// The transformer on the card.
pub struct Transformer<'a> {
    held: Held<'a>,
    model: Moss,
    layout: Layout,
    prepared: usize,
    step_flops: f64,
    pub loading: Loading,
    /// Bytes on the card: the weights, and what a step writes.
    pub weights: u64,
    pub written: u64,
}

impl<'a> Transformer<'a> {
    /// From the transformer's file (ComfyUI's) or shards (the makers').
    pub fn load(gpu: &'a Gpu, files: &[WeightFile], layout: Layout, threads: usize) -> Result<Self> {
        let start = Instant::now();
        let (img, products) = (layout.rows * layout.cols, layout.products);
        ensure!(img >= 128, "a picture is at least 128 squares of 16 pixels");
        ensure!(layout.sigmas.len() >= 2 && layout.sigmas.windows(2).all(|p| p[0] > p[1]), "the noise levels fall from the noise to the picture");
        let numbers = |name: &str| -> Result<Vec<f32>> {
            let file = files.iter().find(|f| f.get(name).is_some()).with_context(|| format!("no file of the transformer has {name}"))?;
            ensure!(
                file.get(name).is_some_and(|t| t.dtype == Dtype::BF16),
                "{name} is not bf16: 8-bit files are not read (--products packs the bf16 one)"
            );
            Ok(file.bytes(name)?.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect())
        };
        let mut bounded = [None; Moss::LAYERS as usize];
        for (n, bounded) in bounded.iter_mut().enumerate() {
            let [queries, keys] = ["q_norm", "k_norm"].map(|part| numbers(&format!("layers.{n}.{part}.weight")));
            *bounded = SingleBlock::shift(Moss::bound(&queries?, &keys?));
        }
        let model = Moss {
            prompts: [layout.negative.unwrap_or(layout.prompt), layout.prompt],
            img,
            batch: if layout.negative.is_some() { 2 } else { 1 },
            bounded,
            steps: layout.sigmas.len() as u32 - 1,
            sampling: true,
            skipped: layout.skipped,
            fused: files.iter().any(|f| f.get("layers.0.proj.qkv.weight").is_some()),
            products,
        };
        let plan = model.plan();
        let prepared = Moss::prepared(&plan);
        let step_flops = plan.calls[prepared..].iter().map(|c| c.flops).sum();
        let weights = plan.bytes(Kind::Weight) + if products.f8() { plan.bytes(Kind::Input) } else { 0 };
        let written = plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output);
        let held = Held::streamed(gpu, plan, "layers.")?;
        let mut filled = load::weights_from(gpu, &held, files, threads)?;
        if products.f8() {
            let begun = Instant::now();
            load::packed_f8(gpu, &held, files, products.eight(), threads)?;
            filled.took += begun.elapsed();
        }
        let (turns, prompt_turns) = model.turns(layout.rows, layout.cols);
        let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        gpu.fill(&held, "turns", &floats(&turns))?;
        gpu.fill(&held, "prompt.turns", &floats(&prompt_turns))?;
        gpu.fill(&held, "limits", &model.limits())?;
        gpu.fill(&held, "sines", &model.sines(&layout.sigmas[..model.steps as usize]))?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled.took };
        Ok(Transformer { held, model, layout, prepared, step_flops, loading, weights, written })
    }

    /// Blocks kept in the machine's memory, and their bytes.
    pub fn streamed(&self) -> (usize, u64) {
        self.held.streamed()
    }

    /// Blocks whose attention's softmax is bounded (it skips its running largest score).
    pub fn bounded(&self) -> usize {
        self.model.bounded.iter().flatten().count()
    }

    /// A step's calls whose label `kept` keeps, run alone, settled: how many, their operations, and the least of a few
    /// runs' time. Run after a sampling, on what it left on the card. For measuring what each kind of call costs.
    pub fn step_of(&self, kept: impl Fn(&str) -> bool) -> Result<(usize, f64, std::time::Duration)> {
        let calls = &self.held.plan.calls;
        let listed: Vec<usize> = (self.prepared..calls.len() - 1).filter(|&c| kept(&calls[c].label)).collect();
        let flops = listed.iter().map(|&c| calls[c].flops).sum();
        let run = |times: u32| self.held.gpu.run_listed(&self.held, &listed, times).map(|d| d / times);
        run(2)?;
        let least = (0..3).map(|_| run(3)).collect::<Result<Vec<_>>>()?.into_iter().min().unwrap_or_default();
        Ok((listed.len(), flops, least))
    }

    /// The operations of a step's products, for a rate.
    pub fn step_flops(&self) -> f64 {
        self.step_flops
    }

    fn passes(&self) -> usize {
        self.model.batch as usize
    }

    /// `states` (the negative prompt's, for a guided sampling, then the prompt's), the noise and the steps on the card,
    /// and what runs once a sampling run.
    fn prepare(&self, states: &[&[u8]], noise: &[f32], guidance: f32) -> Result<std::time::Duration> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        ensure!(states.len() == self.passes(), "the transformer is laid out for {} passes", self.passes());
        ensure!(noise.len() == (self.model.img * Moss::LATENT) as usize, "the noise is not {} tokens of {}", self.model.img, Moss::LATENT);
        gpu.fill(loaded, "context", &self.model.context(states))?;
        gpu.fill(loaded, "steps", &Moss::steps(&self.layout.sigmas, guidance))?;
        gpu.fill(loaded, "state", &noise.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.fill(loaded, "latents", &noise.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.run_plan(loaded, 0..self.prepared, 1)
    }

    fn step(&self, step: u32) -> Result<std::time::Duration> {
        let step = step as u64;
        let shifts = [("mods", step * Moss::MODS_ROW), ("mods.last", step * Moss::LAST_ROW), ("steps", step * Moss::STEP_ROW)];
        self.held.gpu.run_plan_shifted(&self.held, self.prepared..self.held.plan.calls.len(), 1, &shifts)
    }

    /// The first step's predictions, one pass after the other (`rows * cols` tokens of 128 each): what is compared with
    /// a reference.
    pub fn predictions(&self, states: &[&[u8]], noise: &[f32]) -> Result<Vec<Vec<f32>>> {
        self.prepare(states, noise, 1.0)?;
        self.step(0)?;
        let bytes = self.held.gpu.read(&self.held, "prediction")?;
        let all: Vec<f32> = bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect();
        Ok(all.chunks((self.model.img * Moss::LATENT) as usize).map(<[f32]>::to_vec).collect())
    }

    /// A sampling from `noise` (`rows * cols` tokens of 128 floats) with the prompts' states (`TextEncoder::states`: the
    /// negative prompt's first for a guided sampling, the prompt's alone for one without), `guidance` how far past the
    /// negative prompt's prediction a step goes.
    pub fn sample(&self, states: &[&[u8]], noise: &[f32], guidance: f32) -> Result<Sampled> {
        let start = Instant::now();
        let gpu = self.held.gpu;
        let mut on_card = self.prepare(states, noise, guidance)?;
        let (mut each, mut held) = (Vec::new(), Vec::new());
        for step in 0..self.model.steps {
            each.push(self.step(step)?);
            held.extend(gpu.on_card());
        }
        on_card += each.iter().sum::<std::time::Duration>();
        let latents = gpu.read(&self.held, "state")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let flops = self.step_flops * self.model.steps as f64;
        Ok(Sampled { latents, took: start.elapsed(), on_card, flops, held, steps: each })
    }

    /// The same by any sampler: `moves` (`Sampler::moves` of a schedule), of as many calls as the steps the transformer
    /// was laid out for or fewer. `kept` is what is kept of a picture, if any; `cache` skips the calls it can; `fresh` draws a
    /// call's noise where the sampler asks for one, laid out as the latents.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        states: &[&[u8]],
        noise: &[f32],
        moves: &[Move],
        guidance: f32,
        kept: Option<&Kept>,
        mut cache: Option<&mut StepCache>,
        fresh: impl FnMut(usize) -> Vec<f32>,
    ) -> Result<Sampled> {
        let (start, steps) = (Instant::now(), self.model.steps as usize);
        ensure!(!moves.is_empty() && moves.len() <= steps, "the transformer is laid out for {steps} calls, not {}", moves.len());
        let mut levels: Vec<f32> = moves.iter().map(|m| m.sigma as f32).collect();
        levels.resize(steps, 0.0);
        self.held.gpu.fill(&self.held, "sines", &self.model.sines(&levels))?;
        self.prepare(states, noise, guidance)?;
        const PARTS: [(&str, u64); 2] = [("mods", Moss::MODS_ROW), ("mods.last", Moss::LAST_ROW)];
        let mut passes = Passes::new(&self.held, self.prepared, &PARTS, (1.0, guidance))?;
        let velocity = |call: usize, x: &[f32]| passes.keeping(kept, cache.as_deref_mut(), call, moves[call].sigma, x);
        let latents = sampler::walk(moves, noise.to_vec(), velocity, fresh)?;
        // (As they were, for `sample`.)
        self.held.gpu.fill(&self.held, "sines", &self.model.sines(&self.layout.sigmas[..steps]))?;
        Ok(passes.sampled(latents, start, self.step_flops))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_encoder_is_laid_out_whole() {
        assert_eq!((TOWER.inner(), TOWER.qkv(), TOWER.proj()), (4096, 10240, 12352));
        assert_eq!((TOWER.z_at(), TOWER.b_at(), TOWER.a_at()), (8192, 12288, 12320));
        // (ACE Music's, whose numbers its language model still names as constants.)
        assert_eq!((Tower::DIT.qkv(), Tower::DIT.proj(), Tower::DIT.z_at()), (Tower::QKV, Tower::PROJ, Tower::Z_AT));
        assert_eq!((Tower::DIT.b_at(), Tower::DIT.a_at()), (Tower::B_AT, Tower::A_AT));
        let (plan, derived) = encoder_plan("model.language_model", 256);
        assert_eq!(plan.calls.len(), 24 * 9 + 8 * 10 + 1);
        // The tower's tensors, each once: a DeltaNet layer's 14, an attention layer's 11, the last norm.
        let tensors: usize = plan.buffers.iter().filter(|b| b.kind == Kind::Weight).map(|b| b.tensors().len()).sum();
        let made: usize = derived
            .iter()
            .map(|(_, how)| {
                if let Derived::Attention(_) = how {
                    3
                } else if let Derived::Decays(_) = how {
                    2
                } else {
                    1
                }
            })
            .sum();
        assert_eq!(tensors + made, 24 * 14 + 8 * 11 + 1);
        // On a card of 12 GB, in two parts.
        assert_eq!(Parted::new(encoder_plan("language_model", 128).0, 10_300_000_000).unwrap().parts.len(), 2);
        let weights: u64 = plan.buffers.iter().filter(|b| b.kind == Kind::Weight || b.name.starts_with("derived:")).map(|b| b.bytes).sum();
        assert!((13_839_139_328..13_850_000_000).contains(&weights), "{weights}");
    }

    #[test]
    fn a_prompt_is_a_users_turn() {
        let ids = ids(&["", " a cat\n"]).unwrap();
        // <|im_start|> user \n <|im_end|> \n <|im_start|> assistant \n <think> \n
        assert_eq!(ids[0].len(), 10);
        assert_eq!((&ids[1][..3], ids[1].len()), (&ids[0][..3], 12));
    }
}
