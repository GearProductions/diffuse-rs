//! A model run once a request (a text encoder) on a card that cannot hold it whole: its plan cut by its calls into
//! parts that fit, each part's weights read, run and freed before the next part is loaded; what one part writes and
//! a later part reads goes through the system's memory between them. The parts read each weight once, as loading the
//! whole would: what they add is the kernels compiled again for each part and the buffers carried, small beside the
//! weights for a prompt.

use crate::klein::{Held, Loading};
use crate::load;
use anyhow::{Context, Result, ensure};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::collections::HashMap;
use std::ops::Range;
use std::time::{Duration, Instant};

/// Bytes of the card's own memory a model may take: what the card has, less what the driver and the system keep (a
/// tenth, and 512 MB), and no more than the driver says the process may still take (other programs, a display, the
/// engine's own models already loaded hold the rest), less 512 MB. `DIFFUSE_MEMORY=<GB>` says the card is smaller: to
/// try a smaller card's way on a larger one.
pub fn budget(gpu: &Gpu) -> u64 {
    let said = std::env::var("DIFFUSE_MEMORY").ok().and_then(|v| v.parse::<f64>().ok()).map(|gb| (gb * 1e9) as u64);
    let card = said.map_or(gpu.caps.vram, |said| said.min(gpu.caps.vram));
    let room = gpu.room().map_or(u64::MAX, |room| room.saturating_sub(512 << 20));
    (card / 10 * 9).saturating_sub(512 << 20).min(room)
}

/// Every byte a plan holds on the card.
pub fn bytes(plan: &Plan) -> u64 {
    plan.buffers.iter().map(|b| b.bytes).sum()
}

/// A plan in parts that each fit `budget` bytes: consecutive calls, a part ending before the call whose weights
/// would take it past (its weights, and every buffer of the plan that is not a weight, which any part may bind).
pub fn split(plan: &Plan, budget: u64) -> Result<Vec<Range<usize>>> {
    ensure!(!plan.buffers.iter().any(|b| b.kind == Kind::Input && b.name.ends_with(".codes")), "a plan with 8-bit weights is not run in parts");
    let rest: u64 = plan.buffers.iter().filter(|b| b.kind != Kind::Weight).map(|b| b.bytes).sum();
    let (mut parts, mut start, mut held, mut seen) = (Vec::new(), 0, rest, vec![false; plan.buffers.len()]);
    for (i, call) in plan.calls.iter().enumerate() {
        let mut new: Vec<usize> = call.binds.iter().map(|b| b.0).filter(|&b| plan.buffers[b].kind == Kind::Weight && !seen[b]).collect();
        new.sort_unstable();
        new.dedup();
        let more: u64 = new.iter().map(|&b| plan.buffers[b].bytes).sum();
        if held + more > budget && i > start {
            parts.push(start..i);
            (start, held) = (i, rest);
            seen.iter_mut().for_each(|s| *s = false);
            new = call.binds.iter().map(|b| b.0).filter(|&b| plan.buffers[b].kind == Kind::Weight).collect();
            new.sort_unstable();
            new.dedup();
        }
        let more: u64 = new.iter().map(|&b| plan.buffers[b].bytes).sum();
        ensure!(
            held + more <= budget,
            "\"{}\" alone needs {} MB with what the model writes, more than the card's {} MB",
            call.label,
            (held + more) >> 20,
            budget >> 20
        );
        for b in new {
            seen[b] = true;
        }
        held += more;
    }
    parts.push(start..plan.calls.len());
    Ok(parts)
}

/// Qwen3 and Gemma keep the model resident when it fits. On Metal, copying
/// blocks between two allocations of unified memory would not free any RAM.
/// Instead load consecutive parts for each prompt and carry their states.
pub(crate) struct Encoder<'a> {
    pub file: &'a WeightFile,
    storage: Storage<'a>,
}

enum Storage<'a> {
    Loaded(Held<'a>),
    Split { gpu: &'a Gpu, plan: Parted, threads: usize, constant: (&'static str, Vec<u8>) },
}

impl<'a> Encoder<'a> {
    pub fn load(
        gpu: &'a Gpu,
        file: &'a WeightFile,
        plan: Plan,
        threads: usize,
        constant: (&'static str, Vec<u8>),
        stream: Option<&str>,
    ) -> Result<(Self, Loading)> {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            let limit = budget(gpu);
            if bytes(&plan) > limit {
                let storage = Storage::Split { gpu, plan: Parted::new(plan, limit)?, threads, constant };
                return Ok((Self { file, storage }, Loading::default()));
            }
        }
        let held = match stream {
            Some(marker) => Held::streamed(gpu, plan, marker)?,
            None => Held::new(gpu, plan)?,
        };
        let weights = load::weights(gpu, &held, file, threads)?;
        gpu.fill(&held, constant.0, &constant.1)?;
        let loading = Loading { compiling: held.compiling, weights: weights.took, ..Loading::default() };
        Ok((Self { file, storage: Storage::Loaded(held) }, loading))
    }

    pub fn parts(&self) -> usize {
        match &self.storage {
            Storage::Loaded(_) => 1,
            Storage::Split { plan, .. } => plan.parts.len(),
        }
    }

    pub fn streamed(&self) -> (usize, u64) {
        match &self.storage {
            Storage::Loaded(held) => held.streamed(),
            Storage::Split { .. } => (0, 0),
        }
    }

    pub fn run<const N: usize>(&self, inputs: &[(&str, &[u8])], outputs: [&str; N]) -> Result<[Vec<u8>; N]> {
        let values = match &self.storage {
            Storage::Loaded(held) => {
                let gpu = held.gpu;
                for &(name, data) in inputs {
                    gpu.fill(held, name, data)?;
                }
                gpu.run_plan(held, 0..held.plan.calls.len(), 1)?;
                outputs.iter().map(|name| gpu.read(held, name)).collect::<Result<Vec<_>>>()?
            }
            Storage::Split { gpu, plan, threads, constant } => {
                let mut inputs = inputs.to_vec();
                inputs.push((constant.0, &constant.1));
                plan.run(gpu, std::slice::from_ref(self.file), *threads, &inputs, &outputs)?.outputs
            }
        };
        values.try_into().map_err(|_| anyhow::anyhow!("wrong number of text encoder outputs"))
    }
}

/// A plan to run in parts (`split`).
pub struct Parted {
    pub plan: Plan,
    pub parts: Vec<Range<usize>>,
}

/// What a run in parts gave and took.
pub struct Ran {
    /// The outputs asked for, in their order.
    pub outputs: Vec<Vec<u8>>,
    /// The card running the calls; the parts' loading (buffers, kernels, weights, what is carried in), and in it
    /// the kernels' compiling.
    pub on_card: Duration,
    pub loading: Duration,
    pub compiling: Duration,
}

impl Parted {
    pub fn new(plan: Plan, budget: u64) -> Result<Parted> {
        let parts = split(&plan, budget)?;
        Ok(Parted { plan, parts })
    }

    /// The plan run part after part from the model's `files`: each of `inputs` (a buffer's name and its bytes)
    /// given to every part that binds it, each of `outputs` read after the last part that writes it.
    pub fn run(&self, gpu: &Gpu, files: &[WeightFile], threads: usize, inputs: &[(&str, &[u8])], outputs: &[&str]) -> Result<Ran> {
        let plan = &self.plan;
        let index = |name: &str| plan.find(name).with_context(|| format!("the plan has no buffer {name}"));
        // What is in the system's memory between parts: the inputs, then what a part writes that a later part binds.
        let mut carried: HashMap<usize, Vec<u8>> = HashMap::new();
        for (name, bytes) in inputs {
            let i = index(name)?;
            ensure!(bytes.len() as u64 == plan.buffers[i].bytes, "{name} is {} bytes, the plan's {}", bytes.len(), plan.buffers[i].bytes);
            carried.insert(i, bytes.to_vec());
        }
        let wanted = outputs.iter().map(|name| index(name)).collect::<Result<Vec<_>>>()?;
        let bound: Vec<Vec<usize>> = self.parts.iter().map(|range| plan.bound(range.clone())).collect();
        let last = |b: usize| bound.iter().rposition(|part| part.contains(&b));
        let (mut on_card, mut loading, mut compiling) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
        for (n, range) in self.parts.iter().enumerate() {
            let started = Instant::now();
            let loaded = gpu.load(plan.part(range.clone()))?;
            let done = (|| -> Result<()> {
                compiling += loaded.compiling;
                load::weights_from(gpu, &loaded, files, threads)?;
                for b in &bound[n] {
                    if let Some(bytes) = carried.get(b) {
                        gpu.fill(&loaded, &plan.buffers[*b].name, bytes)?;
                    }
                }
                loading += started.elapsed();
                on_card += gpu.run_plan(&loaded, 0..loaded.plan.calls.len(), 1)?;
                for &b in &bound[n] {
                    let kind = plan.buffers[b].kind;
                    if kind != Kind::Weight && kind != Kind::Input && (last(b) > Some(n) || wanted.contains(&b)) {
                        carried.insert(b, gpu.read(&loaded, &plan.buffers[b].name)?);
                    }
                }
                Ok(())
            })();
            gpu.unload(loaded);
            done?;
        }
        let outputs = wanted
            .iter()
            .zip(outputs)
            .map(|(b, name)| carried.remove(b).with_context(|| format!("no part writes {name}")))
            .collect::<Result<Vec<_>>>()?;
        Ok(Ran { outputs, on_card, loading, compiling })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3::{Qwen3, Size};

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn split_encoder_keeps_intermediate_states_and_reloads_for_each_prompt() -> Result<()> {
        use diffuse_spirv::{Elem, rows::Add};
        use diffuse_weights::{Dtype, TensorData, write_safetensors};

        let mut gpu = Gpu::open()?;
        let mut plan = Plan::new();
        let data = |x: f32| half::bf16::from_f32(x).to_le_bytes().repeat(4096);
        let one = data(1.);
        let two = data(2.);
        let tensors = [("a", &one), ("b", &two)].map(|(name, data)| TensorData { name, dtype: Dtype::BF16, shape: &[4096], data });
        let path = std::env::temp_dir().join(format!("diffuse-encoder-{}.safetensors", std::process::id()));
        write_safetensors(&path, &tensors, &Default::default())?;
        let file = WeightFile::open(&path)?;
        std::fs::remove_file(path)?;
        let input = plan.buffer("input", 8192, Kind::Input);
        let fixed = plan.buffer("fixed", 8192, Kind::Input);
        let a = plan.buffer("a", 8192, Kind::Weight);
        let b = plan.buffer("b", 8192, Kind::Weight);
        let first = plan.buffer("first", 8192, Kind::Output);
        let mid = plan.buffer("mid", 8192, Kind::Scratch);
        let last = plan.buffer("last", 8192, Kind::Output);
        let add = Add { tokens: 32, width: 128, elem: Elem::Bf16 };
        for (x, y, z) in [(input, a, first), (first, b, mid), (mid, fixed, last)] {
            plan.call("add", add.kernel(), add.groups(), &[(x, 0), (y, 0), (z, 0)], 0.);
        }
        // Leave room for exactly one weight after the planner's reserves.
        gpu.caps.vram = ((512 << 20) + 6 * 8192 + 1024) * 10 / 9;
        let (encoder, _) = Encoder::load(&gpu, &file, plan, 1, ("fixed", data(4.)), None)?;
        assert_eq!(encoder.parts(), 2);
        for x in [3., 8.] {
            let outputs = encoder.run(&[("input", &data(x))], ["last", "first"])?;
            assert_eq!(outputs, [data(x + 7.), data(x + 1.)]);
        }
        Ok(())
    }

    #[test]
    fn ideogram_s_text_encoder_is_cut_into_parts_that_fit() {
        let plan = Qwen3 { tokens: 128, bounded: true, states: Qwen3::IDEOGRAM, size: Size::QWEN3_VL_8B }.plan();
        let all = bytes(&plan);
        // (The text tower alone, without the table of embeddings: 13.9 GB of the file's 16.3.)
        assert!(all > 13_800_000_000 && all < 14_000_000_000, "{all}");
        // Whole where it fits, as on a 16 GB card's budget; on a 12 GB card's, in two parts; on smaller, more.
        let whole = split(&plan, all).unwrap();
        assert_eq!(whole.len(), 1);
        assert_eq!(whole[0], 0..plan.calls.len());
        for (gb, count) in [(10.0, 2), (6.5, 3), (4.0, 4)] {
            let parts = split(&plan, (gb * 1e9) as u64).unwrap();
            assert_eq!(parts.len(), count, "{gb} GB");
            assert!(parts.windows(2).all(|p| p[0].end == p[1].start) && parts[0].start == 0 && parts.last().unwrap().end == plan.calls.len());
            for range in parts {
                assert!(bytes(&plan.part(range)) <= (gb * 1e9) as u64);
            }
        }
        // A budget under one product's weights (the MLP's pair, 201 MB) is said.
        assert!(split(&plan, 150_000_000).is_err());
    }
}
