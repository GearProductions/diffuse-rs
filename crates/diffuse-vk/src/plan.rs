//! A plan on the card: its buffers allocated, its kernels compiled, and runs of its calls.

use crate::{Buffer, Gpu, Pipeline, Step};
use anyhow::{Context, Result, anyhow, bail, ensure};
use diffuse_spirv::plan::Plan;
use std::ops::Range;
use std::time::{Duration, Instant};

/// A plan whose buffers and kernels the card holds. Give it back to `Gpu::unload`.
pub struct Loaded {
    pub plan: Plan,
    buffers: Vec<Buffer>,
    pipelines: Vec<Pipeline>,
    /// How long the buffers took to allocate and the kernels to compile.
    pub allocating: Duration,
    pub compiling: Duration,
    /// Blocks whose weights lie in the machine's memory (`Gpu::load_streamed`).
    stream: Option<Stream>,
}

/// Blocks of a plan whose weights lie in the machine's memory, each copied onto the card, into one of two slots,
/// just before its calls run.
struct Stream {
    /// Each block's buffers (the plan's), in the same order from block to block.
    blocks: Vec<Vec<usize>>,
    /// Each block's calls.
    calls: Vec<Range<usize>>,
    /// The two slots: a buffer on the card for each of a block's buffers, the largest of them.
    slots: [Vec<Buffer>; 2],
}

/// Each block's calls: from the first that binds one of its buffers to the last. Refused unless the blocks' calls
/// come one block after another, a call binding the buffers of one block at most.
pub fn block_calls(plan: &Plan, blocks: &[Vec<usize>]) -> Result<Vec<Range<usize>>> {
    let mut of = vec![None; plan.buffers.len()];
    for (k, block) in blocks.iter().enumerate() {
        for &b in block {
            ensure!(of[b].is_none(), "{} is in two streamed blocks", plan.buffers[b].name);
            of[b] = Some(k);
        }
    }
    let mut calls: Vec<Option<Range<usize>>> = vec![None; blocks.len()];
    for (i, call) in plan.calls.iter().enumerate() {
        let mut bound = call.binds.iter().filter_map(|(b, _)| of[*b]);
        if let Some(k) = bound.next() {
            ensure!(bound.all(|other| other == k), "{} binds the weights of two streamed blocks", call.label);
            let range = calls[k].get_or_insert(i..i + 1);
            range.end = i + 1;
        }
    }
    let calls: Vec<Range<usize>> =
        calls.into_iter().enumerate().map(|(k, c)| c.with_context(|| format!("streamed block {k} is bound by no call"))).collect::<Result<_>>()?;
    for pair in calls.windows(2) {
        ensure!(pair[0].end <= pair[1].start, "the streamed blocks' calls are not one block after another");
    }
    for (k, range) in calls.iter().enumerate() {
        // (A call within a block's stretch binding another block's weights is caught above; one binding none is
        // the block's own work, as a norm between its products.)
        ensure!(!range.is_empty(), "streamed block {k} has no calls");
    }
    Ok(calls)
}

impl Loaded {
    fn index(&self, name: &str) -> Result<usize> {
        self.plan.find(name).ok_or_else(|| anyhow!("the plan has no buffer named {name}"))
    }

    /// How many blocks of the plan lie in the machine's memory (`Gpu::load_streamed`), and their bytes.
    pub fn streamed(&self) -> (usize, u64) {
        self.stream.as_ref().map_or((0, 0), |s| (s.calls.len(), s.blocks.iter().flatten().map(|&b| self.plan.buffers[b].bytes).sum()))
    }

    /// The plan's buffer of that name, for a kernel run on it outside the plan (`Gpu::run`).
    pub fn buffer(&self, name: &str) -> Result<&Buffer> {
        Ok(&self.buffers[self.index(name)?])
    }
}

impl Gpu {
    /// Refuses a plan with a call of more workgroups along an axis than the device dispatches: a driver runs such a
    /// call in part, or not at all, without a word (an LTX-2.5 decoder of 768 x 768 pixels, 121 frames, made frames
    /// of noise from the tenth on).
    fn dispatchable(&self, plan: &Plan) -> Result<()> {
        let most = self.caps.max_groups;
        match plan.calls.iter().find(|c| (0..3).any(|a| c.groups[a] > most[a])) {
            Some(c) => bail!("{} dispatches {:?} workgroups; the device dispatches at most {most:?}", c.label, c.groups),
            None => Ok(()),
        }
    }

    /// Allocates a plan's buffers and compiles its kernels. On a failure, what was made is freed.
    pub fn load(&self, plan: Plan) -> Result<Loaded> {
        self.dispatchable(&plan)?;
        self.load_streamed(plan, Vec::new())
    }

    /// The same, with the buffers of `blocks` (each a list of the plan's buffers, the same sizes in the same order
    /// from block to block: a transformer's blocks' weights) in the machine's memory, filled as any other; a run
    /// copies each block onto the card into one of two slots as its calls come (`Gpu::run_streamed`), the copy
    /// beside the blocks before it. A model larger than the card runs so, its weights crossing the bus once a run.
    pub fn load_streamed(&self, plan: Plan, blocks: Vec<Vec<usize>>) -> Result<Loaded> {
        self.dispatchable(&plan)?;
        // (On a machine whose memory is the card's, Apple's, nothing is gained: the plan is loaded whole.)
        let blocks = if cfg!(all(target_os = "macos", target_arch = "aarch64")) { Vec::new() } else { blocks };
        let calls = block_calls(&plan, &blocks)?;
        let sizes: Vec<u64> = match blocks.first() {
            Some(first) => {
                ensure!(blocks.iter().all(|b| b.len() == first.len()), "the streamed blocks hold different numbers of buffers");
                (0..first.len()).map(|j| blocks.iter().map(|b| plan.buffers[b[j]].bytes).max().unwrap_or(0)).collect()
            }
            None => Vec::new(),
        };
        let mut machine = vec![false; plan.buffers.len()];
        blocks.iter().flatten().for_each(|&b| machine[b] = true);
        let mut loaded =
            Loaded { plan, buffers: Vec::new(), pipelines: Vec::new(), allocating: Duration::ZERO, compiling: Duration::ZERO, stream: None };
        let made = (|| -> Result<()> {
            let start = Instant::now();
            for (i, space) in loaded.plan.buffers.iter().enumerate() {
                ensure!(space.bytes <= self.caps.max_binding, "{} is {} MB: more than one binding covers", space.name, space.bytes >> 20);
                let buffer = if machine[i] { self.host_buffer(space.bytes) } else { self.buffer(space.bytes) };
                loaded.buffers.push(buffer.with_context(|| format!("the buffer {}", space.name))?);
            }
            if !blocks.is_empty() {
                let slot = || sizes.iter().map(|&size| self.slot_buffer(size)).collect::<Result<Vec<_>>>();
                let slots = [slot().context("a streamed block's slot")?, slot().context("a streamed block's slot")?];
                loaded.stream = Some(Stream { blocks: blocks.clone(), calls: calls.clone(), slots });
            }
            // The rows the plan's kernels read and none writes start as zeros.
            self.clear(&loaded.plan.zeros.iter().map(|(buffer, at)| (&loaded.buffers[*buffer], *at)).collect::<Vec<_>>())?;
            loaded.allocating = start.elapsed();
            let start = Instant::now();
            loaded.pipelines = self.pipelines(&loaded.plan.kernels)?;
            loaded.compiling = start.elapsed();
            // Kept for the next run. A cache that cannot be written costs that run its time, nothing else.
            let _ = self.keep_kernels();
            Ok(())
        })();
        match made {
            Ok(()) => Ok(loaded),
            Err(e) => {
                self.unload(loaded);
                Err(e)
            }
        }
    }

    /// Frees a plan's buffers and kernels.
    pub fn unload(&self, loaded: Loaded) {
        for p in loaded.pipelines {
            self.free_pipeline(p);
        }
        for b in loaded.buffers {
            self.free(b);
        }
        for b in loaded.stream.into_iter().flat_map(|s| s.slots).flatten() {
            self.free(b);
        }
    }

    /// Another plan of the same model in place of `old` (a window of another length, say), keeping the buffers
    /// `keep` says to whose name, size and kind are the same in both, with what they hold: the weights are not read
    /// again. The old ones not kept are freed, then the others made anew (and those the new plan names as zeros
    /// cleared): the card never holds both plans' at once. On a failure, what was made and `old` are freed.
    pub fn replan(&self, old: Loaded, plan: Plan, keep: impl Fn(&diffuse_spirv::plan::Space) -> bool) -> Result<Loaded> {
        self.dispatchable(&plan)?;
        let Loaded { plan: old_plan, buffers: old_buffers, pipelines: old_pipelines, stream: old_stream, .. } = old;
        for p in old_pipelines {
            self.free_pipeline(p);
        }
        // The streamed blocks are the new plan's buffers of the same names, kept in the machine's memory.
        let (blocks, old_slots) = match old_stream {
            Some(Stream { blocks, slots, .. }) => {
                let named = |b: usize| plan.find(&old_plan.buffers[b].name);
                let blocks: Option<Vec<Vec<usize>>> = blocks.iter().map(|block| block.iter().map(|&b| named(b)).collect()).collect();
                (blocks, Some(slots))
            }
            None => (Some(Vec::new()), None),
        };
        let mut spare: Vec<Option<Buffer>> = old_buffers.into_iter().map(Some).collect();
        let mut taken: Vec<Option<Buffer>> = plan
            .buffers
            .iter()
            .map(|space| {
                let same = old_plan.buffers.iter().position(|b| b.name == space.name && b.bytes == space.bytes && b.kind == space.kind);
                same.filter(|_| keep(space)).and_then(|j| spare[j].take())
            })
            .collect();
        for buffer in spare.into_iter().flatten() {
            self.free(buffer);
        }
        let mut loaded =
            Loaded { plan, buffers: Vec::new(), pipelines: Vec::new(), allocating: Duration::ZERO, compiling: Duration::ZERO, stream: None };
        let mut slots_left = old_slots;
        let made = (|| -> Result<()> {
            let blocks = blocks.context("a streamed block's buffer is not in the new plan")?;
            let calls = block_calls(&loaded.plan, &blocks)?;
            let mut machine = vec![false; loaded.plan.buffers.len()];
            blocks.iter().flatten().for_each(|&b| machine[b] = true);
            let start = Instant::now();
            let mut fresh = Vec::new();
            for (i, space) in loaded.plan.buffers.iter().enumerate() {
                match taken[i].take() {
                    Some(buffer) => loaded.buffers.push(buffer),
                    None => {
                        ensure!(space.bytes <= self.caps.max_binding, "{} is {} MB: more than one binding covers", space.name, space.bytes >> 20);
                        let buffer = if machine[i] { self.host_buffer(space.bytes) } else { self.buffer(space.bytes) };
                        loaded.buffers.push(buffer.with_context(|| format!("the buffer {}", space.name))?);
                        fresh.push(i);
                    }
                }
            }
            if !blocks.is_empty() {
                let slots = slots_left.take().context("streamed blocks without slots")?;
                ensure!(
                    blocks.iter().all(|b| b.iter().enumerate().all(|(j, &i)| loaded.plan.buffers[i].bytes <= slots[0][j].size)),
                    "a streamed block of the new plan is larger than its slot"
                );
                loaded.stream = Some(Stream { blocks, calls, slots });
            }
            let zeros: Vec<_> = loaded.plan.zeros.iter().filter(|(b, _)| fresh.contains(b)).map(|(b, at)| (&loaded.buffers[*b], *at)).collect();
            self.clear(&zeros)?;
            loaded.allocating = start.elapsed();
            let start = Instant::now();
            loaded.pipelines = self.pipelines(&loaded.plan.kernels)?;
            loaded.compiling = start.elapsed();
            let _ = self.keep_kernels();
            Ok(())
        })();
        for buffer in taken.into_iter().flatten().chain(slots_left.into_iter().flatten().flatten()) {
            self.free(buffer);
        }
        match made {
            Ok(()) => Ok(loaded),
            Err(e) => {
                self.unload(loaded);
                Err(e)
            }
        }
    }

    /// Writes a buffer of the plan, whole: the bytes must be exactly its size.
    pub fn fill(&self, loaded: &Loaded, name: &str, bytes: &[u8]) -> Result<()> {
        let i = loaded.index(name)?;
        ensure!(
            bytes.len() as u64 == loaded.plan.buffers[i].bytes,
            "{name} holds {} bytes, it was given {}",
            loaded.plan.buffers[i].bytes,
            bytes.len()
        );
        self.upload(&loaded.buffers[i], 0, bytes)
    }

    /// Fills the buffers named, whole, a batch at a time through a staging area of `stage` bytes: `write` is
    /// handed each batch as (the name's place in `names`, the buffer's bytes to fill). See `Gpu::fill_through`.
    pub fn fill_many(&self, loaded: &Loaded, names: &[&str], stage: u64, write: impl FnMut(&mut [(usize, &mut [u8])]) -> Result<()>) -> Result<()> {
        let to = names.iter().map(|n| loaded.index(n).map(|i| &loaded.buffers[i])).collect::<Result<Vec<_>>>()?;
        self.fill_through(&to, stage, write)
    }

    /// Reads a buffer of the plan, whole.
    pub fn read(&self, loaded: &Loaded, name: &str) -> Result<Vec<u8>> {
        let i = loaded.index(name)?;
        self.download(&loaded.buffers[i], 0, loaded.plan.buffers[i].bytes)
    }

    /// Runs some of a plan's calls in order (`0..plan.calls.len()` for all), `times` over, as one submission.
    pub fn run_plan(&self, loaded: &Loaded, calls: Range<usize>, times: u32) -> Result<Duration> {
        self.run_plan_shifted(loaded, calls, times, &[])
    }

    /// Some of a plan's calls recorded once to run many times (`Gpu::repeated`): each run fills the buffer named
    /// `input` whole and hands back the one named `output`.
    pub fn repeat_plan<'a>(&'a self, loaded: &Loaded, calls: Range<usize>, input: &str, output: &str) -> Result<crate::Repeated<'a>> {
        ensure!(loaded.stream.is_none(), "a plan with streamed blocks is run by run_plan");
        let calls = &loaded.plan.calls[calls];
        let bound: Vec<Vec<&Buffer>> = calls.iter().map(|c| c.binds.iter().map(|(b, _)| &loaded.buffers[*b]).collect()).collect();
        let offsets: Vec<Vec<u64>> = calls.iter().map(|c| c.binds.iter().map(|(_, at)| *at).collect()).collect();
        let steps: Vec<Step> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| Step {
                pipeline: &loaded.pipelines[c.kernel],
                buffers: &bound[i],
                groups: c.groups,
                offsets: &offsets[i],
                beside: c.beside,
            })
            .collect();
        self.repeated(&steps, &loaded.buffers[loaded.index(input)?], &loaded.buffers[loaded.index(output)?])
    }

    /// Some of a plan's calls, in the order given (a measurement of what a call costs among the others: the
    /// plan without it).
    pub fn run_listed(&self, loaded: &Loaded, listed: &[usize], times: u32) -> Result<Duration> {
        ensure!(loaded.stream.is_none(), "a plan with streamed blocks is run by run_plan");
        let calls: Vec<&diffuse_spirv::plan::Call> = listed.iter().map(|&i| &loaded.plan.calls[i]).collect();
        let bound: Vec<Vec<&Buffer>> = calls.iter().map(|c| c.binds.iter().map(|(b, _)| &loaded.buffers[*b]).collect()).collect();
        let offsets: Vec<Vec<u64>> = calls.iter().map(|c| c.binds.iter().map(|(_, at)| *at).collect()).collect();
        let steps: Vec<Step> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| Step {
                pipeline: &loaded.pipelines[c.kernel],
                buffers: &bound[i],
                groups: c.groups,
                offsets: &offsets[i],
                beside: c.beside && listed.get(i + 1) == Some(&(listed[i] + 1)),
            })
            .collect();
        self.run(&steps, times)
    }

    /// The same, with every binding of the buffers named starting so many bytes further: a buffer that holds a
    /// row for each step of a sampling is read at this step's row, and nothing is written between steps.
    pub fn run_plan_shifted(&self, loaded: &Loaded, calls: Range<usize>, times: u32, shifts: &[(&str, u64)]) -> Result<Duration> {
        self.run_listed_shifted(loaded, &calls.collect::<Vec<_>>(), times, shifts)
    }

    /// The same for some of the calls only, those of `listed` (in rising order): a plan with calls that some passes
    /// leave out.
    pub fn run_listed_shifted(&self, loaded: &Loaded, listed: &[usize], times: u32, shifts: &[(&str, u64)]) -> Result<Duration> {
        debug_assert!(listed.is_sorted(), "calls in the plan's order");
        let shifts = shifts.iter().map(|(name, by)| loaded.index(name).map(|i| (i, *by))).collect::<Result<Vec<_>>>()?;
        let shift = |buffer: usize| shifts.iter().filter(|(i, _)| *i == buffer).map(|(_, by)| by).sum::<u64>();
        let calls: Vec<&diffuse_spirv::plan::Call> = listed.iter().map(|&i| &loaded.plan.calls[i]).collect();
        // A streamed block's buffers are bound in its slot (block k's in slot k % 2).
        let mut in_slot: Vec<Option<&Buffer>> = vec![None; loaded.buffers.len()];
        if let Some(stream) = &loaded.stream {
            for (k, block) in stream.blocks.iter().enumerate() {
                for (j, &b) in block.iter().enumerate() {
                    in_slot[b] = Some(&stream.slots[k % 2][j]);
                }
            }
        }
        let bound: Vec<Vec<&Buffer>> =
            calls.iter().map(|c| c.binds.iter().map(|(b, _)| in_slot[*b].unwrap_or(&loaded.buffers[*b])).collect()).collect();
        let offsets: Vec<Vec<u64>> = calls.iter().map(|c| c.binds.iter().map(|(b, at)| *at + shift(*b)).collect()).collect();
        let steps: Vec<Step> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| Step {
                pipeline: &loaded.pipelines[c.kernel],
                buffers: &bound[i],
                groups: c.groups,
                offsets: &offsets[i],
                beside: c.beside && listed.get(i + 1) == Some(&(listed[i] + 1)),
            })
            .collect();
        match &loaded.stream {
            None => self.run(&steps, times),
            Some(stream) => self.run_stream(loaded, stream, listed, &steps, times),
        }
    }

    /// A run of some calls of a streamed plan: in stretches, a block's own after its weights' copy into its slot.
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    fn run_stream(&self, loaded: &Loaded, stream: &Stream, listed: &[usize], steps: &[Step], times: u32) -> Result<Duration> {
        let mut segments = Vec::new();
        let mut at = 0;
        for (k, calls) in stream.calls.iter().enumerate() {
            // (Where the block's calls are among those listed.)
            let [start, end] = [calls.start, calls.end].map(|c| listed.partition_point(|&i| i < c));
            if start >= end {
                continue;
            }
            if at < start {
                segments.push(crate::run::Segment { steps: at..start, copies: None });
            }
            let copies = stream.blocks[k].iter().enumerate().map(|(j, &b)| (&loaded.buffers[b], &stream.slots[k % 2][j])).collect();
            segments.push(crate::run::Segment { steps: start..end, copies: Some((k % 2, copies)) });
            at = end;
        }
        if at < listed.len() {
            segments.push(crate::run::Segment { steps: at..listed.len(), copies: None });
        }
        let mut took = Duration::ZERO;
        for _ in 0..times {
            took += self.run_streamed(steps, &segments)?;
        }
        Ok(took)
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn run_stream(&self, _: &Loaded, _: &Stream, _: &[usize], _: &[Step], _: u32) -> Result<Duration> {
        bail!("streamed blocks are loaded whole on this machine")
    }
}
