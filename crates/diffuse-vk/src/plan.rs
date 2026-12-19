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
}

impl Loaded {
    fn index(&self, name: &str) -> Result<usize> {
        self.plan.find(name).ok_or_else(|| anyhow!("the plan has no buffer named {name}"))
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
        let mut loaded = Loaded { plan, buffers: Vec::new(), pipelines: Vec::new(), allocating: Duration::ZERO, compiling: Duration::ZERO };
        let made = (|| -> Result<()> {
            let start = Instant::now();
            for space in &loaded.plan.buffers {
                ensure!(space.bytes <= self.caps.max_binding, "{} is {} MB: more than one binding covers", space.name, space.bytes >> 20);
                loaded.buffers.push(self.buffer(space.bytes).with_context(|| format!("the buffer {}", space.name))?);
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
    }

    /// Another plan of the same model in place of `old` (a window of another length, say), keeping the buffers
    /// `keep` says to whose name, size and kind are the same in both, with what they hold: the weights are not read
    /// again. The others are made anew (and those the new plan names as zeros cleared), the old ones not kept
    /// freed. On a failure, what was made and `old` are freed.
    pub fn replan(&self, old: Loaded, plan: Plan, keep: impl Fn(&diffuse_spirv::plan::Space) -> bool) -> Result<Loaded> {
        self.dispatchable(&plan)?;
        let Loaded { plan: old_plan, buffers: old_buffers, pipelines: old_pipelines, .. } = old;
        for p in old_pipelines {
            self.free_pipeline(p);
        }
        let mut spare: Vec<Option<Buffer>> = old_buffers.into_iter().map(Some).collect();
        let mut loaded = Loaded { plan, buffers: Vec::new(), pipelines: Vec::new(), allocating: Duration::ZERO, compiling: Duration::ZERO };
        let made = (|| -> Result<()> {
            let start = Instant::now();
            let mut fresh = Vec::new();
            for (i, space) in loaded.plan.buffers.iter().enumerate() {
                let same = old_plan.buffers.iter().position(|b| b.name == space.name && b.bytes == space.bytes && b.kind == space.kind);
                match same.filter(|_| keep(space)).and_then(|j| spare[j].take()) {
                    Some(buffer) => loaded.buffers.push(buffer),
                    None => {
                        ensure!(space.bytes <= self.caps.max_binding, "{} is {} MB: more than one binding covers", space.name, space.bytes >> 20);
                        loaded.buffers.push(self.buffer(space.bytes).with_context(|| format!("the buffer {}", space.name))?);
                        fresh.push(i);
                    }
                }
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
        for buffer in spare.into_iter().flatten() {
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
        let calls = &loaded.plan.calls[calls];
        let bound: Vec<Vec<&Buffer>> = calls.iter().map(|c| c.binds.iter().map(|(b, _)| &loaded.buffers[*b]).collect()).collect();
        let offsets: Vec<Vec<u64>> = calls.iter().map(|c| c.binds.iter().map(|(_, at)| *at).collect()).collect();
        let steps: Vec<Step> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| Step { pipeline: &loaded.pipelines[c.kernel], buffers: &bound[i], groups: c.groups, offsets: &offsets[i] })
            .collect();
        self.repeated(&steps, &loaded.buffers[loaded.index(input)?], &loaded.buffers[loaded.index(output)?])
    }

    /// Some of a plan's calls, in the order given (a measurement of what a call costs among the others: the
    /// plan without it).
    pub fn run_listed(&self, loaded: &Loaded, listed: &[usize], times: u32) -> Result<Duration> {
        let calls: Vec<&diffuse_spirv::plan::Call> = listed.iter().map(|&i| &loaded.plan.calls[i]).collect();
        let bound: Vec<Vec<&Buffer>> = calls.iter().map(|c| c.binds.iter().map(|(b, _)| &loaded.buffers[*b]).collect()).collect();
        let offsets: Vec<Vec<u64>> = calls.iter().map(|c| c.binds.iter().map(|(_, at)| *at).collect()).collect();
        let steps: Vec<Step> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| Step { pipeline: &loaded.pipelines[c.kernel], buffers: &bound[i], groups: c.groups, offsets: &offsets[i] })
            .collect();
        self.run(&steps, times)
    }

    /// The same, with every binding of the buffers named starting so many bytes further: a buffer that holds a
    /// row for each step of a sampling is read at this step's row, and nothing is written between steps.
    pub fn run_plan_shifted(&self, loaded: &Loaded, calls: Range<usize>, times: u32, shifts: &[(&str, u64)]) -> Result<Duration> {
        let shifts = shifts.iter().map(|(name, by)| loaded.index(name).map(|i| (i, *by))).collect::<Result<Vec<_>>>()?;
        let shift = |buffer: usize| shifts.iter().filter(|(i, _)| *i == buffer).map(|(_, by)| by).sum::<u64>();
        let calls = &loaded.plan.calls[calls];
        let bound: Vec<Vec<&Buffer>> = calls.iter().map(|c| c.binds.iter().map(|(b, _)| &loaded.buffers[*b]).collect()).collect();
        let offsets: Vec<Vec<u64>> = calls.iter().map(|c| c.binds.iter().map(|(b, at)| *at + shift(*b)).collect()).collect();
        let steps: Vec<Step> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| Step { pipeline: &loaded.pipelines[c.kernel], buffers: &bound[i], groups: c.groups, offsets: &offsets[i] })
            .collect();
        self.run(&steps, times)
    }
}
