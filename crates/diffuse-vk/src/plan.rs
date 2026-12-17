//! A plan on the card: its buffers allocated, its kernels compiled, and runs of its calls.

use crate::{Buffer, Gpu, Pipeline, Step};
use anyhow::{Context, Result, anyhow, ensure};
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
}

impl Gpu {
    /// Allocates a plan's buffers and compiles its kernels. On a failure, what was made is freed.
    pub fn load(&self, plan: Plan) -> Result<Loaded> {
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
