//! A plan on the card: its buffers allocated, its kernels compiled, and runs of its calls.

use crate::{Buffer, Gpu, Pipeline, Step};
use anyhow::{Context, Result, anyhow, ensure};
use diffuse_spirv::plan::Plan;
use std::ops::Range;
use std::time::Duration;

/// A plan whose buffers and kernels the card holds. Give it back to `Gpu::unload`.
pub struct Loaded {
    pub plan: Plan,
    buffers: Vec<Buffer>,
    pipelines: Vec<Pipeline>,
}

impl Loaded {
    fn index(&self, name: &str) -> Result<usize> {
        self.plan.find(name).ok_or_else(|| anyhow!("the plan has no buffer named {name}"))
    }
}

impl Gpu {
    /// Allocates a plan's buffers and compiles its kernels. On a failure, what was made is freed.
    pub fn load(&self, plan: Plan) -> Result<Loaded> {
        let mut loaded = Loaded { plan, buffers: Vec::new(), pipelines: Vec::new() };
        let made = (|| -> Result<()> {
            for space in &loaded.plan.buffers {
                ensure!(space.bytes <= self.caps.max_binding, "{} is {} MB: more than one binding covers", space.name, space.bytes >> 20);
                loaded.buffers.push(self.buffer(space.bytes).with_context(|| format!("the buffer {}", space.name))?);
            }
            for kernel in &loaded.plan.kernels {
                loaded.pipelines.push(self.pipeline(kernel)?);
            }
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

    /// Reads a buffer of the plan, whole.
    pub fn read(&self, loaded: &Loaded, name: &str) -> Result<Vec<u8>> {
        let i = loaded.index(name)?;
        self.download(&loaded.buffers[i], 0, loaded.plan.buffers[i].bytes)
    }

    /// Runs some of a plan's calls in order (`0..plan.calls.len()` for all), `times` over, as one submission.
    pub fn run_plan(&self, loaded: &Loaded, calls: Range<usize>, times: u32) -> Result<Duration> {
        let calls = &loaded.plan.calls[calls];
        let bound: Vec<Vec<&Buffer>> = calls.iter().map(|c| c.binds.iter().map(|(b, _)| &loaded.buffers[*b]).collect()).collect();
        let offsets: Vec<Vec<u64>> = calls.iter().map(|c| c.binds.iter().map(|(_, at)| *at).collect()).collect();
        let steps: Vec<Step> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| Step { pipeline: &loaded.pipelines[c.kernel], buffers: &bound[i], groups: c.groups, offsets: &offsets[i] })
            .collect();
        self.run(&steps, times)
    }
}
