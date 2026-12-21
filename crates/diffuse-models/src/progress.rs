//! How far a pipeline is, told to whoever runs it, who may stop it.

use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use anyhow::Result;
pub use diffuse_vk::{Cancelled, Stop};

/// What a pipeline is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// The prompt read by the text encoder, which is loaded for it.
    EncodeText,
    /// Pictures, clips and sounds that are given, made into latents.
    EncodeGuide,
    /// The transformer's weights onto the card.
    Load,
    /// The steps, of all the stages and chunks together.
    Sample,
    /// The latents made into pictures and sound, tile by tile.
    Decode,
}

/// How far a stage is: `done` of its `total` parts, a report before the first and one after each. Of a step made
/// of several passes (windows over the clip, guidance), `window` says how many are done after each but the last.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Progress {
    pub stage: Stage,
    pub done: u32,
    pub total: u32,
    pub window: Option<(u32, u32)>,
    /// What the part just done took.
    pub took: Duration,
}

/// Who watches a pipeline: its lines of text for people, its progress for programs, neither, or both. When the
/// progress is answered with `ControlFlow::Break`, the pipeline ends there in the error `Cancelled`, and what it
/// held of the card's memory is freed. (To stop it from another thread, and within a pass, `Gpu::stop`.)
#[derive(Default)]
pub struct Watch<'a> {
    say: Option<&'a mut dyn FnMut(String)>,
    tell: Option<&'a mut dyn FnMut(Progress) -> ControlFlow<()>>,
    now: Option<(Stage, u32, u32)>,
}

impl<'a> Watch<'a> {
    /// Nobody.
    pub fn none() -> Watch<'static> {
        Watch::default()
    }

    /// The lines of text only.
    pub fn text(say: &'a mut dyn FnMut(String)) -> Watch<'a> {
        Watch { say: Some(say), ..Watch::default() }
    }

    /// The progress only.
    pub fn progress(tell: &'a mut dyn FnMut(Progress) -> ControlFlow<()>) -> Watch<'a> {
        Watch { tell: Some(tell), ..Watch::default() }
    }

    pub fn both(say: &'a mut dyn FnMut(String), tell: &'a mut dyn FnMut(Progress) -> ControlFlow<()>) -> Watch<'a> {
        Watch { say: Some(say), tell: Some(tell), now: None }
    }

    pub(crate) fn say(&mut self, line: impl Into<String>) {
        if let Some(say) = &mut self.say {
            say(line.into());
        }
    }

    /// A stage of `total` parts begins.
    pub(crate) fn begin(&mut self, stage: Stage, total: usize) -> Result<()> {
        self.now = Some((stage, 0, total as u32));
        self.report(None, Duration::ZERO)
    }

    /// The transformer's weights loaded by `load`: a stage of one part, within the one there is, which goes on after.
    pub(crate) fn loading<T>(&mut self, load: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let (before, start) = (self.now, Instant::now());
        self.begin(Stage::Load, 1)?;
        let loaded = load(self)?;
        self.done(start.elapsed())?;
        self.now = before;
        Ok(loaded)
    }

    /// A part of the stage is done.
    pub(crate) fn done(&mut self, took: Duration) -> Result<()> {
        if let Some((_, done, total)) = &mut self.now {
            *done = (*done + 1).min(*total);
        }
        self.report(None, took)
    }

    /// The `pass`th (from 1) of the `of` passes of a part is done.
    pub(crate) fn passed(&mut self, pass: usize, of: usize, took: Duration) -> Result<()> {
        if pass < of { self.report(Some((pass as u32, of as u32)), took) } else { Ok(()) }
    }

    fn report(&mut self, window: Option<(u32, u32)>, took: Duration) -> Result<()> {
        let (Some(tell), Some((stage, done, total))) = (&mut self.tell, self.now) else { return Ok(()) };
        match tell(Progress { stage, done, total, window, took }) {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(()) => Err(Cancelled.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stage_is_told_part_by_part_until_the_watcher_stops_it() -> Result<()> {
        let mut told = Vec::new();
        let mut tell = |p: Progress| {
            told.push((p.stage, p.done, p.total, p.window));
            if p.done == 2 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
        };
        let mut watch = Watch::progress(&mut tell);
        watch.done(Duration::ZERO)?;
        watch.begin(Stage::Sample, 3)?;
        watch.passed(1, 2, Duration::ZERO)?;
        watch.passed(2, 2, Duration::ZERO)?;
        watch.done(Duration::ZERO)?;
        assert!(watch.done(Duration::ZERO).expect_err("stopped").is::<Cancelled>());
        assert_eq!(
            told,
            [(Stage::Sample, 0, 3, None), (Stage::Sample, 0, 3, Some((1, 2))), (Stage::Sample, 1, 3, None), (Stage::Sample, 2, 3, None)]
        );
        Ok(())
    }
}
