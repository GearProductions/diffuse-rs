//! A plan's weights, from a model's file to the card.

use anyhow::{Context, Result, ensure};
use diffuse_spirv::plan::Kind;
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::{ReadOptions, ReadReport, WeightFile};
use std::time::{Duration, Instant};

/// What loading a plan's weights did.
#[derive(Clone, Copy, Debug, Default)]
pub struct WeightsLoaded {
    pub bytes: u64,
    /// The whole of it, and the part spent reading the file.
    pub took: Duration,
    pub reading: Duration,
    /// True when every byte came through the system's file cache.
    pub cached: bool,
}

/// Fills every weight buffer of a plan from the file: each buffer is one tensor of its name, or several one
/// after another, or several side by side (a row of each in turn). `threads` read the file straight into memory
/// the card copies from, half a gigabyte at a time. A tensor that is missing or not the size the model expects is
/// said before anything is read.
pub fn weights(gpu: &Gpu, loaded: &Loaded, file: &WeightFile, threads: usize) -> Result<WeightsLoaded> {
    weights_from(gpu, loaded, std::slice::from_ref(file), threads)
}

/// The same from a model split over several files (shards): each tensor is read from the file that holds it.
pub fn weights_from(gpu: &Gpu, loaded: &Loaded, files: &[WeightFile], threads: usize) -> Result<WeightsLoaded> {
    let start = Instant::now();
    let spaces: Vec<_> = loaded.plan.buffers.iter().filter(|b| b.kind == Kind::Weight).collect();
    // For each buffer, where each of its tensors is (the file, the place in it) and how long it is.
    let mut places: Vec<Vec<(usize, u64, usize)>> = Vec::with_capacity(spaces.len());
    for space in &spaces {
        let mut parts = Vec::new();
        for name in space.tensors() {
            let found = files.iter().enumerate().find_map(|(f, file)| file.get(name).map(|tensor| (f, tensor)));
            let (f, tensor) = found.with_context(|| match files {
                [file] => format!("{}: the file has no tensor named {name}", file.path().display()),
                _ => format!("none of the model's {} files has a tensor named {name}", files.len()),
            })?;
            parts.push((f, tensor.offset, tensor.len as usize));
        }
        let all: usize = parts.iter().map(|(_, _, len)| len).sum();
        ensure!(all as u64 == space.bytes, "{} holds {all} bytes in the file, the model expects {}", space.name, space.bytes);
        // Side by side: the pieces in the buffer's order are each part's first row, then each part's second.
        if space.rows != 0 {
            let rows = space.rows as usize;
            ensure!(parts.iter().all(|(_, _, len)| len % rows == 0), "{}: a part is not {rows} rows", space.name);
            parts = (0..rows).flat_map(|r| parts.iter().map(move |(f, offset, len)| (*f, offset + (r * (len / rows)) as u64, len / rows))).collect();
        }
        places.push(parts);
    }
    let names: Vec<&str> = spaces.iter().map(|b| b.name.as_str()).collect();
    let (mut report, mut reading) = (ReadReport::default(), Duration::ZERO);
    gpu.fill_many(loaded, &names, 512 << 20, |batch| {
        let begun = Instant::now();
        let mut jobs: Vec<Vec<(u64, &mut [u8])>> = files.iter().map(|_| Vec::new()).collect();
        for (i, bytes) in batch.iter_mut() {
            let mut rest = &mut **bytes;
            for (f, offset, len) in &places[*i] {
                let (part, after) = rest.split_at_mut(*len);
                jobs[*f].push((*offset, part));
                rest = after;
            }
        }
        for (file, jobs) in files.iter().zip(jobs) {
            if !jobs.is_empty() {
                report += file.read_many(jobs, &ReadOptions { threads, ..ReadOptions::default() })?;
            }
        }
        reading += begun.elapsed();
        Ok(())
    })?;
    Ok(WeightsLoaded { bytes: report.total(), took: start.elapsed(), reading, cached: report.cached == report.total() })
}

impl std::fmt::Display for WeightsLoaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (took, how) = (self.took.as_secs_f64(), if self.cached { "through" } else { "past" });
        write!(
            f,
            "{took:.2} s ({:.1} GB/s; {:.2} s of it reading the file {how} the system's cache)",
            self.bytes as f64 / took / 1e9,
            self.reading.as_secs_f64()
        )
    }
}
