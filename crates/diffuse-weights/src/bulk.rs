//! Many byte ranges of a weight file read by several threads, for loads that should run at the disk's speed.

use std::fs::File;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};

use crate::direct::{AlignedBuf, BOUNCE, DIRECT_ALIGN, open_unbuffered, read_unbuffered};
use crate::file::WeightFile;
use crate::pread::read_exact_at;

/// The least bytes that are worth a thread of their own.
const PER_THREAD: usize = 1 << 20;

/// The most bytes one read call may be made to ask for.
const CHUNK_MAX: usize = 1 << 30;

/// How the bulk reader reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadOptions {
    /// How many threads read. Each opens its own handle on the file, because Windows runs the reads of one handle
    /// one after another.
    pub threads: usize,
    /// The most bytes one read call asks for, rounded up to a multiple of `DIRECT_ALIGN` (at most 1 GB).
    pub chunk: usize,
}

impl Default for ReadOptions {
    /// 8 threads and 8 MB per read.
    fn default() -> ReadOptions {
        ReadOptions { threads: 8, chunk: 8 << 20 }
    }
}

/// What a bulk read did: the bytes of destination filled each way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadReport {
    /// Bytes read past the file cache straight into the destination.
    pub direct: u64,
    /// Bytes read past the file cache into an aligned buffer, then copied to the destination.
    pub copied: u64,
    /// Bytes read through the file cache.
    pub cached: u64,
}

impl ReadReport {
    /// All the bytes read.
    pub fn total(&self) -> u64 {
        self.direct + self.copied + self.cached
    }
}

impl std::ops::AddAssign for ReadReport {
    /// Adds what another read did, for a load made of several reads.
    fn add_assign(&mut self, other: ReadReport) {
        self.direct += other.direct;
        self.copied += other.copied;
        self.cached += other.cached;
    }
}

impl WeightFile {
    /// Reads `ranges`, each a file offset and a length in bytes, into `dest` one after another in the order given,
    /// with several threads. `dest` must be as long as the lengths together. Ranges that follow each other in the
    /// file are read as one, so the tensors of a file in file order cost as few reads as their total size allows.
    pub fn read_ranges(&self, ranges: &[(u64, u64)], dest: &mut [u8], options: &ReadOptions) -> Result<ReadReport> {
        let name = self.path.display();
        let mut total = 0u64;
        for &(offset, len) in ranges {
            self.check_range(offset, len)?;
            total = total.saturating_add(len);
        }
        if total != dest.len() as u64 {
            bail!("{name}: the ranges to read hold {total} bytes together but the destination holds {}", dest.len());
        }

        let mut spans: Vec<(u64, usize)> = Vec::new();
        for &(offset, len) in ranges.iter().filter(|range| range.1 > 0) {
            match spans.last_mut() {
                Some(last) if last.0 + last.1 as u64 == offset => last.1 += len as usize,
                _ => spans.push((offset, len as usize)),
            }
        }
        let mut jobs = Vec::with_capacity(spans.len());
        let mut rest = dest;
        for (offset, len) in spans {
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(len);
            jobs.push((offset, head));
            rest = tail;
        }
        self.read_many(jobs, options)
    }

    /// Fills each destination with the file's bytes from the offset beside it, with several threads. This is the
    /// reader under `read_ranges`, for destinations that are not one after another.
    pub fn read_many(&self, jobs: Vec<(u64, &mut [u8])>, options: &ReadOptions) -> Result<ReadReport> {
        if self.patched() == 0 { self.read_plain(jobs, options) } else { self.read_patched(jobs, options) }
    }

    /// `read_many`, the bytes as the file holds them.
    pub(crate) fn read_plain(&self, jobs: Vec<(u64, &mut [u8])>, options: &ReadOptions) -> Result<ReadReport> {
        for (offset, dest) in &jobs {
            self.check_range(*offset, dest.len() as u64)?;
        }

        // Cut the jobs into reads of at most `chunk` bytes. A job's first read stops at a multiple of `chunk` in the
        // file, so that every later one starts on a sector: unbuffered reads then need their aligned buffer only for a
        // job's two ends.
        let chunk = options.chunk.clamp(DIRECT_ALIGN, CHUNK_MAX).next_multiple_of(DIRECT_ALIGN);
        let mut reads: Vec<(u64, &mut [u8])> = Vec::new();
        for (offset, dest) in jobs {
            if dest.is_empty() {
                continue;
            }
            let first = (chunk - (offset % chunk as u64) as usize).min(dest.len());
            let (head, rest) = dest.split_at_mut(first);
            reads.push((offset, head));
            let mut at = offset + first as u64;
            for piece in rest.chunks_mut(chunk) {
                let len = piece.len() as u64;
                reads.push((at, piece));
                at += len;
            }
        }
        if reads.is_empty() {
            return Ok(ReadReport::default());
        }

        // No more threads than reads, and none started for less than a megabyte: a handle and a thread cost more.
        let bytes: usize = reads.iter().map(|read| read.1.len()).sum();
        let threads = options.threads.clamp(1, reads.len()).min(1 + bytes / PER_THREAD);
        let queue = Mutex::new(reads.into_iter());
        let failed = AtomicBool::new(false);
        // What one thread does: take the next read off the queue until none is left or another thread failed.
        let work = |own_handle: bool| -> Result<ReadReport> {
            let outcome = (|| {
                let mut reader = Reader::new(self, own_handle, chunk)?;
                while !failed.load(Ordering::Relaxed) {
                    let next = queue.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).next();
                    let Some((offset, dest)) = next else { break };
                    reader.read(offset, dest)?;
                }
                Ok(reader.finish())
            })();
            if outcome.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
            outcome
        };
        if threads == 1 {
            return work(false);
        }
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads).map(|_| scope.spawn(|| work(true))).collect();
            let mut all = ReadReport::default();
            let mut failure = None;
            for worker in workers {
                match worker.join() {
                    Ok(Ok(report)) => all += report,
                    // The first failure is the one reported: the others are most often the same one again.
                    Ok(Err(e)) => _ = failure.get_or_insert(e),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
            failure.map_or(Ok(all), Err)
        })
    }
}

/// One thread's way into the file.
pub(crate) struct Reader<'a> {
    weights: &'a WeightFile,
    /// This thread's own handle, opened the way the file was; `None` reads through the file's.
    own: Option<File>,
    /// The aligned buffer of a file that is read past the file cache.
    bounce: Option<AlignedBuf>,
    /// What this thread has read so far.
    report: ReadReport,
}

impl<'a> Reader<'a> {
    /// Opens a thread's way into the file: on a handle of its own or (for a lone thread) on the file's. `chunk` is
    /// the longest read it will be asked for.
    pub(crate) fn new(weights: &'a WeightFile, own_handle: bool, chunk: usize) -> Result<Reader<'a>> {
        let name = weights.path.display();
        let spare = || weights.spare.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).pop();
        let own = if !own_handle {
            None
        } else if let Some(file) = spare() {
            Some(file)
        } else {
            let file = if weights.unbuffered { open_unbuffered(&weights.path) } else { File::open(&weights.path) }
                .with_context(|| format!("{name}: could not open the file again to read it"))?;
            let size = file.metadata().with_context(|| format!("{name}: could not read the file's size"))?.len();
            if size != weights.size {
                bail!("{name}: the file changed while it was open (it was {} bytes and is now {size}): open it again", weights.size);
            }
            Some(file)
        };
        let bounce = weights.unbuffered.then(|| AlignedBuf::new(chunk.min(BOUNCE)));
        Ok(Reader { weights, own, bounce, report: ReadReport::default() })
    }

    /// Fills `dest` with the file's bytes from `offset`.
    pub(crate) fn read(&mut self, offset: u64, dest: &mut [u8]) -> Result<()> {
        let file = self.own.as_ref().unwrap_or(&self.weights.file);
        let len = dest.len() as u64;
        match &mut self.bounce {
            Some(bounce) => read_unbuffered(file, bounce.bytes(), offset, dest).map(|direct| {
                self.report.direct += direct;
                self.report.copied += len - direct;
            }),
            None => read_exact_at(file, offset, dest).map(|()| self.report.cached += len),
        }
        .with_context(|| format!("{}: could not read {len} bytes at offset {offset}", self.weights.path.display()))
    }

    /// Ends a thread's reads without a failure: its handle is kept for the next bulk read. Returns what it read.
    pub(crate) fn finish(self) -> ReadReport {
        if let Some(file) = self.own {
            self.weights.spare.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push(file);
        }
        self.report
    }
}
