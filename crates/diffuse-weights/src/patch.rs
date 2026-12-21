//! Rows added to a file's tensors as they are read: how an adapter (a LoRA) is merged into a model whichever way
//! its weights go to the card, without a copy of the model.

use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, ensure};
use half::{bf16, f16};

use crate::bulk::{ReadOptions, ReadReport, Reader};
use crate::dtype::Dtype;
use crate::file::{TensorInfo, WeightFile};

/// Adds a patch's rows (counted from its first) to rows of floats, one after another.
pub type AddRows = Arc<dyn Fn(Range<usize>, &mut [f32]) + Send + Sync>;

/// What is added to a tensor: some of its rows, and what adds to them.
pub(crate) struct Patch {
    rows: Range<usize>,
    add: AddRows,
}

/// A tensor's patches, and the whole of it with them once it was borrowed (`WeightFile::bytes`).
#[derive(Default)]
pub(crate) struct Patched {
    patches: Vec<Patch>,
    whole: OnceLock<Vec<u8>>,
}

impl std::fmt::Debug for Patched {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} patches", self.patches.len())
    }
}

/// The floats of bf16, half or single precision numbers.
pub fn to_floats(dtype: &Dtype, bytes: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        Dtype::BF16 => bytes.as_chunks::<2>().0.iter().map(|b| bf16::from_le_bytes(*b).to_f32()).collect(),
        Dtype::F16 => bytes.as_chunks::<2>().0.iter().map(|b| f16::from_le_bytes(*b).to_f32()).collect(),
        Dtype::F32 => bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        other => anyhow::bail!("numbers of type {other} are not read as floats"),
    })
}

/// A tensor's rows (its first dimension; one for a vector) and the numbers in each.
fn rows_of(tensor: &TensorInfo) -> (usize, usize) {
    let all = tensor.elements() as usize;
    if tensor.shape.len() < 2 { (1, all) } else { (tensor.shape[0] as usize, all / (tensor.shape[0] as usize).max(1)) }
}

impl WeightFile {
    /// Adds to `rows` of the tensor of that name (rows of its first dimension, the rest of it flat; a vector is one
    /// row) what `add` adds, in every read that follows: `bytes`, `read_into`, `read_ranges` and `read_many` give
    /// the sum, made in floats and rounded once to the tensor's type (bf16 or f32). Patches of the same rows add up
    /// before the rounding. The file itself is not touched, nor is `mapped`.
    pub fn patch(&mut self, name: &str, rows: Range<usize>, add: AddRows) -> Result<()> {
        let index = self.index(name).with_context(|| format!("{}: there is no tensor named \"{name}\" to patch", self.path().display()))?;
        let tensor = self.tensor(index);
        ensure!(matches!(tensor.dtype, Dtype::BF16 | Dtype::F32), "{name} is {}: only bf16 and f32 weights are patched", tensor.dtype);
        let (all, _) = rows_of(tensor);
        ensure!(rows.start < rows.end && rows.end <= all, "{name} has {all} rows, not {rows:?}");
        let patched = self.patched.entry(index).or_default();
        patched.patches.push(Patch { rows, add });
        patched.whole = OnceLock::new();
        Ok(())
    }

    /// How many of the file's tensors are patched.
    pub fn patched(&self) -> usize {
        self.patched.len()
    }

    /// The whole of a patched tensor, made the first time it is borrowed.
    pub(crate) fn patched_bytes(&self, index: usize) -> Result<Option<&[u8]>> {
        let Some(patched) = self.patched.get(&index) else { return Ok(None) };
        if patched.whole.get().is_none() {
            let tensor = self.tensor(index);
            let mut bytes = vec![0u8; tensor.len as usize];
            self.read_many(vec![(tensor.offset, &mut bytes[..])], &ReadOptions::default())?;
            // (Two threads may both get here: both made the same bytes.)
            let _ = patched.whole.set(bytes);
        }
        Ok(patched.whole.get().map(Vec::as_slice))
    }

    /// Fills each destination as `read_many` does, the patches added. The rows are summed in memory of their own and
    /// written once: a destination may be memory the card reads, which the processor reads slowly.
    pub(crate) fn read_patched(&self, jobs: Vec<(u64, &mut [u8])>, options: &ReadOptions) -> Result<ReadReport> {
        let mut tensors: Vec<(&TensorInfo, &Patched)> = self.patched.iter().map(|(index, patched)| (self.tensor(*index), patched)).collect();
        tensors.sort_by_key(|(tensor, _)| tensor.offset);
        // The jobs cut at the patched tensors' ends, and inside them after each block of rows.
        let (mut plain, mut blocks) = (Vec::new(), Vec::new());
        for (mut offset, mut rest) in jobs {
            while !rest.is_empty() {
                let next = tensors.iter().find(|(tensor, _)| tensor.end() > offset).filter(|(tensor, _)| tensor.offset < offset + rest.len() as u64);
                let inside = next.filter(|(tensor, _)| tensor.offset <= offset);
                let until = match (inside, next) {
                    (Some((tensor, _)), _) => {
                        let block = rows_of(tensor).1 as u64 * size_of_number(tensor) * block_rows(tensor);
                        (tensor.offset + ((offset - tensor.offset) / block + 1) * block).min(tensor.end())
                    }
                    (None, Some((tensor, _))) => tensor.offset,
                    (None, None) => offset + rest.len() as u64,
                };
                let (piece, after) = rest.split_at_mut(((until - offset) as usize).min(rest.len()));
                let len = piece.len() as u64;
                match inside {
                    Some((tensor, patched)) => blocks.push((*tensor, *patched, offset, piece)),
                    None => plain.push((offset, piece)),
                }
                (offset, rest) = (offset + len, after);
            }
        }
        let mut report = self.read_plain(plain, options)?;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(blocks.len());
        let queue = Mutex::new(blocks.into_iter());
        let work = || -> Result<ReadReport> {
            let mut reader = Reader::new(self, true, BLOCK)?;
            let (mut bytes, mut sums) = (Vec::new(), Vec::new());
            loop {
                let next = queue.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).next();
                let Some((tensor, patched, offset, to)) = next else { return Ok(reader.finish()) };
                bytes.resize(to.len(), 0);
                reader.read(offset, &mut bytes)?;
                patched.add(tensor, (offset - tensor.offset) as usize, &bytes, to, &mut sums);
            }
        };
        let done: Vec<Result<ReadReport>> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
            workers.into_iter().map(|w| w.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
        });
        for one in done {
            report += one?;
        }
        Ok(report)
    }
}

/// About how many bytes of a patched tensor a thread takes at once.
const BLOCK: usize = 1 << 20;

fn size_of_number(tensor: &TensorInfo) -> u64 {
    if tensor.dtype == Dtype::BF16 { 2 } else { 4 }
}

fn block_rows(tensor: &TensorInfo) -> u64 {
    (BLOCK as u64 / (rows_of(tensor).1 as u64 * size_of_number(tensor)).max(1)).max(1)
}

impl Patched {
    /// `bytes`, the tensor's from byte `at` on, with the patches added, into `to`.
    fn add(&self, tensor: &TensorInfo, at: usize, bytes: &[u8], to: &mut [u8], sums: &mut Vec<f32>) {
        let (width, size) = (rows_of(tensor).1, size_of_number(tensor) as usize);
        // (A read that starts or ends inside a number is not one of weights.)
        assert!(at.is_multiple_of(size) && bytes.len().is_multiple_of(size), "a read of half a number of a patched tensor");
        let (first, last) = (at / size / width, (at + bytes.len()).div_ceil(size * width));
        sums.clear();
        sums.resize((last - first) * width, 0.0);
        for p in &self.patches {
            let (a, b) = (p.rows.start.max(first), p.rows.end.min(last));
            if a < b {
                (p.add)(a - p.rows.start..b - p.rows.start, &mut sums[(a - first) * width..(b - first) * width]);
            }
        }
        let sums = &sums[at / size - first * width..];
        if size == 4 {
            for ((o, b), d) in to.as_chunks_mut::<4>().0.iter_mut().zip(bytes.as_chunks::<4>().0).zip(sums) {
                *o = (f32::from_le_bytes(*b) + d).to_le_bytes();
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2")]
            fn wide(bytes: &[u8], sums: &[f32], to: &mut [u8]) {
                add_bf16(bytes, sums, to)
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the processor has AVX2, asked just above.
                return unsafe { wide(bytes, sums, to) };
            }
        }
        add_bf16(bytes, sums, to)
    }
}

/// bf16 numbers and floats summed, each rounded to the nearest bf16, ties to even: without a branch, so that the
/// compiler makes it many at once.
#[inline(always)]
fn add_bf16(bytes: &[u8], sums: &[f32], to: &mut [u8]) {
    for ((o, b), d) in to.as_chunks_mut::<2>().0.iter_mut().zip(bytes.as_chunks::<2>().0).zip(sums) {
        let sum = f32::from_bits((u16::from_le_bytes(*b) as u32) << 16) + d;
        let bits = sum.to_bits();
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16;
        *o = (if sum.is_nan() { 0x7fc0 } else { rounded as u16 }).to_le_bytes();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_are_rounded_as_bf16_rounds() {
        let floats: Vec<f32> = (0..200_000u32).map(|i| f32::from_bits(i.wrapping_mul(2_654_435_761))).filter(|v| v.is_finite()).collect();
        let mut to = vec![0u8; floats.len() * 2];
        add_bf16(&vec![0u8; floats.len() * 2], &floats, &mut to);
        for (o, v) in to.as_chunks::<2>().0.iter().zip(&floats) {
            assert_eq!(bf16::from_le_bytes(*o), bf16::from_f32(*v + 0.0), "{v}");
        }
    }
}
