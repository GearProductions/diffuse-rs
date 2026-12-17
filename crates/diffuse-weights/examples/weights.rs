//! What a safetensors file holds, and how fast this machine reads it.
//!
//! `weights <file> [--read] [--unbuffered] [--threads N] [--chunk-mb N] [--buffer-mb N] [--all]`
//!
//! Prints the file's tensors with their numeric indices folded (`blocks.N.attn.weight [N = 0..19]`). With `--read`,
//! reads every tensor's bytes with the bulk reader into one reused buffer and prints the GB/s. Disk and processor
//! only: no GPU.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use diffuse_weights::{DIRECT_ALIGN, Dtype, ReadOptions, ReadReport, WeightFile, direct_padding};

const USAGE: &str = "usage: weights <file.safetensors> [--read] [--unbuffered] [--threads N] [--chunk-mb N] [--buffer-mb N] [--all]";

/// How many groups of tensors are listed without `--all`.
const LISTED: usize = 40;

/// The command line, parsed.
struct Args {
    path: String,
    /// Read every tensor and time it.
    read: bool,
    /// List every group of tensors instead of the first ones.
    all: bool,
    /// Read past the file cache.
    unbuffered: bool,
    options: ReadOptions,
    /// The size of the buffer the tensors are read into, batch after batch.
    buffer: usize,
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let file = if args.unbuffered { WeightFile::open_unbuffered(&args.path)? } else { WeightFile::open(&args.path)? };
    summary(&file, args.all);
    if args.read {
        read_all(&file, &args)?;
    }
    Ok(())
}

fn parse_args() -> Result<Args> {
    let mut args = Args { path: String::new(), read: false, all: false, unbuffered: false, options: ReadOptions::default(), buffer: 1 << 30 };
    let mut words = std::env::args().skip(1);
    // The number after an option, in megabytes or threads.
    let number = |option: &str, words: &mut dyn Iterator<Item = String>| -> Result<usize> {
        let word = words.next().with_context(|| format!("{option} needs a number after it\n{USAGE}"))?;
        match word.parse() {
            Ok(number) if number > 0 => Ok(number),
            _ => bail!("{option} needs a number above zero after it, not \"{word}\"\n{USAGE}"),
        }
    };
    while let Some(word) = words.next() {
        match word.as_str() {
            "--read" => args.read = true,
            "--unbuffered" => args.unbuffered = true,
            "--all" => args.all = true,
            "--threads" => args.options.threads = number("--threads", &mut words)?,
            "--chunk-mb" => args.options.chunk = number("--chunk-mb", &mut words)? << 20,
            "--buffer-mb" => args.buffer = number("--buffer-mb", &mut words)? << 20,
            _ if word.starts_with("--") => bail!("unknown option {word}\n{USAGE}"),
            _ if args.path.is_empty() => args.path = word,
            _ => bail!("one file at a time: \"{}\" and \"{word}\" were both given\n{USAGE}", args.path),
        }
    }
    if args.path.is_empty() {
        bail!("{USAGE}");
    }
    Ok(args)
}

/// Prints what the header says: sizes, element types, metadata, and the tensors by group.
fn summary(file: &WeightFile, all: bool) {
    let data: u64 = file.tensors().map(|tensor| tensor.len).sum();
    println!("{}", file.path().display());
    println!("  {} in the file: {} of header, {} tensors holding {}", size(file.size()), size(file.data_start()), file.len(), size(data));

    // Count and bytes per element type, the largest first.
    let mut dtypes: BTreeMap<&str, (usize, u64)> = BTreeMap::new();
    for tensor in file.tensors() {
        let entry = dtypes.entry(tensor.dtype.name()).or_default();
        entry.0 += 1;
        entry.1 += tensor.len;
    }
    let mut dtypes: Vec<_> = dtypes.into_iter().collect();
    dtypes.sort_by_key(|&(_, (_, bytes))| std::cmp::Reverse(bytes));
    let dtypes: Vec<String> = dtypes.iter().map(|(name, (count, bytes))| format!("{name} x {count} ({})", size(*bytes))).collect();
    println!("  dtypes: {}", if dtypes.is_empty() { "none".to_owned() } else { dtypes.join(", ") });

    if !file.metadata().is_empty() {
        println!("  metadata: {} entries", file.metadata().len());
        for (key, value) in file.metadata() {
            println!("    {key} = {}", one_line(value, 100));
        }
    }

    let groups = fold(file);
    let listed = if all { groups.len() } else { groups.len().min(LISTED) };
    if listed < groups.len() {
        println!("  tensors, the first {listed} of {} groups (--all lists every one):", groups.len());
    } else {
        println!("  tensors, in {} groups:", groups.len());
    }
    let lines: Vec<(String, String)> = groups[..listed].iter().map(Group::describe).collect();
    let width = lines.iter().map(|line| line.0.chars().count()).max().unwrap_or(0).min(90);
    for (name, what) in lines {
        println!("    {name:<width$}  {what}");
    }
}

/// Tensors whose names differ only in their numeric parts: the blocks of a model, most often.
struct Group {
    /// The name's parts between dots; `None` where the tensors of the group have different numbers.
    parts: Vec<Option<String>>,
    /// The numbers seen at each `None` of `parts`, in the order of the name.
    indices: Vec<BTreeSet<u64>>,
    /// The type and shape of the group's first tensor, and whether all the others have the same.
    dtype: Dtype,
    shape: Vec<u64>,
    uniform: bool,
    count: usize,
    bytes: u64,
}

/// Groups the file's tensors by name with the numeric parts left out, in the order each group first appears.
fn fold(file: &WeightFile) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    let mut by_pattern: BTreeMap<Vec<Option<&str>>, usize> = BTreeMap::new();
    for tensor in file.tensors() {
        // A part made of digits alone is an index; anything else is the name.
        let split: Vec<(&str, Option<u64>)> =
            tensor.name.split('.').map(|part| (part, part.parse().ok().filter(|_| part.bytes().all(|byte| byte.is_ascii_digit())))).collect();
        let pattern: Vec<Option<&str>> = split.iter().map(|&(part, index)| index.is_none().then_some(part)).collect();
        let at = *by_pattern.entry(pattern).or_insert_with(|| {
            groups.push(Group {
                parts: split.iter().map(|&(part, index)| index.is_none().then(|| part.to_owned())).collect(),
                indices: vec![BTreeSet::new(); split.iter().filter(|part| part.1.is_some()).count()],
                dtype: tensor.dtype.clone(),
                shape: tensor.shape.clone(),
                uniform: true,
                count: 0,
                bytes: 0,
            });
            groups.len() - 1
        });
        let group = &mut groups[at];
        for (seen, index) in group.indices.iter_mut().zip(split.iter().filter_map(|part| part.1)) {
            seen.insert(index);
        }
        let same = group.dtype == tensor.dtype && group.shape == tensor.shape;
        group.uniform &= same;
        group.count += 1;
        group.bytes += tensor.len;
    }
    groups
}

impl Group {
    /// The group's line: its name with a letter for each index that varies, then what its tensors are.
    fn describe(&self) -> (String, String) {
        let mut letters = "NMKJIHGFEDCBA".chars();
        let mut indices = self.indices.iter();
        let mut name = Vec::new();
        let mut ranges = Vec::new();
        for part in &self.parts {
            match part {
                Some(part) => name.push(part.clone()),
                None => {
                    let seen = indices.next().expect("one set of indices per numeric part");
                    let (first, last) = (*seen.first().expect("an index per tensor"), *seen.last().expect("an index per tensor"));
                    // An index that never varies stays a number in the name.
                    if first == last {
                        name.push(first.to_string());
                        continue;
                    }
                    let letter = letters.next().unwrap_or('?');
                    name.push(letter.to_string());
                    let missing = if last - first + 1 == seen.len() as u64 { String::new() } else { format!(" ({} of them)", seen.len()) };
                    ranges.push(format!("{letter} = {first}..{last}{missing}"));
                }
            }
        }
        let mut name = name.join(".");
        if !ranges.is_empty() {
            name += &format!(" [{}]", ranges.join(", "));
        }
        let kind = if self.uniform { format!("{} {:?}", self.dtype, self.shape) } else { "types or shapes vary".to_owned() };
        let count = if self.count == 1 { String::new() } else { format!(" x {}", self.count) };
        (name, format!("{kind}{count}, {}", size(self.bytes)))
    }
}

/// Reads every tensor with the bulk reader, in the file's order, a buffer's worth at a time, and prints the speed.
fn read_all(file: &WeightFile, args: &Args) -> Result<()> {
    // Batches of whole tensors that fit the buffer; a tensor larger than the buffer is a batch of its own.
    let mut batches: Vec<Vec<(u64, u64)>> = Vec::new();
    let mut held = 0u64;
    for tensor in file.tensors().filter(|tensor| tensor.len > 0) {
        if batches.is_empty() || held + tensor.len > args.buffer as u64 {
            batches.push(Vec::new());
            held = 0;
        }
        batches.last_mut().expect("a batch was just started").push((tensor.offset, tensor.len));
        held += tensor.len;
    }
    let largest: u64 = batches.iter().map(|batch| batch.iter().map(|range| range.1).sum()).max().unwrap_or(0);
    let largest = usize::try_from(largest).context("a tensor of this file is larger than this machine's address space")?;

    // Written once before the clock starts: fresh memory is given by the system page by page on first touch, and that
    // would be timed as reading. The spare sector is for placing each batch where unbuffered reads need no copy.
    let mut buffer = vec![1u8; largest + DIRECT_ALIGN];
    let start = Instant::now();
    let mut report = ReadReport::default();
    for batch in &batches {
        let bytes: u64 = batch.iter().map(|range| range.1).sum();
        let padding = direct_padding(&buffer, batch[0].0);
        report += file.read_ranges(batch, &mut buffer[padding..padding + bytes as usize], &args.options)?;
    }
    let seconds = start.elapsed().as_secs_f64();

    let ReadOptions { threads, chunk } = args.options;
    let how = if file.is_unbuffered() {
        format!("past the file cache, {} of it through an aligned buffer", size(report.copied))
    } else if args.unbuffered {
        "through the file cache: this volume or system has no unbuffered reads".to_owned()
    } else {
        "through the file cache".to_owned()
    };
    println!(
        "  read {} in {seconds:.3} s: {:.2} GB/s ({threads} thread{} of {} MB reads into a {} MB buffer, {how})",
        size(report.total()),
        report.total() as f64 / 1e9 / seconds.max(1e-9),
        if threads == 1 { "" } else { "s" },
        chunk >> 20,
        buffer.len() >> 20
    );
    if file.is_unbuffered() {
        println!("  this is the disk's speed, and the file is no longer in the file cache: the next read without --unbuffered is the disk's too");
    } else {
        println!("  a file read before comes from the file cache, not the disk: read it once with --unbuffered to time the disk");
    }
    Ok(())
}

/// A byte count for people, in decimal units (the GB of GB/s).
fn size(bytes: u64) -> String {
    match bytes {
        0..1_000 => format!("{bytes} B"),
        1_000..1_000_000 => format!("{:.1} kB", bytes as f64 / 1e3),
        1_000_000..1_000_000_000 => format!("{:.1} MB", bytes as f64 / 1e6),
        _ => format!("{:.2} GB", bytes as f64 / 1e9),
    }
}

/// `text` on one line, cut to `limit` characters: metadata values can be whole JSON documents.
fn one_line(text: &str, limit: usize) -> String {
    let flat: String = text.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    if flat.chars().count() <= limit {
        return flat;
    }
    let cut: String = flat.chars().take(limit).collect();
    format!("{cut}... ({} characters)", flat.chars().count())
}
