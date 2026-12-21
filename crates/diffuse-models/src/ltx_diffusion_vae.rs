//! LTX-2.5's video autoencoder's diffusion decoder (`vae/ltx-2.5-video-vae-bf16.safetensors`: `ltx-core`'s
//! `DiffusionVideoDecoder`), written from the makers' code and the file.
//!
//! A transformer whose tokens look at the tokens around them only (`diffuse_spirv::window`). The latents, un-normalised,
//! go through four stages of blocks (an attention inside windows of 3 x 7 x 7 or 3 x 5 x 5 tokens and a gated MLP, each
//! on the root-mean-square norm of its input and added to it), each stage ending in a layer whose channels become
//! frames and pixels: 4 rows and columns a latent pixel and 4 frames a latent frame before the fourth stage, 8 and 8
//! after it. Eight more blocks then turn noise into the picture in one step, tokens of 4 x 4 pixels a frame with windows
//! of 11 x 11 x 11, the fourth stage's result added to each block's input through a layer of the block's own. The step's
//! time is always the same, so what the blocks' norms are modulated by is weights here, made as the file is read
//! (`Recipe::Modulated`); so is each block's layer from the fourth stage's channels (`Recipe::Folded`).
//!
//! Keyframes (`keyframes`, pictures encoded alone) go through the same layers beside the clip as planes of one frame:
//! a token of the clip also sees the window at its own place in the two planes nearest in time, a plane's token its
//! plane's window and those in the two frames nearest, all in one softmax. A window then is cut at the borders, where
//! without keyframes it moves inward and stays whole.
//!
//! A clip's tokens are too many for keys and values of all its frames at once (1920 x 1088 x 121: 16 million of 256
//! numbers), so a volume is held in chunks of `CHUNK` frames and a block walks them in time: a chunk's keys and values
//! go into a ring of three chunks, and a chunk is attended to and passed through the MLP once the chunk after it has its
//! keys there.
//!
//! Around the model, as the makers': the last latent frame is given twice more (its pixels thrown away), and a latent
//! smaller than 3 x 7 x 7 is made that large by copies of its borders. A clip too large for the card runs the first
//! three stages whole and the rest tile by tile, the tiles' pixels blended (`Tile`).

use crate::flux2::{from_bf16, to_bf16};
use crate::klein::{Held, Loading};
use crate::tiles::Grid;
use anyhow::{Context, Result, ensure};
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::window::{Group, Noise, Normed, PatchBytes, Spread, Turn, Window, WindowAttention};
use diffuse_spirv::{Elem, Kernel};
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::{Dtype, WeightFile};
use std::time::{Duration, Instant};

const BF: Elem = Elem::Bf16;
/// A latent's channels, and a patch's numbers (4 x 4 pixels of three colours).
const LATENT: u32 = 128;
const PATCH: u32 = 48;
/// A head's numbers.
const HEAD: u32 = 64;
const EPS: f32 = 1e-6;
/// Frames of a chunk, and chunks of keys held at once.
const CHUNK: u32 = 8;
const RING: u32 = 3;
/// The frames of queries held: two chunks, then the planes.
const QUERIES: u32 = 2 * CHUNK;
/// Copies of the last latent frame that go through the first stages, and what they are at the fourth's.
const GHOST: u32 = 2;
const GHOST_4: u32 = 4 * GHOST;
/// The least latent (frames, rows, columns): the first stages' windows.
pub const LEAST: [u32; 3] = [3, 7, 7];
/// The first stages: blocks, channels, windows, then the layer after them: its outputs, its frames' and pixels' factors.
const STAGES: [(u32, u32, [u32; 3], u32, u32, u32); 4] =
    [(4, 2048, [3, 7, 7], 4096, 1, 2), (6, 1024, [3, 7, 7], 1024, 2, 1), (4, 512, [3, 5, 5], 4096, 2, 2), (2, 512, [3, 5, 5], 2048, 2, 2)];
/// The diffusion's blocks, channels and window.
const BLOCKS: u32 = 8;
const WIDTH: u32 = 256;
const WINDOW: [u32; 3] = [11, 11, 11];
/// The most a block's scores can be is 8 times the largest product of a query's and a key's norm weight (natural units).
/// All but one of the blocks stay under this: their weights fit a float as they are. (2^110, sums of 1331 of them.)
const HELD: f32 = 110.0;
/// The block whose scores can pass that, and the most its keys' length can be (`8 * max |k_norm|`, checked as the file is
/// read): its queries' scores are lowered by what passes (`Turn::shift`).
const SHARP: (u32, f32) = (3, 42.0);
/// Bytes of an MLP's hidden numbers held at once.
const HIDDEN: u64 = 384 << 20;

/// The tiles of a product of `rows` rows: workgroups of 128 x 128 where the sizes allow it.
fn tiling(rows: u32, outs: u32, ins: u32) -> Tiling {
    if rows >= 128 && outs >= 128 && ins.is_multiple_of(64) {
        Tiling::workgroup(128, 128, 128, 64)
    } else {
        Tiling::subgroup((rows / 16).clamp(1, 4), (outs / 16).min(4), 16)
    }
}

/// The tiles of the MLP's gated pair: half as many rows, as it holds the sums of both its products (a card's registers do not
/// hold them for 128 x 128: 30 times slower in SPIR-V on an RTX 4090).
fn pair_tiling(rows: u32) -> Tiling {
    if rows >= 128 { Tiling::workgroup(128, 64, 128, 64) } else { tiling(rows, 64, 64) }
}

/// How a buffer that is no tensor of the file is made.
#[derive(Clone, Debug)]
enum Recipe {
    /// A tensor as floats.
    Floats(String),
    /// A block's norm's weights times one more than the step's scales, then the step's shifts (`half`: 0 before the
    /// attention, 1 before the MLP), floats.
    Modulated {
        block: u32,
        half: u32,
    },
    /// A block's `context_proj` of the fourth stage's last layer, as one layer.
    Folded {
        block: u32,
    },
    FoldedBias {
        block: u32,
    },
    /// Known as the plan is made.
    Given(Vec<u8>),
}

/// What part of the decoder a plan holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// All of it: latents in, frames of bytes out.
    Whole,
    /// The first three stages of a clip: what the fourth begins from.
    Front,
    /// The rest, for a tile of a clip: its first latent frame, and whether its last is the clip's.
    Tile { first: u32, ends: bool },
}

/// The decoder for a latent (for a tile, the tile's) of `frames x rows x cols`, at least `LEAST`, with keyframes at the
/// clip's frames `keyframes` (each one plane of latents).
#[derive(Clone, Debug)]
pub struct DiffusionDecoder {
    pub frames: u32,
    pub rows: u32,
    pub cols: u32,
    pub keyframes: Vec<u32>,
    pub part: Part,
    /// The noise is given (a check against a reference's) instead of made on the card.
    pub noise_given: bool,
}

/// A layer's result, for a check: after how many calls it is whole, its shape (frames, rows, columns, numbers), and the
/// buffers it lies in, frame after frame, with their bytes.
#[derive(Clone, Debug)]
pub struct Mark {
    pub name: String,
    pub calls: usize,
    pub shape: [u32; 4],
    pub places: Vec<(String, u64)>,
}

/// A plan, and how to fill the buffers that are no tensors of the file.
pub struct Built {
    pub plan: Plan,
    recipes: Vec<(usize, Recipe)>,
    pub marks: Vec<Mark>,
}

/// A volume of tokens in chunks of frames: each chunk's first frame, its length, and the slot it lies in.
#[derive(Clone, Debug)]
struct Volume {
    chunks: Vec<(u32, u32)>,
    slots: Vec<usize>,
    rows: u32,
    cols: u32,
    width: u32,
}

impl Volume {
    fn tokens(&self) -> u32 {
        self.rows * self.cols
    }

    fn frame(&self) -> u64 {
        self.tokens() as u64 * self.width as u64 * 2
    }
}

/// Chunks of `frames`, the first of `first`.
fn chunks(frames: u32, first: u32) -> Vec<(u32, u32)> {
    let mut all = vec![(0, first.min(frames))];
    while let Some(&(at, len)) = all.last().filter(|(at, len)| at + len < frames) {
        all.push((at + len, CHUNK.min(frames - at - len)));
    }
    all
}

/// The runs of `frames` that no chunk of `a` nor of `b` (given in the same frames) splits.
fn pieces(frames: u32, cuts: &[u32]) -> Vec<(u32, u32)> {
    let mut at: Vec<u32> = cuts.iter().copied().filter(|&c| c > 0 && c < frames).chain([0, frames]).collect();
    at.sort_unstable();
    at.dedup();
    at.windows(2).map(|w| (w[0], w[1] - w[0])).collect()
}

/// When each part of a volume's attention runs in a walk over its chunks, and its rows of the table.
struct Walk {
    entries: u32,
    /// For each chunk: the chunk whose keys it waits for, its groups, where its table starts.
    chunks: Vec<(usize, u32, u64)>,
    /// For each plane the same (its groups: one).
    planes: Vec<(usize, u64)>,
}

/// The two of `candidates` nearest to `at`, the earlier in the list first when as near.
fn nearest(at: f32, candidates: impl Iterator<Item = f32>) -> Vec<u32> {
    let mut all: Vec<(f32, u32)> = candidates.enumerate().map(|(i, t)| ((at - t).abs(), i as u32)).collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    all.into_iter().take(2).map(|(_, i)| i).collect()
}

/// A chunk's rows of the table, and the chunk whose keys they wait for.
type Rows = (usize, Vec<Group>);

/// The groups of a volume's attention: for each chunk (then for each plane) the chunk whose keys must be there, and its
/// rows. `times`: the planes' places among the frames.
fn groups(chunks: &[(u32, u32)], kt: u32, times: &[f32]) -> (Vec<Rows>, Vec<(usize, Group)>) {
    let frames = chunks.last().map_or(0, |(at, len)| at + len);
    let holder = |f: u32| chunks.iter().position(|(at, len)| (*at..at + len).contains(&f)).expect("a frame of the volume");
    let ring = |f: u32| (holder(f) as u32 % RING) * CHUNK + f - chunks[holder(f)].0;
    let window = |f: u32| {
        if times.is_empty() {
            let k = kt.min(frames);
            let from = f.saturating_sub(kt / 2).min(frames - k);
            from..from + k
        } else {
            f.saturating_sub(kt / 2)..(f + kt - kt / 2).min(frames)
        }
    };
    let mut of_chunks = Vec::new();
    for (c, &(start, len)) in chunks.iter().enumerate() {
        let mut waits = c;
        let mut rows = Vec::new();
        for first in (0..len).step_by(4) {
            let mut keys: std::collections::BTreeMap<u32, u32> = Default::default();
            let mut queries = Vec::new();
            for i in 0..4.min(len - first) {
                let f = start + first + i;
                queries.push(((c as u32 % 2) * CHUNK + first + i, first + i));
                for k in window(f) {
                    assert!(holder(k) + RING as usize > holder(window(f).end - 1).max(c), "a key's chunk is still in the ring");
                    waits = waits.max(holder(k));
                    *keys.entry(ring(k)).or_default() |= 1 << i;
                }
                for p in nearest(f as f32, times.iter().copied()) {
                    *keys.entry(RING * CHUNK + p).or_default() |= 1 << i;
                }
            }
            rows.push(Group { queries, keys: keys.into_iter().collect() });
        }
        assert!(waits <= c + 1, "a chunk waits for the next one's keys at most");
        of_chunks.push((waits, rows));
    }
    let of_planes = times
        .iter()
        .enumerate()
        .map(|(p, &t)| {
            let seen = nearest(t, (0..frames).map(|f| f as f32));
            let waits = seen.iter().map(|&f| holder(f)).max().unwrap_or(0);
            let mut keys: Vec<(u32, u32)> = seen.iter().map(|&f| (ring(f), 1)).collect();
            keys.push((RING * CHUNK + p as u32, 1));
            (waits, Group { queries: vec![(QUERIES + p as u32, p as u32)], keys })
        })
        .collect();
    (of_chunks, of_planes)
}

/// The middle of the frames that a plane at the clip's frame `at` stands for at a stage with `ratio` frames still to be
/// made of each of its own (`keyframe_stage_times`).
fn stage_time(at: u32, ratio: u32) -> f32 {
    if at == 0 { 0.0 } else { (at as f32 + (ratio - 1) as f32 / 2.0) / ratio as f32 }
}

struct Build {
    b: Built,
    /// Slots of chunks in no volume.
    free: Vec<usize>,
    slots: usize,
    /// Planes: how many, and the two buffers they are written to in turn.
    planes: u32,
    keys: [usize; 2],
    tables: Vec<u8>,
    /// Only the plan's buffers are asked for: no kernel is made.
    sizes: bool,
}

/// A block's fixed things.
struct Layer {
    name: String,
    kernel: [u32; 3],
    /// A diffusion's block.
    block: Option<u32>,
    /// The planes' own results are read by nothing after this block.
    last: bool,
}

impl Build {
    fn new(planes: u32, sizes: bool) -> Build {
        let mut b = Build {
            b: Built { plan: Plan::new(), recipes: Vec::new(), marks: Vec::new() },
            free: Vec::new(),
            slots: 0,
            planes,
            keys: [0; 2],
            tables: Vec::new(),
            sizes,
        };
        if planes > 0 {
            b.keys = [0, 1].map(|i| b.scratch(&format!("keys.x.{i}"), 0));
        }
        b
    }

    /// The scratch buffer of that name, grown to its largest use.
    fn scratch(&mut self, name: &str, bytes: u64) -> usize {
        let p = &mut self.b.plan;
        let i = p.find(name).unwrap_or_else(|| p.buffer(name, 0, Kind::Scratch));
        p.buffers[i].bytes = p.buffers[i].bytes.max(bytes);
        i
    }

    fn slot(&mut self, bytes: u64) -> usize {
        let i = self.free.pop().unwrap_or_else(|| {
            self.slots += 1;
            self.scratch(&format!("x.{}", self.slots - 1), 0)
        });
        let held = &mut self.b.plan.buffers[i].bytes;
        *held = (*held).max(bytes);
        i
    }

    fn volume(&mut self, chunks: Vec<(u32, u32)>, rows: u32, cols: u32, width: u32) -> Volume {
        let mut v = Volume { chunks, slots: Vec::new(), rows, cols, width };
        v.slots = (0..v.chunks.len()).map(|c| self.slot(v.chunks[c].1 as u64 * v.frame())).collect();
        v
    }

    fn made(&mut self, name: &str, bytes: u64, kind: Kind, recipe: Recipe) -> usize {
        let new = self.b.plan.find(name).is_none();
        let i = self.b.plan.buffer(name, bytes, kind);
        if new {
            self.b.recipes.push((i, recipe));
        }
        i
    }

    fn weight(&mut self, name: &str, numbers: u32) -> usize {
        self.b.plan.buffer(name, numbers as u64 * 2, Kind::Weight)
    }

    fn floats(&mut self, name: &str, values: &[f32]) -> usize {
        self.made(name, values.len() as u64 * 4, Kind::Input, Recipe::Given(values.iter().flat_map(|v| v.to_le_bytes()).collect()))
    }

    /// A call of the plan (none when only the buffers are asked for).
    fn call(&mut self, label: impl Into<String>, kernel: impl FnOnce() -> Kernel, groups: [u32; 3], binds: &[(usize, u64)], flops: f64) {
        if !self.sizes {
            self.b.plan.call(label, kernel(), groups, binds, flops);
        }
    }

    /// A product: `from` times a layer's weights (and its bias), added to `start` if there is one, into `to`.
    fn product(
        &mut self,
        label: String,
        g: Gemm,
        from: (usize, u64),
        weight: usize,
        bias: Option<(usize, u64)>,
        start: Option<(usize, u64)>,
        to: (usize, u64),
    ) {
        let g = Gemm { bias: bias.is_some(), plus: start.map(|_| Plus::Start), ..g };
        let mut binds = vec![from, (weight, 0), to];
        binds.extend(start);
        binds.extend(bias);
        let flops = 2.0 * g.m as f64 * g.n as f64 * g.k as f64 * if g.pair == 0 { 1.0 } else { 2.0 };
        self.call(label, || g.kernel(), g.groups(), &binds, flops);
    }

    fn gemm(m: u32, n: u32, k: u32) -> Gemm {
        Gemm::new(m, n, k, BF, tiling(m, n, k))
    }

    /// `planes`: the planes' result is there too.
    fn mark(&mut self, name: &str, v: &Volume, planes: bool) {
        let shape = [v.chunks.iter().map(|c| c.1).sum(), v.rows, v.cols, v.width];
        let places = v.chunks.iter().zip(&v.slots).map(|(c, &s)| (self.b.plan.buffers[s].name.clone(), c.1 as u64 * v.frame())).collect();
        self.b.marks.push(Mark { name: name.into(), calls: self.b.plan.calls.len(), shape, places });
        if planes {
            let place = (self.b.plan.buffers[self.keys[0]].name.clone(), self.planes as u64 * v.frame());
            let shape = [self.planes, v.rows, v.cols, v.width];
            self.b.marks.push(Mark { name: format!("{name}.keys"), calls: self.b.plan.calls.len(), shape, places: vec![place] });
        }
    }

    /// A volume's walk, its groups' rows put in the table.
    fn walk(&mut self, v: &Volume, kt: u32, times: &[f32]) -> Walk {
        let (of_chunks, of_planes) = groups(&v.chunks, kt, times);
        let most = of_chunks.iter().flat_map(|c| &c.1).chain(of_planes.iter().map(|p| &p.1)).map(|g| g.keys.len() as u32).max().unwrap_or(0);
        let entries = most.next_multiple_of(2);
        let mut put = |rows: &[Group]| {
            let at = self.tables.len() as u64;
            self.tables.extend(rows.iter().flat_map(|g| g.numbers(entries)).flat_map(u32::to_le_bytes));
            self.tables.resize(self.tables.len().next_multiple_of(256), 0);
            at
        };
        let chunks = of_chunks.iter().map(|(waits, rows)| (*waits, rows.len() as u32, put(rows))).collect();
        let planes = of_planes.iter().map(|(waits, row)| (*waits, put(std::slice::from_ref(row)))).collect();
        let bytes = self.tables.len() as u64;
        let table = self.b.plan.find("tables").unwrap_or_else(|| self.b.plan.buffer("tables", 0, Kind::Input));
        self.b.plan.buffers[table].bytes = bytes;
        Walk { entries, chunks, planes }
    }

    /// The turns of a volume's places: of its frames then of the planes, and of its rows then its columns.
    fn turns(&mut self, level: &str, v: &Volume, times: &[f32]) -> (usize, usize) {
        let frames = v.chunks.last().map_or(0, |(at, len)| at + len);
        let line = |n: u32| (0..n).map(|i| i as f32).collect::<Vec<_>>();
        let in_time: Vec<f32> = line(frames).into_iter().chain(times.iter().copied()).collect();
        let mut places = Turn::turns(1, &line(v.rows));
        places.extend(Turn::turns(2, &line(v.cols)));
        (self.floats(&format!("{level}.turns"), &Turn::turns(0, &in_time)), self.floats(&format!("{level}.places"), &places))
    }

    /// A block over a volume: `x += attention(norm(x))`, `x += mlp(norm(x))`. For a diffusion's block, the fourth stage's
    /// result (`context`, and the planes' at its end) comes in first.
    #[allow(clippy::too_many_arguments)]
    fn block(&mut self, l: &Layer, v: &mut Volume, walk: &Walk, turns: (usize, usize), context: Option<(usize, u64)>) {
        let (d, tokens, frame, planes) = (v.width, v.tokens(), v.frame(), self.planes);
        let (heads, name) = (d / HEAD, &l.name);
        let frames = v.chunks.last().map_or(0, |(at, len)| at + len);
        let held = CHUNK.max(planes) as u64;
        let normed = self.scratch("normed", held * frame);
        let q = self.scratch("queries", (QUERIES + planes) as u64 * frame);
        let kv = self.scratch("keys+values", (RING * CHUNK + planes) as u64 * frame * 2 + 16 * d as u64 * 4);
        let out = self.scratch("attended", CHUNK as u64 * frame);
        let sharp = l.block == Some(SHARP.0);
        let shifts = sharp.then(|| self.scratch("shifts", ((QUERIES + planes) * tokens * heads) as u64 * 4));
        let factors = |b: &mut Build, half: u32| match l.block {
            Some(block) => b.made(&format!("{name}.norm{}: modulated", half + 1), d as u64 * 8, Kind::Weight, Recipe::Modulated { block, half }),
            None => {
                let tensor = format!("{name}.norm{}.weight", half + 1);
                b.made(&format!("{tensor}: floats"), d as u64 * 4, Kind::Weight, Recipe::Floats(tensor))
            }
        };
        let (first, second) = (factors(self, 0), factors(self, 1));
        let qkv = (self.weight(&format!("{name}.attn.qkv.weight"), 3 * d * d), self.weight(&format!("{name}.attn.qkv.bias"), 3 * d));
        let norms = (self.weight(&format!("{name}.attn.q_norm.weight"), HEAD), self.weight(&format!("{name}.attn.k_norm.weight"), HEAD));

        // `n` frames of `x` normed, their queries put at frame `q_at` of the held and their keys and values at `kv_at`;
        // `place`: their first frame's turns.
        let ready = |b: &mut Build, what: &str, x: usize, n: u32, q_at: Option<u32>, kv_at: u32, place: u32| {
            let k = Normed { frames: n, rows: v.rows, cols: v.cols, width: d, shift: l.block.is_some(), eps: EPS };
            b.call(format!("{name}: {what}norm 1"), || k.kernel(), k.groups(), &[(x, 0), (first, 0), (normed, 0)], 0.0);
            let turned = (turns.0, place as u64 * 16 * 4);
            let turn = Turn { frames: n, rows: v.rows, cols: v.cols, heads, stride: d, at: 0, eps: EPS, times: 1.0, shift: None };
            if let Some(q_at) = q_at {
                let to = (q, q_at as u64 * frame);
                b.product(format!("{name}: {what}queries"), Self::gemm(n * tokens, d, d), (normed, 0), qkv.0, Some((qkv.1, 0)), None, to);
                let turn = Turn { times: std::f32::consts::LOG2_E / 8.0, shift: sharp.then_some((SHARP.1, HELD)), ..turn };
                let mut binds = vec![to, (norms.0, 0), turned, (turns.1, 0)];
                binds.extend(shifts.map(|s| (s, (q_at * tokens * heads) as u64 * 4)));
                b.call(format!("{name}: {what}queries turned"), || turn.kernel(), turn.groups(), &binds, 0.0);
            }
            let to = (kv, kv_at as u64 * frame * 2);
            let g = Gemm { w_at: d, ..Self::gemm(n * tokens, 2 * d, d) };
            b.product(format!("{name}: {what}keys and values"), g, (normed, 0), qkv.0, Some((qkv.1, d as u64 * 2)), None, to);
            let turn = Turn { stride: 2 * d, ..turn };
            b.call(format!("{name}: {what}keys turned"), || turn.kernel(), turn.groups(), &[to, (norms.1, 0), turned, (turns.1, 0)], 0.0);
        };
        let attend = |b: &mut Build, what: &str, groups: u32, table: u64, to: usize, queries: u32| {
            let window = Window {
                groups,
                entries: walk.entries,
                rows: v.rows,
                cols: v.cols,
                heads,
                kh: l.kernel[1],
                kw: l.kernel[2],
                shifted: planes == 0,
                q_stride: d,
                q_at: 0,
                kv_stride: 2 * d,
                k_at: 0,
                v_at: d,
                out_stride: d,
                out_at: 0,
                shifts: sharp,
                warps: 8,
                stages: if l.kernel[1] <= 7 { 2 } else { 1 },
            };
            let k = WindowAttention { window, brick: if l.kernel[2] == 5 { 1 } else { 2 } };
            let tables = b.b.plan.find("tables").expect("the walk's table");
            let mut binds = vec![(q, 0), (kv, 0), (tables, table), (to, 0)];
            binds.extend(shifts.map(|s| (s, 0)));
            let flops = window.flops(queries, l.kernel[0].min(frames));
            b.call(format!("{name}: {what}attention"), || k.kernel(), k.groups(), &binds, flops);
        };
        // What `n` frames' attention gave, and their MLP, added to `x`: into `to`, by way of `on_the_way`.
        let finish = |b: &mut Build, what: &str, from: usize, x: usize, n: u32, on_the_way: usize, to: usize| {
            let proj = (b.weight(&format!("{name}.attn.proj.weight"), d * d), b.weight(&format!("{name}.attn.proj.bias"), d));
            b.product(
                format!("{name}: {what}attention's end"),
                Self::gemm(n * tokens, d, d),
                (from, 0),
                proj.0,
                Some((proj.1, 0)),
                Some((x, 0)),
                (on_the_way, 0),
            );
            let k = Normed { frames: n, rows: v.rows, cols: v.cols, width: d, shift: l.block.is_some(), eps: EPS };
            b.call(format!("{name}: {what}norm 2"), || k.kernel(), k.groups(), &[(on_the_way, 0), (second, 0), (normed, 0)], 0.0);
            let bytes = 8 * d as u64 * tokens as u64;
            let part = ((HIDDEN / bytes) as u32).clamp(1, n);
            let hidden = b.scratch("hidden", part as u64 * bytes);
            let pair = b.b.plan.weights(
                &format!("{name}.mlp.w_gate+w_up"),
                &["gate", "up"].map(|w| format!("{name}.mlp.w_{w}.weight")),
                16 * d as u64 * d as u64,
            );
            let down = b.weight(&format!("{name}.mlp.w_down.weight"), 4 * d * d);
            for at in (0..n).step_by(part as usize) {
                let m = part.min(n - at) * tokens;
                let place = at as u64 * frame;
                b.product(
                    format!("{name}: {what}MLP up"),
                    Gemm { pair: 4 * d, ..Gemm::new(m, 4 * d, d, BF, pair_tiling(m)) }.cached(),
                    (normed, place),
                    pair,
                    None,
                    None,
                    (hidden, 0),
                );
                b.product(
                    format!("{name}: {what}MLP down"),
                    Self::gemm(m, d, 4 * d),
                    (hidden, 0),
                    down,
                    None,
                    Some((on_the_way, place)),
                    (to, place),
                );
            }
        };

        // The fourth stage's result, `n` of its frames from `from`, spread and added to `x`: into `to`.
        let inject = |b: &mut Build, what: &str, from: (usize, u64), n: u32, dropped: u32, of_planes: bool, x: usize, to: usize| {
            let (block, (_, ins, _, outs, time, space)) = (l.block.expect("a diffusion's block"), STAGES[3]);
            let weight = b.made(&format!("{name}: from the context"), outs as u64 * ins as u64 * 2, Kind::Weight, Recipe::Folded { block });
            let bias = b.made(&format!("{name}: from the context, bias"), outs as u64 * 2, Kind::Weight, Recipe::FoldedBias { block });
            let small = tokens / (space * space);
            let wide = b.scratch("wide", (n * small) as u64 * outs as u64 * 2);
            b.product(format!("{name}: {what}context"), Self::gemm(n * small, outs, ins), from, weight, Some((bias, 0)), None, (wide, 0));
            let k = Spread {
                frames: n,
                rows: v.rows / space,
                cols: v.cols / space,
                channels: WIDTH,
                time,
                space,
                dropped,
                plus: true,
                planes: of_planes,
            };
            b.call(format!("{name}: {what}context spread"), || k.kernel(), k.groups(), &[(wide, 0), (x, 0), (to, 0)], 0.0);
        };

        if planes > 0 {
            if let Some(context) = context {
                let from = (self.b.plan.find("keys.context").expect("the planes' context"), 0);
                let _ = context;
                inject(self, "keyframes' ", from, planes, 0, true, self.keys[0], self.keys[1]);
                self.keys.swap(0, 1);
            }
            let x = self.keys[0];
            ready(self, "keyframes' ", x, planes, (!l.last).then_some(QUERIES), RING * CHUNK, frames);
        }
        let attended = (planes > 0).then(|| self.scratch("keys.attended", planes as u64 * frame));
        let (mut done, mut of_plane) = (0, vec![false; planes as usize]);
        for c in 0..v.chunks.len() {
            let (start, n) = v.chunks[c];
            if let Some((context, context_frame)) = context {
                // (A chunk of 8 frames is made from 4 of the context's, one that begins with the clip's lone first frame
                // of 7 as well, that frame's twin dropped.)
                let dropped = u32::from(v.chunks[0].1 == CHUNK - 1 && c == 0);
                let to = self.slot(n as u64 * frame);
                let from = (context, (4 * c) as u64 * context_frame);
                inject(self, "", from, (n + dropped).div_ceil(2), dropped, false, v.slots[c], to);
                self.free.push(std::mem::replace(&mut v.slots[c], to));
            }
            ready(self, "", v.slots[c], n, Some(c as u32 % 2 * CHUNK), c as u32 % RING * CHUNK, start);
            while done < v.chunks.len() && walk.chunks[done].0 <= c && done <= c {
                let (_, rows, table) = walk.chunks[done];
                let n = v.chunks[done].1;
                attend(self, "", rows, table, out, n);
                let to = self.slot(CHUNK as u64 * frame);
                let x = v.slots[done];
                // (The attention's sum goes to the free slot, the MLP's back where the chunk was.)
                finish(self, "", out, x, n, to, x);
                self.free.push(to);
                done += 1;
            }
            if !l.last {
                for (p, plane) in walk.planes.iter().enumerate().filter(|(_, p)| p.0 <= c) {
                    if !std::mem::replace(&mut of_plane[p], true) {
                        attend(self, "keyframes' ", 1, plane.1, attended.expect("planes"), 1);
                    }
                }
            }
        }
        assert_eq!(done, v.chunks.len(), "every chunk is attended to");
        if planes > 0 && !l.last {
            let [x, other] = self.keys;
            finish(self, "keyframes' ", attended.expect("planes"), x, planes, other, x);
        }
    }

    /// A stage's last layer: `v`'s channels become more frames and pixels of a volume in `to`'s chunks.
    fn upsample(&mut self, stage: usize, v: Volume, frames: u32, drop: bool, first: u32) -> Volume {
        let (_, ins, _, outs, time, space) = STAGES[stage];
        let name = format!("decoder.upsamples.{stage}.proj");
        let (weight, bias) = (self.weight(&format!("{name}.weight"), outs * ins), self.weight(&format!("{name}.bias"), outs));
        let dropped = u32::from(drop && time == 2);
        let channels = outs / (time * space * space);
        let to = self.volume(chunks(frames * time - dropped, first), v.rows * space, v.cols * space, channels);
        self.grow_planes(&to);
        // Runs of frames inside one chunk of each.
        let cuts: Vec<u32> = v.chunks.iter().map(|c| c.0).chain(to.chunks.iter().map(|c| (c.0 + dropped).div_ceil(time))).collect();
        for (at, n) in pieces(frames, &cuts) {
            let c = v.chunks.iter().rposition(|c| c.0 <= at).expect("a chunk");
            let made = at * time - if at == 0 { 0 } else { dropped };
            let e = to.chunks.iter().rposition(|c| c.0 <= made).expect("a chunk");
            let lead = if at == 0 { dropped } else { 0 };
            assert!(made + n * time - lead <= to.chunks[e].0 + to.chunks[e].1, "a run inside a chunk");
            let wide = self.scratch("wide", (n * v.tokens()) as u64 * outs as u64 * 2);
            let from = (v.slots[c], (at - v.chunks[c].0) as u64 * v.frame());
            self.product(name.clone(), Self::gemm(n * v.tokens(), outs, ins), from, weight, Some((bias, 0)), None, (wide, 0));
            let k = Spread { frames: n, rows: v.rows, cols: v.cols, channels, time, space, dropped: lead, plus: false, planes: false };
            self.call(
                format!("{name}: spread"),
                || k.kernel(),
                k.groups(),
                &[(wide, 0), (to.slots[e], (made - to.chunks[e].0) as u64 * to.frame())],
                0.0,
            );
        }
        if self.planes > 0 {
            let n = self.planes;
            let wide = self.scratch("wide", (n * v.tokens()) as u64 * outs as u64 * 2);
            self.product(
                format!("{name}: keyframes'"),
                Self::gemm(n * v.tokens(), outs, ins),
                (self.keys[0], 0),
                weight,
                Some((bias, 0)),
                None,
                (wide, 0),
            );
            let k = Spread { frames: n, rows: v.rows, cols: v.cols, channels, time, space, dropped: 0, plus: false, planes: true };
            self.call(format!("{name}: keyframes' spread"), || k.kernel(), k.groups(), &[(wide, 0), (self.keys[0], 0)], 0.0);
        }
        self.free.extend(v.slots);
        to
    }

    /// The planes' buffers made large enough for the planes at `v`'s size.
    fn grow_planes(&mut self, v: &Volume) {
        if self.planes > 0 {
            for i in 0..2 {
                self.scratch(&format!("keys.x.{i}"), self.planes as u64 * v.frame());
            }
        }
    }

    /// Rows copied as they lie.
    fn copy(&mut self, label: &str, frames: u32, v: &Volume, from: (usize, u64), to: (usize, u64)) {
        let k = Spread { frames, rows: v.rows, cols: v.cols, channels: v.width, time: 1, space: 1, dropped: 0, plus: false, planes: false };
        self.call(label, || k.kernel(), k.groups(), &[from, to], 0.0);
    }
}

impl DiffusionDecoder {
    /// The whole decoder for a latent of a clip.
    pub fn whole(frames: u32, rows: u32, cols: u32, keyframes: &[u32]) -> DiffusionDecoder {
        DiffusionDecoder { frames, rows, cols, keyframes: keyframes.to_vec(), part: Part::Whole, noise_given: false }
    }

    /// Frames of the volume the fourth stage takes: 4 a latent frame, the clip's first 1; with the ghosts' at its end.
    pub fn features(&self) -> u32 {
        let (lead, ghost) = match self.part {
            Part::Whole | Part::Front => (3, GHOST_4),
            Part::Tile { first, ends } => (if first == 0 { 3 } else { 0 }, if ends { GHOST_4 } else { 0 }),
        };
        4 * self.frames - lead + ghost
    }

    /// Where the fourth stage's frames begin in the clip's, and the pixels' frames.
    fn origins(&self) -> (u32, u32) {
        match self.part {
            Part::Tile { first, .. } if first > 0 => (4 * first - 3, 8 * first - 7),
            _ => (0, 0),
        }
    }

    /// Frames, rows and columns of the pixels made.
    pub fn pixels(&self) -> [u32; 3] {
        let lone = self.origins().1 == 0;
        [8 * self.frames - if lone { 7 } else { 0 }, 32 * self.rows, 32 * self.cols]
    }

    /// The chunks of the pixels' frames.
    fn pixel_chunks(&self) -> Vec<(u32, u32)> {
        chunks(self.pixels()[0], if self.origins().1 == 0 { CHUNK - 1 } else { CHUNK })
    }

    /// The seeds of a run's noises (`Noise`), a row of 256 bytes each: the chunks' then the planes'. `corner`: the
    /// first row and column of tokens in the clip; `plane`: the first plane's place among the clip's.
    fn seeds(&self, seed: u64, corner: [u32; 2], plane: u32) -> Vec<u8> {
        let origin = self.origins().1;
        let clip = self.pixel_chunks().into_iter().map(|(at, _)| (origin + at, 0));
        let rows = clip.chain([(plane, 1)]).map(|(frame, which)| [seed as u32, (seed >> 32) as u32, frame, corner[0], corner[1], which]);
        rows.flat_map(|row| {
            let mut bytes: Vec<u8> = row.into_iter().flat_map(u32::to_le_bytes).collect();
            bytes.resize(256, 0);
            bytes
        })
        .collect()
    }

    /// The numbers of noise a run reads: 48 a token of 4 x 4 pixels.
    pub fn noise_numbers(&self) -> u64 {
        let [f, h, w] = self.pixels().map(u64::from);
        f * h * w * 3
    }

    /// The planes' places at a stage with `ratio` frames to be made of each of its own, from the stage's frame `origin`.
    fn times(&self, ratio: u32, origin: u32) -> Vec<f32> {
        self.keyframes.iter().map(|&k| stage_time(k, ratio) - origin as f32).collect()
    }

    /// The plan. Given before a run: `latent` (`frames + 2` frames with the last twice more, un-normalised bf16; `keys`
    /// the planes', the keyframes' embedding added: `latents`), or for a tile the chunks of `features` and the planes
    /// after them; `seed` (`seeds`), or `noise.N` a chunk. The result: `rgb`, bytes; for a tile `patches`.
    pub fn build(&self) -> Built {
        self.laid_out(false)
    }

    /// Whether the plan's buffers fit in `budget` bytes, none of them over `most`.
    fn fits(&self, budget: u64, most: u64) -> bool {
        let plan = self.laid_out(true).plan;
        crate::parts::bytes(&plan) <= budget && plan.buffers.iter().all(|b| b.bytes <= most)
    }

    fn laid_out(&self, sizes: bool) -> Built {
        assert!(self.rows >= LEAST[1] && self.cols >= LEAST[2], "a latent of at least {LEAST:?}: {self:?}");
        let planes = self.keyframes.len() as u32;
        let mut b = Build::new(planes, sizes);
        let first_of = |lone: bool| if lone { CHUNK - 1 } else { CHUNK };
        let mut v;
        if matches!(self.part, Part::Tile { .. }) {
            v = b.volume(chunks(self.features(), CHUNK), 4 * self.rows, 4 * self.cols, STAGES[3].1);
            b.grow_planes(&v);
            b.mark("features", &v, planes > 0);
        } else {
            let frames = self.frames + GHOST;
            v = b.volume(chunks(frames, CHUNK), self.rows, self.cols, STAGES[0].1);
            b.grow_planes(&v);
            let (weight, bias) = (b.weight("decoder.conv_in.weight", STAGES[0].1 * LATENT), b.weight("decoder.conv_in.bias", STAGES[0].1));
            let tokens = v.tokens();
            let row = tokens as u64 * LATENT as u64 * 2;
            let latent = b.b.plan.buffer("latent", frames as u64 * row, Kind::Input);
            for c in 0..v.chunks.len() {
                let (at, n) = v.chunks[c];
                b.product(
                    "latents in".into(),
                    Build::gemm(n * tokens, v.width, LATENT),
                    (latent, at as u64 * row),
                    weight,
                    Some((bias, 0)),
                    None,
                    (v.slots[c], 0),
                );
            }
            if planes > 0 {
                let keys = b.b.plan.buffer("keys", planes as u64 * row, Kind::Input);
                b.product(
                    "keyframes in".into(),
                    Build::gemm(planes * tokens, v.width, LATENT),
                    (keys, 0),
                    weight,
                    Some((bias, 0)),
                    None,
                    (b.keys[0], 0),
                );
            }
            for (stage, ratio) in [(0, 8), (1, 8), (2, 4)] {
                let frames = v.chunks.iter().map(|c| c.1).sum();
                self.stage(&mut b, stage, &mut v, &self.times(ratio, 0));
                // (A layer that doubles the frames drops the first: a pair ends at an even frame, so a chunk does too.)
                v = b.upsample(stage, v, frames, true, first_of(STAGES[stage].4 == 2));
                b.mark(&format!("stage.{}", stage + 1), &v, planes > 0);
            }
        }
        if self.part == Part::Front {
            return b.finished();
        }
        let (origin_4, origin_5) = self.origins();
        self.stage(&mut b, 3, &mut v, &self.times(2, origin_4));

        // The context: the fourth stage's frames less the ghosts', in one run.
        let ghost = matches!(self.part, Part::Whole | Part::Tile { ends: true, .. });
        let all = self.features();
        let kept = if ghost { all - GHOST_4 } else { all };
        assert!(2 * kept >= WINDOW[0], "a clip or a tile of at least {} latent frames", LEAST[0]);
        let context = b.scratch("context", kept as u64 * v.frame());
        for c in 0..v.chunks.len() {
            let (at, n) = v.chunks[c];
            if at < kept {
                b.copy("the context", n.min(kept - at), &v, (v.slots[c], 0), (context, at as u64 * v.frame()));
            }
        }
        if planes > 0 {
            let to = b.scratch("keys.context", planes as u64 * v.frame());
            b.copy("the keyframes' context", planes, &v, (b.keys[0], 0), (to, 0));
        }
        let (small, context_frame) = (v.clone(), v.frame());
        b.free.extend(std::mem::take(&mut v.slots));
        b.b.marks.push(Mark {
            name: "stage.4".into(),
            calls: b.b.plan.calls.len(),
            shape: [kept, small.rows, small.cols, small.width],
            places: vec![("context".into(), kept as u64 * context_frame)],
        });

        // The noise, embedded.
        let frames = self.pixels()[0];
        let mut x = b.volume(self.pixel_chunks(), 8 * self.rows, 8 * self.cols, WIDTH);
        b.grow_planes(&x);
        let tokens = x.tokens();
        let (weight, bias) = (b.weight("decoder.conv_in_x_t.weight", WIDTH * PATCH), b.weight("decoder.conv_in_x_t.bias", WIDTH));
        let seed = (!self.noise_given).then(|| b.b.plan.buffer("seed", 256 * (x.chunks.len() as u64 + 1), Kind::Input));
        let noise = |b: &mut Build, n: u32, i: usize, name: &str| match seed {
            Some(seed) => {
                let noise = b.scratch("noise", (CHUNK.max(planes) * tokens * PATCH) as u64 * 2);
                let k = Noise { frames: n, rows: 8 * self.rows, cols: 8 * self.cols, width: PATCH };
                b.call("noise", || k.kernel(), k.groups(), &[(seed, 256 * i as u64), (noise, 0)], 0.0);
                noise
            }
            None => b.b.plan.buffer(name, (n * tokens * PATCH) as u64 * 2, Kind::Input),
        };
        for c in 0..x.chunks.len() {
            let n = x.chunks[c].1;
            let from = noise(&mut b, n, c, &format!("noise.{c}"));
            b.product("noise in".into(), Build::gemm(n * tokens, WIDTH, PATCH), (from, 0), weight, Some((bias, 0)), None, (x.slots[c], 0));
        }
        if planes > 0 {
            let from = noise(&mut b, planes, x.chunks.len(), "noise.keys");
            b.product(
                "keyframes' noise in".into(),
                Build::gemm(planes * tokens, WIDTH, PATCH),
                (from, 0),
                weight,
                Some((bias, 0)),
                None,
                (b.keys[0], 0),
            );
        }
        let times = self.times(1, origin_5);
        let (walk, turns) = (b.walk(&x, WINDOW[0], &times), b.turns("diffusion", &x, &times));
        for block in 0..BLOCKS {
            let l = Layer { name: format!("decoder.diff_blocks.{block}"), kernel: WINDOW, block: Some(block), last: block + 1 == BLOCKS };
            b.block(&l, &mut x, &walk, turns, Some((context, context_frame)));
            b.mark(&format!("block.{block}"), &x, planes > 0 && !l.last);
        }

        // The end: the norm, the layer to patches, and bytes (a tile's patches are blended first, elsewhere).
        let factors = b.made("decoder.norm_out.weight: floats", WIDTH as u64 * 4, Kind::Weight, Recipe::Floats("decoder.norm_out.weight".into()));
        let (weight, bias) = (b.weight("decoder.conv_out.weight", PATCH * WIDTH), b.weight("decoder.conv_out.bias", PATCH));
        let normed = b.scratch("normed", 0);
        let tile = matches!(self.part, Part::Tile { .. });
        let numbers = tokens as u64 * PATCH as u64;
        for c in 0..x.chunks.len() {
            let (at, n) = x.chunks[c];
            let k = Normed { frames: n, rows: x.rows, cols: x.cols, width: WIDTH, shift: false, eps: EPS };
            b.call("the last norm", || k.kernel(), k.groups(), &[(x.slots[c], 0), (factors, 0), (normed, 0)], 0.0);
            let to = match tile {
                true => (b.b.plan.buffer("patches", frames as u64 * numbers * 2, Kind::Output), at as u64 * numbers * 2),
                false => (b.scratch("patches of a chunk", CHUNK as u64 * numbers * 2), 0),
            };
            b.product("patches".into(), Build::gemm(n * tokens, PATCH, WIDTH), (normed, 0), weight, Some((bias, 0)), None, to);
            if !tile {
                let rgb = b.b.plan.buffer("rgb", frames as u64 * numbers, Kind::Output);
                let k = PatchBytes { frames: n, rows: x.rows, cols: x.cols };
                b.call("bytes", || k.kernel(), k.groups(), &[to, (rgb, at as u64 * numbers)], 0.0);
            }
        }
        b.finished()
    }

    /// One of the first four stages' blocks.
    fn stage(&self, b: &mut Build, stage: usize, v: &mut Volume, times: &[f32]) {
        let (blocks, _, kernel, ..) = STAGES[stage];
        let level = format!("stage.{stage}");
        let (walk, turns) = (b.walk(v, kernel[0], times), b.turns(&level, v, times));
        for i in 0..blocks {
            let l = Layer { name: format!("decoder.det_stages.{stage}.{i}"), kernel, block: None, last: false };
            b.block(&l, v, &walk, turns, None);
        }
    }
}

impl Build {
    fn finished(mut self) -> Built {
        let tables = std::mem::take(&mut self.tables);
        let i = self.b.plan.find("tables").expect("a decoder's attention has tables");
        self.b.recipes.push((i, Recipe::Given(tables)));
        // (Rows past the keys of a volume narrower than an attention's run of them, read and given no weight.)
        let i = self.b.plan.find("keys+values").expect("a decoder's attention has keys");
        self.b.plan.zeros_from(i, 0);
        self.b
    }
}

/// A tensor of the file as floats.
fn floats(file: &WeightFile, name: &str) -> Result<Vec<f32>> {
    let tensor = file.get(name).with_context(|| format!("{}: the file has no tensor named {name}", file.path().display()))?;
    ensure!(tensor.dtype == Dtype::BF16, "{name} is {}, LTX's files hold bf16", tensor.dtype.name());
    Ok(file.bytes(name)?.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect())
}

/// A layer's results for one row: `weight` (`[outs][ins]`) times `x`, plus its bias.
fn layer(file: &WeightFile, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let (weight, bias) = (floats(file, &format!("{name}.weight"))?, floats(file, &format!("{name}.bias"))?);
    ensure!(weight.len() == bias.len() * x.len(), "{name} takes {} numbers", weight.len() / bias.len());
    Ok(weight.chunks(x.len()).zip(&bias).map(|(row, b)| row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + b).collect())
}

/// What the step's time adds to every block's modulation: 7 rows of `WIDTH` (the attention's scale, shift and gate, the
/// MLP's, the context's gate; the gates are not used by this decoder). The step is the only one, at time 1.
fn step(file: &WeightFile) -> Result<Vec<f32>> {
    let silu = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| x / (1.0 + (-x).exp())).collect() };
    let angle = |i: usize| 1000.0 * (-(10000f32.ln()) * i as f32 / 128.0).exp();
    let waves: Vec<f32> = (0..128).map(|i| angle(i).cos()).chain((0..128).map(|i| angle(i).sin())).collect();
    let hidden = silu(layer(file, "decoder.t_embedder.mlp.0", &waves)?);
    layer(file, "decoder.shared_adaln.proj", &silu(layer(file, "decoder.t_embedder.mlp.2", &hidden)?))
}

impl Built {
    /// Fills the buffers that are not given before a run: the weights when `weights`, and the tables and turns.
    fn fill(recipes: &[(usize, Recipe)], gpu: &Gpu, loaded: &Loaded, file: &WeightFile, weights: bool) -> Result<Duration> {
        let start = Instant::now();
        let made: std::collections::HashMap<usize, &Recipe> = recipes.iter().map(|(i, r)| (*i, r)).collect();
        let mut stepped: Option<Vec<f32>> = None;
        for (i, space) in loaded.plan.buffers.iter().enumerate() {
            let recipe = made.get(&i);
            if !(matches!(recipe, Some(Recipe::Given(_))) || (weights && space.kind == Kind::Weight)) {
                continue;
            }
            let singles = |v: Vec<f32>| v.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<u8>>();
            let halves = |v: Vec<f32>| v.into_iter().flat_map(|v| to_bf16(v).to_le_bytes()).collect::<Vec<u8>>();
            let bytes = match recipe {
                Some(Recipe::Given(bytes)) => bytes.clone(),
                Some(Recipe::Floats(name)) => singles(floats(file, name)?),
                Some(Recipe::Modulated { block, half }) => {
                    if stepped.is_none() {
                        stepped = Some(step(file)?);
                    }
                    let shared = stepped.as_ref().expect("just made");
                    let name = format!("decoder.diff_blocks.{block}");
                    let own = floats(file, &format!("{name}.scale_shift_table"))?;
                    let norm = floats(file, &format!("{name}.norm{}.weight", half + 1))?;
                    let row = |r: u32| (0..WIDTH as usize).map(move |i| (r * WIDTH) as usize + i).map(|i| shared[i] + own[i]);
                    let scales = row(3 * half).zip(&norm).map(|(s, w)| w * (1.0 + s));
                    singles(scales.chain(row(3 * half + 1)).collect())
                }
                Some(Recipe::Folded { block }) => {
                    let own = floats(file, &format!("decoder.diff_blocks.{block}.context_proj.weight"))?;
                    let shared = floats(file, "decoder.upsamples.3.proj.weight")?;
                    let (outs, ins, w) = (STAGES[3].3 as usize, STAGES[3].1 as usize, WIDTH as usize);
                    let parts = outs / w;
                    let mut folded = vec![0f32; outs * ins];
                    for o in 0..w {
                        for part in 0..parts {
                            let to = &mut folded[(o * parts + part) * ins..][..ins];
                            for c in 0..w {
                                let by = own[o * w + c];
                                for (t, v) in to.iter_mut().zip(&shared[(c * parts + part) * ins..][..ins]) {
                                    *t += by * v;
                                }
                            }
                        }
                    }
                    halves(folded)
                }
                Some(Recipe::FoldedBias { block }) => {
                    let name = format!("decoder.diff_blocks.{block}.context_proj");
                    let (own, bias, shared) = (
                        floats(file, &format!("{name}.weight"))?,
                        floats(file, &format!("{name}.bias"))?,
                        floats(file, "decoder.upsamples.3.proj.bias")?,
                    );
                    let w = WIDTH as usize;
                    let parts = shared.len() / w;
                    let at = |o: usize, part: usize| bias[o] + (0..w).map(|c| own[o * w + c] * shared[c * parts + part]).sum::<f32>();
                    halves((0..w).flat_map(|o| (0..parts).map(move |part| (o, part))).map(|(o, part)| at(o, part)).collect())
                }
                None => {
                    let mut bytes = Vec::with_capacity(space.bytes as usize);
                    for name in space.tensors() {
                        let tensor = file.get(name).with_context(|| format!("{}: the file has no tensor named {name}", file.path().display()))?;
                        ensure!(tensor.dtype == Dtype::BF16, "{name} is {}, LTX's files hold bf16", tensor.dtype.name());
                        bytes.extend_from_slice(file.bytes(name)?);
                    }
                    bytes
                }
            };
            ensure!(bytes.len() as u64 == space.bytes, "{} holds {} bytes, the decoder expects {}", space.name, bytes.len(), space.bytes);
            gpu.fill(loaded, &space.name, &bytes)?;
        }
        Ok(start.elapsed())
    }
}

/// Refuses a file whose norms' weights are not what the attention's kernels were laid out for (`HELD`, `SHARP`).
fn bounded(file: &WeightFile) -> Result<()> {
    let stages = STAGES.iter().enumerate().flat_map(|(s, (blocks, ..))| (0..*blocks).map(move |b| (format!("decoder.det_stages.{s}.{b}"), false)));
    for (name, sharp) in stages.chain((0..BLOCKS).map(|b| (format!("decoder.diff_blocks.{b}"), b == SHARP.0))) {
        let (q, k) = (floats(file, &format!("{name}.attn.q_norm.weight"))?, floats(file, &format!("{name}.attn.k_norm.weight"))?);
        let most = 8.0 * q.iter().zip(&k).map(|(a, b)| (a * b).abs()).fold(0f32, f32::max) * std::f32::consts::LOG2_E;
        let length = 8.0 * k.iter().fold(0f32, |m, v| m.max(v.abs()));
        ensure!(
            if sharp { length <= SHARP.1 } else { most <= HELD },
            "{name}: scores up to 2^{most:.0}, keys up to {length:.1}, more than its attention holds"
        );
    }
    Ok(())
}

/// A clip's latent as the decoder takes it: un-normalised, made as large as `LEAST` by copies of its borders, its last
/// frame twice more; `keys`, planes, only as large as the rows and columns ask, with the keyframes' embedding added.
/// Returns the numbers (bf16) and the shape without the ghosts.
fn prepared(file: &WeightFile, tokens: &[u8], shape: [u32; 3], keys: bool) -> Result<(Vec<u8>, [u32; 3])> {
    let [f, r, c] = shape.map(|v| v as usize);
    let width = LATENT as usize;
    ensure!(tokens.len() == f * r * c * width * 2, "a latent of {shape:?} holds {} bytes, not {}", f * r * c * width * 2, tokens.len());
    let (spread, mean) = (floats(file, "per_channel_statistics.std-of-means")?, floats(file, "per_channel_statistics.mean-of-means")?);
    let tag = if keys { floats(file, "decoder.type_emb")? } else { vec![0.0; width] };
    let least = [if keys { 1 } else { LEAST[0] }, LEAST[1], LEAST[2]];
    let full = [0, 1, 2].map(|a| shape[a].max(least[a]) as usize);
    let (up, across) = ((full[1] - r) / 2, (full[2] - c) / 2);
    let frames = full[0] + if keys { 0 } else { GHOST as usize };
    let mut out = Vec::with_capacity(frames * full[1] * full[2] * width * 2);
    for t in 0..frames {
        for y in 0..full[1] {
            for x in 0..full[2] {
                let (t, y, x) = (t.min(f - 1), y.saturating_sub(up).min(r - 1), x.saturating_sub(across).min(c - 1));
                let cell = &tokens[((t * r + y) * c + x) * width * 2..][..width * 2];
                for (i, v) in cell.as_chunks::<2>().0.iter().enumerate() {
                    out.extend(to_bf16(from_bf16(u16::from_le_bytes(*v)) * spread[i] + mean[i] + tag[i]).to_le_bytes());
                }
            }
        }
    }
    Ok((out, full.map(|v| v as u32)))
}

/// Noise of a clip (`3 x frames x height x width`, colour first) as the tokens' numbers: 4 x 4 pixels a token.
pub fn noise_patches(noise: &[f32], frames: usize, height: usize, width: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(noise.len() * 2);
    for f in 0..frames {
        for y in (0..height).step_by(4) {
            for x in (0..width).step_by(4) {
                for i in 0..PATCH as usize {
                    let (colour, across, down) = (i / 16, i / 4 % 4, i % 4);
                    out.extend(to_bf16(noise[((colour * frames + f) * height + y + down) * width + x + across]).to_le_bytes());
                }
            }
        }
    }
    out
}

/// The diffusion decoder on the card, whole, for a clip of one size.
pub struct Whole<'a> {
    held: Held<'a>,
    file: &'a WeightFile,
    /// The latent as given (frames, rows, columns), and as large as the decoder needs.
    shape: [u32; 3],
    pub model: DiffusionDecoder,
    pub marks: Vec<Mark>,
    pub loading: Loading,
}

impl<'a> Whole<'a> {
    pub fn load(gpu: &'a Gpu, file: &'a WeightFile, shape: [u32; 3], keyframes: &[u32], noise_given: bool) -> Result<Self> {
        bounded(file)?;
        let start = Instant::now();
        let [f, r, c] = [0, 1, 2].map(|a| shape[a].max(LEAST[a]));
        let model = DiffusionDecoder { noise_given, ..DiffusionDecoder::whole(f, r, c, keyframes) };
        let Built { plan, recipes, marks } = model.build();
        let held = Held::new(gpu, plan)?;
        let weights = Built::fill(&recipes, gpu, &held, file, true)?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights };
        Ok(Whole { held, file, shape, model, marks, loading })
    }

    /// Bytes on the card.
    pub fn bytes(&self) -> u64 {
        crate::parts::bytes(&self.held.plan)
    }

    pub fn plan(&self) -> &Plan {
        &self.held.plan
    }

    /// Puts a clip's latent (tokens of 128 bf16, normalised) and its keyframes' (planes of the same) on the card.
    pub fn give(&self, latent: &[u8], keys: &[u8]) -> Result<()> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        gpu.fill(loaded, "latent", &prepared(self.file, latent, self.shape, false)?.0)?;
        let planes = self.model.keyframes.len() as u32;
        if planes > 0 {
            gpu.fill(loaded, "keys", &prepared(self.file, keys, [planes, self.shape[1], self.shape[2]], true)?.0)?;
        }
        Ok(())
    }

    /// The noise of a run: from a seed, or (`noise_given`) these numbers of the clip's tokens and the planes'.
    pub fn seed(&self, seed: u64) -> Result<()> {
        self.held.gpu.fill(&self.held, "seed", &self.model.seeds(seed, [0; 2], 0))
    }

    pub fn noise(&self, clip: &[u8], keys: &[u8]) -> Result<()> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let mut at = 0;
        for i in 0.. {
            let Some(b) = loaded.plan.find(&format!("noise.{i}")) else { break };
            let bytes = loaded.plan.buffers[b].bytes as usize;
            gpu.fill(loaded, &format!("noise.{i}"), clip.get(at..at + bytes).context("too little noise")?)?;
            at += bytes;
        }
        ensure!(at == clip.len(), "noise of {} bytes for {at}", clip.len());
        if !self.model.keyframes.is_empty() {
            gpu.fill(loaded, "noise.keys", keys)?;
        }
        Ok(())
    }

    /// Runs a stretch of the plan's calls.
    pub fn run(&self, calls: std::ops::Range<usize>) -> Result<Duration> {
        self.held.gpu.run_plan(&self.held, calls, 1)
    }

    /// A layer's result, once the calls up to it have run and none after.
    pub fn read(&self, mark: &Mark) -> Result<Vec<u8>> {
        read(&self.held, mark)
    }

    /// Puts other numbers where a layer's result lies.
    pub fn write(&self, mark: &Mark, numbers: &[u8]) -> Result<()> {
        write(&self.held, mark, numbers)
    }

    /// The frames made by the last run: `frames x height x width x 3` bytes, of the latent given.
    pub fn frames(&self) -> Result<Vec<u8>> {
        Ok(cropped(self.held.gpu.read(&self.held, "rgb")?, self.model.pixels(), self.shape))
    }

    /// A clip's frames from its latent, and the time on the card.
    pub fn decode(&self, latent: &[u8], keys: &[u8], seed: u64) -> Result<(Vec<u8>, Duration)> {
        self.give(latent, keys)?;
        self.seed(seed)?;
        let took = self.run(0..self.held.plan.calls.len())?;
        Ok((self.frames()?, took))
    }
}

fn read(held: &Held, mark: &Mark) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(mark.places.iter().map(|p| p.1 as usize).sum());
    for (name, bytes) in &mark.places {
        out.extend(held.gpu.download(held.buffer(name)?, 0, *bytes)?);
    }
    Ok(out)
}

fn write(held: &Held, mark: &Mark, numbers: &[u8]) -> Result<()> {
    let mut at = 0;
    for (name, bytes) in &mark.places {
        held.gpu.upload(held.buffer(name)?, 0, numbers.get(at..at + *bytes as usize).context("too few numbers")?)?;
        at += *bytes as usize;
    }
    Ok(())
}

/// The frames of a latent of `shape` out of those made (`full`: of the latent made as large as `LEAST`).
fn cropped(mut rgb: Vec<u8>, full: [u32; 3], shape: [u32; 3]) -> Vec<u8> {
    let [_, height, width] = full.map(|v| v as usize);
    let [f, r, c] = shape.map(|v| v as usize);
    let (frames, h, w) = (8 * f - 7, 32 * r, 32 * c);
    if (h, w) == (height, width) {
        rgb.truncate(frames * h * w * 3);
        return rgb;
    }
    let (up, across) = ((height / 32 - r) / 2 * 32, (width / 32 - c) / 2 * 32);
    let row = |t: usize, y: usize| ((t * height + up + y) * width + across) * 3;
    (0..frames).flat_map(|t| (0..h).map(move |y| row(t, y))).flat_map(|at| rgb[at..at + w * 3].iter().copied()).collect()
}

/// Latent cells two neighbouring tiles share, and the least tile: the makers' (what eight attentions of 11 tokens reach,
/// 40 of them: 160 pixels, 40 frames).
pub const OVERLAP: [u32; 3] = [5, 5, 5];
pub const LEAST_TILE: [u32; 3] = [10, 10, 10];

/// The tiles for a clip's latent on a card with `budget` bytes, no buffer over `most`: of those that fit, the ones with
/// the fewest cells decoded in all.
fn tiles(shape: [u32; 3], keyframes: &[u32], budget: u64, most: u64) -> Result<Grid> {
    let sizes = |a: usize| {
        let least = LEAST_TILE[a].min(shape[a]);
        (least..=shape[a]).collect::<Vec<u32>>()
    };
    // What a tile's plan holds, nearly: the volume and its context, then the chunks held around it, then the weights.
    let planes = keyframes.len().min(4) as u64;
    let about = |t: [u32; 3]| {
        let token_row = 64 * t[1] as u64 * t[2] as u64 * WIDTH as u64 * 2;
        let frames = 8 * t[0] as u64;
        let kv = token_row * (RING as u64 * CHUNK as u64 + planes) * 2;
        (token_row * (frames * 3 / 2 + 48 + 6 * planes) + kv + (600 << 20), kv.max(frames * token_row / 4))
    };
    let mut all = Vec::new();
    for f in sizes(0) {
        for r in sizes(1) {
            for c in sizes(2) {
                let (bytes, largest) = about([f, r, c]);
                if bytes / 5 * 4 <= budget && largest <= most {
                    let grid = Grid::new(shape, [f, r, c], OVERLAP)?;
                    // (Two tiles a little over half an axis share less than asked: `pinned` adds no third.)
                    let shared = |a: usize| grid.spans[a].windows(2).all(|s| s[0].right >= OVERLAP[a]);
                    if !(0..3).all(shared) {
                        continue;
                    }
                    let count: usize = grid.spans.iter().map(Vec::len).product();
                    all.push((count as u64 * (f * r * c) as u64, count, bytes, grid));
                }
            }
        }
    }
    all.sort_by_key(|(cells, count, bytes, _)| (*cells, *count, *bytes));
    for (.., grid) in all {
        let fits = (0..grid.spans[0].len()).all(|t| tile_model(&grid, t, keyframes).0.fits(budget, most));
        if fits {
            return Ok(grid);
        }
    }
    anyhow::bail!("the diffusion decoder's least tile (320 x 320 pixels, 73 frames) needs more memory than the card's {} MB", budget >> 20)
}

/// The decoder of a grid's `t`th tiles in time, and the first of the clip's keyframes it carries: those in its frames
/// and the nearest on each side of them.
fn tile_model(grid: &Grid, t: usize, keyframes: &[u32]) -> (DiffusionDecoder, u32) {
    let span = grid.spans[0][t];
    let [_, rows, cols] = grid.tile();
    let mut model = DiffusionDecoder {
        frames: span.len,
        rows,
        cols,
        keyframes: Vec::new(),
        part: Part::Tile { first: span.start, ends: span.start + span.len == grid.shape[0] },
        noise_given: false,
    };
    let (from, to) = (model.origins().1, model.origins().1 + model.pixels()[0]);
    let first = keyframes.iter().rposition(|&k| k < from).unwrap_or(0);
    let last = keyframes.iter().position(|&k| k >= to).map_or(keyframes.len(), |p| p + 1);
    model.keyframes = keyframes[first..last].to_vec();
    (model, first as u32)
}

/// The weights of a tile's pixels along an axis: none for the outer quarter of what it shares, whose windows end at the
/// tile's border, then a ramp over the half between, so that two tiles' add up to one.
fn ramp(len: u32, left: u32, right: u32) -> Vec<f32> {
    let one = |at: u32, shared: u32| {
        let (from, over) = (shared / 4, shared - 2 * (shared / 4));
        if shared == 0 || at >= shared { 1.0 } else { ((at as f32 + 0.5 - from as f32) / over as f32).clamp(0.0, 1.0) }
    };
    (0..len).map(|i| one(i, left).min(one(len - 1 - i, right))).collect()
}

/// A blended pixel's numbers, as whole ones of this many to 1.
const ONE: f32 = 16384.0;

/// The diffusion decoder for clips of one size: whole where the card holds it, else tile by tile.
pub struct Decoder<'a> {
    gpu: &'a Gpu,
    file: &'a WeightFile,
    shape: [u32; 3],
    keyframes: Vec<u32>,
    whole: Option<Whole<'a>>,
    grid: Grid,
    pub loading: Loading,
}

impl<'a> Decoder<'a> {
    /// For a latent of `shape`, with keyframes at the clip's frames `keyframes`, in rising order.
    pub fn load(gpu: &'a Gpu, file: &'a WeightFile, shape: [u32; 3], keyframes: &[u32]) -> Result<Self> {
        ensure!(keyframes.is_sorted_by(|a, b| a < b), "keyframes in rising order: {keyframes:?}");
        let full = [0, 1, 2].map(|a| shape[a].max(LEAST[a]));
        let (budget, most) = (crate::parts::budget(gpu), gpu.caps.max_binding);
        let (mut whole, mut grid, mut loading) = (None, Grid::whole(full), Loading::default());
        if DiffusionDecoder::whole(full[0], full[1], full[2], keyframes).fits(budget, most) {
            let w = Whole::load(gpu, file, shape, keyframes, false)?;
            loading = w.loading;
            whole = Some(w);
        } else {
            bounded(file)?;
            grid = tiles(full, keyframes, budget, most)?;
        }
        Ok(Decoder { gpu, file, shape, keyframes: keyframes.to_vec(), whole, grid, loading })
    }

    /// The tiles: how many, and one's frames, rows and columns of latent cells.
    pub fn tiles(&self) -> (usize, [u32; 3]) {
        (self.grid.tiles().len(), self.grid.tile())
    }

    /// A clip's frames (`frames x height x width x 3` bytes) from its latent (tokens of 128 bf16, normalised) and its
    /// keyframes' (planes of the same), and the time on the card.
    pub fn decode(&self, latent: &[u8], keys: &[u8], seed: u64) -> Result<(Vec<u8>, Duration)> {
        match &self.whole {
            Some(whole) => whole.decode(latent, keys, seed),
            None => self.tiled(latent, keys, seed),
        }
    }

    fn tiled(&self, latent: &[u8], keys: &[u8], seed: u64) -> Result<(Vec<u8>, Duration)> {
        let (gpu, grid) = (self.gpu, &self.grid);
        let [f, r, c] = grid.shape;
        let planes = self.keyframes.len() as u32;
        // The first three stages, whole: their result waits in the system's memory.
        let front = DiffusionDecoder { part: Part::Front, ..DiffusionDecoder::whole(f, r, c, &self.keyframes) };
        let Built { plan, recipes, marks } = front.build();
        let mut took;
        let (features, key_features) = {
            let held = Held::new(gpu, plan)?;
            Built::fill(&recipes, gpu, &held, self.file, true)?;
            gpu.fill(&held, "latent", &prepared(self.file, latent, self.shape, false)?.0)?;
            if planes > 0 {
                gpu.fill(&held, "keys", &prepared(self.file, keys, [planes, self.shape[1], self.shape[2]], true)?.0)?;
            }
            took = gpu.run_plan(&held, 0..held.plan.calls.len(), 1)?;
            let of = |name: &str| marks.iter().find(|m| m.name == name).map(|m| read(&held, m)).transpose();
            (of("stage.3")?.context("the third stage's result")?, of("stage.3.keys")?.unwrap_or_default())
        };

        let [frames, height, width] = [8 * f - 7, 32 * r, 32 * c].map(|v| v as usize);
        let mut sum = vec![0i16; frames * height * width * 3];
        let mut held: Option<(Held, DiffusionDecoder, Vec<Mark>)> = None;
        for t in 0..grid.spans[0].len() {
            let (model, first_plane) = tile_model(grid, t, &self.keyframes);
            // (Without keyframes a tile's place in the clip changes only its noise.)
            let alike = |a: &DiffusionDecoder, b: &DiffusionDecoder| {
                let part = |m: &DiffusionDecoder| match m.part {
                    Part::Tile { first, ends } => (first.min(if m.keyframes.is_empty() { 1 } else { u32::MAX }), ends),
                    _ => (0, false),
                };
                part(a) == part(b) && a.keyframes == b.keyframes && a.frames == b.frames
            };
            if !held.as_ref().is_some_and(|(_, before, _)| alike(before, &model)) {
                let Built { plan, recipes, marks } = model.build();
                let (now, weights) = match held.take() {
                    Some((mut now, ..)) => {
                        now.replan(plan, |space| space.kind == Kind::Weight)?;
                        (now, false)
                    }
                    None => (Held::new(gpu, plan)?, true),
                };
                Built::fill(&recipes, gpu, &now, self.file, weights)?;
                held = Some((now, model.clone(), marks));
            }
            let (now, _, marks) = held.as_ref().expect("just made");
            let span = grid.spans[0][t];
            let (origin_4, origin_5) = model.origins();
            let in_time = ramp(model.pixels()[0], 8 * span.left, 8 * span.right);
            for rows in &grid.spans[1] {
                for cols in &grid.spans[2] {
                    let cut = |from: &[u8], first: u32, frames: u32| -> Vec<u8> {
                        let token = STAGES[3].1 as usize * 2;
                        let (h, w) = (4 * r as usize, 4 * c as usize);
                        let (y0, x0, n) = (4 * rows.start as usize, 4 * cols.start as usize, 4 * cols.len as usize * token);
                        let lines = (first as usize..(first + frames) as usize)
                            .flat_map(|f| (y0..y0 + 4 * rows.len as usize).map(move |y| (f * h + y) * w + x0));
                        let mut out = Vec::with_capacity(frames as usize * 4 * rows.len as usize * n);
                        lines.for_each(|at| out.extend_from_slice(&from[at * token..at * token + n]));
                        out
                    };
                    for mark in marks.iter().filter(|m| m.calls == 0) {
                        let numbers = match mark.name.as_str() {
                            "features" => cut(&features, origin_4, model.features()),
                            _ => cut(&key_features, first_plane, model.keyframes.len() as u32),
                        };
                        write(now, mark, &numbers)?;
                    }
                    gpu.fill(now, "seed", &model.seeds(seed, [8 * rows.start, 8 * cols.start], first_plane))?;
                    took += gpu.run_plan(now, 0..now.plan.calls.len(), 1)?;
                    let patches = gpu.read(now, "patches")?;
                    let down = ramp(32 * rows.len, 32 * rows.left, 32 * rows.right);
                    let across = ramp(32 * cols.len, 32 * cols.left, 32 * cols.right);
                    let place = [origin_5, 32 * rows.start, 32 * cols.start].map(|v| v as usize);
                    blend(&mut sum, [height, width], place, [&in_time, &down, &across], &patches);
                }
            }
        }
        let rgb = across_threads(&sum, |v| crate::ltx_video::byte(v as f32 / ONE));
        Ok((cropped(rgb, [frames, height, width].map(|v| v as u32), self.shape), took))
    }
}

/// `sum` turned into bytes, a part a thread.
fn across_threads(sum: &[i16], byte: impl Fn(i16) -> u8 + Sync) -> Vec<u8> {
    let mut out = vec![0u8; sum.len()];
    let part = sum.len().div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (to, from) in out.chunks_mut(part).zip(sum.chunks(part)) {
            let byte = &byte;
            s.spawn(move || to.iter_mut().zip(from).for_each(|(o, v)| *o = byte(*v)));
        }
    });
    out
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).min(16)
}

/// A tile's patches (tokens of 4 x 4 pixels: a colour's columns of 4, as `noise_patches`) added to a clip's pixels at
/// `place` (frame, row, column), by the weights of its frames, rows and columns.
fn blend(sum: &mut [i16], [height, width]: [usize; 2], place: [usize; 3], weights: [&[f32]; 3], patches: &[u8]) {
    let [in_time, down, across] = weights;
    let frame = height * width * 3;
    let (tiles_across, of_tile) = (across.len() / 4, down.len() * across.len() * 3 * 2);
    let end = (place[0] + in_time.len()) * frame;
    let mut work: Vec<_> = sum[place[0] * frame..end].chunks_mut(frame).zip(patches.chunks(of_tile)).zip(in_time).collect();
    let part = work.len().div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for some in work.chunks_mut(part) {
            s.spawn(move || {
                for ((to, from), a) in some.iter_mut().filter(|w| *w.1 > 0.0) {
                    let from = from.as_chunks::<2>().0;
                    for (y, &b) in down.iter().enumerate().filter(|w| *w.1 > 0.0) {
                        let line = &mut to[((place[1] + y) * width + place[2]) * 3..][..across.len() * 3];
                        for (x, &w) in across.iter().enumerate() {
                            let token = &from[(y / 4 * tiles_across + x / 4) * PATCH as usize..][..PATCH as usize];
                            for colour in 0..3 {
                                let v = from_bf16(u16::from_le_bytes(token[16 * colour + 4 * (x % 4) + y % 4]));
                                line[3 * x + colour] += (v.clamp(-1.9, 1.9) * **a * b * w * ONE).round() as i16;
                            }
                        }
                    }
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_hold_a_volume_and_a_doubled_pair_stays_in_one() {
        assert_eq!(chunks(33, 7), [(0, 7), (7, 8), (15, 8), (23, 8), (31, 2)]);
        assert_eq!(chunks(5, 8), [(0, 5)]);
        assert_eq!(pieces(10, &[4, 0, 8, 4, 12]), [(0, 4), (4, 4), (8, 2)]);
    }

    #[test]
    fn a_window_moves_inward_alone_and_is_cut_beside_keyframes() {
        let volume = chunks(33, 7);
        let seen = |all: &[Rows], f: u32| {
            let c = volume.iter().rposition(|c| c.0 <= f).unwrap();
            let i = f - volume[c].0;
            all[c].1[i as usize / 4].keys.iter().filter(|k| k.1 >> (i % 4) & 1 == 1).count()
        };
        let (alone, none) = groups(&volume, 11, &[]);
        assert!((0..33).all(|f| seen(&alone, f) == 11) && none.is_empty());
        let (joint, planes) = groups(&volume, 11, &[0.0, 24.0, 32.0]);
        assert_eq!([0, 3, 16, 32].map(|f| seen(&joint, f)), [6 + 2, 9 + 2, 11 + 2, 6 + 2]);
        // A plane's token sees the two frames nearest and its own plane.
        assert!(planes.iter().all(|(_, g)| g.keys.len() == 3 && g.queries.len() == 1));
    }

    #[test]
    fn keyframes_stand_where_the_makers_put_them() {
        assert_eq!(stage_time(0, 8), 0.0);
        assert_eq!(stage_time(24, 8), 27.5 / 8.0);
        assert_eq!(stage_time(24, 1), 24.0);
    }

    #[test]
    fn a_plan_binds_and_dispatches_what_a_card_takes() {
        for keyframes in [&[][..], &[0, 24, 48]] {
            let whole = DiffusionDecoder::whole(9, 10, 12, keyframes);
            let mut parts = vec![whole.clone(), DiffusionDecoder { part: Part::Front, ..whole.clone() }];
            parts.extend(
                [(0, false), (3, false), (3, true)].map(|(first, ends)| DiffusionDecoder { part: Part::Tile { first, ends }, ..whole.clone() }),
            );
            for model in parts {
                let plan = model.build().plan;
                assert!(plan.calls.iter().all(|c| c.groups.iter().all(|&g| g > 0 && g <= 65535)), "{model:?}");
                assert!(plan.buffers.iter().all(|b| b.bytes > 0), "{model:?}");
                assert_eq!(crate::parts::bytes(&model.laid_out(true).plan), crate::parts::bytes(&plan), "{model:?}");
            }
        }
    }

    #[test]
    fn tiles_fit_share_and_add_up_to_one() {
        let grid = tiles([16, 34, 60], &[], 11 << 30, 4 << 30).unwrap();
        assert!(grid.tiles().len() > 1);
        for (axis, spans) in grid.spans.iter().enumerate() {
            let scale = if axis == 0 { 8 } else { 32 };
            let mut sum = vec![0f32; (grid.shape[axis] * scale) as usize];
            for s in spans {
                assert!(spans.len() == 1 || s.left.max(s.right) >= OVERLAP[axis]);
                for (i, w) in ramp(s.len * scale, s.left * scale, s.right * scale).into_iter().enumerate() {
                    sum[(s.start * scale) as usize + i] += w;
                }
            }
            assert!(sum.iter().all(|v| (v - 1.0).abs() < 1e-5), "axis {axis}: {spans:?}");
        }
    }

    #[test]
    fn a_tile_carries_its_keyframes_and_the_nearest_outside() {
        let grid = Grid::new([31, 10, 10], [13, 10, 10], OVERLAP).unwrap();
        let keys = [0, 48, 96, 144, 192, 240];
        let carried: Vec<(Vec<u32>, u32)> = (0..grid.spans[0].len()).map(|t| tile_model(&grid, t, &keys)).map(|(m, p)| (m.keyframes, p)).collect();
        for (t, (planes, first)) in carried.iter().enumerate() {
            let (model, _) = tile_model(&grid, t, &keys);
            let (from, to) = (model.origins().1, model.origins().1 + model.pixels()[0]);
            assert_eq!(planes[..], keys[*first as usize..*first as usize + planes.len()]);
            assert!(keys.iter().filter(|k| (from..to).contains(k)).all(|k| planes.contains(k)));
            assert!(from == 0 || planes[0] < from);
        }
    }

    #[test]
    fn a_blended_tile_lands_on_its_pixels() {
        // One frame of 8 x 8 pixels in a clip of 2 frames of 8 x 12: each pixel's three numbers say where it is.
        let picture: Vec<f32> = (0..3 * 64).map(|i| i as f32 / 256.0).collect();
        let patches = noise_patches(&picture, 1, 8, 8);
        let mut sum = vec![0i16; 2 * 8 * 12 * 3];
        blend(&mut sum, [8, 12], [1, 0, 4], [&[1.0], &[1.0; 8], &[1.0; 8]], &patches);
        for (y, x, colour) in [(0, 0, 0), (3, 5, 1), (7, 7, 2)] {
            let v = sum[((8 + y) * 12 + 4 + x) * 3 + colour] as f32 / ONE;
            assert!((v - picture[(colour * 8 + y) * 8 + x]).abs() < 0.005, "{y} {x} {colour}: {v}");
        }
    }
}
