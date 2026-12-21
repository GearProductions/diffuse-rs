//! FLUX 3 Image Klein's transformer (black-forest-labs/flux-3-image-klein, `src/flux3/dit.py`), as a plan.
//!
//! One kind of block throughout, and it is FLUX.2's single-stream block number for number: a norm with the
//! timestep's shift and scale, one layer to queries, keys, values and the MLP's gated pairs, attention, and one
//! layer over the attention's result and the MLP's hidden numbers, gated and added to the block's input. The
//! file holds that as six tensors a block (`q_proj`, `k_proj`, `v_proj`, `mlp_in`; `attn_out`, `mlp_out`); the last two
//! are joined at load into one layer.
//!
//! What differs is who attends to whom and whose modulation a token gets. There are three kinds of tokens: the
//! picture's, those of the pictures given as references, and the prompt's. The first 5 blocks are a set for each
//! kind, attending within itself; the 28 that follow run over all of them together, the picture's first and the
//! prompt's last. The picture's tokens are modulated by the timestep, the others by timestep 0, each kind through layers
//! of its own. A model distilled to jump (a "flow map") adds the time the step lands on to all.
//!
//! So of the first blocks only the picture's depend on the picture. The base model's references and prompts go through
//! theirs once a sampling, and a guided step runs the picture's once for both its passes; the reference code runs all of
//! them in every pass. (The distilled model's change with the step, by the time it lands on.)

use crate::flux2::{self, Products, SingleBlock, TimeIn, to_bf16};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{Guided, Norm, QkRope, Side};
use std::ops::Range;

/// FLUX 3 Image Klein's transformer at a size, for a whole sampling.
#[derive(Clone, Copy, Debug)]
pub struct Klein3 {
    /// The picture's tokens, from 128 up, and the references', none or from 128 up.
    pub img: u32,
    pub refs: u32,
    /// Tokens of the longest prompt, its padding included, and whether a prompt is shorter: then each pass's keys end at
    /// its own prompt's (`counts`).
    pub prompt: u32,
    pub limited: bool,
    /// Whether the model is distilled to jump: its first blocks then change with every step.
    pub jumps: bool,
    /// Passes a step: 1, or 2 for a guided sampling (the empty prompt's, then the prompt's).
    pub passes: u32,
    pub steps: u32,
    /// Each block's shift of the attention's bounded softmax (`Attention::shift`), where its scores are bounded: in the
    /// order of `Klein3::blocks`.
    pub bounded: [Option<f32>; Klein3::BLOCKS],
    /// The blocks' large products in bf16 or in 8 bits (`flux2::product`), and their last layer.
    pub products: Products,
    pub second_layer: Products,
}

/// The three kinds of tokens, in the order they take in the joint blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tokens {
    Picture,
    References,
    Prompt,
}

/// A plan, and the parts of a sampling in it.
pub struct Laid {
    pub plan: Plan,
    /// Every step's modulations: run once.
    pub mods: Range<usize>,
    /// The first blocks of a prompt (run for each) and of the references: once a sampling.
    pub prompt: Range<usize>,
    pub refs: Range<usize>,
    /// The first blocks of the picture, and of a model that jumps, all the first blocks: once a step.
    pub image: Range<usize>,
    /// The joint blocks and the last layer: once a pass.
    pub joint: Range<usize>,
    /// The step itself, over every pass's prediction.
    pub step: Range<usize>,
}

/// The buffers the blocks read and write.
struct Buffers {
    /// Tokens between blocks, two buffers in turn.
    a: usize,
    b: usize,
    normed: usize,
    qkv: usize,
    joined: usize,
    turns: usize,
    counts: usize,
    /// A product's input in 8 bits and its scales.
    packed: (usize, usize),
    /// With 8-bit integer products, the queries and keys in bytes and their scales (`QkRope::codes`).
    qk_codes: usize,
    qk_scales: [usize; 2],
}

/// Tokens of one kind among a block's rows: how many, where they are read (a buffer, its first byte) and which
/// modulation they get.
struct Span {
    rows: u32,
    from: (usize, u64),
    mods: (usize, u64),
}

/// The bytes of rows of numbers in bf16.
fn rows_of(rows: u32, numbers: u32) -> u64 {
    rows as u64 * numbers as u64 * 2
}

fn flops(g: &Gemm) -> f64 {
    2.0 * g.m as f64 * g.n as f64 * g.k as f64 * if g.pair == 0 { 1.0 } else { 2.0 }
}

impl Klein3 {
    pub const WIDTH: u32 = 3072;
    pub const HEADS: u32 = 24;
    pub const DIM: u32 = 128;
    /// The MLP's hidden numbers.
    pub const HIDDEN: u32 = 3 * Self::WIDTH;
    /// Numbers of a latent token, and of a text token as the text encoder gives it (eight hidden states of 2560).
    pub const LATENT: u32 = 128;
    pub const CONTEXT: u32 = 20480;
    /// Blocks each kind of token goes through alone, then blocks over all of them.
    pub const EARLY: u32 = 5;
    pub const SINGLE: u32 = 28;
    pub const BLOCKS: usize = (3 * Self::EARLY + Self::SINGLE) as usize;
    pub const AXES: [u32; 4] = [32, 32, 32, 32];
    pub const THETA: f64 = 10000.0;
    /// A picture token's row and column count half along their axes.
    pub const IMAGE_PLACE_SCALE: f32 = 0.5;
    /// Tokens a prompt is padded to a multiple of. (The transformer attends to the padding.)
    pub const PADDED_TO: u32 = 80;
    /// The longest prompt the makers' code reads.
    pub const MAX_PROMPT: u32 = 4096;
    /// The most references, of the makers' code.
    pub const MAX_REFERENCES: usize = 10;
    /// Rows of a step in `vec` and in each layer's modulations: the picture's, then the other tokens'.
    pub const VEC_STEP: u32 = 2;
    pub const STEP_ROW: u64 = flux2::Klein::STEP_ROW;
    /// Bytes of a pass's part of `counts`: the prompt's tokens, and 256 bytes on, all the tokens of a joint block.
    pub const COUNTS: u64 = 512;
    /// The modulations' layers: their buffer's name, the tensor's, the vectors each makes, and which of a step's rows it
    /// is read at.
    const MODS: [(&'static str, &'static str, u32, u32); 7] = [
        ("mods.early.image", "early_stream_modulations.image.lin.weight", 3, 0),
        ("mods.early.refs", "early_stream_modulations.image_cond.lin.weight", 3, 1),
        ("mods.early.txt", "early_stream_modulations.txt.lin.weight", 3, 1),
        ("mods.joint.image", "single_stream_modulations.image.lin.weight", 3, 0),
        ("mods.joint.refs", "single_stream_modulations.image_cond.lin.weight", 3, 1),
        ("mods.joint.txt", "single_stream_modulations.txt.lin.weight", 3, 1),
        ("mods.final", "final_layer.image.adaLN_modulation.1.weight", 2, 0),
    ];

    /// The names of the scales of a block's queries' and keys' norms in the model's file, under the block's own name.
    pub fn scales(block: &str) -> [String; 2] {
        ["query_norm", "key_norm"].map(|name| format!("{block}.norm.{name}.scale"))
    }

    /// Every block's name in the model's file: the picture's first 5, the references', the prompt's, then the 28 over
    /// all.
    pub fn blocks() -> Vec<String> {
        let early = ["content_mode_blocks.image", "content_mode_blocks.image_cond", "txt_mode_blocks"];
        let early = early.iter().flat_map(|set| (0..Self::EARLY).map(move |n| format!("{set}.{n}")));
        early.chain((0..Self::SINGLE).map(|n| format!("single_blocks.{n}"))).collect()
    }

    /// Rows of the prompt's part: the prompt, and at least a block of 128.
    pub fn txt(&self) -> u32 {
        self.prompt.max(128)
    }

    /// Rows of a joint block.
    pub fn all(&self) -> u32 {
        self.img + self.refs + self.txt()
    }

    /// Rows of `vec`: a step's two, and at least a tile of them.
    pub fn vec_rows(&self) -> u32 {
        (Self::VEC_STEP * self.steps).max(128)
    }

    /// Whether a pass's keys are counted (`counts`).
    fn counted(&self) -> bool {
        self.limited || self.prompt < self.txt()
    }

    /// The plan. Given before a run: `latents` (img x 128 bf16), `refs` (refs x 128 bf16) where there are references,
    /// `context` (a pass after the other, `txt()` x 20480 bf16), `counts` (`counts()`), `vec` (`Times::vecs`), `turns`
    /// (floats), `state` (the latents in floats) and `steps` (`flux2::Klein::steps`). The result of a pass is its part of
    /// `prediction` (img x 128): the velocity.
    pub fn plan(&self) -> Laid {
        let (w, img, refs, txt, all) = (Self::WIDTH, self.img, self.refs, self.txt(), self.all());
        assert!(img >= 128 && (refs == 0 || refs >= 128), "a block of 128 tokens must fit the picture, and the references");
        assert!((1..=2).contains(&self.passes) && self.steps >= 1, "a step has one pass, or two for guidance");
        let bf = Elem::Bf16;
        let tile = Tiling::workgroup(128, 128, 128, 64);

        let mut p = Plan::new();
        let latents = p.buffer("latents", rows_of(img, Self::LATENT), Kind::Input);
        let context = p.buffer("context", self.passes as u64 * self.context_part(), Kind::Input);
        let counts = p.buffer("counts", self.passes as u64 * Self::COUNTS, Kind::Input);
        let vec = p.buffer("vec", rows_of(self.vec_rows(), w), Kind::Input);
        let turns = p.buffer("turns", all as u64 * Self::DIM as u64 * 4, Kind::Input);
        let bufs = self.buffers(&mut p, "", all, turns, counts);
        let (a, b) = (bufs.a, bufs.b);
        // Each kind of token after its first blocks: the prompts' one part a pass.
        let early_image = p.buffer("early.image", rows_of(img, w), Kind::Scratch);
        let early_txt = p.buffer("early.txt", self.passes as u64 * self.prompt_part(), Kind::Scratch);
        let prediction = p.buffer("prediction", self.passes as u64 * self.prediction_part(), Kind::Output);

        // The modulations, each a layer over every step's vectors at once.
        let start = p.calls.len();
        let mut mods = [(0usize, 0u64); 7];
        for (at, (name, file, vectors, row)) in mods.iter_mut().zip(Self::MODS) {
            if refs == 0 && name.ends_with(".refs") {
                continue;
            }
            let buffer = p.buffer(name, rows_of(self.vec_rows(), vectors * w), Kind::Scratch);
            let weights = p.buffer(file, rows_of(vectors * w, w), Kind::Weight);
            let g = Gemm::new(self.vec_rows(), vectors * w, w, bf, tile);
            p.call(name, g.kernel(), g.groups(), &[(vec, 0), (weights, 0), (buffer, 0)], 0.0);
            *at = (buffer, rows_of(row, vectors * w));
        }
        let [image_mods, refs_mods, txt_mods, joint_image, joint_refs, joint_txt, last_mods] = mods;
        let mods = start..p.calls.len();

        // The first blocks, a kind of token after the other: the layer into the stream's width, then 5 blocks.
        let start = p.calls.len();
        let layer_in = |p: &mut Plan, label: &str, name: &str, rows: u32, ins: u32, from: usize, a: usize| {
            let (g, weights) = (Gemm::new(rows, w, ins, bf, tile), p.buffer(name, rows_of(w, ins), Kind::Weight));
            p.call(label, g.kernel(), g.groups(), &[(from, 0), (weights, 0), (a, 0)], flops(&g));
        };
        let refs_part = |p: &mut Plan| -> usize {
            if refs == 0 {
                return 0;
            }
            let early_refs = p.buffer("early.refs", rows_of(refs, w), Kind::Scratch);
            let given = p.buffer("refs", rows_of(refs, Self::LATENT), Kind::Input);
            layer_in(p, "references in", "emb_in.image_cond.weight", refs, Self::LATENT, given, a);
            self.early(p, &bufs, Tokens::References, refs_mods, early_refs);
            early_refs
        };
        // (Of a model that jumps, the prompt's run at the same time as the picture's, in buffers of their own: a prompt is
        // short, and alone would leave most of the card idle.)
        let own = self.jumps.then(|| self.buffers(&mut p, "txt.", txt, turns, counts));
        let of_txt = own.as_ref().unwrap_or(&bufs);
        let mut early_refs = if self.jumps { refs_part(&mut p) } else { 0 };
        let prompt = p.calls.len();
        layer_in(&mut p, "prompt in", "txt_in.weight", txt, Self::CONTEXT, context, of_txt.a);
        self.early(&mut p, of_txt, Tokens::Prompt, txt_mods, early_txt);
        let prompt = prompt..p.calls.len();
        if !self.jumps {
            early_refs = refs_part(&mut p);
        }
        let image = p.calls.len();
        layer_in(&mut p, "image in", "emb_in.image.weight", img, Self::LATENT, latents, a);
        self.early(&mut p, &bufs, Tokens::Picture, image_mods, early_image);
        let end = p.calls.len();
        let (prompt, of_refs, image) = if self.jumps {
            p.alongside(prompt, end);
            (start..start, start..start, start..end)
        } else {
            (prompt.clone(), prompt.end..image, image..end)
        };

        // The blocks over all of them: the first reads each kind where its first blocks left it.
        let start = p.calls.len();
        for n in 0..Self::SINGLE {
            let (from, to) = if n % 2 == 0 { (a, b) } else { (b, a) };
            let place = |early: usize, row: u32| if n == 0 { (early, 0) } else { (from, rows_of(row, w)) };
            let mut spans = vec![Span { rows: img, from: place(early_image, 0), mods: joint_image }];
            if refs > 0 {
                spans.push(Span { rows: refs, from: place(early_refs, img), mods: joint_refs });
            }
            spans.push(Span { rows: txt, from: place(early_txt, img + refs), mods: joint_txt });
            self.block(&mut p, &bufs, 3 * Self::EARLY + n, &spans, to, 0, Some(Self::COUNTS / 2));
        }
        let from = if Self::SINGLE.is_multiple_of(2) { a } else { b };
        let norm = Norm { tokens: img, width: w, elem: bf, mods: bf, shift_at: 0, scale_at: w, eps: 1e-6 };
        p.call("last norm, shift and scale", norm.kernel(), norm.groups(), &[(from, 0), last_mods, (bufs.normed, 0)], 0.0);
        let g = Gemm::new(img, Self::LATENT, w, bf, tile);
        let weights = p.buffer("final_layer.image.linear.weight", rows_of(Self::LATENT, w), Kind::Weight);
        p.call("last layer", g.kernel(), g.groups(), &[(bufs.normed, 0), (weights, 0), (prediction, 0)], flops(&g));
        let joint = start..p.calls.len();

        // The step: the latents kept in floats move along the prediction (the guided one of two passes) and are written as
        // the next pass's input.
        let state = p.buffer("state", img as u64 * Self::LATENT as u64 * 4, Kind::Input);
        let rows = p.buffer("steps", self.steps as u64 * Self::STEP_ROW, Kind::Input);
        let step = Guided { numbers: img * Self::LATENT, elem: bf, passes: self.passes };
        p.call("step", step.kernel(), step.groups(), &[(prediction, 0), (state, 0), (latents, 0), (rows, 0)], 0.0);
        let step = joint.end..p.calls.len();
        Laid { plan: p, mods, prompt, refs: of_refs, image, joint, step }
    }

    /// The buffers of blocks over up to `all` tokens, their names after `before`.
    fn buffers(&self, p: &mut Plan, before: &str, all: u32, turns: usize, counts: usize) -> Buffers {
        let (w, named) = (Self::WIDTH, |name: &str| format!("{before}{name}"));
        let (a, b) = (p.buffer(&named("tokens.a"), rows_of(all, w), Kind::Scratch), p.buffer(&named("tokens.b"), rows_of(all, w), Kind::Scratch));
        // (An attention reads whole blocks of keys, past its last token to the end of the last block it walks: they must
        // hold numbers, and start as zeros.)
        let walked = all + SingleBlock::key_slack(all);
        let qkv = p.buffer(&named("qkv"), rows_of(walked, 3 * w), Kind::Scratch);
        p.zeros_from(qkv, 0);
        let eight = self.products.f8() || self.second_layer.f8();
        let packed = if eight {
            // (With room for each kind's rows to start at a multiple of `PACKED_ROWS`.)
            let rows = (all + 3 * PACKED_ROWS) as u64;
            (p.buffer(&named("f8.codes"), rows * 4 * w as u64, Kind::Scratch), p.buffer(&named("f8.scales"), rows * 4, Kind::Scratch))
        } else {
            (0, 0)
        };
        let (qk_codes, qk_scales) = if self.products.int8_scores() {
            let codes = p.buffer(&named("qk.codes"), walked as u64 * 3 * w as u64, Kind::Scratch);
            let scales =
                ["queries", "keys"].map(|name| p.buffer(&named(&format!("qk.scales.{name}")), (walked * Self::HEADS) as u64 * 4, Kind::Scratch));
            for buffer in [codes, scales[0], scales[1]] {
                p.zeros_from(buffer, 0);
            }
            (codes, scales)
        } else {
            (0, [0; 2])
        };
        Buffers {
            a,
            b,
            normed: p.buffer(&named("normed"), rows_of(all, w), Kind::Scratch),
            qkv,
            joined: p.buffer(&named("joined"), rows_of(all, 4 * w), Kind::Scratch),
            turns,
            counts,
            packed,
            qk_codes,
            qk_scales,
        }
    }

    /// Bytes of a pass's part of `context`, of its prompt after the first blocks, and of `prediction`.
    pub fn context_part(&self) -> u64 {
        rows_of(self.txt(), Self::CONTEXT)
    }

    pub fn prompt_part(&self) -> u64 {
        rows_of(self.txt(), Self::WIDTH)
    }

    pub fn prediction_part(&self) -> u64 {
        rows_of(self.img, Self::LATENT)
    }

    /// The buffers of the modulations, and how much further step `step`'s are in each: what its runs shift them by.
    pub fn mods_shifts(&self, step: u64) -> impl Iterator<Item = (&'static str, u64)> {
        let refs = self.refs > 0;
        Self::MODS
            .into_iter()
            .filter(move |(name, ..)| refs || !name.ends_with(".refs"))
            .map(move |(name, _, vectors, _)| (name, step * rows_of(Self::VEC_STEP, vectors * Self::WIDTH)))
    }

    /// The first 5 blocks of a kind of token, from `tokens.a` to `out`.
    fn early(&self, p: &mut Plan, b: &Buffers, kind: Tokens, mods: (usize, u64), out: usize) {
        let (first, rows, turns_at, counts) = match kind {
            Tokens::Picture => (0, self.img, 0, None),
            Tokens::References => (Self::EARLY, self.refs, self.img, None),
            Tokens::Prompt => (2 * Self::EARLY, self.txt(), self.img + self.refs, Some(0)),
        };
        for n in 0..Self::EARLY {
            let (from, to) = if n % 2 == 0 { (b.a, b.b) } else { (b.b, b.a) };
            let to = if n + 1 == Self::EARLY { out } else { to };
            self.block(p, b, first + n, &[Span { rows, from: (from, 0), mods }], to, turns_at, counts);
        }
    }

    /// Block `n` (of `blocks()`) over the spans one after another, attending to each other, into `to`. `turns_at` is the
    /// first token's row in `turns`; the keys that count are said at `counts` bytes in that buffer, if some do not.
    #[allow(clippy::too_many_arguments)]
    fn block(&self, p: &mut Plan, b: &Buffers, n: u32, spans: &[Span], to: usize, turns_at: u32, counts: Option<u64>) {
        let (w, hidden, dim) = (Self::WIDTH, Self::HIDDEN, Self::DIM);
        let rows: u32 = spans.iter().map(|s| s.rows).sum();
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));
        let (bf, name) = (Elem::Bf16, &Self::blocks()[n as usize]);
        let of = |part: &str| format!("{name}.{part}");

        let mut at = 0;
        for span in spans {
            let norm = Norm { tokens: span.rows, width: w, elem: bf, mods: bf, shift_at: 0, scale_at: w, eps: 1e-6 };
            p.call(of("norm, shift and scale"), norm.kernel(), norm.groups(), &[span.from, span.mods, (b.normed, rows_of(at, w))], 0.0);
            at += span.rows;
            if at < rows {
                p.beside();
            }
        }

        // Queries, keys and values, and right after them the MLP's gated pairs, from the same input (in 8 bits, packed
        // once). Those go straight into the last layer's input, beside the attention's result.
        let parts = ["q_proj", "k_proj", "v_proj"].map(|part| of(&format!("{part}.weight")));
        let g = Gemm::new(rows, 3 * w, w, bf, tile);
        flux2::product(p, self.products, b.packed, of("queries, keys, values"), g, &of("qkv"), &parts, (b.normed, 0), &[(b.qkv, 0)], flops(&g));
        p.beside();
        let g = Gemm { pair: hidden, out_stride: 4 * w, out_at: w, ..Gemm::new(rows, hidden, w, bf, half_tiles) }.cached();
        let (label, weights, rest) = (of("the MLP, gated"), of("mlp_in.weight"), [(b.joined, 0)]);
        let named = std::slice::from_ref(&weights);
        let packed = [(b.packed.0, 0), (b.packed.1, 0)];
        flux2::product_of_packed(p, self.products, packed, label, g, &weights, named, (b.normed, 0), &rest, flops(&g));

        let bytes = self.products.int8_scores();
        let qk = QkRope { tokens: rows, codes: bytes, ..Self::rope() };
        let scales = Self::scales(name).map(|scale| p.buffer(&scale, dim as u64 * 2, Kind::Weight));
        let mut binds = vec![(b.qkv, 0), (scales[0], 0), (scales[1], 0), (b.turns, turns_at as u64 * dim as u64 * 4)];
        if bytes {
            binds.extend([(b.qk_codes, 0), (b.qk_scales[0], 0), (b.qk_scales[1], 0)]);
        }
        p.call(of("queries and keys, norm and RoPE"), qk.kernel(), qk.groups(), &binds, 0.0);
        let (shift, counts) = (self.bounded[n as usize], counts.filter(|_| self.counted()));
        let attention = Attention {
            tokens: rows,
            bounded: shift.is_some(),
            shift: shift.unwrap_or(0.0),
            limit: counts.is_some(),
            int8: bytes,
            ..Self::attention()
        };
        let qk = if bytes { b.qk_codes } else { b.qkv };
        let mut binds = vec![(qk, 0), (qk, 0), (b.qkv, 0), (b.joined, 0)];
        binds.extend(counts.map(|at| (b.counts, at)));
        if bytes {
            binds.extend(b.qk_scales.map(|scales| (scales, 0)));
        }
        p.call(of("attention"), attention.kernel(), attention.groups(), &binds, 4.0 * rows as f64 * rows as f64 * w as f64);

        // The last layer, over the attention's result and the MLP's hidden numbers side by side: the file's two.
        let (second, parts) = (of("out"), ["attn_out", "mlp_out"].map(|part| of(&format!("{part}.weight"))));
        if self.second_layer.f8() {
            let floats = self.second_layer.eight() == flux2::Eight::Floats;
            let codes = p.buffer(&format!("{second}{}.codes", if floats { ".f8" } else { "" }), rows_of(w, 4 * w) / 2, Kind::Input);
            (p.buffers[codes].parts, p.buffers[codes].rows) = (parts.to_vec(), w);
        } else {
            p.weights_beside(&second, &parts, rows_of(w, 4 * w), w);
        }
        // (A kind of token has its own gate, so its own product; they run side by side, as the packing of their inputs does.)
        let (mut at, mut calls) = (0, Vec::new());
        for (i, span) in spans.iter().enumerate() {
            let input = (b.joined, rows_of(at, 4 * w));
            // (A binding starts at a multiple of 64 bytes: a span's scales, 4 bytes a row, at a multiple of 64 rows.)
            let row = (at + i as u32 * PACKED_ROWS).next_multiple_of(PACKED_ROWS) as u64;
            let packed = [(b.packed.0, row * 4 * w as u64), (b.packed.1, row * 4)];
            if self.second_layer.f8() {
                let pack = self.second_layer.eight().pack(span.rows, 4 * w);
                let label = of("last layer, gate and sum: its input in 8 bits");
                p.call(label, pack.kernel(), pack.groups(), &[input, packed[0], packed[1]], 0.0);
                if i + 1 < spans.len() {
                    p.beside();
                }
            }
            calls.push((span, input, packed, [(to, rows_of(at, w)), span.from, span.mods]));
            at += span.rows;
        }
        let last = calls.len() - 1;
        for (i, (span, input, packed, rest)) in calls.into_iter().enumerate() {
            let g = Gemm { plus: Some(Plus::Gated(2 * w)), ..Gemm::new(span.rows, w, 4 * w, bf, tile) };
            let label = of("last layer, gate and sum");
            flux2::product_of_packed(p, self.second_layer, packed, label, g, &second, &parts, input, &rest, flops(&g));
            if i < last {
                p.beside();
            }
        }
    }

    /// The norm and the turns of a block's queries and keys.
    fn rope() -> QkRope {
        QkRope {
            tokens: 0,
            heads: Self::HEADS,
            dim: Self::DIM,
            stride: 3 * Self::WIDTH,
            q_at: 0,
            k_at: Self::WIDTH,
            elem: Elem::Bf16,
            scales: Elem::Bf16,
            eps: 1e-6,
            halves: false,
            side: Side::Both,
            turned: Self::DIM,
            norm: true,
            position: false,
            codes: false,
        }
    }

    /// A block's attention.
    fn attention() -> Attention {
        Attention {
            heads: Self::HEADS,
            tokens: 0,
            dim: Self::DIM,
            elem: Elem::Bf16,
            scale: 1.0 / (Self::DIM as f32).sqrt(),
            stride: 3 * Self::WIDTH,
            q_at: 0,
            k_at: Self::WIDTH,
            v_at: 2 * Self::WIDTH,
            out_stride: 4 * Self::WIDTH,
            out_offset: 0,
            threads: 256,
            rows: 128,
            keys: SingleBlock::KEYS,
            narrow: 32,
            bounded: false,
            shift: 0.0,
            reload: false,
            kv_group: 1,
            causal: false,
            limit: false,
            parts: 1,
            walk: SingleBlock::WALK,
            kv_tokens: 0,
            kv_stride: 0,
            int8: false,
        }
    }

    /// The `counts` buffer for the passes' prompts of so many tokens.
    pub fn counts(&self, prompts: &[u32]) -> Vec<u8> {
        assert_eq!(prompts.len(), self.passes as usize, "a prompt a pass");
        let mut bytes = vec![0u8; self.passes as usize * Self::COUNTS as usize];
        for (part, prompt) in bytes.chunks_mut(Self::COUNTS as usize).zip(prompts) {
            part[..4].copy_from_slice(&prompt.to_le_bytes());
            part[Self::COUNTS as usize / 2..][..4].copy_from_slice(&(self.img + self.refs + prompt).to_le_bytes());
        }
        bytes
    }

    /// The timesteps of a sampling in `steps` steps, from 1 (noise) to 0 (the image): evenly spaced, then moved
    /// towards the noise by `alpha`, whatever the image's size. The published code samples with 16 (since 17
    /// October 2026; 6.93 before, which the model's page still names).
    pub fn schedule(steps: u32, alpha: f64) -> Vec<f64> {
        (0..=steps)
            .map(|i| {
                let u = 1.0 - i as f64 / steps as f64;
                alpha * u / (1.0 + (alpha - 1.0) * u)
            })
            .collect()
    }

    /// The tokens' places for a picture of `rows` x `cols` latent tokens, references of such sizes and a prompt of `txt`
    /// tokens, in the joint blocks' order: (time, row, column, position in the text), a picture's rows and columns
    /// halved, the references told apart on the last (-1, -2 ...).
    pub fn places((rows, cols): (u32, u32), refs: &[(u32, u32)], txt: u32) -> Vec<[f32; 4]> {
        let scale = Self::IMAGE_PLACE_SCALE;
        let picture = |rows: u32, cols: u32, l: f32| (0..rows * cols).map(move |i| [0.0, (i / cols) as f32 * scale, (i % cols) as f32 * scale, l]);
        let refs = refs.iter().enumerate().flat_map(|(i, (rows, cols))| picture(*rows, *cols, -1.0 - i as f32));
        picture(rows, cols, 0.0).chain(refs).chain((0..txt).map(|l| [0.0, 0.0, 0.0, l as f32])).collect()
    }

    /// Each token's turns for RoPE, as the plan's `turns` buffer holds them.
    pub fn turns(places: &[[f32; 4]]) -> Vec<f32> {
        flux2::turns(places, Self::AXES, Self::THETA)
    }
}

/// The rows a kind of token's packed input starts at a multiple of: its scales, 4 bytes a row, then start where a binding may.
const PACKED_ROWS: u32 = 64;

/// The makers' samplings: the distilled model's 16 jumps, the base model's 50 guided steps.
pub const STEPS: u32 = 16;
pub const BASE_STEPS: u32 = 50;
pub const BASE_GUIDANCE: f32 = 4.0;
pub const ALPHA: f64 = 16.0;

/// The model's layers that make a step's times the vectors every modulation is computed from: `time_in`, and for
/// a model distilled to jump, `ref_time_in` for the time the step lands on.
pub struct Times {
    time: TimeIn,
    jump: Option<TimeIn>,
}

impl Times {
    /// From the two layers of `time_in` as their bf16 bytes, and those of `ref_time_in` where the file has them.
    pub fn new(time_in: [&[u8]; 2], ref_time_in: Option<[&[u8]; 2]>) -> Times {
        Times { time: TimeIn::new(time_in[0], time_in[1]), jump: ref_time_in.map(|layers| TimeIn::new(layers[0], layers[1])) }
    }

    /// Whether the model jumps: its steps then say where they land.
    pub fn jumps(&self) -> bool {
        self.jump.is_some()
    }

    /// The plan's `vec` buffer for a sampling along `schedule` (1 at pure noise): for each step two rows, the picture's
    /// tokens' vector, which is the timestep's, and the other tokens', timestep 0's. A model that jumps adds the
    /// landing time's vector to both. Each after the `silu` the modulations start with, rounded to bf16 where the
    /// reference implementation rounds.
    pub fn vecs(&self, schedule: &[f64], rows: u32) -> Vec<u8> {
        let still = self.time.embedded(0.0);
        let row = |vector: &[f32], jump: Option<&Vec<f32>>| -> Vec<u8> {
            // (The sum of two bf16 is rounded to one, as the reference's is.)
            let sum = |i: usize| jump.map_or(vector[i], |jump| flux2::from_bf16(to_bf16(vector[i] + jump[i])));
            (0..vector.len()).flat_map(|i| to_bf16(TimeIn::silu(sum(i))).to_le_bytes()).collect()
        };
        let step = |pair: &[f64]| {
            let jump = self.jump.as_ref().map(|layers| layers.embedded(pair[1] as f32));
            [row(&self.time.embedded(pair[0] as f32), jump.as_ref()), row(&still, jump.as_ref())].concat()
        };
        let mut bytes: Vec<u8> = std::thread::scope(|scope| {
            let started: Vec<_> = schedule.windows(2).map(|pair| scope.spawn(|| step(pair))).collect();
            started.into_iter().flat_map(|t| t.join().expect("a step's vectors")).collect()
        });
        bytes.resize(rows_of(rows, Klein3::WIDTH) as usize, 0);
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn distilled() -> Klein3 {
        let bounded = [Some(0.0); Klein3::BLOCKS];
        let (products, second_layer) = (Products::Bf16, Products::Bf16);
        Klein3 { img: 4096, refs: 1024, prompt: 160, limited: false, jumps: true, passes: 1, steps: 16, bounded, products, second_layer }
    }

    #[test]
    fn the_plan_reads_the_published_files_tensors() {
        let laid = distilled().plan();
        let read: std::collections::BTreeSet<&str> = laid.plan.buffers.iter().filter(|b| b.kind == Kind::Weight).flat_map(|b| b.tensors()).collect();
        // The distilled file's 359 but the four layers of `time_in` and `ref_time_in`, which the CPU reads.
        assert_eq!(read.len(), 355);
        // With those (a base model's two), the published count of numbers.
        let w = Klein3::WIDTH as u64;
        assert_eq!(laid.plan.bytes(Kind::Weight) / 2 + w * 256 + w * w, 5_538_458_368);
        // Without references their blocks are not loaded.
        let alone = Klein3 { refs: 0, ..distilled() }.plan();
        assert!(alone.refs.is_empty() && !alone.plan.buffers.iter().any(|b| b.name.contains("image_cond")));
        // The parts follow each other: a step of the distilled model is one run.
        assert_eq!((laid.mods.start, laid.mods.end), (0, laid.prompt.start));
        assert_eq!((laid.prompt.end, laid.refs.end), (laid.refs.start, laid.image.start));
        assert!(laid.prompt.is_empty() && laid.refs.is_empty());
        let base = Klein3 { jumps: false, ..distilled() }.plan();
        assert_eq!((base.prompt.len(), base.refs.len(), base.image.len()), (31, 31, 31));
        assert_eq!((base.prompt.end, base.refs.end, base.image.end), (base.refs.start, base.image.start, base.joint.start));
        // (The same calls, whichever way they are laid.)
        assert_eq!((base.plan.calls.len(), base.joint.start), (laid.plan.calls.len(), laid.joint.start));
        assert_eq!((laid.image.end, laid.joint.end, laid.step.end), (laid.joint.start, laid.step.start, laid.plan.calls.len()));
    }

    #[test]
    fn eight_bits_replace_the_blocks_layers() {
        for products in [Products::F8, Products::I8] {
            let laid = Klein3 { products, second_layer: products, passes: 2, limited: true, jumps: false, ..distilled() }.plan();
            let codes: Vec<_> = laid.plan.buffers.iter().filter(|b| b.kind == Kind::Input && b.name.ends_with(".codes")).collect();
            assert_eq!(codes.len(), 3 * Klein3::BLOCKS);
            // Every block's weights but the scales, a byte a number.
            assert_eq!(codes.iter().map(|b| b.bytes).sum::<u64>(), Klein3::BLOCKS as u64 * 13 * 3072 * 3072);
            assert!(!laid.plan.buffers.iter().any(|b| b.kind == Kind::Weight && b.name.contains("proj")));
        }
    }

    #[test]
    fn a_short_prompt_is_laid_out_in_128_rows_and_counted() {
        let model = Klein3 { prompt: 80, refs: 0, ..distilled() };
        assert_eq!((model.txt(), model.all()), (128, 4224));
        let counts = model.counts(&[80]);
        assert_eq!((counts[0], &counts[256..260]), (80, &4176u32.to_le_bytes()[..]));
        let plan = model.plan().plan;
        let at = plan.find("counts").unwrap();
        // The prompt's 5 blocks and the 28 over all.
        assert_eq!(plan.calls.iter().filter(|c| c.binds.iter().any(|(b, _)| *b == at)).count(), 33);
    }

    #[test]
    fn the_schedule_runs_from_noise_to_the_image() {
        let s = Klein3::schedule(16, 16.0);
        assert_eq!((s.len(), s[0], s[16]), (17, 1.0, 0.0));
        assert!(s.windows(2).all(|p| p[1] < p[0]));
        // Halfway along, alpha 16 is still close to the noise: 16 * 0.5 / (1 + 15 * 0.5).
        assert!((s[8] - 8.0 / 8.5).abs() < 1e-12);
    }

    #[test]
    fn places_put_the_image_first_and_halve_its_rows_and_columns() {
        let p = Klein3::places((2, 3), &[(1, 2), (1, 1)], 2);
        assert_eq!(p.len(), 6 + 3 + 2);
        assert_eq!(p[5], [0.0, 0.5, 1.0, 0.0]);
        assert_eq!((p[7], p[8]), ([0.0, 0.0, 0.5, -1.0], [0.0, 0.0, 0.0, -2.0]));
        assert_eq!(p[10], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(Klein3::turns(&p).len(), 11 * 128);
    }
}
