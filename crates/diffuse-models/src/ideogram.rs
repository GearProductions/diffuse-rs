//! Ideogram 4.6 dev's transformer (ideogram-oss/ideogram4.6, `modeling_ideogram4_6.py`; diffusers'
//! `Ideogram46Transformer2DModel`), as a plan, and what its sampling computes on the CPU.
//!
//! One stream, 4608 wide, 18 heads of 256, 34 blocks of Z-Image's shape: a norm by the root mean square with
//! learnt weights, times `1 + scale`; queries, keys and values (no bias), each head's queries and keys normed and
//! turned (RoPE, a head's first half paired with its second, the pairs' axes interleaved over time, row and
//! column); attention over every token; a layer; the result normed again, gated by `tanh` of the timestep's gate
//! and added to the stream; then the same for a gated MLP (`silu(w1 x) * w3 x`, 12288 wide). The timestep's
//! vector (512 numbers) makes every block's modulation through a layer of its own.
//!
//! The stream holds the prompt's tokens and the picture's (no guidance: one pass a step). A prompt token is
//! Qwen3-VL's 13 states of it (53 248 numbers), normed and put into the stream's width; a picture token a 2 x 2
//! patch of FLUX.2's latents (128 numbers) put into it likewise. Each kind adds learnt rows saying what it is
//! (`embed_image_indicator`, `reference_latent_indicator`): constant, they are added to the two layers' biases
//! once (`Ideogram::biases`). The prompt's part does not depend on the timestep: it runs once a prompt and is
//! copied into the stream at every step (the reference computes it again every step).
//!
//! The reference lays the stream out as the prompt then the picture; here the picture comes first, so that its
//! rows start the stream. Every token sees every other and each is turned by its own place, so the order changes
//! nothing.
//!
//! With 8-bit `products` (`flux2::Products`) the blocks' four large products multiply 8-bit numbers, their weights
//! packed with a scale a row as they load (9.3 GB in place of 18.6); in integers, and where a head is taken whole
//! (`bounded`), the attentions' scores are made from bytes too.
//!
//! Text to image only for now: the reference pictures an edit starts from (`ref_latent_proj`, the encoder's
//! latents in 4 x 4 patches) are not laid out.

use crate::flux2::{self, Products, SingleBlock, from_bf16, to_bf16};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{Copy, Guided, Norm, NormGateAdd, QkRope, RmsNorm, RmsScale, Side};

/// Ideogram 4.6's transformer for a prompt and a picture's size.
#[derive(Clone, Copy, Debug)]
pub struct Ideogram {
    /// The prompt's tokens: the text encoder's rows of the prompt in its template.
    pub prompt: u32,
    /// The picture's tokens (latent pixels in 2 x 2 patches): its rows times its columns.
    pub img: u32,
    /// The shift of the attention's bounded softmax (`Attention::shift`), where every block's scores are bounded
    /// under `SingleBlock::BOUNDED_UNDER` plus 8 by their learnt scales (`score_bound`, `SingleBlock::shift`); none
    /// keeps the running largest score.
    pub bounded: Option<f32>,
    /// For a sampling of so many steps: the plan ends with the step, and holds every step's vector.
    pub sampling: Option<u32>,
    /// The blocks' large products in bf16, or in 8 bits (`flux2::product`).
    pub products: Products,
}

/// The buffers a block reads and writes.
struct Buffers {
    normed: usize,
    qkv: usize,
    attended: usize,
    projected: usize,
    hidden: usize,
    mods: usize,
    vec: usize,
    turns: usize,
    /// In 8 bits: a product's input packed (tokens x up to 12288 bytes) and a scale a token.
    codes: usize,
    code_scales: usize,
    /// With the scores from bytes: the queries' and keys' bytes at their numbers' places in `qkv`, and a scale a
    /// token's head each.
    qk_codes: usize,
    q_code_scales: usize,
    k_code_scales: usize,
}

impl Ideogram {
    pub const WIDTH: u32 = 4608;
    pub const HEADS: u32 = 18;
    pub const DIM: u32 = 256;
    pub const HIDDEN: u32 = 12288;
    pub const LAYERS: u32 = 34;
    /// FLUX.2's latent channels, and a token's numbers: a 2 x 2 patch of them, a pixel's channels together.
    pub const CHANNELS: u32 = 32;
    pub const LATENT: u32 = 128;
    /// A prompt token's numbers: the text encoder's 13 states of 4096 (`Ideogram::context`).
    pub const CONTEXT: u32 = 13 * 4096;
    /// Numbers of the timestep's vector (`adaln_dim`), and of the embedding it is made from.
    pub const TIME: u32 = 512;
    pub const EMBEDDING: u32 = 4608;
    /// RoPE: the base of the frequencies, and how many of a head's 128 pairs turn with the row and with the column
    /// (the second and third of `mrope_section`); every third pair from the second turns with the row, from the
    /// third with the column, up to three times their number; all the others with the time.
    pub const THETA: f64 = 5_000_000.0;
    pub const SECTIONS: [u32; 3] = [24, 20, 20];
    /// Where the picture's places start, on each axis: far past any prompt's.
    pub const PICTURE_PLACE: u32 = 65536;
    pub const EPS: f32 = 1e-5;
    /// The norm of the prompt's states.
    pub const CONTEXT_EPS: f32 = 1e-6;
    /// The last norm's.
    pub const LAST_EPS: f32 = 1e-6;
    /// The longest prompt the model reads.
    pub const MAX_PROMPT: u32 = 2048;
    /// Rows of the buffer a step's vector is given in: row 0 is the vector, row 1 its `silu` (the last layer's
    /// modulation starts with one); the others are 0.
    pub const VEC_ROWS: u32 = 128;
    pub const STEP_ROW: u64 = flux2::Klein::STEP_ROW;
    pub const VEC_STEP: u64 = Self::VEC_ROWS as u64 * Self::TIME as u64 * 2;
    /// The label of the first call of a step: the calls before it are the prompt's part.
    pub const STEP_START: &str = "image in";

    /// Rows of the prompt's part: the prompt, and at least a block of 128.
    pub fn txt(&self) -> u32 {
        self.prompt.max(128)
    }

    /// The stream's rows: the picture's, then the prompt's.
    pub fn all(&self) -> u32 {
        self.img + self.prompt
    }

    /// The names of a block's weights, under its own name (`layers.3`).
    pub fn block_weights(block: &str) -> Vec<String> {
        let of = |name: &str| format!("{block}.{name}");
        [
            "adaln_modulation.weight",
            "adaln_modulation.bias",
            "attention.to_q.weight",
            "attention.to_k.weight",
            "attention.to_v.weight",
            "attention.to_out.0.weight",
            "attention.norm_q.weight",
            "attention.norm_k.weight",
            "attention_norm1.weight",
            "attention_norm2.weight",
            "ffn_norm1.weight",
            "ffn_norm2.weight",
            "feed_forward.w1.weight",
            "feed_forward.w2.weight",
            "feed_forward.w3.weight",
        ]
        .map(of)
        .to_vec()
    }

    /// The plan. Given before a run: `latents` (img x 128 bf16, the picture's patches), `context` (`txt()` rows of
    /// 53 248 bf16: the prompt's states, `Ideogram::context`, zeros past them), `vec` (see `VEC_ROWS`, a step's
    /// rows after another's), `turns` (`turns()`), `image.bias` and `prompt.bias` (`biases()`). The result is
    /// `prediction` (img x 128): the velocity, the picture's change per unit of time towards the image. The calls
    /// before the one labelled `STEP_START` are the prompt's part: run once a prompt.
    pub fn plan(&self) -> Plan {
        let (w, img, txt, all) = (Self::WIDTH, self.img, self.txt(), self.all());
        assert!(img >= 128, "the picture's tokens: a block of 128 at least");
        assert!(self.prompt >= 1 && self.prompt <= Self::MAX_PROMPT, "a prompt has 1 to {} tokens", Self::MAX_PROMPT);
        let bf = Elem::Bf16;
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let rows_of = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;

        let mut p = Plan::new();
        let latents = p.buffer("latents", rows_of(img, Self::LATENT), Kind::Input);
        let context = p.buffer("context", rows_of(txt, Self::CONTEXT), Kind::Input);
        let steps = self.sampling.unwrap_or(1);
        let vec = p.buffer("vec", rows_of(steps * Self::VEC_ROWS, Self::TIME), Kind::Input);
        let turns = p.buffer("turns", all as u64 * Self::DIM as u64 * 4, Kind::Input);
        let image_bias = p.buffer("image.bias", rows_of(1, w), Kind::Input);
        let prompt_bias = p.buffer("prompt.bias", rows_of(1, w), Kind::Input);
        let (a, b) = (p.buffer("tokens.a", rows_of(all, w), Kind::Scratch), p.buffer("tokens.b", rows_of(all, w), Kind::Scratch));
        // (An attention reads whole blocks of keys, past the last row to the end of the last block it walks: they
        // must hold numbers, and start as zeros.)
        let slack = all + SingleBlock::key_slack(all);
        let qkv = p.buffer("qkv", rows_of(slack, 3 * w), Kind::Scratch);
        p.zeros_from(qkv, 0);
        let (codes, code_scales) = if self.products.f8() {
            (p.buffer("f8.codes", all as u64 * Self::HIDDEN as u64, Kind::Scratch), p.buffer("f8.scales", all as u64 * 4, Kind::Scratch))
        } else {
            (0, 0)
        };
        let (qk_codes, q_code_scales, k_code_scales) = if self.int8_scores() {
            let heads = slack as u64 * Self::HEADS as u64 * 4;
            let codes = p.buffer("qk.codes", slack as u64 * 3 * w as u64, Kind::Scratch);
            let (q, k) = (p.buffer("qk.query_scales", heads, Kind::Scratch), p.buffer("qk.key_scales", heads, Kind::Scratch));
            for b in [codes, q, k] {
                p.zeros_from(b, 0);
            }
            (codes, q, k)
        } else {
            (0, 0, 0)
        };
        let bufs = Buffers {
            normed: p.buffer("normed", rows_of(all, w), Kind::Scratch),
            qkv,
            attended: p.buffer("attended", rows_of(all, w), Kind::Scratch),
            projected: p.buffer("projected", rows_of(all, w), Kind::Scratch),
            hidden: p.buffer("hidden", rows_of(all, Self::HIDDEN), Kind::Scratch),
            mods: p.buffer("mods", rows_of(Self::VEC_ROWS, 4 * w), Kind::Scratch),
            vec,
            turns,
            codes,
            code_scales,
            qk_codes,
            q_code_scales,
            k_code_scales,
        };
        let prediction = p.buffer("prediction", rows_of(img, Self::LATENT), Kind::Output);

        // The prompt's part: its states normed, then into the stream's width.
        let prompt = p.buffer("prompt", rows_of(txt, w), Kind::Scratch);
        let normed = p.buffer("prompt.normed", rows_of(txt, Self::CONTEXT), Kind::Scratch);
        let norm = RmsNorm { tokens: txt, width: Self::CONTEXT, elem: bf, weights: bf, eps: Self::CONTEXT_EPS };
        let weights = weight(&mut p, "llm_cond_norm.weight", rows_of(1, Self::CONTEXT));
        p.call("prompt: norm", norm.kernel(), norm.groups(), &[(context, 0), (weights, 0), (normed, 0)], 0.0);
        let g = Gemm { bias: true, ..Gemm::new(txt, w, Self::CONTEXT, bf, tile) };
        let weights = weight(&mut p, "llm_cond_proj.weight", rows_of(w, Self::CONTEXT));
        p.call("prompt in", g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (prompt, 0), (prompt_bias, 0)], flops(&g));

        // A step: the picture's patches into the stream's width, the prompt after them, the 34 blocks.
        let g = Gemm { bias: true, ..Gemm::new(img, w, Self::LATENT, bf, tile) };
        let weights = weight(&mut p, "input_proj.weight", rows_of(w, Self::LATENT));
        p.call(Self::STEP_START, g.kernel(), g.groups(), &[(latents, 0), (weights, 0), (a, 0), (image_bias, 0)], flops(&g));
        let copy = Copy { tokens: self.prompt, width: w, elem: bf };
        p.call("prompt into the stream", copy.kernel(), copy.groups(), &[(prompt, 0), (a, rows_of(img, w))], 0.0);
        for n in 0..Self::LAYERS {
            self.block(&mut p, &bufs, &format!("layers.{n}"), (a, b));
        }

        // The last layer: the picture's tokens normed (LayerNorm without weights) times `1 + scale`, the scale from
        // `silu` of the vector (row 1); the shift the norm also adds is read from zeros beside it.
        let last = p.buffer("mods.last", rows_of(Self::VEC_ROWS, 2 * w), Kind::Scratch);
        p.zeros_from(last, rows_of(1, 2 * w) + rows_of(1, w));
        let g = Gemm { bias: true, out_stride: 2 * w, ..Gemm::new(Self::VEC_ROWS, w, Self::TIME, bf, tile) };
        let (weights, bias) = (
            weight(&mut p, "final_layer.adaln_modulation.weight", rows_of(w, Self::TIME)),
            weight(&mut p, "final_layer.adaln_modulation.bias", rows_of(1, w)),
        );
        p.call("last modulation", g.kernel(), g.groups(), &[(vec, 0), (weights, 0), (last, 0), (bias, 0)], 0.0);
        let norm = Norm { tokens: img, width: w, elem: bf, mods: bf, shift_at: w, scale_at: 0, eps: Self::LAST_EPS };
        p.call("last norm", norm.kernel(), norm.groups(), &[(a, 0), (last, rows_of(1, 2 * w)), (bufs.normed, 0)], 0.0);
        let g = Gemm { bias: true, ..Gemm::new(img, Self::LATENT, w, bf, tile) };
        let (weights, bias) = (
            weight(&mut p, "final_layer.linear.weight", rows_of(Self::LATENT, w)),
            weight(&mut p, "final_layer.linear.bias", rows_of(1, Self::LATENT)),
        );
        p.call("last layer", g.kernel(), g.groups(), &[(bufs.normed, 0), (weights, 0), (prediction, 0), (bias, 0)], flops(&g));

        // A sampling's step: the state moved along the velocity, and the next step's patches.
        if self.sampling.is_some() {
            let state = p.buffer("state", img as u64 * Self::LATENT as u64 * 4, Kind::Input);
            let rows = p.buffer("steps", steps as u64 * Self::STEP_ROW, Kind::Input);
            let step = Guided { numbers: img * Self::LATENT, elem: bf, passes: 1 };
            p.call("step", step.kernel(), step.groups(), &[(prediction, 0), (state, 0), (latents, 0), (rows, 0)], 0.0);
        }
        p
    }

    /// Calls of the plan that make the prompt's part of the stream: run once a prompt, before the steps.
    pub fn prompt_calls(plan: &Plan) -> usize {
        plan.calls.iter().position(|c| c.label == Self::STEP_START).expect("the plan has its picture's input")
    }

    /// One block over the whole stream: from `stream.0` through `stream.1` back to `stream.0`.
    fn block(&self, p: &mut Plan, b: &Buffers, name: &str, stream: (usize, usize)) {
        let (w, dim, heads, hidden, all) = (Self::WIDTH, Self::DIM, Self::HEADS, Self::HIDDEN, self.all());
        let bf = Elem::Bf16;
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));
        let rows_of = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let (from, mid) = stream;
        let of = |part: &str| format!("{name}.{part}");

        // The modulation: scale and gate of the attention, then of the MLP.
        let g = Gemm { bias: true, ..Gemm::new(Self::VEC_ROWS, 4 * w, Self::TIME, bf, tile) };
        let (weights, bias) =
            (weight(p, &of("adaln_modulation.weight"), rows_of(4 * w, Self::TIME)), weight(p, &of("adaln_modulation.bias"), rows_of(1, 4 * w)));
        p.call(format!("{name}: modulation"), g.kernel(), g.groups(), &[(b.vec, 0), (weights, 0), (b.mods, 0), (bias, 0)], 0.0);
        let opening = |p: &mut Plan, label: &str, norm: &str, scale_at: u32, x: usize| {
            let weights = weight(p, &of(norm), rows_of(1, w));
            let k = RmsScale { tokens: all, width: w, elem: bf, weights: bf, scale_at, shift_at: None, eps: Self::EPS };
            p.call(format!("{name}: {label}"), k.kernel(), k.groups(), &[(x, 0), (weights, 0), (b.mods, 0), (b.normed, 0)], 0.0);
        };
        let closing = |p: &mut Plan, label: &str, norm: &str, gate_at: u32, start: usize, to: usize| {
            let weights = weight(p, &of(norm), rows_of(1, w));
            let k = NormGateAdd { tokens: all, width: w, elem: bf, weights: bf, gate_at: Some(gate_at), eps: Self::EPS };
            let binds = [(start, 0), (b.projected, 0), (weights, 0), (b.mods, 0), (to, 0)];
            p.call(format!("{name}: {label}"), k.kernel(), k.groups(), &binds, 0.0);
        };

        // Attention.
        opening(p, "norm and scale", "attention_norm1.weight", 0, from);
        let parts = ["to_q", "to_k", "to_v"].map(|part| of(&format!("attention.{part}.weight")));
        let g = Gemm::new(all, 3 * w, w, bf, tile);
        let label = format!("{name}: queries, keys, values");
        self.product(p, b, label, g, &of("attention.qkv"), &parts, (b.normed, 0), &[(b.qkv, 0)], flops(&g));
        let int8 = self.int8_scores();
        let qk = QkRope {
            tokens: all,
            heads,
            dim,
            stride: 3 * w,
            q_at: 0,
            k_at: w,
            elem: bf,
            scales: bf,
            eps: Self::EPS,
            halves: true,
            side: Side::Both,
            turned: dim,
            norm: true,
            position: false,
            codes: int8,
        };
        let scales = [weight(p, &of("attention.norm_q.weight"), rows_of(1, dim)), weight(p, &of("attention.norm_k.weight"), rows_of(1, dim))];
        let mut binds = vec![(b.qkv, 0), (scales[0], 0), (scales[1], 0), (b.turns, 0)];
        if int8 {
            binds.extend([(b.qk_codes, 0), (b.q_code_scales, 0), (b.k_code_scales, 0)]);
        }
        p.call(format!("{name}: queries and keys, norm and RoPE"), qk.kernel(), qk.groups(), &binds, 0.0);
        let attention = self.attention();
        let flops = 4.0 * all as f64 * all as f64 * w as f64;
        let binds = if int8 {
            vec![(b.qk_codes, 0), (b.qk_codes, 0), (b.qkv, 0), (b.attended, 0), (b.q_code_scales, 0), (b.k_code_scales, 0)]
        } else {
            vec![(b.qkv, 0), (b.qkv, 0), (b.qkv, 0), (b.attended, 0)]
        };
        p.call(format!("{name}: attention"), attention.kernel(), attention.groups(), &binds, flops);
        let g = Gemm::new(all, w, w, bf, tile);
        let (label, weights) = (format!("{name}: attention's layer"), of("attention.to_out.0.weight"));
        self.product(p, b, label, g, &weights, std::slice::from_ref(&weights), (b.attended, 0), &[(b.projected, 0)], self::flops(&g));
        closing(p, "norm, gate and sum", "attention_norm2.weight", w, from, mid);

        // The MLP.
        opening(p, "second norm and scale", "ffn_norm1.weight", 2 * w, mid);
        let parts = ["w1", "w3"].map(|part| of(&format!("feed_forward.{part}.weight")));
        let g = Gemm { pair: hidden, ..Gemm::new(all, hidden, w, bf, half_tiles) }.cached();
        let label = format!("{name}: the MLP, gated");
        self.product(p, b, label, g, &of("feed_forward.w13"), &parts, (b.normed, 0), &[(b.hidden, 0)], 2.0 * self::flops(&g));
        let g = Gemm::new(all, w, hidden, bf, tile);
        let (label, weights) = (format!("{name}: second layer"), of("feed_forward.w2.weight"));
        self.product(p, b, label, g, &weights, std::slice::from_ref(&weights), (b.hidden, 0), &[(b.projected, 0)], self::flops(&g));
        closing(p, "second norm, gate and sum", "ffn_norm2.weight", 3 * w, mid, from);
    }

    /// A block's large product (`flux2::product`), in bf16 or in 8 bits as the model's `products` say.
    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        p: &mut Plan,
        b: &Buffers,
        label: String,
        g: Gemm,
        name: &str,
        parts: &[String],
        input: (usize, u64),
        rest: &[(usize, u64)],
        flops: f64,
    ) {
        flux2::product(p, self.products, (b.codes, b.code_scales), label, g, name, parts, input, rest, flops);
    }

    /// Whether the attentions' scores are made from bytes: with 8-bit integer products, where a head of 256 is
    /// taken whole (`bounded`; the scores of bytes are a token's whole head).
    pub fn int8_scores(&self) -> bool {
        self.products.int8_scores() && self.bounded.is_some()
    }

    /// The blocks' attention over the stream. Bounded, a head of 256 is taken whole; otherwise as two parts of 128
    /// (the scores summed over both, a workgroup making one part of the result), which on a Quadro RTX 6000 runs as
    /// fast as a whole head that keeps a running largest score (17.5 ms an attention at 1024 x 1024, against 13.8
    /// bounded: `attn_bench`, 18 December 2026).
    pub fn attention(&self) -> Attention {
        let w = Self::WIDTH;
        let parts = if self.bounded.is_some() { 1 } else { 2 };
        Attention {
            heads: Self::HEADS,
            tokens: self.all(),
            dim: Self::DIM / parts,
            elem: Elem::Bf16,
            scale: 1.0 / (Self::DIM as f32).sqrt(),
            stride: 3 * w,
            q_at: 0,
            k_at: w,
            v_at: 2 * w,
            out_stride: w,
            out_offset: 0,
            threads: 256,
            rows: 128,
            keys: SingleBlock::KEYS,
            narrow: 32,
            bounded: self.bounded.is_some(),
            shift: self.bounded.unwrap_or(0.0),
            reload: parts > 1,
            kv_group: 1,
            causal: false,
            limit: false,
            parts,
            walk: SingleBlock::WALK,
            kv_tokens: 0,
            kv_stride: 0,
            int8: self.int8_scores(),
        }
    }

    /// The largest score the blocks' attention can give, from each block's learnt scales of the queries and of
    /// the keys (normed heads of 256: `|score| <= 16 * |q scale| * |k scale|`). `SingleBlock::shift` of the largest
    /// block's is the plan's `bounded`; the published weights' is 71.2 (block 27; the others under 50).
    pub fn score_bound(query_scales: &[f32], key_scales: &[f32]) -> f32 {
        let largest = |s: &[f32]| s.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        (Self::DIM as f32).sqrt() * largest(query_scales) * largest(key_scales)
    }

    /// Each pair's axis (0 time, 1 row, 2 column): Qwen3-VL's interleaved layout.
    pub fn axis(pair: u32) -> usize {
        let [_, rows, cols] = Self::SECTIONS;
        if pair % 3 == 1 && pair < 3 * rows {
            1
        } else if pair % 3 == 2 && pair < 3 * cols {
            2
        } else {
            0
        }
    }

    /// The `turns` buffer for a picture of `rows` x `cols` tokens: for each row of the stream, the cos then the
    /// sin of each of a head's 128 pairs. The picture's token at (row, column) is at (65536, 65536 + row, 65536 +
    /// column), the prompt's `n`-th at (n, n, n). As the reference computes them: the frequencies and their
    /// products with the places in floats (the places past 65536 are where that matters), the cos and sin of
    /// those.
    pub fn turns(&self, rows: u32, cols: u32) -> Vec<f32> {
        assert_eq!(rows * cols, self.img, "the picture's tokens");
        let pairs = Self::DIM / 2;
        let frequencies: Vec<f32> = (0..pairs).map(|i| 1.0 / (Self::THETA.powf((2 * i) as f64 / Self::DIM as f64) as f32)).collect();
        let start = Self::PICTURE_PLACE;
        let picture = (0..rows).flat_map(|r| (0..cols).map(move |c| [start, start + r, start + c]));
        let prompt = (0..self.prompt).map(|n| [n, n, n]);
        let mut turns = Vec::with_capacity((self.all() * Self::DIM) as usize);
        for place in picture.chain(prompt) {
            for (pair, frequency) in frequencies.iter().enumerate() {
                let angle = (place[Self::axis(pair as u32)] as f32 * frequency) as f64;
                turns.extend([angle.cos() as f32, angle.sin() as f32]);
            }
        }
        turns
    }

    /// The `image.bias` and `prompt.bias` buffers (bf16): the picture's layer's bias and the prompt's, each with
    /// the rows that say what a token is added (`embed_image_indicator`: row 1 for the picture's tokens, row 0 for
    /// the prompt's; `reference_latent_indicator`: row 0 for both, neither being a reference picture's).
    /// Arguments: the file's `input_proj.bias`, `llm_cond_proj.bias`, `embed_image_indicator.weight`,
    /// `reference_latent_indicator.weight`, bf16.
    pub fn biases(image: &[u8], prompt: &[u8], indicator: &[u8], reference: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let w = Self::WIDTH as usize;
        let numbers = |bytes: &[u8]| -> Vec<f32> { bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect() };
        let (image, prompt, indicator, reference) = (numbers(image), numbers(prompt), numbers(indicator), numbers(reference));
        assert!(image.len() == w && prompt.len() == w, "the layers' biases are {w} wide");
        assert!(indicator.len() == 2 * w && reference.len() == 2 * w, "the indicators are two rows of {w}");
        let summed =
            |bias: &[f32], kind: &[f32]| -> Vec<u8> { (0..w).flat_map(|i| to_bf16(bias[i] + kind[i] + reference[i]).to_le_bytes()).collect() };
        (summed(&image, &indicator[w..]), summed(&prompt, &indicator[..w]))
    }

    /// The `context` buffer from the text encoder's 13 states of the prompt (each `prompt` rows of 4096 bf16, in
    /// `Qwen3::IDEOGRAM`'s order): a token's numbers are its states' interleaved, the 13 states' first numbers,
    /// then their second numbers, and so on (the reference stacks the states last and flattens); zeros past the
    /// prompt, to `txt()` rows.
    pub fn context(&self, states: &[&[u8]]) -> Vec<u8> {
        let (width, taps) = (4096usize, states.len());
        assert_eq!(taps * width, Self::CONTEXT as usize, "13 states of 4096");
        let row = Self::CONTEXT as usize * 2;
        let mut bytes = vec![0u8; self.txt() as usize * row];
        for (tap, state) in states.iter().enumerate() {
            assert_eq!(state.len(), self.prompt as usize * width * 2, "a state is the prompt's {} tokens", self.prompt);
            for (token, numbers) in state.as_chunks::<2>().0.chunks_exact(width).enumerate() {
                for (i, number) in numbers.iter().enumerate() {
                    let at = token * row + (i * taps + tap) * 2;
                    bytes[at..at + 2].copy_from_slice(number);
                }
            }
        }
        bytes
    }

    /// The times of a sampling in `steps` steps of a picture of `height` x `width` pixels, from the noise (near 0)
    /// to the picture (near 1): the reference's logit-normal schedule (`get_schedule_for_resolution`, preset
    /// `V4_6_TURBO_12`) at evenly spaced points, last to first. Floats, as the reference ends with them.
    pub fn schedule(steps: u32, height: u32, width: u32) -> Vec<f32> {
        let mean = MU + ALPHA * ((height as f64 * width as f64) / (512.0 * 512.0)).ln();
        let (low, high) = (1.0 / (1.0 + (0.5 * LOGSNR_MAX).exp()), 1.0 / (1.0 + (0.5 * LOGSNR_MIN).exp()));
        // The points as `torch.linspace` makes them in floats: from the start below the half, from the end after.
        let step = 1.0f32 / steps as f32;
        let point = |i: u32| if i < steps.div_ceil(2) { step * i as f32 } else { 1.0 - step * (steps - i) as f32 };
        let time = |u: f32| -> f32 {
            let z = inverse_normal(u as f64);
            let y = mean + STD * z;
            let t = 1.0 - 1.0 / (1.0 + (-y).exp());
            t.clamp(low, high) as f32
        };
        (0..=steps).rev().map(|i| time(point(i))).collect()
    }

    /// The `steps` buffer: for each step, how far it moves the state along the velocity (the next time less this
    /// one, as the reference subtracts the two floats).
    pub fn steps(times: &[f32]) -> Vec<u8> {
        let mut rows = Vec::with_capacity(times.len() * Self::STEP_ROW as usize);
        for pair in times.windows(2) {
            rows.extend(((pair[1] as f64 - pair[0] as f64) as f32).to_le_bytes());
            rows.extend(1f32.to_le_bytes());
            rows.resize(rows.len().next_multiple_of(Self::STEP_ROW as usize), 0);
        }
        rows
    }

    /// A sampling's tokens as FLUX.2's decoder takes them (`flux2_vae::Decoder::tokens`' order: a channel's four
    /// pixels together) from the model's (a pixel's 32 channels together).
    pub fn decoder_tokens(tokens: &[f32]) -> Vec<f32> {
        let (c, n) = (Self::CHANNELS as usize, Self::LATENT as usize);
        assert!(tokens.len().is_multiple_of(n), "tokens of 128");
        let mut out = vec![0f32; tokens.len()];
        for (token, numbers) in tokens.chunks_exact(n).enumerate() {
            for (i, v) in numbers.iter().enumerate() {
                out[token * n + (i % c) * 4 + i / c] = *v;
            }
        }
        out
    }

    /// The model's tokens of a picture's latents as FLUX.2's encoder makes them (32 channels of `2 rows` x `2 cols`,
    /// channel by channel): what `decoder_tokens` and `decoder_latents` undo.
    pub fn picture_tokens(latents: &[f32], rows: u32, cols: u32) -> Vec<f32> {
        let (c, h, w) = (Self::CHANNELS as usize, 2 * rows as usize, 2 * cols as usize);
        assert_eq!(latents.len(), c * h * w, "the latents are 32 channels of {h} x {w}");
        let mut out = vec![0f32; latents.len()];
        for (i, v) in latents.iter().enumerate() {
            let (ch, y, x) = (i / (h * w), i / w % h, i % w);
            let slot = (y % 2 * 2 + x % 2) * c + ch;
            out[((y / 2) * (w / 2) + x / 2) * 4 * c + slot] = (v - LATENT_SHIFT[slot]) / LATENT_SCALE[slot];
        }
        out
    }

    /// The decoder's `bn.scale+shift` buffer for Ideogram's latents: the model's latents are FLUX.2's less
    /// `LATENT_SHIFT`, divided by `LATENT_SCALE` (each number of a token its own), in the decoder's order.
    pub fn decoder_latents() -> Vec<u8> {
        let (c, n) = (Self::CHANNELS as usize, Self::LATENT as usize);
        let slot = |s: usize| (s % 4) * c + s / 4;
        let scales = (0..n).map(|s| LATENT_SCALE[slot(s)]);
        let shifts = (0..n).map(|s| LATENT_SHIFT[slot(s)]);
        scales.chain(shifts).flat_map(|v| v.to_le_bytes()).collect()
    }
}

fn flops(g: &Gemm) -> f64 {
    2.0 * g.m as f64 * g.n as f64 * g.k as f64
}

/// The weight buffer of that name, made the first time it is asked for.
fn weight(p: &mut Plan, name: &str, bytes: u64) -> usize {
    p.find(name).unwrap_or_else(|| p.buffer(name, bytes, Kind::Weight))
}

/// The sampling as its makers set it (`PRESETS_4_6["V4_6_TURBO_12"]`): 12 steps, no guidance, the schedule's mean
/// `MU` at 512 x 512 moved by `ALPHA` times the logarithm of the pixels' ratio, its spread `STD`.
pub const STEPS: u32 = 12;
pub const MU: f64 = 1.25;
pub const STD: f64 = 2.25;
pub const ALPHA: f64 = 0.25;
/// The schedule's times are kept within the ones these log signal-to-noise ratios give.
const LOGSNR_MIN: f64 = -15.0;
const LOGSNR_MAX: f64 = 18.0;

/// The point below which a normal draw falls with probability `p`: Wichura's algorithm AS241 (as Python's
/// `statistics.NormalDist.inv_cdf`), within a few units of the last place of a double. Infinite at 0 and 1. (Its
/// constants as published, past a double's digits.)
#[allow(clippy::excessive_precision)]
pub fn inverse_normal(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let poly = |r: f64, c: &[f64]| c.iter().fold(0.0, |sum, k| sum * r + k);
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        let num = poly(
            r,
            &[
                2.509_080_928_730_122_7e3,
                3.343_057_558_358_812_8e4,
                6.726_577_092_700_870_1e4,
                4.592_195_393_154_987_1e4,
                1.373_169_376_550_946_1e4,
                1.971_590_950_306_551_4e3,
                1.331_416_678_917_843_8e2,
                3.387_132_872_796_366_6,
            ],
        );
        let den = poly(
            r,
            &[
                5.226_495_278_852_854_6e3,
                2.872_908_573_572_194_3e4,
                3.930_789_580_009_271_1e4,
                2.121_379_430_158_659_6e4,
                5.394_196_021_424_751_1e3,
                6.871_870_074_920_579_1e2,
                4.231_333_070_160_091_1e1,
                1.0,
            ],
        );
        return q * num / den;
    }
    let r = if q <= 0.0 { p } else { 1.0 - p };
    let r = (-r.ln()).sqrt();
    let x = if r <= 5.0 {
        let r = r - 1.6;
        let num = poly(
            r,
            &[
                7.745_450_142_783_414_1e-4,
                2.272_384_498_926_918_5e-2,
                2.417_807_251_774_506_1e-1,
                1.270_458_252_452_368_4,
                3.647_848_324_763_204_6,
                5.769_497_221_460_691_4,
                4.630_337_846_156_545_3,
                1.423_437_110_749_683_6,
            ],
        );
        let den = poly(
            r,
            &[
                1.050_750_071_644_416_8e-9,
                5.475_938_084_995_344_9e-4,
                1.519_866_656_361_645_7e-2,
                1.481_039_764_274_800_7e-1,
                6.897_673_349_851_000_5e-1,
                1.676_384_830_183_803_8,
                2.053_191_626_637_758_8,
                1.0,
            ],
        );
        num / den
    } else {
        let r = r - 5.0;
        let num = poly(
            r,
            &[
                2.010_334_399_292_288_1e-7,
                2.711_555_568_743_487_6e-5,
                1.242_660_947_388_078_4e-3,
                2.653_218_952_657_612_3e-2,
                2.965_605_718_285_048_9e-1,
                1.784_826_539_917_291_3,
                5.463_784_911_164_114_4,
                6.657_904_643_501_103_8,
            ],
        );
        let den = poly(
            r,
            &[
                2.044_263_103_389_939_8e-15,
                1.421_511_758_316_445_9e-7,
                1.846_318_317_510_054_7e-5,
                7.868_691_311_456_132_6e-4,
                1.487_536_129_085_061_5e-2,
                1.369_298_809_227_358_1e-1,
                5.998_322_065_558_879_4e-1,
                1.0,
            ],
        );
        num / den
    };
    if q < 0.0 { -x } else { x }
}

/// The timestep's vector, on the CPU: sines of the time, two layers with `silu` between (4608 wide), a layer to
/// 512 and `silu`, in bf16 as the reference computes it.
pub struct TimeEmbed {
    first: (Vec<f32>, Vec<f32>),
    second: (Vec<f32>, Vec<f32>),
    to_vec: (Vec<f32>, Vec<f32>),
}

impl TimeEmbed {
    /// From the file's `t_embedding.mlp_in`, `t_embedding.mlp_out` and `adaln_proj` (each its weight and bias,
    /// bf16).
    pub fn new(first: [&[u8]; 2], second: [&[u8]; 2], to_vec: [&[u8]; 2]) -> TimeEmbed {
        let numbers = |bytes: &[u8]| -> Vec<f32> { bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect() };
        let (e, t) = (Ideogram::EMBEDDING as usize, Ideogram::TIME as usize);
        assert!(first[0].len() == e * e * 2 && first[1].len() == e * 2, "t_embedding.mlp_in is 4608 x 4608 with its bias");
        assert!(second[0].len() == e * e * 2 && second[1].len() == e * 2, "t_embedding.mlp_out is 4608 x 4608 with its bias");
        assert!(to_vec[0].len() == t * e * 2 && to_vec[1].len() == t * 2, "adaln_proj is 512 x 4608 with its bias");
        let pair = |[w, b]: [&[u8]; 2]| (numbers(w), numbers(b));
        TimeEmbed { first: pair(first), second: pair(second), to_vec: pair(to_vec) }
    }

    /// The vector at time `t` (0 is noise, 1 the picture): the time rounded to bf16 as the model takes it, its
    /// sines and cosines (of `10000 t` times frequencies from 1 to 1/10000) in floats, then the layers.
    pub fn embedded(&self, t: f32) -> Vec<f32> {
        let round = |x: f32| from_bf16(to_bf16(x));
        let silu = |v: f32| round(v / (1.0 + (-v).exp()));
        let half = Ideogram::EMBEDDING as usize / 2;
        let scaled = 1e4f32 * round(t);
        let step = -(10000f64.ln() / (half - 1) as f64) as f32;
        let angles: Vec<f32> = (0..half).map(|i| scaled * (i as f32 * step).exp()).collect();
        let sines: Vec<f32> =
            angles.iter().map(|a| round((*a as f64).sin() as f32)).chain(angles.iter().map(|a| round((*a as f64).cos() as f32))).collect();
        let layer = |x: &[f32], (weights, bias): &(Vec<f32>, Vec<f32>)| -> Vec<f32> {
            weights
                .chunks_exact(x.len())
                .zip(bias)
                .map(|(row, b)| {
                    let mut sums = [0f32; 8];
                    for (a, v) in row.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
                        for i in 0..8 {
                            sums[i] += a[i] * v[i];
                        }
                    }
                    round(sums.iter().sum::<f32>() + b)
                })
                .collect()
        };
        let middle: Vec<f32> = layer(&sines, &self.first).into_iter().map(silu).collect();
        let embedded = layer(&middle, &self.second);
        layer(&embedded, &self.to_vec).into_iter().map(silu).collect()
    }

    /// The plan's `vec` rows for a time: the vector, then its `silu`.
    pub fn vec(&self, t: f32) -> Vec<u8> {
        let o = Ideogram::TIME as usize;
        let mut bytes = vec![0u8; Ideogram::VEC_ROWS as usize * o * 2];
        for (i, v) in self.embedded(t).into_iter().enumerate() {
            bytes[2 * i..2 * i + 2].copy_from_slice(&to_bf16(v).to_le_bytes());
            let silu = v / (1.0 + (-v).exp());
            bytes[2 * (o + i)..2 * (o + i) + 2].copy_from_slice(&to_bf16(silu).to_le_bytes());
        }
        bytes
    }
}

/// The statistics the model's latents are normalised by (ideogram-oss/ideogram4.6 `latent_norm.py`, Apache-2.0):
/// FLUX.2's latents less the shift, divided by the scale, each number of a token (a pixel's 32 channels, four
/// pixels) its own.
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
pub const LATENT_SHIFT: [f32; 128] = [
    0.01984364, 0.10149707, 0.29689495, 0.27188619, -0.21445648, -0.15979549, 0.05021099, -0.15083604,
    -0.15360136, -0.20131799, 0.01922352, 0.0622626, 0.10140969, -0.06739428, 0.3758261, -0.233712,
    0.35164491, -0.02590912, -0.0271935, -0.10833897, -0.1476848, -0.01130957, -0.2298372, 0.23526423,
    -0.10893522, 0.11957631, 0.04047799, 0.3134589, -0.17225064, -0.18646109, -0.34691978, -0.03571246,
    0.02583857, 0.10190072, 0.28402294, 0.26952152, -0.21634675, -0.17938656, 0.04358909, -0.15007621,
    -0.1548502, -0.18971131, 0.02710861, 0.05609494, 0.10697846, -0.06854968, 0.38167698, -0.24269937,
    0.35705471, -0.03063305, -0.02946109, -0.11244286, -0.14336038, -0.01362137, -0.21863696, 0.23228983,
    -0.11739769, 0.11693044, 0.02563311, 0.31356594, -0.17420591, -0.19006285, -0.34905377, -0.04025005,
    0.01924137, 0.07652984, 0.2995608, 0.2628057, -0.22011674, -0.12715361, 0.04879879, -0.14075719,
    -0.15935895, -0.2123584, 0.01974813, 0.05523547, 0.10011992, -0.06428964, 0.37781868, -0.21491644,
    0.34254215, -0.03153528, -0.0310082, -0.10761415, -0.14730405, -0.02475182, -0.2285588, 0.2515081,
    -0.10445128, 0.12446, 0.07062869, 0.30880162, -0.18016875, -0.18869164, -0.34533499, -0.0129177,
    0.02578168, 0.07993659, 0.28642181, 0.26038408, -0.22459419, -0.14820155, 0.04059549, -0.14043529,
    -0.16111187, -0.2020305, 0.02602069, 0.04852717, 0.10432153, -0.06309942, 0.38402443, -0.22397003,
    0.34814481, -0.03774432, -0.03381438, -0.11245691, -0.14128767, -0.02853208, -0.21752016, 0.24872463,
    -0.11399775, 0.1222687, 0.05620835, 0.309178, -0.18065738, -0.19401479, -0.34495114, -0.01760592,
];
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
pub const LATENT_SCALE: [f32; 128] = [
    1.63933691, 1.70204478, 1.73642566, 1.90004803, 1.6675316, 1.69059584, 1.56853198, 1.62314944,
    1.89106626, 1.58086668, 1.60822129, 1.60962993, 1.63322129, 1.56074359, 1.73419528, 1.7919265,
    1.64040632, 1.66802808, 1.60390303, 1.75480492, 1.63187587, 1.64334594, 1.61722884, 1.60146046,
    1.63459219, 1.55291476, 1.68771497, 1.68415657, 1.78966054, 1.66631641, 1.65626686, 1.65976433,
    1.63487607, 1.69513249, 1.72933756, 1.91310663, 1.67035057, 1.72286863, 1.56719251, 1.61934825,
    1.88628859, 1.56911539, 1.59455129, 1.60829869, 1.62470611, 1.56052853, 1.73677003, 1.77563606,
    1.63732541, 1.66370527, 1.59508952, 1.75153949, 1.63029275, 1.64517667, 1.61659342, 1.59722044,
    1.64103121, 1.5408531, 1.68610394, 1.67772755, 1.78998563, 1.66621713, 1.65458955, 1.66041308,
    1.64710857, 1.68163503, 1.74000294, 1.92784786, 1.67411194, 1.67395548, 1.57406532, 1.62199356,
    1.87618195, 1.5584375, 1.57438785, 1.61711053, 1.63094305, 1.55644029, 1.73124302, 1.80666627,
    1.6463621, 1.65932006, 1.60816188, 1.75682671, 1.64695873, 1.63121722, 1.61380832, 1.60478651,
    1.63396035, 1.53505068, 1.65534289, 1.67132281, 1.80317197, 1.6767314, 1.65700938, 1.68426259,
    1.65339716, 1.67540638, 1.73298504, 1.94067348, 1.67893609, 1.70635117, 1.5730906, 1.61928553,
    1.87148809, 1.56244866, 1.56697152, 1.61584394, 1.62759496, 1.55480378, 1.73484107, 1.79055143,
    1.64688773, 1.66121492, 1.60135887, 1.75254572, 1.64798332, 1.62989921, 1.61381592, 1.60792883,
    1.63939668, 1.53075757, 1.65371318, 1.66801185, 1.80029087, 1.67591476, 1.65655173, 1.68533454,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ideogram_s_transformer_is_laid_out_whole() {
        let model = Ideogram { prompt: 37, img: 4096, bounded: None, sampling: Some(12), products: Products::Bf16 };
        assert_eq!((model.txt(), model.all()), (128, 4133));
        let plan = model.plan();
        // Every tensor of the published file but the timestep's layers (on the CPU), the reference pictures'
        // layer and indicator, and the two biases and the picture's indicator (given as `image.bias` and
        // `prompt.bias`).
        let tensors: usize = plan.buffers.iter().filter(|b| b.kind == Kind::Weight).map(|b| b.tensors().len()).sum();
        assert_eq!(tensors, 34 * 15 + 1 + 1 + 1 + 2 + 2);
        let (w, h, l, c, t) = (4608u64, 12288u64, 128u64, 53248u64, 512u64);
        let block = 4 * w * w + 3 * w * h + 4 * w + 2 * 256 + 4 * w * t + 4 * w;
        let numbers = 34 * block + c + w * c + w * l + (w * t + w) + (l * w + l);
        assert_eq!(plan.bytes(Kind::Weight), 2 * numbers);
        // Published: 9 281 661 568 numbers; less the time's layers, the reference pictures' layer, the biases and
        // the indicators.
        let rest = 2 * (w * w + w) + (t * w + t) + (512 * w + w) + w + w + 2 * w + 2 * w;
        assert_eq!(numbers + rest, 18_563_323_136 / 2);
        let prompt = Ideogram::prompt_calls(&plan);
        assert_eq!((prompt, plan.calls.last().unwrap().label.as_str()), (2, "step"));
        assert_eq!(plan.calls.len(), 2 + 2 + 34 * 11 + 3 + 1);
        // Bounded, a head is one part of 256; otherwise two of 128, the queries read again.
        let (whole, halves) = (Ideogram { bounded: Some(1.2), ..model }.attention(), model.attention());
        // In 8-bit integers the scores are from bytes only where a head is taken whole.
        let eight = Ideogram { products: Products::I8, ..model };
        assert!(!eight.int8_scores() && Ideogram { bounded: Some(1.2), ..eight }.int8_scores());
        let codes: u64 = eight.plan().buffers.iter().filter(|b| b.kind == Kind::Input && b.name.ends_with(".codes")).map(|b| b.bytes).sum();
        assert_eq!(codes, 34 * (4 * 4608 * 4608 + 3 * 4608 * 12288));
        let plan = Ideogram { products: Products::I8, bounded: Some(1.2), ..model }.plan();
        assert!(plan.find("qk.codes").is_some());
        assert_eq!((whole.dim, whole.parts, whole.shift, whole.reload), (256, 1, 1.2, false));
        assert_eq!((halves.dim, halves.parts, halves.bounded, halves.reload), (128, 2, false, true));
    }

    #[test]
    fn the_places_interleave_their_axes() {
        // Of the 128 pairs: rows at 1, 4 ... 58, columns at 2, 5 ... 59, time everywhere else.
        let axes: Vec<usize> = (0..128).map(Ideogram::axis).collect();
        assert_eq!((axes.iter().filter(|a| **a == 1).count(), axes.iter().filter(|a| **a == 2).count()), (20, 20));
        assert_eq!((&axes[..6], axes[58], axes[59], axes[61], axes[62]), (&[0, 1, 2, 0, 1, 2][..], 1, 2, 0, 0));
        let model = Ideogram { prompt: 3, img: 2 * 64, bounded: None, sampling: None, products: Products::Bf16 };
        let turns = model.turns(2, 64);
        assert_eq!(turns.len(), 131 * 256);
        // The picture's token at row 1, column 5 (the 69th), pair 1 (a row's): 65537 times its frequency.
        let frequency = 1.0 / (5e6f64.powf(2.0 / 256.0) as f32);
        let at = (69 * 128 + 1) * 2;
        assert_eq!(turns[at], ((65537.0f32 * frequency) as f64).cos() as f32);
        // Pair 2 is a column's, pair 3 the time's.
        let column = 1.0 / (5e6f64.powf(4.0 / 256.0) as f32);
        assert_eq!(turns[at + 3], ((65541.0f32 * column) as f64).sin() as f32);
        // The prompt's second token is at 1 on every axis.
        let at = 129 * 256;
        assert_eq!((turns[at], turns[at + 2]), (1f64.cos() as f32, ((1.0 / 5e6f64.powf(2.0 / 256.0) as f32) as f64).cos() as f32));
    }

    #[test]
    fn the_schedule_runs_from_the_noise_to_the_picture() {
        // Python's `statistics.NormalDist().inv_cdf`.
        for (p, want) in [(0.5, 0.0), (0.0833333358168602, -1.3829941109015567), (0.975, 1.9599639845400536), (1e-10, -6.361340902404056)] {
            assert!((inverse_normal(p) - want).abs() < 1e-14 * want.abs().max(1.0), "{p}: {}", inverse_normal(p));
        }
        let times = Ideogram::schedule(12, 1024, 1024);
        assert_eq!(times.len(), 13);
        // The ends are the bounds: 1 / (1 + e^9) and 1 / (1 + e^-7.5).
        assert_eq!((times[0], times[12]), ((1.0 / (1.0 + 9f64.exp())) as f32, (1.0 / (1.0 + (-7.5f64).exp())) as f32));
        assert!(times.windows(2).all(|t| t[0] < t[1]));
        let rows = Ideogram::steps(&times);
        assert_eq!(rows.len(), 12 * 256);
        assert_eq!(f32::from_le_bytes(rows[..4].try_into().unwrap()), (times[1] as f64 - times[0] as f64) as f32);
    }

    #[test]
    fn tokens_and_states_are_laid_out_as_the_reference_s() {
        // A token's number for channel c of pixel p is at p * 32 + c here, c * 4 + p for the decoder.
        let tokens: Vec<f32> = (0..256).map(|i| i as f32).collect();
        let decoder = Ideogram::decoder_tokens(&tokens);
        assert_eq!((decoder[4 * 5 + 2], decoder[128 + 1]), ((2 * 32 + 5) as f32, (128 + 32) as f32));
        let affine = Ideogram::decoder_latents();
        let float = |i: usize| f32::from_le_bytes(affine[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!((float(4 * 5 + 2), float(128 + 4 * 5 + 2)), (LATENT_SCALE[2 * 32 + 5], LATENT_SHIFT[2 * 32 + 5]));
        // The context interleaves the states: state s's number i at i * 13 + s.
        let model = Ideogram { prompt: 2, img: 128, bounded: None, sampling: None, products: Products::Bf16 };
        let states: Vec<Vec<u8>> = (0..13).map(|s| (0..2 * 4096).flat_map(|i| to_bf16((s * 10000 + i) as f32).to_le_bytes()).collect()).collect();
        let refs: Vec<&[u8]> = states.iter().map(|s| s.as_slice()).collect();
        let context = model.context(&refs);
        let number = |at: usize| from_bf16(u16::from_le_bytes([context[2 * at], context[2 * at + 1]]));
        assert_eq!(context.len(), 128 * 53248 * 2);
        assert_eq!((number(7 * 13 + 3), number(53248 + 13 + 12)), (from_bf16(to_bf16(30007.0)), from_bf16(to_bf16(124097.0))));
        assert_eq!(number(2 * 53248), 0.0);
    }
}
