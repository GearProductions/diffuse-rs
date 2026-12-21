//! LTX-2.5's sound decoder (`vae/ltx-2.5-audio-vae-bf16.safetensors`: `ltx-core`'s audio autoencoder's decoder,
//! `Vocoder` and `VocoderWithBWE`), written from the makers' code and the file.
//!
//! The audio latents (25 tokens a second, each 8 channels of 16 mel bins) become a stereo log-mel spectrogram (64
//! bins, 100 rows a second: `4 T - 3` rows of `T` tokens) by a decoder of causal 3 x 3 convolutions (each row
//! reads itself and the two before), residual blocks with pixel norms and SiLU, and two doublings in time and
//! frequency. A vocoder (a BigVGAN v2: transposed convolutions and residual blocks of dilated convolutions between
//! anti-aliased Snake activations) makes it 16 kHz. Then its bandwidth is extended to 48 kHz: the 16 kHz sound's own
//! mel spectrogram (a causal STFT by the file's windowed bases) goes through a second, smaller vocoder, whose result
//! is added to the sound resampled three times by a windowed sinc; clamped to [-1, 1] and rounded to bf16 as the
//! makers' pipeline returns it.
//!
//! On the card: the decoder in bf16, as the makers run it; the vocoders' products in halves with sums, residual
//! streams and activations in floats (the makers run them in floats: they say bf16 degrades them). On the CPU, in
//! floats: the mel spectrogram between the two vocoders and the resampling.
//!
//! The decoder's spectrograms are `diffuse_spirv::video::Video`s of time rows (a frame a row, a picture one row of
//! bins high), so a causal 3 x 3 convolution is a 1 x 3 one reading three frames, the first two before the row's;
//! the vocoders' signals are `diffuse_spirv::line::Line`s.

use crate::flux2::{from_bf16, to_bf16};
use anyhow::{Context, Result, ensure};
use diffuse_spirv::Elem;
use diffuse_spirv::gemm::{Conv, Gemm, Plus, Tiling, Window};
use diffuse_spirv::line::{Activation, Line, Mean, SpectrumOut};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::video::{Doubled, Ends, Halved, PixelNorm, SpectrumIn, Video};
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::{Dtype, WeightFile};
use std::time::{Duration, Instant};

const BF: Elem = Elem::Bf16;
const HALF: Elem = Elem::F16;
const F32: Elem = Elem::F32;
/// Rows of zeros around a vocoder's signals: past the widest reach (a kernel of 11 at dilation 5 reaches 25).
const PAD: u32 = 32;
/// A latent token: 8 channels of 16 bins.
const LATENT: u32 = 8;
const BINS: u32 = 16;
/// The latent's channels on the card: padded to a product's depth.
const LATENT_WIDE: u32 = 16;
/// The spectrogram's mel bins, and its channels on the card (left and right, padded).
const MELS: u32 = 64;
const SIDES_WIDE: u32 = 16;
/// The vocoder's samples a spectrogram row, the extension's hop (samples of 16 kHz a row of its spectrogram), its
/// STFT's window, and how many times as many samples it makes.
const HOP16: u32 = 160;
const HOP: u32 = 80;
const WINDOW: usize = 512;
const RATIO: u32 = 3;
/// The residual blocks' kernels and dilations (each of a stage's three blocks, three convolutions each).
const KERNELS: [u32; 3] = [3, 7, 11];
const DILATIONS: [u32; 3] = [1, 3, 5];

/// A vocoder's generator: its tensors' prefix, its first convolution's channels (halved at each stage), each
/// stage's upsampling and transposed convolution's kernel.
#[derive(Clone, Copy, Debug)]
struct Generator {
    prefix: &'static str,
    initial: u32,
    rates: &'static [u32],
    kernels: &'static [u32],
}

/// 16 kHz from the spectrogram.
const VOCODER: Generator = Generator { prefix: "vocoder.vocoder", initial: 1536, rates: &[5, 2, 2, 2, 2, 2], kernels: &[11, 4, 4, 4, 4, 4] };
/// 48 kHz's residual from the 16 kHz sound's own spectrogram.
const EXTENSION: Generator = Generator { prefix: "vocoder.bwe_generator", initial: 512, rates: &[6, 5, 2, 2, 2], kernels: &[12, 11, 4, 4, 4] };

impl Generator {
    /// Channels after stage `i` (`None`: before the first), as on the card: padded to a multiple of 16.
    fn channels(&self, after: Option<usize>) -> u32 {
        let c = after.map_or(self.initial, |i| self.initial >> (i + 1));
        c.next_multiple_of(16)
    }
    /// Samples a spectrogram row makes.
    fn upsampling(&self) -> u32 {
        self.rates.iter().product()
    }
}

/// How a weight buffer is made from the file's tensors.
#[derive(Clone, Debug)]
enum Recipe {
    /// A convolution's weights (`[outs][ins][window..]` in the file) with the window first on the card
    /// (`[window][outs][ins]`), outputs and inputs padded with zeros to `outs` and `ins`, as `elem`.
    Taps { name: String, outs: u32, ins: u32, elem: Elem },
    /// A transposed 1-D convolution (`[ins][outs][kernel]` in the file, padding `(kernel - stride) / 2`) as a
    /// convolution of three taps (the input rows before, at and after) to `stride` phases of `outs` outputs, halves.
    Phases { name: String, stride: u32, kernel: u32, outs: u32, ins: u32 },
    /// A bias padded to `outs`, `times` over (a transposed convolution's phases), as `elem`.
    Bias { name: String, outs: u32, times: u32, elem: Elem },
    /// A Snake activation's parameters (`Activation`'s, floats): `exp(alpha)`, `1 / exp(beta)`, both rounded to
    /// bf16 when `rounded` (as PyTorch computes them from bf16 parameters), and the two filters.
    Snake { name: String, channels: u32, rounded: bool },
    /// Tensors as floats, one after another.
    Floats(Vec<String>),
}

/// How to fill a plan's weight buffers (by their places in the plan).
pub struct Recipes(Vec<(usize, Recipe)>);

/// A plan and how to fill its weights.
pub struct Built {
    pub plan: Plan,
    pub recipes: Recipes,
}

/// The tiles of a product of `m` rows: workgroups of 128 x 128 where the sizes allow it.
fn tiling(m: u32, outs: u32, ins: u32) -> Tiling {
    if m >= 128 && outs >= 128 && ins.is_multiple_of(64) {
        Tiling::workgroup(128, 128, 128, 64)
    } else {
        Tiling::subgroup((m / 16).clamp(1, 4), (outs / 16).min(4), 16)
    }
}

/// A plan as it is built, with buffers grown to their largest use.
struct Build {
    p: Plan,
    recipes: Vec<(usize, Recipe)>,
    /// Bytes before a spectrogram's first row in its buffer: room for two rows of zeros before it (a causal
    /// convolution reads them) at every size (`Spectra`).
    zero: u64,
    snake_rounded: bool,
    split: bool,
}

impl Build {
    fn grow(&mut self, buffer: usize, bytes: u64) {
        let space = &mut self.p.buffers[buffer];
        space.bytes = space.bytes.max(bytes);
    }

    fn scratch(&mut self, name: &str) -> usize {
        self.p.buffer(name, 0, Kind::Scratch)
    }

    fn weight(&mut self, name: &str, bytes: u64, recipe: Recipe) -> usize {
        let fresh = self.p.find(name).is_none();
        let i = self.p.buffer(name, bytes, Kind::Weight);
        if fresh {
            self.recipes.push((i, recipe));
        }
        i
    }

    // The decoder's spectrograms. Row `r` of a spectrogram is in slot `r + 2` of its buffer, slot 2 starting
    // `zero` bytes in; slots 0 and 1 are zeros (never written but with zeros). As a `Video` (frame `f` in slot
    // `f + 1`) it is bound a slot early: `at(video, channels, 1)`.

    /// Where to bind a buffer for a kernel that walks from slot `slot` (counting the two of zeros), its `lead`
    /// pixels before.
    fn at(&self, video: Video, channels: u32, slot: u32) -> u64 {
        let unit = channels as u64 * BF.bytes() as u64;
        let (per_slot, lead) = (video.image.pixels() as u64 * unit, video.image.lead() as u64 * unit);
        self.zero + slot as u64 * per_slot - 2 * per_slot - lead
    }

    /// Bytes of a buffer that holds `video` (its frames and the slot after them, as a `Video` bound by `at`).
    fn end(&self, video: Video, channels: u32) -> u64 {
        self.at(video, channels, 1) + video.bytes(channels, BF)
    }

    /// A causal 3 x 3 convolution (`{name}.conv.weight` and `.bias`) of `from` (`ins` channels, read from slot
    /// `first`: 0 for the rows themselves, 1 for the rows of a doubled spectrogram less its first) into `video`'s
    /// rows in `to`, added to `start`'s if there is one.
    #[allow(clippy::too_many_arguments)]
    fn causal(&mut self, name: &str, video: Video, ins: u32, outs: u32, from: usize, first: u32, to: usize, start: Option<usize>) {
        self.grow(to, self.end(video, outs));
        let window = Window { y: 1, x: 0, height: 1, width: 3 };
        let m = video.image.pixels() * video.frames;
        let g = Gemm {
            conv: Some(Conv::video(video.image, window, video.frames, 3)),
            bias: true,
            plus: start.map(|_| Plus::Start),
            panel: 0,
            ..Gemm::new(m, outs, ins, BF, tiling(m, outs, ins))
        };
        let weight = format!("{name}.conv.weight");
        let weights = self.weight(&weight, 9 * (outs * ins) as u64 * 2, Recipe::Taps { name: weight.clone(), outs, ins, elem: BF });
        let bias = format!("{name}.conv.bias");
        let bias = self.weight(&bias, outs as u64 * 2, Recipe::Bias { name: bias.clone(), outs, times: 1, elem: BF });
        let mut binds = vec![(from, self.at(video, ins, first)), (weights, 0), (to, self.at(video, outs, 2))];
        binds.extend(start.map(|s| (s, self.at(video, outs, 2))));
        binds.push((bias, 0));
        let flops = 2.0 * (video.frames * video.image.width) as f64 * (9 * outs) as f64 * ins as f64;
        self.p.call(format!("{name}: convolution"), g.kernel(), g.groups(), &binds, flops);
    }

    /// The pixel norm (eps 1e-6) and SiLU of `from`'s rows into `to`.
    fn pixel_norm(&mut self, name: &str, video: Video, channels: u32, from: usize, to: usize) {
        self.grow(to, self.end(video, channels));
        let k = PixelNorm { video, channels, eps: 1e-6, silu: true, ends: Ends::Zeros, elem: BF };
        let at = self.at(video, channels, 1);
        self.p.call(format!("{name}: pixel norm"), k.kernel(), k.groups(), &[(from, at), (to, at)], 0.0);
    }

    /// A residual block of the decoder from `x` (`ins` channels) into `to` (`outs`): norm, SiLU, convolution,
    /// twice, plus `x` (through a 1 x 1 convolution where the channels change).
    #[allow(clippy::too_many_arguments)]
    fn block(&mut self, name: &str, video: Video, ins: u32, outs: u32, x: usize, to: usize, maps: &Maps) {
        self.pixel_norm(&format!("{name}.norm1"), video, ins, x, maps.normed);
        self.causal(&format!("{name}.conv1"), video, ins, outs, maps.normed, 0, maps.hidden, None);
        self.pixel_norm(&format!("{name}.norm2"), video, outs, maps.hidden, maps.normed);
        let start = if ins == outs {
            x
        } else {
            let name = format!("{name}.nin_shortcut");
            self.grow(maps.shortcut, self.end(video, outs));
            let m = video.image.pixels() * video.frames;
            let g = Gemm {
                conv: Some(Conv::video(video.image, Window::ONE, video.frames, 1)),
                bias: true,
                panel: 0,
                ..Gemm::new(m, outs, ins, BF, tiling(m, outs, ins))
            };
            let weight = format!("{name}.conv.weight");
            let weights = self.weight(&weight, (outs * ins) as u64 * 2, Recipe::Taps { name: weight.clone(), outs, ins, elem: BF });
            let bias = format!("{name}.conv.bias");
            let bias = self.weight(&bias, outs as u64 * 2, Recipe::Bias { name: bias.clone(), outs, times: 1, elem: BF });
            let binds = [(x, self.at(video, ins, 2)), (weights, 0), (maps.shortcut, self.at(video, outs, 2)), (bias, 0)];
            let flops = 2.0 * (video.frames * video.image.width) as f64 * (outs * ins) as f64;
            self.p.call(format!("{name}: convolution"), g.kernel(), g.groups(), &binds, flops);
            maps.shortcut
        };
        self.causal(&format!("{name}.conv2"), video, outs, outs, maps.normed, 0, to, Some(start));
    }

    // The vocoders' lines. A product's input is halves: the high ones, then (`split`) a line of the low ones.

    /// Lines of halves a product's input is: 2 when split.
    fn planes(&self) -> u32 {
        if self.split { 2 } else { 1 }
    }

    /// A 1-D convolution of `taps` taps `step` apart (`weights`, `[taps][outs][ins]`), centred: of `from` (a line of
    /// `len` rows of `ins` halves, `planes` of them) into `to` from byte `to_at` (`m` rows of `outs`, floats), with
    /// `bias` and `start` if given.
    #[allow(clippy::too_many_arguments)]
    fn line_conv(
        &mut self,
        label: String,
        m: u32,
        len: u32,
        planes: u32,
        ins: u32,
        outs: u32,
        taps: u32,
        step: u32,
        from: usize,
        weights: usize,
        to: (usize, u64),
        bias: Option<usize>,
        start: Option<usize>,
    ) {
        let reach = step * (taps - 1) / 2;
        let rows = Line { len, pad: PAD }.rows();
        let conv = if planes == 2 { Conv::split_line(taps, step, rows) } else { Conv::line(taps, step) };
        let g = Gemm {
            conv: Some(conv),
            bias: bias.is_some(),
            plus: start.map(|_| Plus::Start),
            panel: 0,
            out: F32,
            ..Gemm::new(m, outs, ins, HALF, tiling(m, outs, ins))
        };
        let a_at = (PAD - reach) as u64 * ins as u64 * HALF.bytes() as u64;
        let mut binds = vec![(from, a_at), (weights, 0), to];
        binds.extend(start.map(|s| (s, to.1)));
        binds.extend(bias.map(|b| (b, 0)));
        let flops = 2.0 * m as f64 * (taps * outs) as f64 * ins as f64 * planes as f64;
        self.p.call(label, g.kernel(), g.groups(), &binds, flops);
    }

    /// A 1-D convolution of the file (`{name}.weight` and `.bias`) over a line of `len` samples (`planes` of
    /// halves) into `to`'s samples (floats).
    #[allow(clippy::too_many_arguments)]
    fn conv1d(
        &mut self,
        name: &str,
        len: u32,
        planes: u32,
        ins: u32,
        outs: u32,
        kernel: u32,
        dilation: u32,
        from: usize,
        to: usize,
        start: Option<usize>,
    ) {
        let line = Line { len, pad: PAD };
        self.grow(to, line.bytes(outs, F32));
        let weight = format!("{name}.weight");
        let weights = self.weight(&weight, (kernel * outs * ins) as u64 * 2, Recipe::Taps { name: weight.clone(), outs, ins, elem: HALF });
        let bias = format!("{name}.bias");
        let bias = self.weight(&bias, outs as u64 * 4, Recipe::Bias { name: bias.clone(), outs, times: 1, elem: F32 });
        let to_at = line.row_bytes(PAD, outs, F32);
        self.line_conv(format!("{name}: convolution"), len, len, planes, ins, outs, kernel, dilation, from, weights, (to, to_at), Some(bias), start);
    }

    /// The anti-aliased Snake activation `name` of a line of `len` samples (floats) into `to` (halves, split).
    fn snake(&mut self, name: &str, len: u32, channels: u32, from: usize, to: usize) {
        let line = Line { len, pad: PAD };
        self.grow(to, self.planes() as u64 * line.bytes(channels, HALF));
        let k = Activation { line, channels, input: F32, output: HALF, split: self.split };
        let params = self.weight(name, k.parameters() as u64 * 4, Recipe::Snake { name: name.into(), channels, rounded: self.snake_rounded });
        self.p.call(format!("{name}: Snake"), k.kernel(), k.groups(), &[(from, 0), (params, 0), (to, 0)], 0.0);
    }

    /// The mean of `froms` (floats) into `to`: halves (split) for a product, or floats.
    fn mean(&mut self, label: String, len: u32, channels: u32, froms: &[usize], to: usize, halves: bool) {
        let line = Line { len, pad: PAD };
        let output = if halves { HALF } else { F32 };
        let split = halves && self.split;
        self.grow(to, if split { 2 } else { 1 } * line.bytes(channels, output));
        let k = Mean { line, channels, count: froms.len() as u32, input: F32, output, split };
        let mut binds: Vec<(usize, u64)> = froms.iter().map(|f| (*f, 0)).collect();
        binds.push((to, 0));
        self.p.call(label, k.kernel(), k.groups(), &binds, 0.0);
    }

    /// A vocoder's generator from `input` (a line of `len` rows of 128 halves, `input_planes` of them: the left's
    /// 64 mel bins then the right's) into `output` (`len x upsampling` rows of 16 floats, the first two the left and
    /// the right sample).
    fn generator(&mut self, model: Generator, input: usize, input_planes: u32, len: u32, output: usize) {
        let prefix = model.prefix;
        let [x, r1, r2, wide] = ["x", "r1", "r2", "wide"].map(|n| self.scratch(&format!("vocoder.{n}")));
        let finals = ["f0", "f1", "f2"].map(|n| self.scratch(&format!("vocoder.{n}")));
        let [h, mean] = ["h", "mean"].map(|n| self.scratch(&format!("vocoder.{n}")));
        // The first convolution, its result as halves for the first transposed one.
        let channels = model.channels(None);
        self.conv1d(&format!("{prefix}.conv_pre"), len, input_planes, 2 * MELS, channels, 7, 1, input, wide, None);
        self.mean(format!("{prefix}.conv_pre: halves"), len, channels, &[wide], mean, true);
        let (mut len, mut ins) = (len, channels);
        let stages = model.rates.len();
        for (i, (&rate, &kernel)) in model.rates.iter().zip(model.kernels).enumerate() {
            let outs = model.channels(Some(i));
            let next = len * rate;
            // The transposed convolution: three taps to `rate` phases, row q's phases rows q rate.. of the result.
            let name = format!("{prefix}.ups.{i}");
            let to = Line { len: next, pad: PAD };
            self.grow(x, to.bytes(outs, F32));
            let weight = format!("{name}.weight");
            let weights =
                self.weight(&weight, 3 * (rate * outs * ins) as u64 * 2, Recipe::Phases { name: weight.clone(), stride: rate, kernel, outs, ins });
            let bias = format!("{name}.bias");
            let bias = self.weight(&bias, (rate * outs) as u64 * 4, Recipe::Bias { name: bias.clone(), outs, times: rate, elem: F32 });
            let planes = self.planes();
            self.line_conv(
                format!("{name}: transposed"),
                len,
                len,
                planes,
                ins,
                rate * outs,
                3,
                1,
                mean,
                weights,
                (x, to.row_bytes(PAD, outs, F32)),
                Some(bias),
                None,
            );
            len = next;
            // Three residual blocks from the same input, each three pairs of convolutions; their mean.
            for (j, &k) in KERNELS.iter().enumerate() {
                let block = format!("{prefix}.resblocks.{}", 3 * i + j);
                let mut stream = x;
                for (q, &d) in DILATIONS.iter().enumerate() {
                    let into = [r1, r2, finals[j]][q];
                    self.snake(&format!("{block}.acts1.{q}"), len, outs, stream, h);
                    self.conv1d(&format!("{block}.convs1.{q}"), len, planes, outs, outs, k, d, h, wide, None);
                    self.snake(&format!("{block}.acts2.{q}"), len, outs, wide, h);
                    self.conv1d(&format!("{block}.convs2.{q}"), len, planes, outs, outs, k, 1, h, into, Some(stream));
                    stream = into;
                }
            }
            // (Halves for the next transposed convolution; floats for the last activation.)
            self.mean(format!("{prefix} stage {i}: mean"), len, outs, &finals, mean, i + 1 < stages);
            ins = outs;
        }
        self.snake(&format!("{prefix}.act_post"), len, ins, mean, h);
        let weight = format!("{prefix}.conv_post.weight");
        let weights =
            self.weight(&weight, (7 * SIDES_WIDE * ins) as u64 * 2, Recipe::Taps { name: weight.clone(), outs: SIDES_WIDE, ins, elem: HALF });
        let planes = self.planes();
        self.line_conv(format!("{prefix}.conv_post: convolution"), len, len, planes, ins, SIDES_WIDE, 7, 1, h, weights, (output, 0), None, None);
    }
}

/// Bytes for two rows of zeros and a lead before the first row of each of these spectrograms (and their channels).
fn room(uses: &[(Video, u32)]) -> u64 {
    let most = uses.iter().map(|(v, c)| (2 * v.image.pixels() + v.image.lead()) as u64 * *c as u64 * BF.bytes() as u64).max().unwrap();
    most.next_multiple_of(256)
}

/// The decoder's (or the encoder's) spectrogram buffers.
struct Maps {
    normed: usize,
    hidden: usize,
    shortcut: usize,
}

/// LTX-2.5's sound decoder for `tokens` audio tokens (25 a second): `4 tokens - 3` spectrogram rows, 160 samples
/// a row at 16 kHz, three times as many at 48 kHz.
#[derive(Clone, Copy, Debug)]
pub struct AudioDecoder {
    pub tokens: u32,
    /// The Snake activations' `exp(alpha)` and `1 / exp(beta)` rounded to bf16 (`false`: floats). The makers'
    /// vocoder runs under float autocast and computes them in floats: on the fox prompt's sound, from its decoder's
    /// spectrogram, the 16 kHz sound was 66.4 dB from theirs with floats and 37.5 dB rounded.
    pub snake_rounded: bool,
    /// The vocoders' products read each input as two halves, high and low (nearly floats, at twice the work), as
    /// the makers run them in floats; `false`: one half.
    pub split: bool,
}

impl AudioDecoder {
    pub fn new(tokens: u32) -> AudioDecoder {
        AudioDecoder { tokens, snake_rounded: false, split: true }
    }
    /// The decoder's spectrogram rows.
    pub fn rows(&self) -> u32 {
        4 * self.tokens - 3
    }
    /// Samples at 16 kHz.
    pub fn samples16(&self) -> u32 {
        HOP16 * self.rows()
    }
    /// Samples at 48 kHz.
    pub fn samples(&self) -> u32 {
        RATIO * self.samples16()
    }
    /// The rows of the extension's spectrogram.
    pub fn extension_rows(&self) -> u32 {
        self.samples16() / HOP
    }

    /// The spectrograms on the way: the levels' (rows, bins, channels).
    fn levels(&self) -> [(u32, u32, u32); 3] {
        let t = self.tokens;
        [(t, BINS, 512), (2 * t - 1, 2 * BINS, 256), (4 * t - 3, 4 * BINS, 128)]
    }

    /// Room for two rows of zeros and a lead before a spectrogram's first row, for every spectrogram on the way.
    fn zero(&self) -> u64 {
        let t = self.tokens;
        let uses = [
            (Video::new(t, 1, BINS), LATENT_WIDE),
            (Video::new(t, 1, BINS), 512),
            (Video::new(2 * t, 1, 2 * BINS), 512),
            (Video::new(2 * t - 1, 1, 2 * BINS), 512),
            (Video::new(2 * t - 1, 1, 2 * BINS), 256),
            (Video::new(4 * t - 2, 1, 4 * BINS), 256),
            (Video::new(4 * t - 3, 1, 4 * BINS), 256),
            (Video::new(4 * t - 3, 1, 4 * BINS), 128),
            (Video::new(4 * t - 3, 1, 4 * BINS), SIDES_WIDE),
        ];
        room(&uses)
    }

    fn build(&self) -> Build {
        Build { p: Plan::new(), recipes: Vec::new(), zero: self.zero(), snake_rounded: self.snake_rounded, split: self.split }
    }

    /// The decoder and the vocoder: Input `latent` (`tokens` tokens of 128 bf16, a channel's 16 bins after
    /// another's), Output `wave` (`samples16` rows of 16 floats: the left and the right sample, then zeros).
    pub fn vocoder(&self) -> Built {
        ensure_long(self.tokens);
        let mut b = self.build();
        let latent = b.p.buffer("latent", (self.tokens * LATENT * BINS) as u64 * 2, Kind::Input);
        let stats = ["audio_vae.per_channel_statistics.std-of-means", "audio_vae.per_channel_statistics.mean-of-means"].map(String::from);
        let stats = b.weight("audio_vae.per_channel_statistics", (2 * LATENT * BINS) as u64 * 4, Recipe::Floats(stats.to_vec()));
        let [x0, x1, normed, hidden, shortcut, doubled] =
            ["x0", "x1", "normed", "hidden", "shortcut", "doubled"].map(|n| b.scratch(&format!("spectrum.{n}")));
        for buffer in [x0, x1, normed, hidden, shortcut, doubled] {
            b.p.zeros_from(buffer, 0);
        }
        let maps = Maps { normed, hidden, shortcut };
        let [(t, bins, ch), (t1, bins1, ch1), (t0, bins0, ch0)] = self.levels();
        let v = Video::new(t, 1, bins);
        b.grow(x0, b.end(v, LATENT_WIDE));
        let k = SpectrumIn { video: v, latent: LATENT, channels: LATENT_WIDE, elem: BF };
        let at = b.at(v, LATENT_WIDE, 1);
        b.p.call("audio: latents in", k.kernel(), k.groups(), &[(latent, 0), (stats, 0), (x0, at)], 0.0);
        let d = "audio_vae.decoder";
        b.causal(&format!("{d}.conv_in"), v, LATENT_WIDE, ch, x0, 0, x1, None);
        let (mut cur, mut other) = (x1, x0);
        let step = |b: &mut Build, name: String, video: Video, ins: u32, outs: u32, cur: &mut usize, other: &mut usize| {
            b.block(&name, video, ins, outs, *cur, *other, &maps);
            std::mem::swap(cur, other);
        };
        for name in ["mid.block_1", "mid.block_2", "up.2.block.0", "up.2.block.1", "up.2.block.2"] {
            step(&mut b, format!("{d}.{name}"), v, ch, ch, &mut cur, &mut other);
        }
        // Each doubling: nearest neighbours in time and frequency, the convolution, the first row dropped (the
        // convolution's rows read the doubled rows from the second on).
        let upsample = |b: &mut Build, name: String, video: Video, channels: u32, cur: &mut usize, other: &mut usize| {
            let k = Doubled { video, channels, elem: BF };
            let twice = k.result();
            b.grow(doubled, b.end(twice, channels));
            let binds = [(*cur, b.at(video, channels, 1)), (doubled, b.at(twice, channels, 1))];
            b.p.call(format!("{name}: doubled"), k.kernel(), k.groups(), &binds, 0.0);
            let result = Video::new(twice.frames - 1, 1, twice.image.width);
            b.causal(&format!("{name}.conv"), result, channels, channels, doubled, 1, *other, None);
            std::mem::swap(cur, other);
            result
        };
        let v1 = upsample(&mut b, format!("{d}.up.2.upsample"), v, ch, &mut cur, &mut other);
        assert_eq!(v1, Video::new(t1, 1, bins1));
        step(&mut b, format!("{d}.up.1.block.0"), v1, ch, ch1, &mut cur, &mut other);
        for name in ["up.1.block.1", "up.1.block.2"] {
            step(&mut b, format!("{d}.{name}"), v1, ch1, ch1, &mut cur, &mut other);
        }
        let v0 = upsample(&mut b, format!("{d}.up.1.upsample"), v1, ch1, &mut cur, &mut other);
        assert_eq!(v0, Video::new(t0, 1, bins0));
        step(&mut b, format!("{d}.up.0.block.0"), v0, ch1, ch0, &mut cur, &mut other);
        for name in ["up.0.block.1", "up.0.block.2"] {
            step(&mut b, format!("{d}.{name}"), v0, ch0, ch0, &mut cur, &mut other);
        }
        b.pixel_norm(&format!("{d}.norm_out"), v0, ch0, cur, normed);
        b.causal(&format!("{d}.conv_out"), v0, ch0, SIDES_WIDE, normed, 0, other, None);
        // The spectrogram as the vocoder's line.
        let k = SpectrumOut { video: v0, channels: SIDES_WIDE, sides: 2, pad: PAD, input: BF, output: HALF };
        let mel = b.scratch("mel");
        b.grow(mel, k.line().bytes(2 * MELS, HALF));
        let at = b.at(v0, SIDES_WIDE, 1);
        b.p.call("audio: spectrogram out", k.kernel(), k.groups(), &[(other, at), (mel, 0)], 0.0);
        let wave = b.p.buffer("wave", self.samples16() as u64 * SIDES_WIDE as u64 * 4, Kind::Output);
        // (The decoder's spectrogram is bf16: exact in one half.)
        b.generator(VOCODER, mel, 1, self.rows(), wave);
        Built { plan: b.p, recipes: Recipes(b.recipes) }
    }

    /// The bandwidth extension's generator: Input `mel` (a line of `extension_rows` rows of 128 halves between
    /// `PAD` rows of zeros: the left's 64 log-mel bins then the right's), Output `residual` (`samples` rows of 16
    /// floats, the first two the left and the right).
    pub fn extension(&self) -> Built {
        ensure_long(self.tokens);
        let mut b = self.build();
        let rows = self.extension_rows();
        // (Its spectrogram is floats: two halves, when split.)
        let planes = b.planes();
        let mel = b.p.buffer("mel", planes as u64 * Line { len: rows, pad: PAD }.bytes(2 * MELS, HALF), Kind::Input);
        let residual = b.p.buffer("residual", (rows * EXTENSION.upsampling()) as u64 * SIDES_WIDE as u64 * 4, Kind::Output);
        b.generator(EXTENSION, mel, planes, rows, residual);
        Built { plan: b.p, recipes: Recipes(b.recipes) }
    }

    /// A spectrogram (rows of [left, right] bins) as a vocoder's input line: halves between `PAD` rows of zeros,
    /// then (`split`) the line of what each half left out.
    pub fn mel_line(mel: &[[Vec<f32>; 2]], split: bool) -> Vec<u8> {
        let rows = mel.len() as u32;
        let line = Line { len: rows, pad: PAD };
        let plane = line.bytes(2 * MELS, HALF) as usize;
        let mut bytes = vec![0u8; if split { 2 } else { 1 } * plane];
        for (r, sides) in mel.iter().enumerate() {
            for (s, bins) in sides.iter().enumerate() {
                for (m, v) in bins.iter().enumerate() {
                    let at = (((PAD as usize + r) * 2 + s) * MELS as usize + m) * 2;
                    let high = half::f16::from_f32(*v);
                    bytes[at..at + 2].copy_from_slice(&high.to_bits().to_le_bytes());
                    if split {
                        let low = half::f16::from_f32(v - high.to_f32());
                        bytes[plane + at..plane + at + 2].copy_from_slice(&low.to_bits().to_le_bytes());
                    }
                }
            }
        }
        bytes
    }
}

/// LTX-2.5's sound encoder for a spectrogram of `rows` rows (100 a second, `ltx_listen::log_mel`): the decoder's mirror,
/// two residual blocks a level and two halvings in time and frequency, to a quarter as many latent tokens.
#[derive(Clone, Copy, Debug)]
pub struct AudioEncoder {
    pub rows: u32,
}

impl AudioEncoder {
    /// The latent tokens it makes.
    pub fn tokens(&self) -> u32 {
        self.rows.div_ceil(2).div_ceil(2)
    }

    /// The result in its buffer: a frame a token, a picture one row of 16 bins.
    pub fn result(&self) -> Video {
        Video::new(self.tokens(), 1, BINS)
    }

    /// The first byte of the result's first slot, bound as a `Video`, and its channels (the first 8 the means).
    pub fn result_at(&self) -> (u64, u32) {
        (self.build().at(self.result(), LATENT_WIDE, 1), LATENT_WIDE)
    }

    fn build(&self) -> Build {
        let [v0, v1, v2] = [(self.rows, MELS), (self.rows.div_ceil(2), MELS / 2), (self.tokens(), BINS)].map(|(t, bins)| Video::new(t, 1, bins));
        let uses = [(v0, SIDES_WIDE), (v0, 128), (v1, 128), (v1, 256), (v2, 256), (v2, 512), (v2, LATENT_WIDE)];
        Build { p: Plan::new(), recipes: Vec::new(), zero: room(&uses), snake_rounded: false, split: false }
    }

    /// The encoder: Inputs `mel` (each row's 64 log-mel bins of the left then of the right, bf16) and `as_is` (128
    /// ones then 128 zeros, floats), Output `encoded` (`result`, bound at `result_at`; not normalized).
    pub fn encoder(&self) -> Built {
        assert!(self.tokens() >= 5, "a sound of {} rows is too short to encode (17 at least)", self.rows);
        let mut b = self.build();
        let mel = b.p.buffer("mel", (self.rows * 2 * MELS) as u64 * 2, Kind::Input);
        let as_is = b.p.buffer("as_is", (4 * MELS) as u64 * 4, Kind::Input);
        let [x0, x1, normed, hidden, shortcut, whole] =
            ["x0", "x1", "normed", "hidden", "shortcut", "whole"].map(|n| b.scratch(&format!("spectrum.{n}")));
        let encoded = b.p.buffer("encoded", 0, Kind::Output);
        for buffer in [x0, x1, normed, hidden, shortcut, whole] {
            b.p.zeros_from(buffer, 0);
        }
        let maps = Maps { normed, hidden, shortcut };
        let mut v = Video::new(self.rows, 1, MELS);
        b.grow(x0, b.end(v, SIDES_WIDE));
        let k = SpectrumIn { video: v, latent: 2, channels: SIDES_WIDE, elem: BF };
        let at = b.at(v, SIDES_WIDE, 1);
        b.p.call("audio: spectrogram in", k.kernel(), k.groups(), &[(mel, 0), (as_is, 0), (x0, at)], 0.0);
        let e = "audio_vae.encoder";
        b.causal(&format!("{e}.conv_in"), v, SIDES_WIDE, 128, x0, 0, x1, None);
        let (mut cur, mut other, mut ins) = (x1, x0, 128);
        for (level, outs) in [128, 256, 512].into_iter().enumerate() {
            for block in 0..2 {
                b.block(&format!("{e}.down.{level}.block.{block}"), v, ins, outs, cur, other, &maps);
                std::mem::swap(&mut cur, &mut other);
                ins = outs;
            }
            if level < 2 {
                let name = format!("{e}.down.{level}.downsample");
                b.causal(&name, v, ins, ins, cur, 0, whole, None);
                let k = Halved { video: v, channels: ins, elem: BF };
                let half = k.result();
                b.grow(other, b.end(half, ins));
                let binds = [(whole, b.at(v, ins, 1)), (other, b.at(half, ins, 1))];
                b.p.call(format!("{name}: halved"), k.kernel(), k.groups(), &binds, 0.0);
                std::mem::swap(&mut cur, &mut other);
                v = half;
            }
        }
        for name in ["mid.block_1", "mid.block_2"] {
            b.block(&format!("{e}.{name}"), v, ins, ins, cur, other, &maps);
            std::mem::swap(&mut cur, &mut other);
        }
        b.pixel_norm(&format!("{e}.norm_out"), v, ins, cur, normed);
        b.causal(&format!("{e}.conv_out"), v, ins, LATENT_WIDE, normed, 0, encoded, None);
        Built { plan: b.p, recipes: Recipes(b.recipes) }
    }
}

/// The decoder's products need some rows: a sound of at least 5 tokens (a fifth of a second).
fn ensure_long(tokens: u32) {
    assert!(tokens >= 5, "a sound of {tokens} tokens is too short to decode (5 at least)");
}

/// The extension's spectrogram of the 16 kHz sound (`samples`, left and right, already clamped): for each side and
/// each row of 80 samples, the causal STFT (the 432 samples before padded with zeros) by the file's windowed bases
/// (`basis`, 514 rows of 512: 257 real parts then 257 imaginary), the magnitudes by the mel filters (`filters`, 64 of
/// 257), `ln(max(mel, 1e-5))`. Rows of [left, right] bins.
pub fn spectrogram(samples: &[Vec<f32>; 2], basis: &[f32], filters: &[f32], threads: usize) -> Vec<[Vec<f32>; 2]> {
    let len = samples[0].len();
    let rows = len / HOP as usize;
    let freqs = WINDOW / 2 + 1;
    let row = |r: usize| -> [Vec<f32>; 2] {
        [0, 1].map(|s| {
            let y = &samples[s];
            // The window ends at sample 80 r + 80 (the padding before is zeros).
            let start = (r * HOP as usize) as isize - (WINDOW - HOP as usize) as isize;
            let mut magnitude = vec![0f32; freqs];
            for (f, mag) in magnitude.iter_mut().enumerate() {
                let (re_row, im_row) = (&basis[f * WINDOW..(f + 1) * WINDOW], &basis[(f + freqs) * WINDOW..(f + freqs + 1) * WINDOW]);
                let (mut re, mut im) = (0f32, 0f32);
                for t in 0..WINDOW {
                    let i = start + t as isize;
                    if i >= 0 && (i as usize) < len {
                        let v = y[i as usize];
                        re += v * re_row[t];
                        im += v * im_row[t];
                    }
                }
                *mag = (re * re + im * im).sqrt();
            }
            (0..MELS as usize)
                .map(|m| filters[m * freqs..(m + 1) * freqs].iter().zip(&magnitude).map(|(a, b)| a * b).sum::<f32>().max(1e-5).ln())
                .collect()
        })
    };
    let mut out: Vec<[Vec<f32>; 2]> = (0..rows).map(|_| [Vec::new(), Vec::new()]).collect();
    let chunk = rows.div_ceil(threads.max(1));
    std::thread::scope(|scope| {
        for (c, part) in out.chunks_mut(chunk.max(1)).enumerate() {
            scope.spawn(move || {
                for (i, slot) in part.iter_mut().enumerate() {
                    *slot = row(c * chunk + i);
                }
            });
        }
    });
    out
}

/// The 16 kHz sound three times as many samples (`UpSample1d(3, "hann")`: a 43-tap windowed sinc, rolloff 0.99,
/// the ends repeated), floats.
pub fn resampled(samples: &[f32]) -> Vec<f32> {
    let (ratio, width) = (RATIO as usize, 7usize);
    let taps = 2 * width * ratio + 1;
    let filter: Vec<f32> = (0..taps)
        .map(|i| {
            let t = (i as f32 / ratio as f32 - width as f32) * 0.99f32;
            let clamped = t.clamp(-6.0, 6.0);
            let w = (clamped * std::f32::consts::PI / 6.0 / 2.0).cos().powi(2);
            let sinc = if t == 0.0 { 1.0 } else { (std::f32::consts::PI * t).sin() / (std::f32::consts::PI * t) };
            sinc * w * 0.99 / ratio as f32
        })
        .collect();
    let len = samples.len();
    // The input padded by 7 repeats each side; the transposed convolution's sample n sums xp[i] f[n - 3 i]; the
    // result is from 42 on, 3 len of them, times 3.
    let xp = |i: usize| samples[i.saturating_sub(width).min(len - 1)];
    (0..ratio * len)
        .map(|j| {
            let n = j + 2 * width * ratio;
            let mut v = 0f32;
            for i in n.saturating_sub(taps - 1).div_ceil(ratio)..=n / ratio {
                if i < len + 2 * width {
                    v += xp(i) * filter[n - ratio * i];
                }
            }
            ratio as f32 * v
        })
        .collect()
}

/// Fills a plan's weights from the sound decoder's file.
pub fn weights(gpu: &Gpu, loaded: &Loaded, recipes: &Recipes, file: &WeightFile) -> Result<Duration> {
    let start = Instant::now();
    let floats = |name: &str| -> Result<(Vec<f32>, Vec<u64>)> {
        let tensor = file.get(name).with_context(|| format!("{}: the file has no tensor named {name}", file.path().display()))?;
        ensure!(tensor.dtype == Dtype::BF16, "{name} is {}, LTX's files hold bf16", tensor.dtype.name());
        Ok((file.bytes(name)?.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect(), tensor.shape.clone()))
    };
    let put = |bytes: &mut Vec<u8>, v: f32, elem: Elem| match elem {
        Elem::F32 => bytes.extend(v.to_le_bytes()),
        Elem::F16 => bytes.extend(half::f16::from_f32(v).to_bits().to_le_bytes()),
        _ => bytes.extend(to_bf16(v).to_le_bytes()),
    };
    for (buffer, recipe) in &recipes.0 {
        let space = &loaded.plan.buffers[*buffer];
        let mut bytes = Vec::with_capacity(space.bytes as usize);
        match recipe {
            Recipe::Taps { name, outs, ins, elem } => {
                let (w, shape) = floats(name)?;
                let (o, i) = (shape[0] as usize, shape[1] as usize);
                let window = shape[2..].iter().product::<u64>() as usize;
                for t in 0..window {
                    for out in 0..*outs as usize {
                        for input in 0..*ins as usize {
                            let v = if out < o && input < i { w[(out * i + input) * window + t] } else { 0.0 };
                            put(&mut bytes, v, *elem);
                        }
                    }
                }
            }
            Recipe::Phases { name, stride, kernel, outs, ins } => {
                let (w, shape) = floats(name)?;
                ensure!(shape.len() == 3 && shape[2] == *kernel as u64, "{name} is {shape:?}, a transposed convolution of {kernel} taps");
                let (i_n, o_n, k) = (shape[0] as i64, shape[1] as i64, shape[2] as i64);
                let (r, p) = (*stride as i64, (shape[2] as i64 - *stride as i64) / 2);
                // Tap t reads input row q + t - 1; result phase phi of row q is output q r + phi, which input
                // q - s reaches through the kernel's tap s r + phi + p, s = 1 - t.
                for t in 0..3i64 {
                    let s = 1 - t;
                    for phi in 0..r {
                        for out in 0..*outs as i64 {
                            for input in 0..*ins as i64 {
                                let j = s * r + phi + p;
                                let v = if out < o_n && input < i_n && (0..k).contains(&j) { w[((input * o_n + out) * k + j) as usize] } else { 0.0 };
                                put(&mut bytes, v, HALF);
                            }
                        }
                    }
                }
            }
            Recipe::Bias { name, outs, times, elem } => {
                let (b, _) = floats(name)?;
                for _ in 0..*times {
                    for out in 0..*outs as usize {
                        put(&mut bytes, b.get(out).copied().unwrap_or(0.0), *elem);
                    }
                }
            }
            Recipe::Snake { name, channels, rounded } => {
                let (alpha, _) = floats(&format!("{name}.act.alpha"))?;
                let (beta, _) = floats(&format!("{name}.act.beta"))?;
                let round = |v: f32| if *rounded { from_bf16(to_bf16(v)) } else { v };
                for c in 0..*channels as usize {
                    put(&mut bytes, alpha.get(c).map_or(0.0, |a| round(a.exp())), F32);
                }
                for c in 0..*channels as usize {
                    let inv = beta.get(c).map_or(0.0, |b| if *rounded { round(1.0 / round(b.exp())) } else { 1.0 / (b.exp() + 1e-9) });
                    put(&mut bytes, inv, F32);
                }
                for filter in [format!("{name}.upsample.filter"), format!("{name}.downsample.lowpass.filter")] {
                    let (f, _) = floats(&filter)?;
                    ensure!(f.len() == Activation::TAPS as usize, "{filter} has {} taps, the activation {}", f.len(), Activation::TAPS);
                    for v in f {
                        put(&mut bytes, v, F32);
                    }
                }
            }
            Recipe::Floats(names) => {
                for name in names {
                    for v in floats(name)?.0 {
                        put(&mut bytes, v, F32);
                    }
                }
            }
        }
        ensure!(bytes.len() as u64 == space.bytes, "{} holds {} bytes once converted, the model expects {}", space.name, bytes.len(), space.bytes);
        gpu.fill(loaded, &space.name, &bytes)?;
    }
    Ok(start.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sound_s_sizes() {
        let d = AudioDecoder::new(51);
        assert_eq!((d.rows(), d.samples16(), d.samples(), d.extension_rows()), (201, 32160, 96480, 402));
        assert_eq!((VOCODER.upsampling(), EXTENSION.upsampling()), (160, 240));
        assert_eq!((VOCODER.channels(None), VOCODER.channels(Some(0)), VOCODER.channels(Some(5)), EXTENSION.channels(Some(4))), (1536, 768, 32, 16));
    }

    #[test]
    fn the_encoder_s_sizes_and_weights() {
        let e = AudioEncoder { rows: 205 };
        assert_eq!((e.tokens(), e.result()), (52, Video::new(52, 1, 16)));
        let built = e.encoder();
        // Each of its 22 convolutions' weights and bias.
        assert_eq!(built.plan.buffers.iter().filter(|b| b.kind == Kind::Weight).count(), 2 * 22);
        assert!(built.plan.buffers.iter().find(|b| b.name == "encoded").unwrap().bytes >= e.result_at().0 + e.result().bytes(16, BF));
    }

    #[test]
    fn the_plans_read_every_weight() {
        let d = AudioDecoder::new(51);
        let vocoder = d.vocoder();
        let weights = |b: &Built| b.plan.buffers.iter().filter(|s| s.kind == Kind::Weight).count();
        // The decoder: stats, conv_in, 2 + 3 + 3 + 3 blocks of 2 convolutions, 2 shortcuts, 2 upsamplings, conv_out
        // (weights and biases); the vocoder: conv_pre (2), per stage the transposed (2) and 3 x 3 x (2 snakes + 2
        // convolutions x 2), act_post, conv_post.
        let decoder = 1 + 2 + 11 * 2 * 2 + 2 * 2 + 2 * 2 + 2;
        let generator = |stages: usize| 2 + stages * (2 + 9 * (2 + 4)) + 1 + 1;
        assert_eq!(weights(&vocoder), decoder + generator(6));
        assert_eq!(weights(&d.extension()), generator(5));
        let wave = vocoder.plan.buffers.iter().find(|s| s.name == "wave").unwrap();
        assert_eq!(wave.bytes, 32160 * 16 * 4);
    }

    #[test]
    fn the_resampler_keeps_a_constant() {
        let out = resampled(&[0.5; 64]);
        assert_eq!(out.len(), 192);
        // A windowed sinc's taps sum to about 1 a phase: a constant stays (nearly) itself away from nothing.
        assert!(out.iter().all(|v| (v - 0.5).abs() < 0.01), "{:?}", &out[..6]);
    }
}
