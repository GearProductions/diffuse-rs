//! ACE Music V1 Flash's audio decoder: 128 numbers a latent frame (25 frames a second) to the complex spectra of
//! a song's left and right channels, then an inverse STFT to 48 kHz (ACE-Music/ACE-Music-V1-Flash, `decoder/`;
//! the network is EAR_VAE2's spectral decoder, `acemusic/backend/pytorch/audio_decoder_model.py`).
//!
//! The network: a bottleneck of two 1 x 1 convolutions over the frames (128 to 8192 numbers, Snake activations),
//! whose 8192 numbers a frame are 1024 channels of 8 frequency bins; a block to 2048 channels, split into the left
//! and the right channel's 1024; then for each, seven blocks that double or quadruple the frequency bins (and
//! double the frames twice), each a 3 x 3 convolution and a transposed one between Snake activations learnt per
//! frequency bin, added to a 1 x 1 projection of the block's input; and a 7 x 7 convolution to the real and the
//! imaginary part of 2048 bins (the Nyquist bin is 0).
//!
//! Each image is laid out with its border (`diffuse_spirv::image`): time down, frequency across, a pixel its
//! channels. A transposed convolution is computed phase by phase, each phase an ordinary convolution over the
//! input's grid (`Interleaved`); the 7 x 7 one as a 1 x 1 convolution to its 98 taps, then the taps gathered
//! (`Gathered`). The network runs in f16 (as the makers' pipeline runs it on a GPU), its sums in floats.
//!
//! "ACE Music" (https://acemusic.ai): the weights are under the ACE Music v1 Flash Community License Agreement.

use anyhow::{Context, Result, bail, ensure};
use diffuse_spirv::Elem;
use diffuse_spirv::gemm::{Conv, Gemm, Plus, Tiling, Window};
use diffuse_spirv::image::{Along, Gathered, Image, Interleaved, Snake};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::{Dtype, WeightFile};

const E: Elem = Elem::F16;

/// The decoder for a chunk of `frames` latent frames.
#[derive(Clone, Copy, Debug)]
pub struct AudioDecoder {
    pub frames: u32,
}

/// How a buffer of weights is made from the file's tensors.
#[derive(Clone, Debug)]
enum Recipe {
    /// A Snake activation's alphas then inverse betas, floats.
    Snake(String),
    /// A 1 x 1 convolution's weights (`[outs][ins]`, or `[outs][1][1][ins]`), its outputs `from..from + outs` in
    /// `order` (output `i` of the buffer is the file's `order[i]`), `held` rows with zeros past them.
    Rows { name: String, order: Vec<u32>, held: u32 },
    /// A bias, the same.
    Bias { name: String, order: Vec<u32> },
    /// A 3 x 3 convolution's weights (`[outs][3][3][ins]`), outputs `from..from + outs`, as the window's taps.
    Taps { name: String, from: u32, outs: u32 },
    /// A phase of a transposed convolution (`[outs][kh][kw][ins]`, `stride`, `pad`): the window's taps, outputs
    /// `from..from + outs`.
    Phase { name: String, stride: [u32; 2], pad: [u32; 2], kernel: [u32; 2], phase: [u32; 2], window: Window, from: u32, outs: u32 },
    /// The 7 x 7 head's weights as a 1 x 1 convolution to its taps (`held` outputs, tap (ty, tx)'s at
    /// `(ty * 7 + tx) * 2`).
    Head { name: String, held: u32 },
    /// Floats as they are.
    Floats(String),
}

/// The plan, as it is built: the buffers of the images on the way.
struct Build {
    p: Plan,
    recipes: Vec<(usize, Recipe)>,
}

impl Build {
    fn weight(&mut self, name: &str, bytes: u64, recipe: Recipe) -> usize {
        let i = self.p.buffer(name, bytes, Kind::Weight);
        if !self.recipes.iter().any(|(b, _)| *b == i) {
            self.recipes.push((i, recipe));
        }
        i
    }

    /// A scratch buffer by name, made large enough.
    fn scratch(&mut self, name: &str, bytes: u64) -> usize {
        let i = match self.p.find(name) {
            Some(i) => i,
            None => self.p.buffer(name, 0, Kind::Scratch),
        };
        let b = &mut self.p.buffers[i];
        b.bytes = b.bytes.max(bytes);
        i
    }

    /// The Snake activation of `name` over an image (its parameters a column) from `x` into `to`.
    fn snake(&mut self, name: &str, image: Image, channels: u32, x: usize, to: usize) {
        let snake = Snake { along: Along::Columns(image), channels, elem: E };
        let params = self.weight(&format!("{name}.alpha+inverse_beta"), snake.parameters() as u64 * 8, Recipe::Snake(name.into()));
        self.p.call(format!("{name}: Snake"), snake.kernel(), snake.groups(), &[(x, 0), (params, 0), (to, 0)], 0.0);
    }

    /// A convolution over `image` (`window`, `ins` to `outs` channels) with its bias, added to `start` if there
    /// is one; `to` at byte `at`.
    fn conv(
        &mut self,
        label: &str,
        image: Image,
        window: Window,
        ins: u32,
        outs: u32,
        x: usize,
        weights: usize,
        bias: Option<usize>,
        start: Option<usize>,
        to: (usize, u64),
    ) {
        let g = Gemm {
            conv: Some(Conv { image, window }),
            bias: bias.is_some(),
            plus: start.map(|_| Plus::Start),
            panel: 0,
            ..Gemm::new(image.pixels(), outs, ins, E, AudioDecoder::tiling(outs))
        };
        let mut binds = vec![(x, 0), (weights, 0), to];
        binds.extend(start.map(|s| (s, 0)));
        binds.extend(bias.map(|b| (b, 0)));
        let flops = 2.0 * (image.height * image.width) as f64 * (window.taps() * outs) as f64 * ins as f64;
        self.p.call(label, g.kernel(), g.groups(), &binds, flops);
    }

    /// A 1 x 1 convolution's weights and bias, outputs `from..from + outs`.
    fn rows(&mut self, name: &str, ins: u32, from: u32, outs: u32) -> (usize, usize) {
        let order: Vec<u32> = (from..from + outs).collect();
        let tag = if from == 0 { String::new() } else { format!("@{from}") };
        let weights = self.weight(
            &format!("{name}.weight{tag}"),
            (outs * ins) as u64 * 2,
            Recipe::Rows { name: format!("{name}.weight"), order: order.clone(), held: outs },
        );
        let bias = self.weight(&format!("{name}.bias{tag}"), outs as u64 * 2, Recipe::Bias { name: format!("{name}.bias"), order });
        (weights, bias)
    }

    /// The transposed convolution of block `name` over `image` (`channels` in and out), phase by phase into
    /// `phases`, one image after the other.
    fn transposed(&mut self, name: &str, image: Image, stride: [u32; 2], channels: u32, x: usize, phases: usize) {
        let kernel = stride.map(|s| 3.max(2 * s));
        let pad = [0, 1].map(|a| (kernel[a] - stride[a]) / 2);
        let bias = self.weight(
            &format!("{name}.transposed_conv.bias"),
            channels as u64 * 2,
            Recipe::Bias { name: format!("{name}.transposed_conv.bias"), order: (0..channels).collect() },
        );
        for py in 0..stride[0] {
            for px in 0..stride[1] {
                let phase = [py, px];
                let window = AudioDecoder::window(stride, pad, kernel, phase);
                let weights = self.weight(
                    &format!("{name}.transposed_conv.weight~{py}{px}"),
                    (window.taps() * channels * channels) as u64 * 2,
                    Recipe::Phase { name: format!("{name}.transposed_conv.weight"), stride, pad, kernel, phase, window, from: 0, outs: channels },
                );
                let at = (py * stride[1] + px) as u64 * image.bytes(channels, E);
                self.conv(
                    &format!("{name}: transposed, phase {py} {px}"),
                    image,
                    window,
                    channels,
                    channels,
                    x,
                    weights,
                    Some(bias),
                    None,
                    (phases, at),
                );
            }
        }
    }
}

impl AudioDecoder {
    /// Numbers a latent frame.
    pub const LATENT: u32 = 128;
    /// The channels' unit (`C0`, the config's `width`).
    pub const WIDTH: u32 = 128;
    /// The inverse STFT: its size, its hop, and the samples a latent frame makes (four hops).
    pub const FFT: usize = 4096;
    pub const HOP: usize = 480;
    pub const SAMPLES: usize = 1920;
    /// Frequency bins the network makes (the Nyquist bin, 0, is added).
    pub const BINS: u32 = 2048;
    /// A song is decoded in chunks of `CHUNK` frames, `OVERLAP` frames shared with the next.
    pub const CHUNK: u32 = 128;
    pub const OVERLAP: u32 = 32;
    /// The seven blocks of each channel: inputs and outputs in `WIDTH`s, stride (frames, bins).
    pub const STAGES: [(u32, u32, [u32; 2]); 7] =
        [(8, 8, [2, 2]), (8, 4, [2, 2]), (4, 4, [1, 2]), (4, 4, [1, 2]), (4, 2, [1, 4]), (2, 2, [1, 2]), (2, 1, [1, 2])];
    /// Frequency bins of the image the blocks start from.
    pub const FIRST_BINS: u32 = 8;
    /// The head's window, and its taps' numbers a pixel as computed (98, then zeros up to a tile).
    pub const HEAD: u32 = 7;
    pub const HEAD_HELD: u32 = 128;

    /// The tiles of a convolution with `outs` outputs.
    fn tiling(outs: u32) -> Tiling {
        if outs >= 128 { Tiling::workgroup(128, 128, 128, 64) } else { Tiling::subgroup(4, (outs / 16).min(4), 16) }
    }

    /// The pixels around an input pixel that phase `phase` of a transposed convolution reads: along each side,
    /// output `o = s m + r` takes input `m + d` through kernel tap `j = r + pad - s d`, for each `d` whose `j` is in
    /// the kernel. Panics unless those `d` are a run within -1..=1.
    fn window(stride: [u32; 2], pad: [u32; 2], kernel: [u32; 2], phase: [u32; 2]) -> Window {
        let run = |a: usize| -> (u32, u32) {
            let ds: Vec<i32> =
                (-1..=1).filter(|d| (0..kernel[a] as i32).contains(&(phase[a] as i32 + pad[a] as i32 - stride[a] as i32 * d))).collect();
            assert!(!ds.is_empty() && ds.windows(2).all(|w| w[1] == w[0] + 1), "a phase reads a run of the 3 x 3 window");
            ((ds[0] + 1) as u32, ds.len() as u32)
        };
        let ((y, height), (x, width)) = (run(0), run(1));
        Window { y, x, height, width }
    }

    /// The images on the way: the bottleneck's (frames x 8), then each block's output.
    pub fn images(&self) -> Vec<Image> {
        let mut image = Image::new(self.frames, Self::FIRST_BINS);
        let mut all = vec![image];
        for (_, _, [s0, s1]) in Self::STAGES {
            image = Image::new(s0 * image.height, s1 * image.width);
            all.push(image);
        }
        all
    }

    /// Frames of the spectrum (four a latent frame) and its bins.
    pub fn spectrum(&self) -> (u32, u32) {
        let last = *self.images().last().unwrap();
        (last.height, last.width)
    }

    /// The plan. Given before a run: `latents`, `frames` x 128 numbers in f16 (frame by frame). The result is
    /// `spectrum`: the left channel's then the right's, each frames x `BINS` complex numbers (real, imaginary)
    /// in floats.
    pub fn plan(&self) -> Plan {
        self.build().p
    }

    fn build(&self) -> Build {
        assert!(self.frames >= 128, "a chunk of 128 frames at least (the bottleneck's products take 128 rows a block)");
        let (t, w) = (self.frames, Self::WIDTH);
        let mut b = Build { p: Plan::new(), recipes: Vec::new() };
        let latents = b.p.buffer("latents", (t * Self::LATENT) as u64 * 2, Kind::Input);
        let images = self.images();
        let (frames, bins) = self.spectrum();
        let side = (frames * bins) as u64 * 2 * 4;
        let spectrum = b.p.buffer("spectrum", 2 * side, Kind::Output);

        // The bottleneck: Snake, 128 to 8192, Snake, 8192 to 8192 plus the shortcut's 128 to 8192, written as an
        // image of 1024 channels by 8 bins (the file's output `channel * 8 + bin` becomes `bin * 1024 + channel`).
        let wide = 64 * w;
        let rows = |n: u32| (t * n) as u64 * 2;
        let tok_a = b.scratch("rows.a", rows(Self::LATENT));
        let snake = Snake { along: Along::Channels(t), channels: Self::LATENT, elem: E };
        let params = b.weight("bottleneck_block.act.alpha+inverse_beta", Self::LATENT as u64 * 8, Recipe::Snake("bottleneck_block.act".into()));
        b.p.call("bottleneck: Snake", snake.kernel(), snake.groups(), &[(latents, 0), (params, 0), (tok_a, 0)], 0.0);
        let tok_h = b.scratch("rows.h", rows(wide));
        let (wts, bias) = b.rows("bottleneck_block.conv1", Self::LATENT, 0, wide);
        let g = Gemm { bias: true, ..Gemm::new(t, wide, Self::LATENT, E, Self::tiling(wide)) };
        let flops = |n: u32, k: u32| 2.0 * t as f64 * n as f64 * k as f64;
        b.p.call("bottleneck: first layer", g.kernel(), g.groups(), &[(tok_a, 0), (wts, 0), (tok_h, 0), (bias, 0)], flops(wide, Self::LATENT));
        let tok_h2 = b.scratch("rows.h2", rows(wide));
        let snake = Snake { along: Along::Channels(t), channels: wide, elem: E };
        let params = b.weight("bottleneck_block.act2.alpha+inverse_beta", wide as u64 * 8, Recipe::Snake("bottleneck_block.act2".into()));
        b.p.call("bottleneck: second Snake", snake.kernel(), snake.groups(), &[(tok_h, 0), (params, 0), (tok_h2, 0)], 0.0);
        let regrouped: Vec<u32> = (0..wide).map(|o| (o % (8 * w)) * 8 + o / (8 * w)).collect();
        let tok_s = b.scratch("rows.a", rows(wide));
        let shortcut = b.weight(
            "bottleneck_block.shortcut.weight~regrouped",
            (wide * Self::LATENT) as u64 * 2,
            Recipe::Rows { name: "bottleneck_block.shortcut.weight".into(), order: regrouped.clone(), held: wide },
        );
        let shortcut_bias = b.weight(
            "bottleneck_block.shortcut.bias~regrouped",
            wide as u64 * 2,
            Recipe::Bias { name: "bottleneck_block.shortcut.bias".into(), order: regrouped.clone() },
        );
        let g = Gemm { bias: true, ..Gemm::new(t, wide, Self::LATENT, E, Self::tiling(wide)) };
        b.p.call(
            "bottleneck: shortcut",
            g.kernel(),
            g.groups(),
            &[(latents, 0), (shortcut, 0), (tok_s, 0), (shortcut_bias, 0)],
            flops(wide, Self::LATENT),
        );
        let second = b.weight(
            "bottleneck_block.conv2.weight~regrouped",
            (wide * wide) as u64 * 2,
            Recipe::Rows { name: "bottleneck_block.conv2.weight".into(), order: regrouped.clone(), held: wide },
        );
        let second_bias = b.weight(
            "bottleneck_block.conv2.bias~regrouped",
            wide as u64 * 2,
            Recipe::Bias { name: "bottleneck_block.conv2.bias".into(), order: regrouped },
        );
        // (Its own buffer, all zeros at the start: the product writes the picture's pixels, never the border.)
        let first = images[0];
        let z = b.p.buffer("image.z", first.bytes(8 * w, E), Kind::Scratch);
        b.p.zeros_from(z, 0);
        let g = Gemm { bias: true, plus: Some(Plus::Start), out_stride: first.row * 8 * w, ..Gemm::new(t, wide, wide, E, Self::tiling(wide)) };
        let z_at = (first.at(0, 0) * 8 * w) as u64 * 2;
        b.p.call(
            "bottleneck: second layer",
            g.kernel(),
            g.groups(),
            &[(tok_h2, 0), (second, 0), (z, z_at), (tok_s, 0), (second_bias, 0)],
            flops(wide, wide),
        );

        // The block before the split: Snake, 3 x 3 from 1024 to 2048, Snake, then for each channel its half of the
        // transposed convolution (stride 1) plus its half of the projection.
        let (ins, outs) = (8 * w, 16 * w);
        let name = "pre_split_block";
        let a = b.scratch("image.a", first.bytes(outs, E));
        b.snake(&format!("{name}.act"), first, ins, z, a);
        let h = b.scratch("image.h", first.bytes(outs, E));
        let taps = b.weight(
            &format!("{name}.conv1.weight"),
            (9 * outs * ins) as u64 * 2,
            Recipe::Taps { name: format!("{name}.conv1.weight"), from: 0, outs },
        );
        let bias =
            b.weight(&format!("{name}.conv1.bias"), outs as u64 * 2, Recipe::Bias { name: format!("{name}.conv1.bias"), order: (0..outs).collect() });
        b.conv(&format!("{name}: convolution"), first, Window::ALL, ins, outs, a, taps, Some(bias), None, (h, 0));
        // (Its own buffer: both sides read it, and each side's blocks use the others.)
        let split = b.p.buffer("image.split", first.bytes(outs, E), Kind::Scratch);
        b.snake(&format!("{name}.act"), first, outs, h, split);
        let half = outs / 2;
        for (side_index, side_name) in ["left", "right"].into_iter().enumerate() {
            let from = side_index as u32 * half;
            let s = b.scratch("image.s", first.bytes(half, E));
            let (wts, bias) = b.rows(&format!("{name}.projection"), ins, from, half);
            b.conv(&format!("{name}: projection, {side_name}"), first, Window::ONE, ins, half, z, wts, Some(bias), None, (s, 0));
            let x = b.scratch("image.x", first.bytes(half, E));
            // (Its transposed convolution of all 2048 channels to this side's 1024, the projection added.)
            let kernel = [3, 3];
            let window = Self::window([1, 1], [1, 1], kernel, [0, 0]);
            let tag = if from == 0 { String::new() } else { format!("@{from}") };
            let wts = b.weight(
                &format!("{name}.transposed_conv.weight{tag}"),
                (9 * half * outs) as u64 * 2,
                Recipe::Phase {
                    name: format!("{name}.transposed_conv.weight"),
                    stride: [1, 1],
                    pad: [1, 1],
                    kernel,
                    phase: [0, 0],
                    window,
                    from,
                    outs: half,
                },
            );
            let bias = b.weight(
                &format!("{name}.transposed_conv.bias{tag}"),
                half as u64 * 2,
                Recipe::Bias { name: format!("{name}.transposed_conv.bias"), order: (from..from + half).collect() },
            );
            b.conv(&format!("{name}: transposed, {side_name}"), first, window, outs, half, split, wts, Some(bias), Some(s), (x, 0));
            self.side(&mut b, side_name, x, spectrum, side_index as u64 * side);
        }
        b
    }

    /// One channel's seven blocks and head, from its image in `x` to its spectrum at byte `at` of `spectrum`.
    fn side(&self, b: &mut Build, side_name: &str, mut x: usize, spectrum: usize, at: u64) {
        let w = Self::WIDTH;
        let images = self.images();
        for (i, (ins, outs, stride)) in Self::STAGES.into_iter().enumerate() {
            let (ins, outs, image, to) = (ins * w, outs * w, images[i], images[i + 1]);
            let name = format!("decoder_stream.{i}");
            // The projection, at the input's resolution (the nearest-pixel doubling commutes with a 1 x 1).
            let s = b.scratch("image.s", image.bytes(outs, E));
            let (wts, bias) = b.rows(&format!("{name}.projection"), ins, 0, outs);
            b.conv(&format!("{name}: projection, {side_name}"), image, Window::ONE, ins, outs, x, wts, Some(bias), None, (s, 0));
            let a = b.scratch("image.a", image.bytes(ins.max(outs), E));
            b.snake(&format!("{name}.act"), image, ins, x, a);
            let h = b.scratch("image.h", image.bytes(outs, E));
            let taps = b.weight(
                &format!("{name}.conv1.weight"),
                (9 * outs * ins) as u64 * 2,
                Recipe::Taps { name: format!("{name}.conv1.weight"), from: 0, outs },
            );
            let bias = b.weight(
                &format!("{name}.conv1.bias"),
                outs as u64 * 2,
                Recipe::Bias { name: format!("{name}.conv1.bias"), order: (0..outs).collect() },
            );
            b.conv(&format!("{name}: convolution, {side_name}"), image, Window::ALL, ins, outs, a, taps, Some(bias), None, (h, 0));
            b.snake(&format!("{name}.act"), image, outs, h, a);
            let phases = b.scratch("image.phases", (stride[0] * stride[1]) as u64 * image.bytes(outs, E));
            b.transposed(&name, image, stride, outs, a, phases);
            let next = if b.p.buffers[x].name == "image.x" { "image.y" } else { "image.x" };
            let y = b.scratch(next, to.bytes(outs, E));
            let interleaved = Interleaved { image, stride, channels: outs, elem: E };
            b.p.call(format!("{name}: interleaved, {side_name}"), interleaved.kernel(), interleaved.groups(), &[(phases, 0), (s, 0), (y, 0)], 0.0);
            x = y;
        }
        // The head: its taps by a 1 x 1 convolution, then gathered.
        let image = *images.last().unwrap();
        let taps = b.scratch("image.taps", image.bytes(Self::HEAD_HELD, E));
        let head = b.weight(
            "output_conv.weight~taps",
            (Self::HEAD_HELD * w) as u64 * 2,
            Recipe::Head { name: "output_conv.weight".into(), held: Self::HEAD_HELD },
        );
        let g = Gemm {
            conv: Some(Conv { image, window: Window::ONE }),
            panel: 0,
            ..Gemm::new(image.pixels(), Self::HEAD_HELD, w, E, Self::tiling(Self::HEAD_HELD))
        };
        let flops = 2.0 * (image.height * image.width) as f64 * (Self::HEAD * Self::HEAD * 2 * w) as f64;
        b.p.call(format!("head: taps, {side_name}"), g.kernel(), g.groups(), &[(x, 0), (head, 0), (taps, 0)], flops);
        let bias = b.weight("output_conv.bias", 8, Recipe::Floats("output_conv.bias".into()));
        let gathered = Gathered { image, side: Self::HEAD, outs: 2, held: Self::HEAD_HELD, elem: E };
        b.p.call(format!("head: gathered, {side_name}"), gathered.kernel(), gathered.groups(), &[(taps, 0), (bias, 0), (spectrum, at)], 0.0);
    }

    /// The latents (frames of 128 floats) as the plan's `latents`.
    pub fn given(latents: &[f32]) -> Vec<u8> {
        latents.iter().flat_map(|v| f16_bits(*v).to_le_bytes()).collect()
    }

    /// The left and right spectra from the plan's `spectrum`: each frames x (`BINS` + 1) complex numbers, the
    /// Nyquist bin 0.
    pub fn spectra(&self, bytes: &[u8]) -> [Vec<[f32; 2]>; 2] {
        let (frames, bins) = self.spectrum();
        let numbers: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let side = (frames * bins * 2) as usize;
        [0, 1].map(|s| {
            let mut out = Vec::with_capacity((frames * (bins + 1)) as usize);
            for f in 0..frames as usize {
                let row = &numbers[s * side + f * bins as usize * 2..][..bins as usize * 2];
                out.extend(row.as_chunks::<2>().0.iter().copied());
                out.push([0.0, 0.0]);
            }
            out
        })
    }
}

/// A song's latents decoded chunk by chunk, as the makers' streaming player decodes them (`iter_pcm`): chunks of
/// `CHUNK` frames, each starting `CHUNK - OVERLAP` after the last but the last, which ends with the song; each
/// chunk's samples kept up to `OVERLAP / 2` frames before its end (the last's to its end), from where the one
/// before stopped.
pub struct SongDecoder<'a> {
    gpu: &'a Gpu,
    decoder: AudioDecoder,
    loaded: Option<Loaded>,
    threads: usize,
}

/// A decoded song: 48 kHz stereo, interleaved (left, right), and what took the time.
pub struct Decoded {
    pub samples: Vec<f32>,
    pub chunks: usize,
    pub on_card: std::time::Duration,
    pub stft: std::time::Duration,
}

impl<'a> SongDecoder<'a> {
    /// The decoder on the card, its weights from `decoder/weights.safetensors`.
    pub fn load(gpu: &'a Gpu, file: &WeightFile, threads: usize) -> Result<SongDecoder<'a>> {
        let decoder = AudioDecoder { frames: AudioDecoder::CHUNK };
        let loaded = gpu.load(decoder.plan())?;
        if let Err(e) = weights(gpu, &loaded, &decoder, file) {
            gpu.unload(loaded);
            return Err(e);
        }
        Ok(SongDecoder { gpu, decoder, loaded: Some(loaded), threads })
    }

    /// Where each chunk starts and the frames whose samples it gives, for a song of `frames` frames.
    pub fn chunks(frames: u32) -> Vec<(u32, std::ops::Range<u32>)> {
        let (chunk, overlap) = (AudioDecoder::CHUNK, AudioDecoder::OVERLAP);
        let last = frames.saturating_sub(chunk);
        let mut starts: Vec<u32> = (0..last).step_by((chunk - overlap) as usize).collect();
        starts.push(last);
        let mut from = 0;
        starts
            .into_iter()
            .filter_map(|start| {
                let end = frames.min(start + chunk);
                let stable = if start == last { end } else { end - overlap / 2 };
                (stable > from).then(|| {
                    let kept = from..stable;
                    from = stable;
                    (start, kept)
                })
            })
            .collect()
    }

    /// The song's latents (`frames` x 128 floats, frame by frame) to its samples. The card computes a chunk's
    /// spectra while the CPU turns the chunk before into samples.
    pub fn decode(&self, latents: &[f32]) -> Result<Decoded> {
        let (latent, spl) = (AudioDecoder::LATENT as usize, AudioDecoder::SAMPLES);
        let frames = (latents.len() / latent) as u32;
        ensure!(
            frames >= AudioDecoder::CHUNK,
            "a song of {frames} frames: {} at least ({} s)",
            AudioDecoder::CHUNK,
            AudioDecoder::CHUNK as f32 / 25.0
        );
        let loaded = self.loaded.as_ref().expect("loaded until dropped");
        let chunks = Self::chunks(frames);
        let length = AudioDecoder::CHUNK as usize * spl;
        let (send, receive) = std::sync::mpsc::sync_channel::<[Vec<[f32; 2]>; 2]>(1);
        let (mut samples, mut stft) = (Vec::with_capacity(frames as usize * spl * 2), std::time::Duration::ZERO);
        let on_card = std::thread::scope(|s| -> Result<std::time::Duration> {
            let card = s.spawn(|| -> Result<std::time::Duration> {
                let (calls, mut on_card) = (0..loaded.plan.calls.len(), std::time::Duration::ZERO);
                for (start, _) in &chunks {
                    let part = &latents[*start as usize * latent..][..AudioDecoder::CHUNK as usize * latent];
                    self.gpu.fill(loaded, "latents", &AudioDecoder::given(part))?;
                    on_card += self.gpu.run_plan(loaded, calls.clone(), 1)?;
                    let spectra = self.decoder.spectra(&self.gpu.read(loaded, "spectrum")?);
                    if send.send(spectra).is_err() {
                        break;
                    }
                }
                Ok(on_card)
            });
            for (start, kept) in &chunks {
                let Ok(spectra) = receive.recv() else { break };
                let begun = std::time::Instant::now();
                let [left, right] = spectra.map(|side| inverse_stft(&side, length, self.threads));
                stft += begun.elapsed();
                for i in (kept.start - start) as usize * spl..(kept.end - start) as usize * spl {
                    samples.extend([left[i], right[i]]);
                }
            }
            drop(receive);
            card.join().map_err(|_| anyhow::anyhow!("the card's thread panicked"))?
        })?;
        Ok(Decoded { samples, chunks: chunks.len(), on_card, stft })
    }
}

impl Drop for SongDecoder<'_> {
    fn drop(&mut self) {
        if let Some(loaded) = self.loaded.take() {
            self.gpu.unload(loaded);
        }
    }
}

/// A 48 kHz stereo WAV file of 16-bit samples (clamped to -1..1), its bytes.
pub fn wav(samples: &[f32]) -> Vec<u8> {
    let data = samples.len() as u32 * 2;
    let mut out = Vec::with_capacity(44 + data as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    // PCM, two channels, 48000 a second, 4 bytes a frame, 16 bits.
    for v in [
        16u32.to_le_bytes().as_slice(),
        &1u16.to_le_bytes(),
        &2u16.to_le_bytes(),
        &48_000u32.to_le_bytes(),
        &192_000u32.to_le_bytes(),
        &4u16.to_le_bytes(),
        &16u16.to_le_bytes(),
    ] {
        out.extend_from_slice(v);
    }
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    out
}

/// The nearest f16 to a float, as its bits.
pub fn f16_bits(v: f32) -> u16 {
    half::f16::from_f32(v).to_bits()
}

/// Fills the plan's weights from the decoder's file (`decoder/weights.safetensors`, f32).
pub fn weights(gpu: &Gpu, loaded: &Loaded, decoder: &AudioDecoder, file: &WeightFile) -> Result<()> {
    let floats = |name: &str| -> Result<(Vec<f32>, Vec<u64>)> {
        let tensor = file.get(name).with_context(|| format!("{}: no tensor named {name}", file.path().display()))?;
        ensure!(tensor.dtype == Dtype::F32, "{name} is {}, the decoder's file holds f32", tensor.dtype.name());
        let numbers = file.bytes(name)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        Ok((numbers, tensor.shape.clone()))
    };
    let halves = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| f16_bits(*x).to_le_bytes()).collect() };
    for (buffer, recipe) in decoder.build().recipes {
        let space = &loaded.plan.buffers[buffer];
        let bytes = match &recipe {
            Recipe::Snake(name) => {
                let ((alpha, _), (inverse, _)) = (floats(&format!("{name}.alpha"))?, floats(&format!("{name}.inverse_beta"))?);
                alpha.iter().chain(&inverse).flat_map(|v| v.to_le_bytes()).collect()
            }
            Recipe::Floats(name) => floats(name)?.0.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Recipe::Rows { name, order, held } => {
                let (numbers, shape) = floats(name)?;
                let ins = (numbers.len() as u64 / shape[0]) as usize;
                let mut out = vec![0f32; *held as usize * ins];
                for (i, o) in order.iter().enumerate() {
                    out[i * ins..][..ins].copy_from_slice(&numbers[*o as usize * ins..][..ins]);
                }
                halves(&out)
            }
            Recipe::Bias { name, order } => {
                let (numbers, _) = floats(name)?;
                halves(&order.iter().map(|o| numbers[*o as usize]).collect::<Vec<_>>())
            }
            Recipe::Taps { name, from, outs } => {
                let (numbers, shape) = floats(name)?;
                ensure!(shape[1..3] == [3, 3], "{name} is {shape:?}, a 3 x 3 convolution's");
                let ins = shape[3] as usize;
                let mut out = Vec::with_capacity(9 * *outs as usize * ins);
                for tap in 0..9 {
                    for o in *from..*from + *outs {
                        out.extend_from_slice(&numbers[(o as usize * 9 + tap) * ins..][..ins]);
                    }
                }
                halves(&out)
            }
            Recipe::Phase { name, stride, pad, kernel, phase, window, from, outs } => {
                let (numbers, shape) = floats(name)?;
                ensure!(shape[1..3] == [kernel[0] as u64, kernel[1] as u64], "{name} is {shape:?}, a {kernel:?} kernel's");
                let ins = shape[3] as usize;
                let (kh, kw) = (kernel[0] as usize, kernel[1] as usize);
                let mut out = Vec::with_capacity(window.taps() as usize * *outs as usize * ins);
                for ty in 0..window.height {
                    for tx in 0..window.width {
                        // The input pixel `d` from the output's (-1, 0 or 1 along each side), and the kernel's tap.
                        let d = [window.y + ty, window.x + tx].map(|v| v as i32 - 1);
                        let j = [0, 1].map(|a| (phase[a] as i32 + pad[a] as i32 - stride[a] as i32 * d[a]) as usize);
                        for o in *from..*from + *outs {
                            out.extend_from_slice(&numbers[((o as usize * kh + j[0]) * kw + j[1]) * ins..][..ins]);
                        }
                    }
                }
                halves(&out)
            }
            Recipe::Head { name, held } => {
                let (numbers, shape) = floats(name)?;
                let side = AudioDecoder::HEAD as usize;
                ensure!(shape == [2, side as u64, side as u64, AudioDecoder::WIDTH as u64], "{name} is {shape:?}");
                let ins = shape[3] as usize;
                let mut out = vec![0f32; *held as usize * ins];
                for tap in 0..side * side {
                    for c in 0..2 {
                        out[(tap * 2 + c) * ins..][..ins].copy_from_slice(&numbers[(c * side * side + tap) * ins..][..ins]);
                    }
                }
                halves(&out)
            }
        };
        if bytes.len() as u64 != space.bytes {
            bail!("{} holds {} bytes once converted, the plan expects {}", space.name, bytes.len(), space.bytes);
        }
        gpu.fill(loaded, &space.name, &bytes)?;
    }
    Ok(())
}

/// The inverse STFT the makers' pipeline ends with (`torch.istft`, centred, a periodic Hann window of `FFT`,
/// hop `HOP`): each frame's spectrum (`FFT / 2 + 1` bins; the imaginary parts of the first and the last are not
/// used) to `FFT` samples, windowed, added where they overlap and divided by the window's squares added the same
/// way; the first `FFT / 2` samples dropped, `length` kept. In floats, frames on `threads` threads.
pub fn inverse_stft(spectrum: &[[f32; 2]], length: usize, threads: usize) -> Vec<f32> {
    let (n, hop) = (AudioDecoder::FFT, AudioDecoder::HOP);
    let bins = n / 2 + 1;
    let frames = spectrum.len() / bins;
    let window: Vec<f64> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()).collect();
    let fft = Fft::new(n);
    let mut wave = vec![0f32; frames * n];
    let per = frames.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (part, out) in wave.chunks_mut(per * n).enumerate() {
            let (fft, window) = (&fft, &window);
            s.spawn(move || {
                let mut buffer = vec![[0f64; 2]; n];
                for (k, frame) in out.chunks_mut(n).enumerate() {
                    let f = part * per + k;
                    let bins_of = &spectrum[f * bins..][..bins];
                    // The whole spectrum from its half: bin n - k is bin k's conjugate.
                    for k in 0..bins {
                        let [re, im] = bins_of[k];
                        let im = if k == 0 || k == bins - 1 { 0.0 } else { im };
                        buffer[k] = [re as f64, im as f64];
                        if k > 0 && k < bins - 1 {
                            buffer[n - k] = [re as f64, -im as f64];
                        }
                    }
                    fft.inverse(&mut buffer);
                    for (i, v) in frame.iter_mut().enumerate() {
                        *v = (buffer[i][0] / n as f64 * window[i]) as f32;
                    }
                }
            });
        }
    });
    // Overlapped and divided by the window's squares, then the centre's padding dropped.
    let total = n + hop * (frames - 1);
    let (mut sum, mut squares) = (vec![0f64; total], vec![0f64; total]);
    for f in 0..frames {
        for i in 0..n {
            sum[f * hop + i] += wave[f * n + i] as f64;
            squares[f * hop + i] += window[i] * window[i];
        }
    }
    (0..length)
        .map(|i| {
            let at = i + n / 2;
            if at < total && squares[at] > 1e-11 { (sum[at] / squares[at]) as f32 } else { 0.0 }
        })
        .collect()
}

/// A complex FFT of a power of two, in doubles (iterative, radix 2).
struct Fft {
    n: usize,
    twiddles: Vec<[f64; 2]>,
    reversed: Vec<usize>,
}

impl Fft {
    fn new(n: usize) -> Fft {
        assert!(n.is_power_of_two());
        let bits = n.trailing_zeros();
        let twiddles = (0..n / 2)
            .map(|k| {
                let a = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
                [a.cos(), a.sin()]
            })
            .collect();
        let reversed = (0..n).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect();
        Fft { n, twiddles, reversed }
    }

    /// `x[t] = sum_k X[k] e^(2 pi i k t / n)`, in place (no division by n).
    fn inverse(&self, x: &mut [[f64; 2]]) {
        let n = self.n;
        for i in 0..n {
            let j = self.reversed[i];
            if i < j {
                x.swap(i, j);
            }
        }
        let mut size = 2;
        while size <= n {
            let (half, step) = (size / 2, n / size);
            for start in (0..n).step_by(size) {
                for k in 0..half {
                    let [c, s] = self.twiddles[k * step];
                    let [br, bi] = x[start + k + half];
                    let t = [br * c - bi * s, br * s + bi * c];
                    let [ar, ai] = x[start + k];
                    x[start + k] = [ar + t[0], ai + t[1]];
                    x[start + k + half] = [ar - t[0], ai - t[1]];
                }
            }
            size *= 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transposed_convolution_s_phases_read_runs_of_the_window() {
        // Stride 2, kernel 4, padding 1: phase 0 reads the input pixel and the one before, phase 1 it and the next.
        assert_eq!(AudioDecoder::window([1, 2], [1, 1], [3, 4], [0, 0]), Window { y: 0, x: 0, height: 3, width: 2 });
        assert_eq!(AudioDecoder::window([1, 2], [1, 1], [3, 4], [0, 1]), Window { y: 0, x: 1, height: 3, width: 2 });
        // Stride 4, kernel 8, padding 2: phases 0 and 1 the pixel and the one before, 2 and 3 it and the next.
        let w = |p| AudioDecoder::window([1, 4], [1, 2], [3, 8], [0, p]);
        assert_eq!([0, 1, 2, 3].map(|p| w(p).x), [0, 0, 1, 1]);
        assert_eq!(AudioDecoder::window([1, 1], [1, 1], [3, 3], [0, 0]), Window::ALL);
    }

    #[test]
    fn the_decoder_is_laid_out_whole() {
        let decoder = AudioDecoder { frames: 128 };
        assert_eq!(decoder.spectrum(), (512, 2048));
        let plan = decoder.plan();
        // The bottleneck's five, the split's three and two of two; each side seven blocks of five and their
        // phases, the head's two.
        let phases: u32 = AudioDecoder::STAGES.iter().map(|(_, _, [a, b])| a * b).sum();
        assert_eq!(plan.calls.len() as u32, 5 + 3 + 2 * (2 + 7 * 5 + phases + 2));
        let weights: u64 = plan.buffers.iter().filter(|b| b.kind == Kind::Weight).map(|b| b.bytes).sum();
        // Half the file's 724 MB (f16), the head's padding apart.
        assert!((340 << 20..350 << 20).contains(&weights), "{} MB of weights", weights >> 20);
        let flops: f64 = plan.calls.iter().map(|c| c.flops).sum();
        assert!((4.5e12..5.0e12).contains(&flops), "{flops:e}");
    }

    #[test]
    fn a_song_s_chunks_cover_it_once() {
        // 300 frames: chunks at 0, 96 and 172 (the last ends with the song), keeping 0..112, 112..208, 208..300.
        assert_eq!(SongDecoder::chunks(300), vec![(0, 0..112), (96, 112..208), (172, 208..300)]);
        assert_eq!(SongDecoder::chunks(128), vec![(0, 0..128)]);
        for frames in 128..1000 {
            let chunks = SongDecoder::chunks(frames);
            assert_eq!(chunks.first().unwrap().1.start, 0);
            assert!(chunks.windows(2).all(|w| w[0].1.end == w[1].1.start) && chunks.last().unwrap().1.end == frames);
            assert!(chunks.iter().all(|(start, kept)| *start <= kept.start && kept.end <= start + 128));
        }
    }

    #[test]
    fn the_fft_inverts_a_known_spectrum() {
        // One bin of 1 at k = 3: a cosine and a sine of 3 turns over 16 samples.
        let fft = Fft::new(16);
        let mut x = vec![[0f64; 2]; 16];
        x[3] = [1.0, 0.0];
        fft.inverse(&mut x);
        for (t, v) in x.iter().enumerate() {
            let a = 2.0 * std::f64::consts::PI * 3.0 * t as f64 / 16.0;
            assert!((v[0] - a.cos()).abs() < 1e-12 && (v[1] - a.sin()).abs() < 1e-12);
        }
    }

    #[test]
    fn the_inverse_stft_gives_back_a_tone_s_frames() {
        // A sine wave's STFT (as torch's, centred with reflection), inverted, is the sine wave.
        let (n, hop) = (AudioDecoder::FFT, AudioDecoder::HOP);
        let length = 8 * AudioDecoder::SAMPLES;
        let tone: Vec<f64> = (0..length).map(|i| (i as f64 * 0.05).sin()).collect();
        let frames = 1 + length / hop;
        let padded: Vec<f64> = (0..length + n)
            .map(|i| {
                let j = i as i64 - (n / 2) as i64;
                let j = if j < 0 {
                    -j
                } else if j >= length as i64 {
                    2 * (length as i64 - 1) - j
                } else {
                    j
                };
                tone[j as usize]
            })
            .collect();
        let window: Vec<f64> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()).collect();
        let mut spectrum = Vec::new();
        for f in 0..frames {
            let mut x: Vec<[f64; 2]> = (0..n).map(|i| [padded[f * hop + i] * window[i], 0.0]).collect();
            // The forward transform by the inverse one: conjugate in, conjugate out.
            for v in x.iter_mut() {
                v[1] = -v[1];
            }
            Fft::new(n).inverse(&mut x);
            spectrum.extend(x[..n / 2 + 1].iter().map(|v| [v[0] as f32, -v[1] as f32]));
        }
        let back = inverse_stft(&spectrum, length, 3);
        let worst = back.iter().zip(&tone).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
        assert!(worst < 1e-4, "{worst}");
    }
}
