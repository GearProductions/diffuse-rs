# Benchmarks

Speed is measured, not quoted. One section per date; keep the history. Each number says its machine, driver,
sizes and command, and sits beside its reference taken on the same machine the same day.

**Fresh or settled.** The test machine's card (a Max-Q, limited to 300 W) runs about 17 % faster for the first
0.15 s of work after resting, then settles (found on 17 December: 40 runs of 10 blocks one after the other took
6.45, 6.73, 7.50, 7.58, 7.62, 7.69, 7.76, then 7.78 to 7.83 ms a block). A time is *settled* when it is taken
after 1.5 s of the same work, *fresh* when it is the first run after a rest. A comparison uses the same kind on
both sides, and a whole model's speed is settled. The first two sections below were taken before this was known:
their runs are short (40 to 130 ms), on both sides, so they compare fresh with fresh.

## 21 December 2026, last of all: FLUX 3 Klein's steps skipped, and Krea 2's and MOSS-Image's samplers against ComfyUI

A rented RTX 5090 (Linux, driver 595.91.07, limited to 450 W).

**Steps skipped** (`--cache`), measured as in [the night's section](#21-december-2026-night-steps-skipped---cache-off-by-default):
1024 x 1024, the same four prompts, `diffuse image --cache X` against `--cache 0.0001` from the same noise, Euler, bf16. The
times are of the sampling alone.

| | Threshold | Calls skipped | Sampling | Times as fast | PSNR (dB) |
|---|---:|---:|---:|---:|---:|
| FLUX 3 Klein base, 50 steps, guidance 4 | none | | 20.06 s | | |
| | **0.1** | 15.75 | 13.80 s | 1.45 | 30.1 (25.6 to 34.2) |
| | 0.2 | 25.75 | 9.83 s | 2.04 | 26.6 (23.9 to 30.0) |
| FLUX 3 Klein, 16 steps | none | | 3.56 s | | |
| | **0.1** | 1 | 3.35 s | 1.06 | two the same picture, 35.0 and 32.3 |
| | 0.2 | 5 | 2.45 s | 1.45 | 25.8 (22.9 to 29.0) |

What the pictures look like: at 0.1 the base model's are the whole sampling's with small things moved (gears on the
watchmaker's bench, the trees of the poster); the lettering ("OPEN LATE", "ALPINE LINE 1923") held at both thresholds on
both models, and the faces and compositions too. At 0.2 the base model's poster has its viaduct and trees drawn otherwise.
An edit of a 1024 x 1024 picture by the base model (`diffuse edit --model flux3-base --cache`) took 20.3 s where it took
42.7 s, 27 of 50 calls skipped, and looked the same. The command no longer refuses `--cache` with FLUX 3 Klein.

**Samplers, and a picture kept in part** (`krea2_check samplers`, `moss_check samplers`, against ComfyUI at `12bf1e3` with
PyTorch 2.14.1 from the same noises, by `scripts/reference/walk_ref.py`: 512 x 512, 8 steps, three noises; Krea 2 Raw at
ComfyUI's cfg 4.5, the makers' guidance 3.5; MOSS-Image at 3). The rms of the final latents from ComfyUI's in f32, beside
that of ComfyUI's own in bf16, the mean over the three noises:

| | Krea 2 Turbo | ComfyUI, bf16 | Krea 2 Raw | ComfyUI, bf16 | MOSS-Image | ComfyUI, bf16 |
|---|---:|---:|---:|---:|---:|---:|
| `euler` | 0.0146 | 0.0469 | 0.0354 | 0.0647 | 0.101 | 0.107 |
| `euler-ancestral` | 0.0268 | 0.0737 | 0.0361 | 0.0700 | 0.186 | 0.240 |
| `lcm` | 0.0580 | 0.0847 | 0.0806 | 0.152 | 0.184 | 0.205 |
| `er-sde` | 0.0294 | 0.0628 | 0.0480 | 0.0745 | 0.142 | 0.169 |
| `res-2m` | 0.0147 | 0.0638 | 0.0527 | 0.113 | 0.164 | 0.247 |
| a start at 0.6, part kept | 0.0047 | 0.0122 | 0.0149 | 0.0244 | 0.0279 | 0.0349 |

Another sampler is 0.069 to 0.9 away. Where the picture is kept the latents are the picture's own (0 apart). The
picture's latents are 0.00256 from ComfyUI's encoder's in f32 on Krea 2 (Qwen-Image's encoder; ComfyUI's bf16 0.00340)
and 0.00997 on MOSS-Image (FLUX.2's small one; 0.84 of ComfyUI's bf16 error). ComfyUI's MOSS-Image runs every block in
both passes: the check matches it with no block skipped, where the makers (and `diffuse image`) skip block 22 in the
empty prompt's pass.

From the fox picture, 1024 x 1024 (looked at, not measured): at `--strength 0.6` Krea 2 Turbo turns it to a watercolour and
keeps the fox, wall and fields where they were; MOSS-Image keeps it a photograph, the fox redrawn. With `--mask` (a
rectangle over the fox, a cat asked for) both show the rectangle's edges: the mist lighter inside, the cat cut off at its
side.

## 21 December 2026, later still: LTX-2.5's diffusion decoder (1.45 s against its makers' 2.35 to 3.66)

One rented RTX 4090 24 GB (driver 615.71.09, Linux). The decoder alone, loaded, on latents of each size, in bf16. The makers' code at
`c3a7efb` with natten 0.21.7, its second run: `chunked_eager` is their default, `combined_compile` their fastest way. Theirs is the
wall clock of the decode, its frames left on the card; "to decode" is the same here with the frames in the system's memory, and
"on the card" the card's own time, the lowest of five runs.

| | on the card | to decode | `chunked_eager` | `combined_compile` |
|---|---:|---:|---:|---:|
| 960 x 640, 73 frames | 1.05 s | **1.45 s**, 5.3 GB | 3.66 s, 7.0 GB | 2.35 s, 13.5 GB |
| the same with keyframes (4; the makers' run: 3) | 1.18 s | not measured, 5.8 GB | 4.79 s, 6.9 GB | refuses: no tile fits |
| 1920 x 1088, 121 frames | 5.8 s | **7.1 s**, 19.3 GB, whole | 30.3 s, 14.2 GB, in tiles | not measured |
| the same with keyframes (4; the makers' run: 5) | 6.3 s | not measured, 21.0 GB, whole | refuses: no tile fits | not measured |

- In SPIR-V alone (`DIFFUSE_PTX=0`) the first line is 1.24 s on the card and the third 6.9 s.
- On a Quadro RTX 6000 24 GB (driver 581.42, Windows), SPIR-V, the first line is 4.0 s on the card; the makers' code was not run
  there. The whole `diffuse video --decoder diffusion` of 49 frames of 768 x 512 takes 83.8 s there, 8.8 s of it decoding (the
  kernels' first compiling included), and by `--dfr 1` 94.6 s.
- The memory is what the plan holds; the makers' is PyTorch's peak.
- The first run of a size compiles its kernels, up to 26 s; later ones find them in the driver's cache and are ready in 2 to 3 s.

**In tiles.** 1920 x 1088, 121 frames, planned as for a smaller card (`DIFFUSE_MEMORY`), the time on the card and in all, loading and
copies through the system's memory included:

| planned for | tiles | on the card | in all |
|---|---:|---:|---:|
| 24 GB | whole | 6.0 s | 10.0 s |
| 16 GB | 2 | 6.8 s | 22.2 s |
| 12 GB | 3 | 7.9 s | 24.9 s |
| 8 GB | 4 | 7.9 s | 24.4 s |

The tiled frames are 60.7 dB or more from the whole decode's (59 to 60 on 768 x 512 clips). The makers' tiles each draw their own noise: theirs of a
768 x 512 clip are 33 dB from their whole decode.

**Accuracy** (`ltx_check diffusion`, against the makers' code in f32, in `combined_compile`'s way of attending, not compiled): 33
frames of 320 x 256 with 4 keyframes. The makers' `chunked` ways pad the clip's left and right borders with copies, which their
code calls an approximation; the first and last 5 columns of tokens differ there, and are not what this was checked against.

| rms from f32 | diffuse-rs | the makers' code, bf16 |
|---|---:|---:|
| after the first stage | **0.0043** | 0.0054 |
| the second | **0.0073** | 0.0087 |
| the third | **0.0054** | 0.0060 |
| the diffusion's first block | **0.0046** | 0.0059 |
| its fourth | **0.0077** | 0.0092 |
| its last | **0.0066** | 0.0078 |
| the frames | **56.1 dB** | 55.3 dB |

## 21 December 2026: sparse attention in LTX-2.5's large stages (`--sparse`)

A rented RTX 5090 (Linux, driver 595.71.05), the distilled model in 8 bits with a scale for each 128 numbers, 1920 x 1088, 8 steps
at half the size, always whole, then 3 at the size. The number is how far above the mean a block's score must be for the block
to be attended to exactly. Times are of one step at the size, the least and the most of three.

| Clip | Whole | `--sparse 1` | `--sparse 1.3` |
|---|---:|---:|---:|
| 121 frames | 9.5 to 9.9 s | 5.7 to 5.8 s | 5.4 to 5.5 s |
| 241 frames | 28.2 to 29.4 s | 12.8 to 13.1 s | |

The sampling of the 241 frames took 126 s in place of 197. A whole command gains less, as reading the prompt, loading, the first stage
and decoding are what they were: 130 s in place of 140 for the 121 frames of the fisherman.

With `--dfr 2`, 121 frames made into 241 at 48 a second, every pass after the first is sparse: the second stage's steps take 9.8 to 10.0 s in
place of 19.5 to 20.2, the round's two parts 10.0 to 10.2 and 7.7 to 7.8 s in place of 20.3 to 20.7 and 14.4 to 14.6, the whole command
244 s in place of 341 (22.1 dB and 0.707 from the whole attention's clip, of the market).

What it costs, against the whole attention's clip of the same seed (the paper has 25.69 dB and 0.870 for LTX-2.3):

| Clip | `--sparse 1`: PSNR, SSIM | `--sparse 1.3` |
|---|---:|---:|
| A fisherman talks to the camera, 121 frames | 29.2 dB, 0.900 | |
| A fox walks through snow, 121 frames | 25.9 dB, 0.868 | 25.2 dB, 0.859 |
| A crowded night market, 121 frames | 22.5 dB, 0.720 | 21.9 dB, 0.701 |
| The market, 241 frames | 23.3 dB, 0.739 | |

- These say that the clip is another one, not that it is worse. Three pairs of 121 frames at 1920 x 1088, whole and at 1 (a fox, a
  man talking, the market; made anew for this, the fox from another prompt), were reviewed blind by a model of another maker
  (OpenAI's `gpt-6.3-astra`, in Codex), which looked at runs of consecutive frames and crops without knowing which was which, then again
  with the order swapped. It found no real difference in either order for the fox. For the man it preferred the second clip shown both times,
  whichever that was, and for the market the sparse one narrowly, then neither: no preference that holds.
- What holds is that the sparse clip keeps a little more fine texture and that this texture is a little less steady. With the motion taken
  out (optical flow), the part of the fine detail that changes from a frame to the next is 6 to 9 % larger: 0.70 against 0.66 for the fox, 0.46
  against 0.42 for the man, 0.58 against 0.53 for the market. It shows, if at all, on snow, foliage and wet cloth in a fast pan.
- The attention alone, 32,768 tokens of 32 heads of made-up numbers: 98.7 ms whole, 13.8 ms at 1, 12.6 ms at 1.3. With every block
  kept it is the whole attention's result to the last digit shown, and 0.0017 of rms from the same written out on the processor
  (`sparse_check`).

## 21 December 2026, night: steps skipped (`--cache`, off by default)

A rented RTX 5090 (Linux, driver 595.112.07), 1024 x 1024, guided, bf16, Euler. Each picture is held against the same
sampling with nothing skipped, from the same noise. Four prompts (a portrait, a shop window with a sign, a watchmaker's
bench, a poster with lettering), three edits for Qwen-Image-Edit, two clips for LTX-2.5; the means, and the PSNR of the
worst and the best. The times are of the sampling alone.

| | Threshold | Calls skipped | Sampling | Times as fast | PSNR (dB) |
|---|---:|---:|---:|---:|---:|
| FLUX.2 Klein base, 50 steps | none | | 17.1 s | | |
| | **0.1** | 12.5 | 13.0 s | 1.32 | 33.7 (24.3 to 38.7) |
| | 0.15 | 21.75 | 9.8 s | 1.74 | 31.6 (23.9 to 39.7) |
| | 0.2 | 26.75 | 8.1 s | 2.11 | 28.0 (19.6 to 37.4) |
| MOSS-Image, 50 steps | none | | 23.5 s | | |
| | **0.1** | 15 | 16.5 s | 1.43 | 33.9 (30.1 to 37.5) |
| | 0.2 | 27.75 | 10.5 s | 2.24 | 25.0 (22.3 to 28.2) |
| Krea 2 Raw, 52 steps | none | | 54.2 s | | |
| | **0.1** | 23.75 | 29.5 s | 1.84 | 26.6 (17.7 to 35.3) |
| | 0.2 | 33.75 | 19.1 s | 2.85 | 20.6 (15.4 to 23.4) |
| Qwen-Image-Edit-2511, 40 steps | none | | 73.7 s | | |
| | **0.1** | 25.3 | 27.0 s | 2.73 | 30.4 (28.0 to 31.7) |
| | 0.2 | 27.7 | 22.8 s | 3.24 | 23.9 (22.0 to 25.6) |
| Ideogram 4.6 dev, 48 steps | none | | 20.3 s | | |
| | **0.1** | 14.75 | 14.1 s | 1.44 | 38.5 (29.4 to 42.3) |
| | 0.2 | 25 | 9.8 s | 2.07 | 27.6 (23.7 to 32.2) |
| Ideogram 4.6 dev, its own 12 steps | **0.1** | 0 or 1 | | | |
| | 0.2 | 0 to 2 | | | |
| LTX-2.5 dev, 30 steps, 768 x 512, 73 frames | **0.1** | 0 | | 1 | the same clip |
| | 0.2 | 8 and 9 | | 1.3 | 21.1 and 20.1 |

Klein's latents are 0.131, 0.163 and 0.256 of their rms apart at the three thresholds.

What the pictures look like:

- At 0.1, the default, the same composition, faces and lettering. The watchmaker's bench is where it hurts: the loupe and
  the thumb on it drawn otherwise by Klein, several watches and a hand by Krea 2, whose skin is a little smoother too.
- At 0.2, small objects change everywhere, and some of it is damage and not only difference: Krea 2's poster says "102S"
  for "1923" and its freckles are gone, Qwen-Image-Edit's new sign is smeared. Klein's, MOSS-Image's and Ideogram's
  lettering held.
- LTX-2.5 at 0.2 makes another clip: another woman, other signs, a frisbee that smears, a sound with nothing in common with
  the first.

How to read a distance: a whole sampling is not that near itself. MOSS-Image's loop on the card and the host's loop, which
rounds the latents elsewhere, are the same after a step and 0.0002 apart after five; after 50 steps their pictures are at
27.9 dB (23.2 to 31.1), with nothing skipped. A noise moved by one part in a million goes as far. Klein's two loops are at 37.8 dB.
So a PSNR in the thirties is a picture as good as the other; under that, only looking tells.

Fewer steps in the same time are further off: Klein in 38 steps (12.8 s) is at 24.8 dB from its 50, in 28 (9.4 s) at 22.8, where
skipping gives 33.7 and 31.6 in 13.0 and 9.8 s.

The reuse is not EasyCache's own. Theirs keeps the last difference between the velocity and the latents; here the velocity
goes on along the line through the last two calls made. The same rule, the same prompts, PSNR:

| | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---:|---:|---:|---:|
| Klein, EasyCache's | 30.7 | 28.0 | 25.0 | 23.0 |
| Klein, the line | 33.7 | 31.6 | 28.0 | 24.5 |
| MOSS-Image, EasyCache's | 34.4 | | 23.8 | |
| MOSS-Image, the line | 33.9 | | 25.0 | |

The paper's threshold of 0.05 skipped nothing in Klein's 50 steps.

`cache_check <flux-2-klein-base-4b> <qwen_3_4b> <flux2-vae> --threshold 0.1,0.15,0.2 --prompts <file>`; the other models by
`diffuse image` and `diffuse edit` with `--cache`, against `--cache 0.0001`, which skips nothing.

## 21 December 2026, last: LTX-2.5's dev model, retakes, sounds and DFR

A rented RTX PRO 6000 Blackwell Server Edition (Linux), `Lightricks/LTX-2.5` at `69ecadd4`, 8-bit weights with a scale for
each 128 numbers. The references are the makers' code at `c3a7efb` in bf16 (`scripts/reference/ltx_ref.py`), at 768 x 512 and
49 frames; a distance is of the predictions for the same latents, as a share of their rms, the video's then the sound's.
Every reference's tokens, places, masks and marks are the engine's exactly.

| | step | video | sound |
|---|---|---:|---:|
| Dev model, guided, Euler (four passes a step) | 0 | 0.0444 | 0.0296 |
| | 2 | 0.0634 | 0.0595 |
| Dev model, guided, second order | the second evaluation | 0.1186 | 0.0496 |
| Retake of a part of a clip | 0 | 0.0333 | 0.0189 |
| | a later one | 0.0260 | 0.0113 |
| Retake of the pictures, the sound kept | 0 | 0.0278 | |
| A sound without a video | 0 | | 0.0098 |
| DFR, first stage | 0 | 0.0781, keyframes 0.0799 | 0.0151 |
| | 6 | 0.0284, keyframes 0.0350 | 0.0063 |
| DFR, second stage with the detailing LoRA | 8 | 0.0393, keyframes 0.0640 | 0.0083 |
| DFR, a round of twice the frames | 11 | 0.0818, keyframes 0.1376 | |
| | 15 | 0.0299, keyframes 0.0880 | |

The guidance itself, the levels and the loops are the makers' to the last bit of bf16 (unit tests). The temporal upscaler is
0.0577 from theirs in bf16; the sound's encoder 0.0787.

Whole clips, on the same card, `diffuse video`:

| | took |
|---|---:|
| 960 x 640, 73 frames, distilled | 99.8 s |
| the same, `--dev plain` | 172.4 s |
| the same, a part made again by the dev model (`--dev plain --retake`) | 181.7 s |
| the same, `--dev fine` | 407.8 s |
| the same, `--dfr 1` | 60.5 s to 72.7 s |
| 960 x 640, `--dfr 2`: 145 frames, 48 a second | 127.9 s |
| 1920 x 1280, `--dfr 2 --stages 3`: 145 frames | 235.5 s |

- The times are of whole commands, loading included, on a machine that ran other work beside them: they say what a clip
  costs, not which mode is faster. The distilled clip's has 36 s of decoding, most of it the decoder's kernels compiled
  for the first time (9 to 10 s in the clips after it); `--dev fine`'s is from before the LoRA merge below, which took
  64 s in place of 127 s in `--dev plain`.
- Packing the 8-bit weights on the card takes 15.4 s in place of 133 s on that machine's processor, and gives the same
  bits. On the Quadro RTX 6000's driver it first did not (0.05 % of the codes one apart, 1 to 3 % of the scales in their
  last bits): the driver simplified the correction of a division. It is now kept as written, and `pack_check` is in the suite.
- LoRAs merge at 36.1 GFLOPS a thread in place of 9.2.

## 21 December 2026: Kandinsky ImageSR 2.0 Flash

A rented RTX 4090 (Linux, driver 580.82), bf16, x4 at creativity 4. The reference is the makers' package (1.2.0) from the
same files, on the same card and day, each a median of settled runs. Its attention has three ways to run: NATTEN's kernels,
its fastest, which had to be built from source (0.21.7), and PyTorch's own attention, which it falls back to
without NATTEN.

| Picture | diffuse-rs | Makers' code, with NATTEN | Makers' code, without |
|---|---:|---:|---:|
| 160 x 136 to 640 x 544 | 209 ms | **150 ms** | 224 ms |
| 420 x 300 to 1680 x 1200 | 1153 ms | **1084 ms** | 1249 ms |
| 512 x 512 to 2048 x 2048 | **2430 ms** | 2482 ms | 2803 ms |

So the engine is behind the makers' fastest form on small pictures and level with it at 2048 x 2048. Its time includes
bringing the picture back as bytes; the reference's ends with the picture on the card. At 2048 x 2048 the card works 2.08 s
of the 2.43 (encoder 522 ms, transformer 629 ms at 113 TFLOPS, decoder 928 ms); the reference's parts take 506, 673 and
1258 ms. 1024 x 1024 to 4096 x 4096 takes 9.4 s from the command (one run) with 11.5 GB of the card's memory in use, against
9.8 s and 8.1 GB of the reference's own allocations.
The 4B model (`diffuse upscale`): 17.6 s for the same picture, and 6.5 s against 2.9 s at 2048 x 2048.

Errors against the makers' code in f32 (`flash_check`):

| Picture | Velocity: diffuse-rs | PyTorch, bf16 | Picture: diffuse-rs | PyTorch, bf16 |
|---|---:|---:|---:|---:|
| 61 x 47 (padded) | 0.01007 | 0.01002 | 0.03296 | 0.03291 |
| 160 x 136 | 0.00490 | 0.00552 | 0.02554 | 0.02528 |
| 420 x 300 | 0.00516 | 0.00533 | 0.02439 | 0.02471 |
| 512 x 512 | 0.00696 | 0.00718 | 0.01651 | 0.01666 |

## 21 December 2026, later still: FLUX 3 Image Klein, whole (on an RTX 5090, 16 steps in 3.02 s against ComfyUI's 2.96; in 8 bits 1.39 against 1.95)

One rented RTX 5090 (570 W, driver 620.70.06, Linux). The makers' files for ComfyUI, `black-forest-labs/flux-3-image-klein-comfy` at
`09192d1a`, in bf16. ComfyUI at `12bf1e3`, PyTorch 2.14.1+cu130, `scripts/reference/comfy/flux3_klein*.json` through `comfy_bench.py`, the
runs after the first. 1024 x 1024.

| | diffuse-rs, sampling | ComfyUI, sampling | diffuse-rs, with the decoding | ComfyUI, its whole run |
|---|---:|---:|---:|---:|
| 16 steps, bf16 | 3.02 s (187 ms a step) | **2.96 s** | 3.12 s | 3.36 s |
| 16 steps, 8 bits | **1.39 s** (86 ms, `i8`), 1.96 s (`f8`) | 1.95 s (`fp8_e4m3fn_fast`) | 1.50 s (`i8`) | 2.15 s |
| an edit of one 1024 x 1024 picture, bf16 | 6.70 s (417 ms) | | 6.80 s | 7.21 s |
| the same, 8 bits | 3.30 s (205 ms, `i8`), 4.66 s (`f8`) | | 3.40 s (`i8`) | 4.64 s |
| the base model, 50 guided steps, bf16 | 18.6 s (344 ms) | 19.2 s | 18.7 s | 19.7 s |
| the same, 8 bits | 7.99 s (157 ms, `i8`), 13.6 s (`f8`) | | 8.1 s (`i8`) | 12.1 s |

- ComfyUI's sampling is its own rate, given where it was read (5.41 and 8.21 steps a second; 2.61 for the base). Its whole run also
  writes the picture's file, and for an edit may do more that ours has counted apart (reading the picture, 0.3 s), so the last two columns
  flatter ours a little.
- In bf16 the distilled model's sampling is 2 % behind ComfyUI's.
- The base model's steps were not steady here: one to four of the 50 took 0.4 to 1.8 s in every bf16 and `f8` run, on the engine's side,
  and in one `f8` edit four did. The totals above hold them; the cause was not found (a rented machine's other work, or ours).
- The card's most used through the command: 13.5 GB in bf16, 9.2 in `f8`, 8.1 in `i8`; an edit 15.9, 11.0 and 9.7.
- **Streaming.** Planned as for a 9 GB card, bf16 streams 13 of the blocks (3.2 GB): 189 ms a step, and an edit 19 (4.7 GB): 419 ms.
  `i8` planned as for a 6 GB card streams 8 (1.0 GB): 87 ms. The pictures are the same bit for bit. The whole command's most used was
  then 11.0, 11.9 and 7.4 GB, above the 9, 9 and 6 planned for. Which step holds it was not looked into, so this does not show that
  cards that small run it.

**What made it faster.** Calls that touch nothing of each other's now run without waiting for one another (`Plan::beside`): the MLP
beside the queries, keys and values, a stream's norms, packings and last layers beside the other's; and the prompt's first 5 blocks beside
the picture's (`Plan::alongside`). A pass went from 200.3 to 188.6 ms with the first and to 186.5 with the second (bf16), 88 to 82 ms in
`i8` and 128 to 120 in `f8`.

**Accuracy** (`flux3_check`, against `flux3_ref.py`: the makers' own code at `bfc8889a`, computed in f32 and as they run it in bf16), on
an RTX PRO 5000 Blackwell:

| rms from f32 | diffuse-rs, bf16 | f8 | i8 | the makers' code, bf16 |
|---|---:|---:|---:|---:|
| a pass (rms 1.045) | 0.0385 | 0.0765 | 0.0803 | 0.0335 |
| a pass of the base model (1.032) | 0.0117 | 0.0240 | 0.0292 | 0.0139 |
| a pass of an edit (0.994) | 0.0280 | 0.0626 | 0.0914 | 0.0309 |
| the latents after 16 steps (0.864) | 0.0195 | 0.0913 | 0.1001 | 0.0281 |
| an edit's (0.873) | 0.0255 | 0.256 | 0.107 | 0.0396 |
| the base model's, after 50 (0.918) | 0.0416 | 0.126 | 0.125 | 0.0414 |

On the RTX 5090 the same pass is 0.0332 off in bf16, 0.0646 in `f8` and 0.102 in `i8`, and the latents after 16 steps 0.0214 and 0.112
(bf16, `i8`). The prompt's tokens are the makers' own, a reference picture's 0.0132 from their encoder's (rms 0.924), the
schedule's times within 6e-8.

**LoRAs.** Merged against ComfyUI's own merge (`lora_check`, 48 layers of the first 2 blocks): 0.1885 of what the LoRA adds, which is
bf16's own rounding.

**Samplers, and a picture kept in part** (`flux3_check samplers`, against ComfyUI at `12bf1e3` from the same noises: 512 x 512, 8 steps, three
noises; an RTX 5090, driver 610.57.04). The rms of the final latents from ComfyUI's in f32, beside that of ComfyUI's own in bf16:

| | distilled | ComfyUI, bf16 | base, guidance 4 | ComfyUI, bf16 |
|---|---:|---:|---:|---:|
| `euler` | 0.116 | 0.133 | 0.178 | 0.183 |
| `euler-ancestral` | 0.190 | 0.117 | 0.103 | 0.118 |
| `lcm` | 0.330 | 0.273 | 0.305 | 0.308 |
| `er-sde` | 0.360 | 0.369 | 0.319 | 0.218 |
| `res-2m` | 0.077 | 0.168 | 0.183 | 0.191 |
| from a picture at 0.6, a part kept | 0.087 | 0.089 | 0.077 | 0.076 |

A single noise moves these a lot (`lcm` 0.10 to 0.69): the averages of three do not rank the two programs. The nearest other sampler is
0.28 to 1.0 away. ComfyUI has no `res-2s`, so that one was only looked at. Outside a mask the pixels are the given picture's, every
one.

**On Windows**, an RTX PRO 6000 Blackwell Max-Q (300 W, driver 621.61), settled: a pass at 1024 x 1024 is 167 ms in bf16, 103 in `i8` and
109 in `f8` (0.0353, 0.0933 and 0.0712 from f32), an edit's 380 ms, and 16 steps in bf16 2.87 s, their latents 0.0191 from f32. The samplers
are right there too. Streaming is not free on that machine: at 768 x 512, planned as for a 9 GB card, 12 blocks (2.9 GB) are streamed and
a step takes 217 ms against 62, with the same picture bit for bit. That is 13 GB copied a second, so the copies probably set the pace: a
step this short does not hide them.

## 21 December 2026, later: Krea 2 (on an RTX 5090, Turbo's 8 steps in 3.90 s against ComfyUI's 4.40; in 8 bits 1.73 against 2.61)

The files of `Comfy-Org/Krea-2` at `588feaf9`, in bf16. ComfyUI at `12bf1e3`, PyTorch 2.14.1+cu130,
`scripts/reference/comfy/krea2_turbo.json` through `comfy_bench.py`, the runs after the first. 1024 x 1024, 8 steps, a prompt
of 29 tokens, on two rented cards, on Linux.

An RTX 5090 (570 W, driver 620.70.06):

| | diffuse-rs | ComfyUI |
|---|---:|---:|
| bf16, 8 steps | **3.90 s** (485 ms a step) | 4.40 s |
| bf16, sampling and decoding | 3.96 s | 4.56 s, writing the file too |
| 8 bits, 8 steps | **1.73 s** (215 ms, `--products i8`), 2.34 s (`f8`) | 2.61 s (`fp8_e4m3fn_fast`) |
| 8 bits, sampling and decoding | 1.79 s (`i8`), 2.40 s (`f8`) | 2.79 s, writing the file too |

The card's most used through the command: 28.6 GB in bf16, 16.5 GB in `f8`, 13.5 GB in `i8`. ComfyUI's sampling time is
its own rate, 1.82 and 3.06 steps a second; its whole run also writes the picture's file, which ours leaves out, so the sampling is
the comparison to read.

An RTX PRO 5000 Blackwell 48 GB (300 W; driver 580.196.07), **held back by its machine**: the driver reported "HW power brake
slowdown" active, and had for 7.7 days, so it ran at a fraction of its speed. Both programs ran under it, but these times say
nothing about that card:

| | diffuse-rs | ComfyUI |
|---|---:|---:|
| bf16, a step | 1797 ms | 1940 ms |
| bf16, 8 steps | 14.4 s | 15.5 s |
| 8-bit floats, a step | 1067 ms (`--products f8`) | 1180 ms (`fp8_e4m3fn_fast`) |
| 8-bit floats, 8 steps | 8.6 s | 9.4 s |
| 8-bit integers, a step | 1230 ms (`--products i8`) | |
| the whole command, everything loaded from disk, bf16 | 18.7 s | 34.8 s (the first run) |

The rest of this section was measured on this second card, its speeds with the same caution.

- This driver has no 8-bit floats in Vulkan, so with `i8` the MLP's second layer ran in bf16 (375 ms of the 1230).
- Raw's 52 guided steps take 189 s in bf16 (3.6 s a step of two passes).

**Memory, and streaming.** The card's most used through the command: 24.1 GB in bf16, 13.0 GB in `f8`, 15.7 GB in `i8`. Planned as for
a 16 GB card, bf16 streams 16 of the 28 blocks (13.9 GB) and peaks at 12.8 GB, 1804 ms a step; `f8` planned as for a 12 GB card
streams 10 (4.3 GB) and peaks at 9.8 GB, 1074 ms a step. The pictures are the same bit for bit as when nothing is streamed.

**Accuracy** (`krea2_check`, against `krea2_ref.py`: the makers' own model code, computed in f32 and as they run it in bf16). The
text states are ComfyUI's, which it computes in f32 from bf16 weights.

| rms from f32 | diffuse-rs, bf16 | i8 | f8 | the makers' code, bf16 |
|---|---:|---:|---:|---:|
| Raw, a pass at t = 0.75, 512 x 512 (rms 1.190) | **0.0077** | 0.0129 | 0.0197 | 0.0683 |
| Turbo, the same (rms 1.255) | **0.098** | 0.177 | 0.102 | 0.316 |
| Turbo, the latents after 8 steps, 1024 x 1024 (rms 0.477) | **0.034** | 0.141 | 0.119 | 0.082 |

- Text states: 0.0019 from f32 for the first (rms 0.27), 0.096 for the last (rms 10.7). The reference's latents decoded here are
  0.78 levels of 255 from ComfyUI's picture.
- Nearly all of the makers' bf16 error is one rounding. The first block's keys have a channel whose learnt scale is 52.8 (the
  others' median is 1.4), so for every token it is near 600, where bf16's numbers are 4 apart. Rounding the keys alone, in f32
  otherwise, moves Turbo's velocity by 0.323; every other intermediate alone moves it by under 0.05. A softmax does not see a
  vector taken from all the keys, so in the 2 blocks whose scores have no bound (0 and 26) the keys are counted from the
  picture's last token's before they are rounded.
- On the RTX 5090 the latents end 0.032 from f32 in bf16, 0.190 in `i8` and 0.151 in `f8`: the 8-bit paths differ from card to card.
- With that in all 28 blocks Turbo's pass is nearer still in bf16 (0.039) and further in f8 (0.247), its finished latents are the
  same distance (0.034, and 0.116 in f8), and the step 2.5 to 5 % slower: it stays in the two. A single Turbo pass on pure noise
  is a jumpy measure; the suite's bounds are on Raw's.

**LoRAs.** Merged weights against ComfyUI's own merge (`lora_check`; the first 2 blocks of each kind): the style LoRA in diffusers'
names (264 layers) 0.276 of what it adds, bf16's rounding being 0.303; the makers' Turbo LoRA for Raw (271 layers) 0.152, the rounding
0.162. (Below the rounding, since the file holds some tensors in f32.) No layer of either was unknown.

**On Windows**, an RTX PRO 6000 Blackwell Max-Q (300 W, driver 621.61), settled: a pass of Raw at 512 x 512 is 119 ms in bf16, 66 in
`i8` and 68 in `f8` (0.0076, 0.0160 and 0.0201 from f32), and Turbo's 8 steps at 1024 x 1024 in bf16 take 3.60 s, their latents 0.036 from
f32. Streaming costs a lot there: Turbo at 768 x 512, planned as for a 16 GB card, streams 16 blocks (13.9 GB) and a step takes 1011 ms
against 171, with the same picture bit for bit. That is 14 GB copied a second, so the copies probably set the pace. The braked card
above hid them behind its slow steps.

## 21 December 2026, later: MOSS-Image

A rented RTX 5090 (vast.ai, driver 610.57.04, Linux), 1024 x 1024. Weights: `OpenMOSS-Team/MOSS-Image-SFT` at `f972bd4b`
and ComfyUI's files of the same model (`Comfy-Org/MOSS-Image` at `2929efe3`). References: the makers' pipeline in PyTorch
2.16.0 (`scripts/reference/moss_ref.py`), and ComfyUI 0.49.0 (`12bf1e33`, comfy-kitchen 0.2.44), whose times are of a whole
request with the models loaded and the prompt read, so sampling and decoding; the engine's add the decoding (0.13 s) to
the sampling.

| | diffuse-rs | ComfyUI | makers' code |
|---|---:|---:|---:|
| 50 guided steps, bf16 | 27.6 s | 30.4 s (30.4 s with `--fast`) | 35.0 s (sampling) |
| 50 guided steps, 8-bit integers | 12.7 s | **10.6 s** (`int8_convrot`) | |
| 4 steps with a LoRA, bf16 | 1.3 s | 1.5 s | |
| 4 steps with a LoRA, 8-bit integers | 0.7 s | 0.7 s | |
| a guided pass, bf16 | 538 to 542 ms | about 602 ms | 692 ms |
| a guided pass, 8-bit integers | 241 ms settled, 248 to 251 in a sampling | about 205 ms | |
| a guided pass, 8-bit floats | 352 ms | | |

**In 8 bits ComfyUI takes 17 % less time.** The difference is the attention: 0.54 ms for one of 4164 tokens in ComfyUI's kernel,
which holds the values and the weights in integers too, against 0.95 to 1.02 ms here (scores in integers, values in
bf16). The same was tried here, in `Attention`: a weight as a byte by its row's largest, the product with the values summed
in integers. It was slower on every tile tried (1.39 ms at best against 0.95, 24 heads of 4224 tokens), and not kept. Most
likely the row's largest and the conversions, a step each with cooperative matrices, cost more than the integer product
saves; that was not measured apart. The products are not the difference: seven other cuts of the largest one were tried, none faster (637 TFLOPS).

Distance from the makers' code in f32, as a share of the result's rms:

| | diffuse-rs bf16 | PyTorch bf16 | diffuse-rs i8 | f8 |
|---|---:|---:|---:|---:|
| the prompt's states (10 and 68 tokens) | 0.0304, 0.0204 | 0.0359, 0.0240 | | |
| a guided pass, 1024 x 1024 (with, without the prompt) | 0.0208, 0.0212 | 0.0220, 0.0224 | 0.0422, 0.0399 | 0.0571, 0.0544 |
| a guided pass, 512 x 512 | 0.0216, 0.0225 | 0.0237, 0.0242 | 0.0414, 0.0415 | |
| the latents after 50 steps, 1024 x 1024 | 0.1156 | 0.1146 | 0.202 | |
| the latents after 8 steps, 512 x 512 | 0.0833 | 0.0790 | 0.1674 | |

- The noise levels of 8 and 50 steps are the reference run's bit for bit (PyTorch's own differ by a float's last bit from
  one build to another), and the prompts' ids the same. Their latents decoded here are 0.42 levels
  of 255 from their picture.
- The MLP's second layer is in integers with `--products i8`: with it in 8-bit floats a pass is a little further (0.0437,
  0.0434), but the latents after 50 steps are nearer (0.180 against 0.202).
- 37 of the 42 blocks have scores that cannot overflow, by their norms' weights, and skip the pass that finds the largest.
- Weights on the card: 10.16 GB in bf16, 5.42 GB in 8 bits. The text encoder reads a prompt in 45 ms (PyTorch: 41 to 46).
  With `DIFFUSE_MEMORY=12` it runs in 2 parts (the same distances, 2.3 s a prompt), and 3 of the transformer's blocks are
  streamed at the same speed (139.9 ms a step against 139.6 at 512 x 512).
- On Windows, an RTX PRO 6000 Blackwell Max-Q (driver 621.61): a guided pass at 1024 x 1024 is 387.5 ms in bf16 and
  252.2 ms in 8-bit integers, settled (distances 0.0205 and 0.0420), 50 steps in integers 13.4 s; at 512 x 512, 90.1 and
  55.4 ms, and 107.2 ms in bf16 with the SPIR-V products (`DIFFUSE_PTX=0`). A prompt is read in 27 ms, 5.7 s in 2 parts.
- Few-step LoRAs are merged as ComfyUI merges them, to bf16's rounding (`lora_check`, the first 2 blocks: 0.551082 for the
  4-step one and 0.946573 for the 8-step one, the rounding's own numbers). Their pictures, and the base model's, were
  looked at.

## 21 December 2026: LoRAs merged as the weights load

`lora_check` compares each merged weight with the one ComfyUI's own loader makes (`scripts/reference/lora_ref.py`,
ComfyUI at `71096d1`, on the processor, in f32). The distance is a share of what the LoRAs add; "rounding" is what holding
ComfyUI's f32 result in bf16 costs by itself, the least a bf16 merge can be apart.

| Model | LoRAs | layers | diffuse-rs | rounding |
|---|---|---:|---:|---:|
| FLUX.2 Klein 4B | diffusers' names, at 0.8 | 86 | 0.198584 | 0.198584 |
| FLUX.2 Klein 4B | kohya's names, with alphas | 80 | 0.360877 | 0.360877 |
| FLUX.2 Klein 4B | the makers' names | 80 | 0.361779 | 0.361779 |
| FLUX.2 Klein 4B | two at once, at 0.7 and 0.5 | 80 + 80 | 0.413152 | 0.413152 |
| Z-Image (2 blocks of each kind compared) | the makers' names | 240 | 0.544594 | 0.544594 |
| Qwen-Image-Edit-2511 (2 blocks compared) | Lightning, 4 steps | 720 | 0.851468 | 0.851468 |

- ComfyUI skips three layers of the first LoRA (the final projection and two modulations) that the engine merges.
- This ComfyUI does not know Ideogram's names in diffusers' form, so the 2-step LoRA was checked by its pictures: sharp
  in 2 steps with it, dark and blurred without.
- Klein with its LoRA of 86 layers, whole command on an RTX PRO 6000 Blackwell (driver 621.61): 8.2 s against 7.3 s
  without; the 4 steps 0.59 s against 0.60 s.
- On a Quadro RTX 6000 (driver 581.42), Ideogram's picture in 2 steps samples in 3.4 s, Qwen-Image-Edit's in 4 steps in 14.4 s.

## 20 December 2026, latest: LTX-2.5's text encoder against the reference, on Windows and Linux

The regression suite gains `ltx-states` and `ltx-states-streamed`: Gemma 4's 49 states of the fox prompt (37 tokens,
`ltx_check states`) against the states the makers' code gave (`scripts/reference/ltx_ref.py`), and the same with
`DIFFUSE_MEMORY=12`, which streams 28 of its layers (12.7 GB) from the machine's memory. Each also checks that this
engine's tokenizer gives the reference's ids. The weights as published (LTX-2.5 at `69ecadd4`, the encoder in bf16,
`gemma4-12b-with-proj-ltx-2.5-bf16.safetensors`).

| | the card | distance from the reference (of rms): mean of states 1 to 48, worst, last | a prompt, whole | streamed (12 GB) |
|---|---|---|---:|---:|
| Windows | Quadro RTX 6000 (Turing, driver 581.42) | 0.0096, 0.0411, 0.0042 | 112 ms | 1063 ms |
| Linux | rented RTX 4500 Ada (vast.ai, driver 595.91.07, Ubuntu 22.04) | 0.0083, 0.0298, 0.0051 | 317 ms | 711 ms |

- On each machine all 49 states are the same bit for bit whole and streamed.
- The two cards differ from each other by their kernels (Ada's products are not Turing's); the Ada is the closer to
  the reference on 35 of the 48 states.
- A short prompt is too little work to hide the copies behind: streamed, a prompt costs the time to copy the 12.7 GB
  across the bus, once per prompt (0.4 to 1 s here).
- The rented machine's container held only NVIDIA's compute libraries, so Vulkan saw only llvmpipe (the engine says
  so and stops). The same driver's Vulkan libraries from NVIDIA's installer (`NVIDIA-Linux-x86_64-595.91.07.run -x`,
  its `lib*.so.595.91.07` not already there and `nvidia_icd.json`) made the card usable.

## 20 December 2026, later again: streamed blocks (LTX-2.5 and Qwen-Image-Edit on a 16 GB card, and as on a 12 GB one)

A model larger than the card keeps some blocks' weights in the machine's memory (`Gpu::load_streamed`). Before
each such block runs, its weights are copied onto the card into one of two slots. The copy is made by the card's
copy engines (a queue of the family that copies and does not compute) while the blocks before it compute, and
timeline semaphores order the two queues. The blocks so kept are the fewest that let the rest fit
(`parts::budget`: the card less a tenth and 512 MB, and no more than the driver says is free), spread evenly through
the model so that each copy has several blocks' time to arrive (`stream::choose`). LTX-2.5's transformer and Gemma
4 encoder, and Qwen-Image-Edit's transformer, text encoder and modulation, load so.

One rented RTX 5060 Ti 16 GB (vast.ai; driver 595.91.07, PCIe 4.0 x8, 62 GB of memory), Linux binaries
of this branch built on Ubuntu 22.04 (WSL). Weights as published, each file checked against its SHA-256:
Qwen-Image-Edit-2511 at `6f3ccc0b`, LTX-2.5 at `69ecadd4`. `DIFFUSE_MEMORY=<GB>` plans as for a card of that size.
Memory is the card's most used through the whole command. The clips and the edits are each the same bit for bit
whatever was streamed (`cf7e72ff` and `14cf9bf5`): the numbers do not depend on what is streamed.

**A pass, streamed blocks beside the kernels and between them** (`qwen_check pass`, `ltx_check pass`; the copies
between the kernels with `DIFFUSE_COPIER=0`):

| | streamed | copies beside | copies between | error |
|---|---|---:|---:|---|
| Qwen-Image-Edit, whole | none | 893 ms | | velocity 0.0170 of rms |
| Qwen-Image-Edit, `DIFFUSE_MEMORY=8` | 35 of 60 blocks, 8.2 GB | 921 ms | 1506 ms | 0.0170 |
| LTX-2.5 (20.0 GB of weights) | 16 of 48 blocks, 6.4 GB | 827 ms | 1283 ms | video 0.04447 apart, audio 0.01454 |

The copies between the kernels cost what crossing the bus costs (about 13.5 GB/s); beside them, Qwen-Image-Edit's
pass is 3 % slower with more than half its blocks in the machine's memory, and LTX's no slower than the bus allows.
LTX's video error is the same with the copies beside and between, which rules out the copies; the RTX 4090's in the
section below, with nothing streamed, was 0.0399.

**The commands** (Qwen-Image-Edit: the fox at 1024 x 1024 made a watercolour, 40 steps with true CFG; LTX-2.5:
49 frames of 768 x 512 with sound, 8 + 3 steps), the kernels compiled before (a fresh machine's first clip took
224.6 s, 113.7 s of it compiling the decoders' kernels):

| | streamed | steps | in all | memory |
|---|---|---:|---:|---:|
| Qwen-Image-Edit, the whole card | none (the transformer 14.0 GB) | 310.4 s (80 passes) | 373.4 s | 14.2 GB |
| Qwen-Image-Edit, as on 12 GB | encoder 9 layers, transformer 21 blocks (4.9 GB) | 310.9 s | 367.1 s | **11.1 GB** |
| LTX-2.5, the whole card | encoder 18 layers, transformer 17 blocks (6.8 GB) | 830 and 2088 ms | **89.9 s** | 15.0 GB |
| LTX-2.5, as on 12 GB | encoder 28 layers, transformer 29 blocks (11.6 GB) | 862 and 2120 ms | 92.6 s | **10.4 GB** |

Neither ran on a 16 GB card before: the earlier round's 5060 Ti stopped Qwen-Image-Edit after 16 minutes (the driver
had put working memory in the system's), and LTX-2.5 needed 20.6 GB (the 4090: 94.5 s to load and sample).
Planned as for a 12 GB card, both fit in 11.1 GB, Qwen-Image-Edit at the same speed and LTX-2.5 3 % slower. The edit
and the clip were looked at: the watercolour keeps the composition; the fox runs across snow at sunrise, frame
after frame.

Rented for about 0.6 dollars (the first host, its uploads at 25 KB/s through vast's proxy, returned after a few
minutes).

## 20 December 2026, later still: Z-Image and Ideogram in 8 bits, a text encoder in parts (both models on a 12 GB card)

Two rented cards (vast.ai, `nvidia/cuda:12.8.1-base-ubuntu22.04`): an RTX 5060 Ti 16 GB (driver 595.112.07, 180 W)
and an RTX 3060 12 GB (driver 595.71.05, 170 W). Linux binaries of this branch built on Ubuntu 22.04 (WSL); the
weights as in the section below (Z-Image at `04cc4abb`, Ideogram 4.6 dev at `3293483f`, each file checked against
its SHA-256), the same reference files as the Quadro RTX 6000's. The prompt: "A red fox asleep on a mossy stone wall at dawn,
mist in the valley behind, 85 mm photograph", seed 1, 1024 x 1024. Memory is the card's most used.

**Z-Image's pass in 8 bits** (`zimage_pass`, two guided passes of 1024 picture tokens; PyTorch in bf16 is 0.02895
from the pass in f32):

| RTX 5060 Ti | error | times bf16's | a pass | memory |
|---|---:|---:|---:|---:|
| bf16 | 0.02403 | | 592.6 ms | 12.0 GB |
| 8-bit floats (`--products f8`) | 0.12428 | 4.3 | 345.6 ms | 6.4 GB |
| 8-bit integers, every product | 0.33262 | 11.5 | 211.7 ms | 6.4 GB |
| the same, the scores in bf16 | 0.32670 | 11.3 | 223.3 ms | |
| integers, queries, keys and values in bf16 | 0.31926 | 11.0 | 318.7 ms | |
| integers, the attention's layer in bf16 | 0.32728 | 11.3 | 252.4 ms | |
| integers, the MLP's first layer in bf16 | 0.32012 | 11.1 | 389.9 ms | |
| integers, the MLP's second layer in bf16 | 0.14966 | 5.2 | 302.4 ms | |
| **integers, the MLP's second layer in 8-bit floats (`--products i8`)** | **0.16095** | **5.6** | **238.3 ms** | 6.4 GB |

The MLP's second layer reads `silu(w1 x) * w3 x`, whose few outlying channels leave one scale a token too coarse for
integers; 8-bit floats keep them. So `--products i8` holds that layer in floats, or in bf16 on a card without them:
on the RTX 3060 a pass is 0.15221 (5.3 times) in 625.3 ms and 7.8 GB, against 0.32792 in 465.1 ms with every
product in integers. Klein's products are not changed. The 4-step sampling check: 1.2693 (5060 Ti) and 1.2670 (3060)
from the sampling in f32, PyTorch's 0.8383 (1.5 times), the same latents twice.

**Z-Image's command**, 50 guided steps:

| | sampling | in all | memory |
|---|---:|---:|---:|
| RTX 5060 Ti, bf16 | 125.0 s (2498 ms a step) | 135.7 s | 12.5 GB |
| RTX 5060 Ti, `--products f8` | 79.7 s | 91.9 s | 7.0 GB |
| RTX 5060 Ti, `--products i8` | **55.5 s** (1106 ms a step) | **66.0 s** | 7.1 GB |
| RTX 3060, `--products i8` | **140.1 s** (2797 ms a step) | **151.9 s** | 8.4 GB |

The RTX 3060 could not run Z-Image before (11.7 GB of bf16 weights). The pictures are the same scene, each of the
8-bit ones a little differently laid out; with every product in integers (50.5 s on the 5060 Ti) the sky was
mottled, with the second layer in floats it is as smooth as bf16's. The bf16 picture is the same bit for bit as the
section below's on its 5060 Ti (`eed729d0`): the bf16 plan is unchanged.

**Ideogram in 8 bits** (`--products i8`: its four products and, its head of 256 taken whole, the attentions' scores
in integers). Its pass at 512 x 512 against the reference: 0.09552 (5060 Ti) and 0.09425 (3060) from the pass in
f32, PyTorch's 0.01754 (5.4 times), 9.8 GB; with the MLP's second layer in floats 0.07962 (4.5 times) but 11 % slower
(789 against 710 ms a pass at 1024 x 1024), so Ideogram keeps every product in integers. A pass at 1024 x 1024:
713 ms on the 5060 Ti, 1938 ms on the 3060, 10.2 GB.

**A text encoder in parts.** Ideogram's (Qwen3-VL-8B's text tower) holds 13.9 GB: a card that cannot hold it runs it
in parts, each part's layers loaded, run and freed before the next, what a part leaves for the next carried in the
system's memory (`parts::Parted`). Its 13 states against the reference are the same to the digit whole and in parts:

| Ideogram's text encoder | parts | a prompt | memory |
|---|---:|---:|---:|
| RTX 5060 Ti | 1 | 92 ms (loaded once, 5.1 s) | 13.4 GB |
| RTX 5060 Ti, `DIFFUSE_MEMORY=8` | 3 | 4.9 s | 6.4 GB |
| RTX 3060 | 2 | 5.3 s | 10.6 GB |
| RTX 3060, `DIFFUSE_MEMORY=8` | 3 | 6.5 s | 6.5 GB |

The parts are cut by the smaller of the card's size and what the driver says the process may still take
(`VK_EXT_memory_budget`). On the 5060 Ti with a Z-Image pass check holding 6.4 GB in another process, the encoder ran
in 2 parts, its states the same to the digit, 6.3 s a prompt; the build before this guard planned it whole and
failed to allocate (`the buffer language_model.layers.25.mlp.gate_up`).

**Ideogram's command**, 12 steps, `--products i8`: 22.7 s in all on the 5060 Ti (12 steps in 8.7 s, 13.4 GB, the
encoder whole; with `DIFFUSE_MEMORY=10` in 2 parts, 22.3 s and 10.2 GB, the same picture bit for bit); 40.6 s on the
3060 (12 steps in 23.3 s, 10.6 GB, the encoder in 2 parts; with `DIFFUSE_MEMORY=10` 39.1 s, the same picture).
Neither card could run it before (18.6 GB of transformer in bf16); the 4090 took 33.4 s in bf16 (section below).

## 20 December 2026, last: the other models on rented GeForce cards (all right where they fit; Z-Image needs 16 GB, Ideogram 24, LTX-2.5 24)

Nine rented cards (vast.ai, one each, `nvidia/cuda:12.8.1-base-ubuntu22.04`), seven of which ran the models (a 3090
and a 5090 were returned before theirs). Linux binaries of `main`'s code at 9e81909 built on Ubuntu 22.04 (WSL). Each model's checks from `tests/regress/suite.json` against the same reference files
as the Quadro RTX 6000's (made by the makers' code), then each model's command. The weights as published, each file checked
against its SHA-256: Z-Image (`Tongyi-MAI/Z-Image` at `04cc4abb`), FLUX 3 Image Klein (`3b767ff9`), Ideogram 4.6 dev
(`3293483f`), ACE Music V1 Flash (`24af681c`), Kandinsky ImageSR 2.0 (`8282a763`), Qwen-Image-Edit-2511
(`6f3ccc0b`), LTX-2.5 (`69ecadd4`). Times are the whole command's unless said; memory is the card's most used.

Every check that ran said `right`, its distances from the f32 reference within a few percent of the Quadro RTX 6000's (FLUX 3
0.0187 against 0.0189; Z-Image's pass 0.0238 to 0.0240 against 0.0241; ACE's DiT 0.0362 to 0.0365 against 0.0373;
Kandinsky's velocity 0.0747 to 0.0755 against 0.0795; Qwen-Edit's velocity 0.0170 to 0.0176 against 0.0183;
Ideogram's 0.0179 against 0.0174; LTX's video prediction 0.0399 against 0.0386). The pictures are right (Z-Image's
fox, Ideogram's, the watercolor edit, the 4x upscale looked at); the 40 s songs and the upscales are the same bit for
bit on the 3060, 3080 Ti, 4060 Ti and 4070 (the songs on the 4090 too; its upscale and Z-Image's picture, on
driver 590.48, differ), and again on the 5060 Ti and 5070.

| Card (driver) | FLUX 3 Klein, a pass, 4096 tokens | Z-Image, 1024², 50 guided steps | Ideogram, 1024², 12 steps | ACE Music, a 40 s song | Kandinsky SR, 512 to 2048 | Qwen-Edit 2511, 1024², 40 steps |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 12 GB (595.71) | 1956 ms | does not fit | does not fit | 53.8 s, 3.0 GB | 36.7 s, 10.4 GB | not run (12 GB) |
| RTX 3080 Ti 12 GB (615.71) | 719 ms | does not fit | does not fit | 36.6 s | 24.9 s | not run (12 GB) |
| RTX 4070 12 GB (615.71) | 801 ms | does not fit | does not fit | 28.4 s | 16.6 s | not run (12 GB) |
| RTX 5070 12 GB (620.73) | 674 ms | does not fit | does not fit | 24.2 s | 14.8 s | not run (12 GB) |
| RTX 4060 Ti 16 GB, 100 W (615.71) | 1121 ms | 170.0 s (148.2 sampling), 12.2 GB | does not fit | 35.4 s | 21.5 s | 441.8 s (361.0 sampling), 14.9 GB |
| RTX 5060 Ti 16 GB (620.70) | 941 ms | 141.5 s (127.5), 12.2 GB | does not fit | 24.5 s | 18.1 s | stalled: stopped after 16 min |
| RTX 4090 24 GB (590.48) | 313 ms | 53.0 s (40.6), 12.3 GB | 33.4 s (7.2 sampling), 18.0 GB | 27.2 s | 10.0 s | 200.6 s (106.7), 14.0 GB |

- **"Does not fit"**: the weights are held in bf16 (Z-Image's transformer 11.7 GB, Ideogram's 18.6 GB with a 16.3 GB
  text encoder), and the engine stops at the first buffer the card cannot hold ("A device memory allocation has
  failed"). FLUX 3 Klein's pass takes 9.4 to 10.3 GB, Kandinsky 10.3 to 12.5, ACE 2.8 to 4.0.
- **Qwen-Image-Edit at the edge of 16 GB:** the 4060 Ti held it (14.9 GB at most). The 5060 Ti (69 MB less memory)
  ran its 40 steps at 100 % and 40 W of its 150: the driver had put part of the working memory in the system's,
  read over PCIe; stopped after 16 minutes. Its check (one pass, smaller) ran: 915 ms against the 4060 Ti's 1054.
- **LTX-2.5 on the 4090** (24 GB): its check right (a pass 407 ms against the Quadro RTX 6000's 686), a clip of 49
  frames of 768 x 512 sampled in 94.5 s with the load (8 steps of 407 ms, 3 of 840), 20.6 GB; then driver 590.48
  refused four kernels of the sound's decoder (`vkCreateComputePipelines`: "an unknown error", VK_ERROR_UNKNOWN), so
  neither clip nor the sound check finished. The four are valid SPIR-V (`spirv-val`): f16 products into floats,
  tiles of 128 x 128 by 64, 128 threads, workgroup scope, which the driver lists as supported. The Quadro RTX 6000's 581.42 and
  the RTX PRO 6000's 621.61 take them; a 3090 and a 5090 on 610.57 were returned before their LTX run. `DIFFUSE_REFUSED`
  (new) keeps a refused kernel in a folder, for a validator or a driver's bug report.
- **Where 8 bits would help most on these cards:** Z-Image and Ideogram in 8-bit integers would fit 12 and 16 GB
  cards (Klein's i8 takes 5.3 GB), and their products would run at the integer rate, as Klein's `--products i8` does.

Rented for about 33 dollars, most of it per-GB download charges (one host billed 0.052 dollars a GB) and downloads
done twice after a script of mine ran two downloaders on the same files.

## 20 December 2026, later: the attentions' scores in 8-bit integers (FLUX.2 Klein 1.8 to 2.1 times as fast as ComfyUI's fastest on seven GeForce cards)

After the 8-bit integer products, attention was the largest part of a step on GeForce cards (43 % of a pass
on the 4060 Ti), its two products in bf16 with float sums, at half rate. `--products i8` now computes its scores from
queries and keys in signed bytes: the queries' and keys' kernel (norm and RoPE) writes each token's head as bytes
with a scale of its own (its largest number over 127) instead of writing it back in bf16
(`QkRope::codes`), and the attention multiplies the bytes on the matrix units into 32-bit integer sums, which
become floats once, times both scales (`Attention::int8`, NVIDIA's second cooperative matrix extension, SPIR-V;
from Ampere on). The weights times the values stay bf16 with float sums. Klein's scores are bounded (under 67.7
for its learnt scales), so the softmax keeps no largest score, as before.

Seven rented cards (vast.ai, one each, `nvidia/cuda:12.8.1-base-ubuntu22.04`), Linux binaries built on Ubuntu
22.04 (WSL): this branch and `main` (06f99b8) side by side on each card, then ComfyUI v0.45.3 (`71096d1a`, PyTorch
2.10.0+cu128) on the same card the same hour, measured as on 20 December below (FLUX.2 Klein 4B distilled,
Comfy-Org's download at `5b3abca`, 1024 x 1024, 4 steps, the fox prompt, seeds 1 to 4 for one load; the
sampling's time, settled: seeds 2 to 4; ComfyUI's `(t12 - t4) / 2` over three warm runs each).

| Card | Driver, power limit | Engine, bf16 | `--products i8`, `main` | `--products i8` now | ComfyUI, bf16 | ComfyUI's fastest |
|---|---|---:|---:|---:|---:|---:|
| RTX 3060 12 GB | 595.112.07, 170 W | 5.61 to 5.67 s | 2.71 to 2.89 s | **2.41 to 2.45 s** | 6.25 s | 4.87 s (bf16, `--fast`) |
| RTX 3080 Ti 12 GB | 615.71.09, 300 W (350 W stock) | 2.21 to 2.22 s | 1.11 to 1.15 s | **1.00 to 1.01 s** | 2.40 s | 1.77 s (bf16, `--fast`) |
| RTX 3090 24 GB | 595.91.07, 300 W (350 W stock) | 2.18 to 2.19 s | 1.12 s | **1.01 to 1.03 s** | 2.38 s | 1.82 s (bf16, `--fast`) |
| RTX 4060 Ti 16 GB | 615.71.09, 100 W (its host's cap; 165 W stock) | 3.50 to 3.51 s | 1.59 to 1.60 s | **1.40 s** | 3.92 s | 2.89 s (`fp8_e4m3fn_fast`) |
| RTX 4070 12 GB | 610.57.04, 200 W | 2.58 to 2.61 s | 1.26 s | **1.12 s** | 2.84 s | 1.98 s (`fp8_e4m3fn_fast`) |
| RTX 5060 Ti 16 GB | 620.73.04, 150 W (180 W stock) | 3.04 s | 1.45 s | **1.27 to 1.28 s** | 3.51 s | 2.48 s (`fp8_e4m3fn_fast`) |
| RTX 5070 12 GB | 595.99.02, 200 W (250 W stock) | 2.22 to 2.23 s | 1.04 to 1.05 s | **0.93 s** | 2.50 s | 1.73 s (`fp8_e4m3fn_fast`, `--fast`) |

- **9 to 13 % off `--products i8`** on every card, which puts it 1.76 (3080 Ti) to 2.06 (4060 Ti) times as fast
  as ComfyUI's fastest. The engine's memory: 5.2 to 5.3 GB in 8 bits (the bytes and their scales add 48 MB),
  7.6 to 7.7 GB in bf16; ComfyUI's: 11.2 to 11.6 GB on the 12 GB cards, 14.1 to 15.5 GB on the 16 GB ones, 17.9
  to 21.0 GB on the 3090.
- **Where the time went** (the 4060 Ti, `klein_pass --kinds`, every call alone, ms a pass): attention 167.3 to
  115.1; the queries' and keys' kernel 11.5 to 9.2 (no bf16 written back); the pass 386.3 to 341.9 ms settled.
  The products (149 to 164 TFLOPS, at the card's integer rate) are now half the pass and attention a third.
- **The error.** Klein's pass against the published model's code (black-forest-labs/flux2 at `50fe516`) in f32,
  on the same seeded inputs as `klein_pass.py` (the distilled weights): on the RTX 3090, bf16 0.01162, bf16 with
  byte scores 0.01368 (PyTorch's bf16: 0.01430); `--products i8` 0.05512 before, 0.05542 now (+0.5 %). On a rented
  RTX PRO 6000 Blackwell Max-Q (595.99.02, 275 W): `main`'s i8 0.05458, now 0.05565 (+2 %), the pass 107.4 to
  109.0 ms before, 103.8 to 104.8 now. The RTX PRO 6000 was not used for this.
- **The pictures:** 24.0 to 28.7 dB from bf16's (seeds 1 to 4: 25.5, 25.5, 24.0, 28.7), where the products alone
  gave 23.4 to 30.1: the same scenes. They are the same bit for bit on the 3060, 3080 Ti, 3090, 4060 Ti and 4070,
  and on the 5060 Ti and 5070 (another set, in every mode: Blackwell's kernels differ); bf16's and `main`'s i8
  pictures are those of the earlier runs.

The attention alone (`attn_bench`, Klein's sizes and tile: 256 threads, 128 queries x 64 keys, a walk of 8, ms):

| Card | bf16, bounded (as before) | bytes, bounded (now) | bf16, largest score kept | f16 sums, f16 numbers | f16 sums, bf16 numbers converted |
|---|---:|---:|---:|---:|---:|
| RTX 4060 Ti (100 W) | 7.38 | **4.52 to 5.02** | 8.80 | 7.72 to 8.22 | 19.75 |
| RTX 3060 | 26.42 to 26.72 | **18.16 to 18.69** | 31.36 | 26.85 to 26.88 | 60.26 |

- **Tried and dropped: 16-bit sums.** f16 with f16 sums runs at twice bf16's rate on these cards, but a weight in
  f16 must stay under 65504: Klein's bounded weights reach `exp(67.7)`, so the softmax must keep each row's largest
  score, whose reductions cost more than the halves save. Converting bf16 numbers to f16 in the kernel costs more
  still. With byte scores and f16 values summed in f16 (`--elem f16`) the attention took 6.5 to 7.0 ms on the
  4060 Ti, against 4.5 to 5.0 bounded with bf16 values.
- **Tried and dropped: the softmax's totals as a product** (the weights times a block of ones, instead of a sum by
  row each block): slower (3060: 33.3 against 26.4 ms in bf16, 25.0 against 18.5 with bytes).
- The scales cost nothing measurable: without their loads (a wrong result, for the time only) the attention took
  4.74 ms on the 4060 Ti, against 4.53 with them. A tile of 128 threads and 64 x 64 measured 4 to 8 % faster in
  this bench; not yet tried in the model.
- `attn_bench` takes the bench's sizes at random numbers, uploaded as bytes with `--int8`: it times an attention
  as the model's does on the 4060 Ti, and on the 3060 about twice as slowly as a block does (`block_bench`: 15.3 ms
  for its bf16 attention); compare its rows only with each other.

Rented for about 3.2 dollars in all.

## 20 December 2026, GeForce cards (8-bit integers: FLUX.2 Klein 1.5 to 1.8 times as fast as ComfyUI's fastest on an RTX 3060, 3080 Ti, 4060 Ti and 4070)

Five rented GeForce cards of 12 and 16 GB (vast.ai, one each, the card alone in an
`nvidia/cuda:12.8.1-base-ubuntu22.04` container), Linux binaries built on Ubuntu 22.04 (WSL) from this branch.
FLUX.2 Klein 4B distilled from Comfy-Org's download (`Comfy-Org/Flux-2-Klein-4B` at `5b3abca`), 1024 x 1024, 4
steps, the fox prompt, seeds 1 to 4 for one load (`diffuse image --count 4`); the time is the sampling's, settled.
ComfyUI v0.45.3 (`71096d1a`) on PyTorch 2.10.0+cu128 (Python 3.12), on the same card the same hour, its own
workflow (`scripts/reference/comfy/klein_distilled.json`) through `comfy_bench.py`, three warm runs each of 4 and
12 steps: its sampling is `(t12 - t4) / 2`, which leaves out its prompt and decoding as the engine's time does.
Memory is the card's most used while the command ran (`nvidia-smi` every 250 ms).

| Card | Driver, power limit | Engine, bf16 | Engine, `--products i8` | ComfyUI, bf16 | ComfyUI's fastest |
|---|---|---:|---:|---:|---:|
| RTX 3060 12 GB | 595.112.07, 170 W | 5.68 to 5.93 s | **2.81 to 2.84 s** | 6.23 s | 4.84 s (bf16, `--fast`) |
| RTX 3080 Ti 12 GB | 595.99.02, 350 W | 2.15 to 2.17 s | **1.14 to 1.17 s** | 2.30 s | 1.70 s (bf16, `--fast`) |
| RTX 4060 Ti 16 GB | 620.73.04, 165 W | 3.48 to 3.51 s | **1.56 to 1.57 s** | 3.90 s | 2.89 s (`fp8_e4m3fn_fast`) |
| RTX 4070 12 GB | 620.73.04, 140 W (its host's cap; 200 W stock) | 2.54 to 2.56 s | **1.33 to 1.34 s** | 2.85 s | 2.07 s (`fp8_e4m3fn_fast`, with or without `--fast`) |
| RTX 4080 16 GB | 595.91.07, 320 W | 1.54 s | not run | 1.76 s | 1.27 s (`fp8_e4m3fn_fast`, `--fast`) |

The engine's memory: 7.7 to 7.9 GB in bf16, 5.3 to 5.4 GB in 8 bits; ComfyUI's: 11.6 to 11.8 GB on the 12 GB
cards, 14.5 to 15.9 GB on the 16 GB ones. The 4080's 8-bit floats took 1.01 to 1.05 s; int8 was added after it was
returned (the 4060 Ti and the 4070 show what int8 is there against 8-bit floats: the same rate as 8-bit floats with
16-bit sums, which took 0.75 to 0.78 s on the 4080).

The product of 4608 x 3072 by 3072 x 9216 (`cuda_gemm`, PTX, settled), in TFLOPS:

| Card | bf16, float sums | f16, 16-bit sums | 8-bit integers | 8-bit floats, float sums | 8-bit floats, 16-bit sums |
|---|---:|---:|---:|---:|---:|
| RTX 3060 | 26.2 | 44.3 | **82.6** | no 8-bit floats before Ada | |
| RTX 3080 Ti | 70.9 | 124.6 | **209.4** | | |
| RTX 4060 Ti | 45.7 | 77.8 | **150.0** | 88.4 | 147.4 |
| RTX 4070 (140 W) | 59.2 | 68.6 | **145.5** | 113.4 | 134.5 |
| RTX 4080 | 96.2 | 163.2 | not run | 185.3 | 316.0 |

- **GeForce cards sum floats at half rate.** NVIDIA halves a GeForce card's tensor rate when the sums are 32-bit
  floats (bf16, and 8-bit floats), not when they are 16-bit floats or integers. Integers are exact and 8-bit
  integers keep their full rate: 3.0 to 3.3 times bf16's on these cards, 2.5 on the 140 W 4070, which its power
  holds back in every mode but the first.
- **8-bit integers** (`--products i8`, new): the large layers' weights packed to integers with a scale a row as
  they load, each layer's input packed with a scale a token by a kernel before it, `mma` of 16 x 8 x 32 of `s8`
  into 32-bit integer sums, which become floats once, times both scales (`diffuse_cuda::gemm::Product::int8`).
  From Ampere on (`sm_80`). On the RTX PRO 6000 Blackwell, Klein's pass against the reference in f32:
  error 0.0573, 3.9 times bf16's 0.0148, where 8-bit floats give 0.0807 (5.4 times); the pass 89.2 ms against 93.6
  in 8-bit floats; a picture 0.39 to 0.40 s against 0.41.
- **The pictures:** 23.4 to 30.1 dB from bf16's (seeds 1 to 4: 28.2, 30.1, 23.4, 27.2), where 8-bit floats give
  23.1 to 25.9 dB on the same card; the same scenes. Integer sums are exact, so the int8 pictures are the same
  bit for bit on the 3060, the 3080 Ti, the 4060 Ti and the 4070; their bf16 pictures are too.
- **8-bit floats with 16-bit sums**, tried first and dropped: twice 8-bit floats' rate on GeForce cards (147 against
  88 TFLOPS on the 4060 Ti), but a sum must stay under 65504, so the inputs must be packed small. Klein's tokens
  need most of the 8-bit range (a few channels far larger than the rest) and its weights little: packing the
  tokens to 448 and the weights to 2 overflowed, 256 and 0.25 held, at 6.2 times bf16's error. Integers run as
  fast and nearer the reference, so the model offers those; the PTX product keeps its 16-bit sums (`Product::half`).
- **ComfyUI's `--fast`** (16-bit sums, among others) takes 26 % off its bf16 sampling on the 3080 Ti and 22 % on
  the 3060, nothing on Ada with 8-bit floats. Its 8-bit floats there sum in floats, at half rate, which is the gap.
- **Where the time goes now:** a Klein block in bf16 on the 4060 Ti (`block_bench`, ms): the first layer 5.78,
  attention 7.12, the gated MLP 11.19, the second layer 10.70. With the products three times as fast, attention
  (bf16, float sums: half rate on these cards too) becomes the largest part of a step.

Rented for about 2.1 dollars in all.

## Apple M5

### 22 December 2026, LTX attention and decoding

Apple M5, 10 GPU cores and 32 GB unified memory, macOS 26.3 system Metal 4
driver, Rust 1.100 release on battery. Use the [imported Q4 pack and fox
prompt](METAL.md#generate) and [optional diffusion decoder](METAL.md#ltx-video-options).
Each command ran once in a fresh process. Times include loading, prompt
encoding, sampling, decoding and writing the MP4. Model downloads ran in
the background. A single pair gives a rough wall time comparison.

```sh
/usr/bin/time -p scripts/metal/diffuse video "$motion" --size 1024x640 --frames 49 \
  --stage1-steps 3 --stage2-steps 2 --seed 10 --sparse 1 -o out/fox-sparse.mp4
/usr/bin/time -p scripts/metal/diffuse video "$motion" --size 1024x640 --frames 49 \
  --stage1-steps 3 --stage2-steps 2 --seed 10 -o out/fox-dense.mp4
for decoder in conv diffusion; do
  /usr/bin/time -p scripts/metal/diffuse video "$motion" --size 384x384 --frames 17 \
    --stage1-steps 2 --stage2-steps 1 --decoder "$decoder" --seed 10 -o "out/$decoder.mp4"
done
```

| 1024 × 640, 49 frames | Refinement steps | Sampling | Wall |
|---|---:|---:|---:|
| Dense | 15.672 s and 15.713 s | 51.9 s | 71.38 s |
| Sparse at 1 | 13.309 s and 13.299 s | 48.2 s | 68.75 s |

Sparse attention saved about 15% of the two refinement steps and 4% of
the full command. It changed details in the snow and the fox. The RGB
frames decoded by FFmpeg averaged 27.06 dB PSNR against the dense clip.
Both outputs have 49 frames and 48 kHz stereo. In `sparse_check 4096`,
keeping every block reproduced dense attention to the check's four decimal
places. Against the CPU implementation on 4,001 valid tokens, the relative
RMS error stayed below 0.002 across all four heads and thresholds.

| 384 × 384, 17 frames | Decode | Wall |
|---|---:|---:|
| Convolutional | 2.3 s | 18.80 s |
| Diffusion | 4.4 s | 21.33 s |

The diffusion decoder produced a similar, softer clip. On 5 × 17 × 23
queries with four heads, `window_bench` measured 0.00240 relative RMS error
against CPU softmax for 11 × 11 × 11 windows (0.00231 with `--cut --shifts`).
The original Metal shader at `4a123f3` compiled but gave 0.19151 on the
first case. A 16-column tile with masked columns fixes it.

### 22 December 2026, Z-Image step caching

The same M5, driver and build as above. One fresh process per command on
battery, using the [fox prompt](METAL.md#generate) and seed 1. Both runs
use the host sampling loop. The very low threshold skipped no calls.

```sh
for threshold in 0.0001 0.15; do
  /usr/bin/time -p scripts/metal/diffuse image "$prompt" --model z-image --size 256x256 \
    --steps 50 --cache "$threshold" -o "out/z-$threshold.png"
done
```

| Threshold | Calls skipped | Sampling | Wall |
|---|---:|---:|---:|
| 0.0001 | 0 of 50 | 37.83 s | 42.66 s |
| 0.15 | 21 of 50 | 22.26 s | 26.21 s |

The second PNG had 30.61 dB RGB PSNR against the first. The composition
stayed similar. Fur, ears and the background changed. The gain depends
on the schedule. With the same prompt at 512 × 512 and 24 guided steps,
`--cache 0.1` skipped zero calls. The host loop also rounds differently
from the default GPU loop, so skipping nothing can still change pixels.

### 22 December 2026, MOSS-Image SFT

On the same M5 and release build, one fresh process with the same fox
prompt and the [BF16 weights](METAL.md#moss-image) took 25.25 s including
loading and saving the PNG. Sampling took 18.98 s and skipped 15 of 50
model calls. This run has no uncached timing for comparison.

```sh
/usr/bin/time -p scripts/metal/diffuse image "$prompt" --model moss --size 256x256 \
  --steps 50 --seed 1 --cache 0.1 -o out/moss.png
```

In the separate `walk_check` comparison, the host and GPU loops agreed
to six decimal places after steps one and two. A 512 × 512 masked edit
with `--sampler res-2m` changed the top 192 rows and preserved the RGB
values of the remaining 320 rows exactly.

### 21 December 2026, Mac compatibility after #58

Apple M5, 10 GPU cores, 32 GB unified memory, macOS 26.3 system Metal 4
driver, Rust 1.100 release, on battery. Use the [weights and prompts](METAL.md)
with the default memory budget. Each command starts a fresh process.
Wall time includes loading and writing the result.

```sh
/usr/bin/time -p scripts/metal/diffuse image "$prompt" --size 512x512 --steps 2 -o out/fox512.png
/usr/bin/time -p scripts/metal/diffuse image "$prompt" --model z-image --size 512x512 --distill 2 -o out/z512.png
/usr/bin/time -p scripts/metal/diffuse video "$motion" --size 768x512 --frames 49 --seed 10 --stage1-steps 5 --stage2-steps 1 -o out/short.mp4
```

| Approximate preview | Main at `d0303c4`, wall | Mac changes, wall | Output compared with main |
|---|---:|---:|---|
| Klein, 2 steps | 6.33 s | 5.43 s | Identical PNG |
| Z-Image, 2-step adapter | 10.10 s | 7.69 s | Identical PNG |
| LTX-2.5 Q4, 5 + 1 steps | 48.60 s | 43.27 s | Identical MP4 including stereo audio |

These single runs check for regressions. Main ran first, file caches
could differ and the second set overlapped a weight download. The times
do not establish a speedup. At 528 × 528 the main build refused Klein's
1,601 tokens. Metal now handles the final query without padding the whole image.

With the downloads finished, we enlarged the same Klein PNG from 512 × 512
to 2048 × 2048. Each model ran once in its own process, Flash first.
Processing includes the encoder, transformer, decoder and readback.
Both PNGs decoded at the expected size.

```sh
/usr/bin/time -p scripts/metal/diffuse upscale out/fox512.png --model flash --scale 4 --creativity 4 -o out/flash4x.png
/usr/bin/time -p scripts/metal/diffuse upscale out/fox512.png --model 4b --scale 4 --creativity 4 -o out/4b4x.png
```

| Kandinsky ImageSR 2.0 | Processing | Wall |
|---|---:|---:|
| Flash, `18fa6a87` | 18.9 s | 22.59 s |
| 4B, `8282a763` | 54.9 s | 56.73 s |

Flash took about 40% of the 4B wall time on this input. The two models
produce different images. For Flash, the Metal window kernel was also
checked against a CPU softmax over the nearest 31 × 31 window on a
37 × 51 grid with two heads. The largest absolute difference at the
sampled positions was 0.000237.

### 20 December 2026, prompt encoding

10 GPU cores, 32 GB unified memory, macOS 26.3 system Metal 4 driver,
Rust 1.100 release. [Imported weights](METAL.md#import-tested-snapshots).
Run with `DIFFUSE_MEMORY` unset on a Mac large enough for the resident reference.

```sh
prompt="A red fox asleep on a mossy stone wall at dawn, mist in the valley behind, 85 mm photograph"
CARGO_TARGET_DIR=target/metal cargo run --release -p diffuse-models --example metal_encoders -- models/native "$prompt"
```

Each model first produced reference states with resident weights. The
example then interleaved three runs of each configuration, with a new
device handle and encoder each time. Medians include encoder setup,
weight loading and prompt execution through state readback. The split
runs use the same planning budget as `DIFFUSE_MEMORY=3`. Peak MB counts
Metal allocations observed by the engine during this stage only. Other
processes, CPU buffers and the rest of generation are outside the measurement.

| Encoder | Resident MB | Resident ms | Parts | Split MB | Split ms |
|---|---:|---:|---:|---:|---:|
| Klein Qwen3 | 5492 | 644 | 3 | 2152 | 710 |
| Z-Image Qwen3, 128 rows | 7075 | 608 | 4 | 2129 | 678 |
| LTX-2.5 Gemma 4, affine Q4 | 6440 | 823 | 4 | 2155 | 1048 |

With the earlier fixed 512 rows, resident Z-Image used 7102 MB and took
828 ms on the same prompt. All returned states matched each model's
reference byte for byte. The two-step Klein and Z-Image previews and
the 5 + 1 LTX preview from the runs below also matched the earlier
Rust files with both the default and reduced budgets.

### 19 December 2026, full generation

19 December 2026, 10 GPU cores, 32 GB unified memory, macOS 26.3 system
Metal 4 driver, Rust 1.100 release. [Commands, prompts and weight revisions](METAL.md).
The reference is the [MLX experiment](https://github.com/GearProductions/diffuse-rs/pull/39)
on the same Mac that day (MLX 0.32.5, MFLUX or ltx-2-mlx).

Each row starts a fresh process. Times are single observations during normal
desktop use. We timed MLX and Rust separately with `/usr/bin/time -p` on battery.
Each image pair uses seeds 1 and 2, sharing the weights and text encoding.
Sampling times are per seed. Wall time includes loading, prompt encoding,
decoding and writing both PNGs. Metal merges each adapter once. MLX applies
the adapter while sampling.

| Image | Metal sampling, seconds | MLX sampling, seconds | Metal wall, seconds | MLX wall, seconds |
|---|---:|---:|---:|---:|
| Klein 4B, 1024 × 1024, 4 steps | 14.33 / 14.45 | 14.013 / 13.939 | 35.22 | 35.98 |
| Klein approximate preview, 512 × 512, 2 steps | 1.89 / 1.84 | 1.978 / 1.893 | 7.26 | 8.76 |
| Z-Image, 512 × 512, approximate 2-step adapter | 2.51 / 2.40 | 3.128 / 2.907 | 12.04 | 15.40 |
| Z-Image, 512 × 512, approximate 4-step adapter | 4.87 / 4.71 | 5.993 / 5.806 | 14.72 | 20.49 |

The earlier native build (`5fb0d1c`) took 43.01, 9.89, 13.19 and 17.26 s
respectively. All eight PNGs matched that build byte for byte. An earlier
MLX run took 30.99 s for the full Klein pair, including 11.332 and 11.269 s
of sampling. The variation exceeds the margin in the table for Klein.

At 512 × 512 without an adapter, 50 guided Z-Image steps for seed 1 took
122.08 s (126.48 s wall), down from 151.53 s (156.60 s wall). The PNG
matched the earlier Rust output byte for byte. The earlier MLX run took
127.499 s (133.684 s wall). This reference predates the battery repeats.
Some early MLX runs overlapped with weight downloads.

Against the earlier MLX outputs the full Klein PNGs measured 26.10 and
31.39 dB PSNR (8-bit RGB). Seed 1 measured 31.92 dB for the Klein preview,
26.67 and 27.88 dB for the two Z-Image adapters and 31.72 dB for guided
Z-Image. The earlier Quadro RTX 6000 results were 2.15–2.18 s for Klein
sampling at 1024 and 22.2 s for the 50 guided Z-Image steps. The RTX PRO
6000 Blackwell took 0.60–0.61 s for Klein sampling in BF16. The short
schedules change the image and do not match those NVIDIA workloads.

**LTX-2.5 distilled with sound**, 768 × 512, 49 frames at 24 fps, seed 10.
Launch to MP4, with prepacked affine Q4 weights on both backends.

| Schedule | Metal, seconds | MLX, seconds | Earlier Metal, seconds | Earlier MLX, seconds |
|---|---:|---:|---:|---:|
| 8 coarse + 3 refinement steps | 65.34 | 68.74 | 82.43 | 62.52 |
| Approximate preview, 5 + 1 | 39.32 | 39.79 | 51.76 | 39.28 |

The full Metal run spent 4.5 s on the prompt, 2.0 s loading the transformer,
54.6 s sampling with upsampling and 5.7 s decoding. The 8 coarse passes
took about 2.90 s each, the 3 refinement passes 8.73–8.77 s each.
The loader transposes BF16 weights directly and prepares the upsampler
during coarse sampling. It prepares the audio decoder during video decoding.

Both Rust MP4s matched the earlier native files byte for byte. The Rust and
MLX implementations differ in noise, prompt tokenization and residual
precision. Both full clips show a fox moving through snow. FFmpeg decoded
49 frames and a 48 kHz stereo track. Audio was very quiet (Metal peak
−54.3 dBFS, MLX −42.6 dBFS).

The historical Quadro run took 97.5 s including 43.0 s to read and pack the
transformer into 8 bits, and 22.5 s to sample with upsampling. The M5's lower
wall time depends on using prepacked weights and excludes the one-time
[import](METAL.md#import-tested-snapshots). The GPU passes were slower on the
M5. Precision, prompts and hardware differ across the two runs.

**Metal kernels.** Run the hardware checks with
`CARGO_TARGET_DIR=target/metal cargo test --release -p diffuse-vk --lib metal::tests -- --ignored --nocapture --test-threads=1`.
The timings use the median of nine submissions after 1.5 s of warm-up.
The BF16 projection (4608 × 3072 input, 9216 × 3072 weights) took 19.80 ms,
13.18 TFLOPS on the GPU. MLX 0.32.5 took 20.60 ms (12.67 TFLOPS)
timing a synchronous `mlx.core.eval(a @ b.T)` on resident BF16 tensors.
This includes host overhead, while Rust reads GPU command timestamps.
Earlier results on the same shape were 24.27 ms (10.75 TFLOPS) in Rust
and 15.73 TFLOPS in MLX. At 1536 tokens, 24 heads of 128 channels,
attention took 5.11 ms against 4.42 ms in the earlier run.

The timing tests check constant
inputs analytically. With random inputs and a CPU reference, maximum
absolute error at 128 tokens and 101 valid keys was 0.00075 or less for
full attention and 0.0026 or less under the causal mask. A separate
188160-wide test checks the connector's addressing. The first implementation
passed short-row tests but corrupted the prompt at that width.

## 19 December 2026, Linux (five more cards, rented: every kernel right, FLUX.2 Klein in 0.48 to 2.6 s)

Linux binaries built on Ubuntu 22.04 (WSL, the same commit for all), run in an `nvidia/cuda:12.8.1-base-ubuntu22.04`
container on one rented card each (vast.ai), the card alone in its container. The weights are Comfy-Org's
download (`Comfy-Org/Flux-2-Klein-4B` at `5b3abca`: the distilled transformer, Qwen3-4B, FLUX.2's autoencoder).
The kernels' checks are against sums on the CPU in doubles; the products are of 4608 rows, settled.

| Card | Architecture | Driver, power limit | Kernels | Product 9216 x 3072, PTX | the same, 8-bit | A Klein block | 4 steps, 1024 x 1024 | 8-bit |
|---|---|---|---|---:|---:|---:|---:|---:|
| RTX 3090 | Ampere, 8.6 | 595.91.07 | right | 59.0 TFLOPS | not on Ampere | 26.3 ms | 2.60 to 2.62 s | not on Ampere |
| A100 SXM4 40 GB | Ampere, 8.0 | 615.71.09, 400 W | right | 196.7 | not on Ampere | 10.6 ms | 1.00 to 1.01 s | not on Ampere |
| RTX 4090 | Ada, 8.9 | 610.57.04, 370 W | right | 145.7 | 278.0 | 10.2 ms | 1.02 to 1.06 s | 0.69 to 0.72 s |
| H100 SXM 80 GB | Hopper, 9.0 | 595.112.13, 700 W | right | no CUDA in Vulkan | no CUDA in Vulkan | 6.1 ms | 0.58 to 0.59 s | needs CUDA in Vulkan |
| RTX 5090 | Blackwell, 12.0 | 595.71.05, 450 W | right | 210.4 | 399.7 | 7.5 ms | 0.74 s | 0.48 to 0.49 s |

- **The products are at the cards' rates.** GeForce cards sum bf16 products into floats at half the rate of the
  professional ones: the 5090's 210 TFLOPS and 400 in 8 bits are its rated 209.5 and 419; the 4090's 146 and 278
  are 88 % and 84 % of 165 and 330; the 3090's 59 of 71. So there the engine's Vulkan products are as fast as its
  PTX (the 4090's best Vulkan tile 148.3 TFLOPS), and sampling with `DIFFUSE_PTX=0` takes the same time (the 3090's
  2.54 to 2.58 s, a little faster). The A100's 197 TFLOPS are 63 % of its 312: room left there.
- **The H100's driver does not offer `VK_NV_cuda_kernel_launch`**: the engine runs its Vulkan kernels, the
  fastest sampling of the five all the same (the card's 700 W and HBM3). Its block at 228 TFLOPS is a quarter of
  Hopper's rate; Hopper's own product instructions (`wgmma`) are not reached from Vulkan.
- **8 bits** need Ada or later (`cvt` and `mma` of e4m3 are sm_89); on Ampere and on the H100 `--products f8` stops
  with a sentence saying so.
- **The pictures:** the same scenes on every card. The 3090, the 4090 and the A100 make the same pictures bit for
  bit; the 5090 and the H100 each their own (other tiles), 23.7 to 29.6 dB from the others, as near as a card's 8-bit
  pictures are to its bf16 ones (23.4 to 30.0 dB). On every card the pictures with and without PTX are the same bit
  for bit.
- **What Linux found** (each fixed in this change):
  - Without a display, NVIDIA's Vulkan entry (`libGLX_nvidia`) gives the loader no instance, and only Mesa's CPU
    device (llvmpipe) was left: the engine opened it and failed on the matrix units. It now asks through the
    driver's EGL library, and never runs on a CPU device unless told to.
  - One host (the 3090's) mounted only NVIDIA's compute libraries, ignoring `NVIDIA_DRIVER_CAPABILITIES=all`: no
    Vulkan driver at all. The same version's libraries from NVIDIA's installer made up for it (`docs/USAGE.md`).
  - Comfy-Org's copy of FLUX.2's autoencoder names its tensors as Black Forest Labs' code does (`decoder.up.3`,
    `mid.attn_1.q`), not as `diffusers` does: the decoder said a tensor was missing. It now reads both.
  - A failed `diffuse image` left empty PNGs where the pictures would be (and would have emptied an older picture
    of the same name): every output is now written beside and renamed when whole.
- The 4090's attention benchmark (`attn_bench`, its first tile) took 11.4 ms where the 5090 takes 1.8; the attention
  inside the block is 2.5 ms there. Not looked into yet.

Rented for about 1.5 dollars in all.

## 19 December 2026 (Blackwell against ComfyUI: even; the products are the gap on both cards; the engine's own products in PTX beat cuBLAS)

**FLUX.2 Klein against ComfyUI on the RTX PRO 6000 Blackwell Max-Q** (driver 621.61, nothing else on the card).
ComfyUI v0.45.3 (`71096d1a`) checked out apart, on the machine's PyTorch 2.10.0+cu130 (Python 3.13), with the two
packages that version pins newer than the machine has (comfy-kitchen 0.2.41, comfy-aimdo 0.6.0) installed into a
folder of their own and put first on the path (`COMFY_BENCH_PATH`); nothing of the machine's ComfyUI was imported or
written. Its defaults on this card: the weights in bf16, PyTorch's attention (cuDNN's flash kernel), dynamic VRAM.
The workflow, files and prompt of the section below.

| FLUX.2 Klein 4B distilled, 1024 x 1024 | diffuse-rs | ComfyUI |
|---|---:|---:|
| The 4 steps | 0.68 to 0.70 s | 0.66 s (a step 0.165 s: 12 steps 2.43 to 2.54 s, 4 steps 1.15 to 1.19 s) |
| A picture, the models loaded | about 1.07 s (4 pictures in 10.3 s, 1 in 9.0) | 1.15 to 1.19 s |
| One pass, 4096 image and 512 text tokens | 162.3 ms settled | 155.5 ms (median of 5) |
| its products | 125.3 ms (215 to 235 TFLOPS) | 95.0 ms (CUTLASS `s16816gemm` 128 x 256 and 256 x 128, 3 stages) |
| its attention | 29.5 ms | 25.5 ms (cuDNN's flash kernel) |
| the rest | 6.6 ms | 19.6 ms |

The pass is checked: from the base model's weights its velocity is 0.01490 from the pass in f32, PyTorch's bf16
0.01482 (as on 17 December; a first run read the distilled weights against the base model's reference and was
0.41 off, which is that mismatch, not the engine).

**The products alone, settled** (the median of five runs of 20 after 1.5 s of the same work), the 4608 rows of a
1024 x 1024 pass:

| Outputs x inner | Quadro RTX 6000: Vulkan, best tile | cuBLAS fp16 | RTX PRO 6000: Vulkan, best tile | cuBLAS bf16 |
|---|---:|---:|---:|---:|
| 9216 x 3072 | 74.1 | 82.6 | 236.5 | 271.0 |
| 18432 x 3072 | 72.6 | 81.1 | 241.2 | 267.6 |
| 3072 x 12288 | 74.4 | 82.4 | 222.8 | 255.4 |
| 27648 x 3072 | | | | 270.0 |

On both cards the driver's products (`VK_NV_cooperative_matrix2`) stop 12 to 15 % short of cuBLAS. Tried on the
Quadro, none closing it: other tiles (128 x 128 x 64 by 128 threads stays the best but by 3 %; 128 x 256 by 256
threads, 256 x 128, deeper or shallower steps); reading the next step's tiles before multiplying the held ones
(64 TFLOPS at 32 deep against 59, 38 to 42 at 64 deep: the registers overflow); NVIDIA's tensor addressing
(`coopMatLoadTensorNV`, slices of a tensor layout and a transposing view: 50 to 71, never above the plain loads).
On the Quadro bf16 and halves run at the same speed (50.9 and 50.6 TFLOPS for the same tile).

**8-bit floats on the Blackwell card** (Vulkan, `--f8`): both operands e4m3, the weights with a scale a row
(`pack_fp8`), 393 to 416 TFLOPS settled on these shapes, 1.7 times the bf16 products; the results 3.3 % (rms) from
the bf16 product on numbers uniform in -1 to 1. Reading bf16 rows and converting their tiles to 8 bits inside the
product gains nothing (240 TFLOPS against 234): an 8-bit mode needs the kernels before the products to write 8-bit
numbers.

**The engine's own products in PTX** (`diffuse-cuda`, `cuda_gemm`): the driver's CUDA interface (`nvcuda`), PTX
written from Rust and compiled by the driver, no toolkit. Built as CUTLASS builds its Ampere products: blocks of
128 x 256 by 8 warps of 64 x 64, steps of 32 copied into shared memory by `cp.async` 3 steps ahead, rows of shared
memory with their 16-byte pieces swapped against bank conflicts, `ldmatrix`, `mma.sync` 16 x 8 x 16 in bf16 with
float sums, results rounded to bf16. Each result checked on 400 places against sums in doubles (error 0.028 of
results of rms 17: bf16's rounding).

| RTX PRO 6000 Blackwell, TFLOPS settled | first version | fragments read ahead | best block order |
|---|---:|---:|---:|
| 9216 x 3072 | 251.7 | 278.8 | 278.8 (along the outputs) |
| 18432 x 3072 | | 275.6 | 275.6 (along the outputs) |
| 27648 x 3072 | | 199.7 | 275.1 (along the rows) |
| 3072 x 12288 | | 257.5 (128 x 128 blocks) | 257.5 |

- The first version waited on shared memory at each step: after the step's barrier every warp read its fragments
  before its first product, and with one block of 8 warps a multiprocessor nothing hid that. Reading the next
  step's first fragments right after the barrier, and the second half's while the first half multiplies, as
  CUTLASS does, gave 11 % (202 to 238 registers a thread, none spilled). Stages (3 or 4) and block shapes
  (128 x 256, 256 x 128) change it by under 1 %; 128 x 128 blocks are 5 % slower except where they fill the last
  wave (3072 outputs).
- The order of the blocks matters once a layer's weights pass the card's 128 MB cache: blocks along the outputs read
  the 170 MB of the 27648-output layer again for every two rows of blocks (200 TFLOPS); groups of rows that go
  through the outputs together read them once (16 rows: 258; all 36: 275). Where the weights fit, along the outputs
  stays 1 to 2 % faster.

**The PTX products in the models.** NVIDIA's Vulkan driver runs CUDA kernels in a Vulkan command buffer
(`VK_NV_cuda_kernel_launch`, on both cards' drivers), reading the device's buffers by address: no memory shared
between two APIs, no semaphores, the products between the other kernels in the same submission. A product the PTX
computes (bf16, plain, a gated pair or gated and added to a start, results in longer rows; rows need not be whole
blocks) carries a PTX form, which a device that runs CUDA kernels takes in place of the SPIR-V (`DIFFUSE_PTX=0`
keeps to the SPIR-V); a driver that refuses it (the Quadro: the PTX is for Ampere on) gets the SPIR-V. Run so, the
products are as fast as through CUDA (278.0, 276.8 and 259.8 TFLOPS on 9216, 27648 and 3072 outputs). The gated
pair runs at 282; the gated sum at 249 against 255 plain, once its starts are all read before any result is
written (one at a time, each waiting out the memory's latency behind a store that might be to the same place:
241).

| FLUX.2 Klein 4B, RTX PRO 6000 Blackwell | Vulkan only | with the PTX products | ComfyUI |
|---|---:|---:|---:|
| A pass (4096 + 512 tokens), settled | 161.5 to 163.0 ms | **142.3 ms** | 155.5 ms |
| the MLP's gated pair, 30 calls alone | 55.6 ms (235 TFLOPS) | 46.2 ms (283) | |
| the second layer, gated and summed | 38.0 ms (217) | 34.8 ms (238) | |
| queries, keys, values | 28.1 ms (232) | 24.1 ms (271) | |
| 4 steps at 1024 x 1024 (distilled), a picture after the first | 0.68 to 0.70 s | **0.60 to 0.61 s** | 0.66 s |

The pass's velocity is 0.01490 from the f32 pass either way (PyTorch bf16: 0.01482), and the four pictures are bit
for bit the same: both products add the same 16 x 8 x 16 tiles of the inner numbers in the same order and round
once. On the Quadro RTX 6000 the command still samples in 2.16 to 2.17 s, the SPIR-V taken, no error from the driver.

The PTX product then took every end of the Vulkan product but three (a convolution's borders, a split of the gates,
a gated sum with a bias of its own): a start, a bias, a scale a row of weights (8-bit weights widened), GELU (with
the error function, Abramowitz and Stegun's 7.1.26 as the Vulkan kernels have it, or by tanh) and SiLU, of a bias's
result rounded to bf16 first as the Vulkan product rounds it. Each checked by `vk_cuda_gemm` against sums in doubles
(4608 x 3072 x 3072: 237 to 246 TFLOPS with an end, the pair with scales 277), and in the models: Klein's text
encoder (Qwen3-4B, a start added in place), its decoder and its pass give the same errors to the last digit with the
PTX products and without.

**FLUX.2 Klein in 8-bit floats** (`--products f8`, an approximate mode). The blocks' large products (each
single-stream block's two layers, each stream's four in the two-stream blocks) multiply e4m3 numbers: the weights
packed with a scale a row as they load (on the card, by the same kernel), each layer's input packed with a scale a
token by a kernel before it (0.04 to 0.12 ms), the sums multiplied by both scales. The PTX product of 8-bit floats
(`mma` of 16 x 8 x 32, the same fragments as bf16's) runs at 487 to 521 TFLOPS on Klein's shapes, 1.85 times its
bf16 product, against the Vulkan products' 393 to 416 of 8-bit floats. The weights take half the memory (3.5 GB).

| FLUX.2 Klein 4B distilled, RTX PRO 6000 Blackwell | diffuse-rs bf16 | diffuse-rs 8-bit | ComfyUI bf16 | ComfyUI `fp8_e4m3fn_fast` |
|---|---:|---:|---:|---:|
| A pass (4096 + 512 tokens) | 142.3 ms | **92.5 ms** | 155.5 ms | |
| 4 steps at 1024 x 1024 | 0.60 to 0.61 s | **0.41 s** | 0.66 s | 0.49 s (12 steps 2.00 to 2.03 s, 4 steps 1.01 to 1.05 a picture) |
| A pass's velocity from the f32 pass (rms 0.616) | 0.0149 | 0.0807 | 0.0148 (PyTorch bf16) | |
| Its pictures against the same mode's bf16 ones, 4 seeds | | 23.0 to 27.3 dB (mean 5.0 to 9.2 of 255) | | 21.8 to 24.6 dB (mean 8.0 to 10.7) |

The 8-bit pictures are the same scenes, clean, with small changes of pose and detail (the fox's tail falls
otherwise); ComfyUI's move further from its bf16 ones than the engine's do from its own, as its fast mode casts
both operands to e4m3 with no scale (activations clamped to 448). The 8-bit weights are read in bf16 and packed on
the card: 0.04 to 0.11 s of packing, against 18.9 s for `pack_fp8` on 8 threads of the CPU. Read from the file
straight into one staging area mapped once (`Gpu::refill`), the 7 GB of bf16 rows take 1.8 s to read and 1.1 s to
send (4.3 s with a staging area made for each tensor); four pictures from the command's start take 11.6 s, against
11.4 in bf16.

## 18 December 2026, ComfyUI (FLUX.2 Klein 4B distilled: the engine samples 24 % faster than ComfyUI on the Quadro RTX 6000, in 45 % of the memory; ComfyUI's products are 18 % faster than the engine's)

ComfyUI is the reference to beat: its own model code under PyTorch, the weights in the type it picks for the card.
Quadro RTX 6000, driver 581.42; ComfyUI v0.45.3 (`71096d1a`) checked out apart, run by
`scripts/reference/comfy_bench.py` (a workflow, localhost, no custom nodes) and `comfy_profile.py` (one pass under
PyTorch's profiler), PyTorch 2.10.0+cu128, its defaults: PyTorch's attention, "dynamic VRAM", every model in fp16 on
this card (it has no bf16 on its tensor cores). The same files on both sides (`flux-2-klein-4b.safetensors`,
`qwen_3_4b.safetensors`, `flux2-vae.safetensors`), the workflow `scripts/reference/comfy/klein_distilled.json`
(Flux2Scheduler, euler, BasicGuider: the published 4 steps), 1024 x 1024, the prompt of the Ideogram section, padded
to 512 tokens on both sides. The engine: `diffuse image --model klein --count 1` and `--count 4`, `klein_pass --kinds`.

| FLUX.2 Klein 4B distilled, 1024 x 1024 | diffuse-rs | ComfyUI |
|---|---:|---:|
| The 4 steps | 2.15 to 2.18 s | 2.68 s (a step 0.671 s: the workflow at 12 steps, 8.95 to 9.06 s, less at 4) |
| A picture, the models loaded (sampling, decoding, the PNG) | 3.1 s (4 pictures in 15.9 s, 1 in 6.6) | 3.63 to 3.65 s (a new seed) |
| The first picture, every model read from the disk | 6.6 s from the command's start | 6.69 s, once started (16.7 s) |
| The card's memory, most | 8.3 GB | 18.6 GB |

ComfyUI's progress bar says 2.06 steps a second at the end of 4: its rate is smoothed, not the steps' mean, and the
4 steps take 2.68 s. (A first reading of it gave ComfyUI 1.94 s and the lead; the 12-step run corrects it.)

One pass (4096 image tokens, 512 of text), each kernel's time by kind: the engine's calls each run alone
(`--kinds`), ComfyUI's kernels as PyTorch's profiler counts them:

| A pass | diffuse-rs | ComfyUI |
|---|---:|---:|
| Products | 369 ms (70 to 86 TFLOPS) | 303 ms (cuBLAS `turing_fp16_s1688gemm`, 256 x 128 tiles, float sums) |
| Attention | 140 ms (47 TFLOPS) | 205 ms (PyTorch's memory-efficient kernel, `fmha_cutlassF` for sm75) |
| The rest (norms, modulation, RoPE, sums) | 21 ms | 135 ms (separate elementwise kernels) |
| The pass | 530 ms | 645 ms |

The engine wins on attention and on fusing the rest into its products; cuBLAS's products are 18 % faster than its
own. Those products are 70 % of the engine's pass: the next speed is there.

## 18 December 2026, last (Qwen-Image-Edit 2511 and 2509: an edit of 512 x 512 in 4 steps in 76 s against diffusers' 1041 s; 40 steps at 1024 x 1024 in 352 s and 14.7 GB)

Quadro RTX 6000, driver 581.42; Qwen/Qwen-Image-Edit-2511 at `6f3ccc0b` (every file's SHA-256 checked), the transformer
of Qwen/Qwen-Image-Edit-2509 at `d3968ef9` (its text encoder and autoencoder are 2511's); Apache-2.0. The reference is
diffusers 0.39.0 (`QwenImageEditPlusPipeline`) and transformers 5.15.0 under PyTorch 2.10.0+cu128, driven by
`scripts/reference/qwen_edit_ref.py`, the transformer streamed a block at a time from the CPU
(`enable_group_offload`): its 41 GB of bf16 do not fit the card. The picture: `ref/ideogram/fox1024.png` (SHA-256
`7acbec79...`), its top 1024 x 680 for the checks; the prompt "Make the fox a watercolor painting on rough paper,
keep its pose and the forest behind it."; the negative " ", true CFG 4.

diffusers 0.39 under transformers 5 does not pass `mm_token_type_ids` to the text encoder, which then places the
picture's tokens on one axis instead of three (the prompt's states 54 % of their rms apart). The model was released
with the three; the engine places them so, and the reference is patched to pass them.

| An edit, the picture 1024 x 680, the result 512 x 512, 4 steps | diffuse-rs (`qwen_check edit`) | diffusers |
|---|---:|---:|
| The picture encoded (1248 x 832) | 5.4 s (with the load) | |
| The prompt and the negative read (the prompt's states 219 tokens after the template's) | 13.2 s (with the load) | 39 s, with both loads and the picture's encoding |
| The transformer loaded (8 bits, groups of 128) | 29.2 s, 14.0 GB | streamed |
| 4 steps, 8 passes (1024 tokens of noise, 4056 of the picture's) | 15.4 s | 1002 s |
| In all | 76.1 s | 1041 s |
| The card's memory, most | 14.8 GB | 24.1 GB |

| The same edit, against diffusers' | |
|---|---|
| The noise levels (exponential shift, `mu` from the noise's 1024 tokens, stretched to 0.02) | 8.7e-8 of rms |
| The first step's two passes, on diffusers' inputs (`qwen_check pass` on a `step` file) | 2511: 0.56 % and 0.54 % of rms (worst 0.031), in groups of 32 0.52 %; 1.87 s a pass |
| The same for 2509 (no `zero_cond_t`) | 1.38 % and 1.23 % (worst 0.094), in groups of 32 1.39 %; against the passes in float32 ours 1.09 % and 1.14 %, diffusers' bf16 1.93 % and 2.04 % |
| The latents the sampling ends with, on diffusers' prompt states | 9.2 % of rms; the result 21.2 dB from theirs |
| Two roundings of our own sampling (groups of 128 and 32), for scale | 6.7 % apart; 23.9 dB |
| The whole edit from the picture and the prompt | the prompt's states 26.9 %, the latents 13.0 %, the result 19.3 dB |

Four steps at CFG 4 carry a pass's rounding far (each step's prediction is 4 times one pass less 3 times the
other): our own two roundings end as far apart as we end from diffusers, and the three pictures are the same edit,
told apart only in their details. The prompt's states are as far from diffusers' bf16 as bf16 is from floats: the
language model's last states 32.4 % from the text encoder run in float32 on the CPU, diffusers' own 33.1 %; the vision
tower's 13.1 %, theirs 14.2 %.

| At the default settings (`diffuse edit`, 40 steps, the picture 1024 x 1024, the result 1024 x 1024) | 2511 | 2509 |
|---|---:|---:|
| The picture encoded; the prompts read; the modulation; the transformer loaded | 4.8; 14.6; 7.1; 33.7 s | 0.5; 6.5; 8.2; 31.5 s |
| 40 steps, 80 passes (4096 tokens of noise, 4096 of the picture's) | 289.5 s (3.6 s a pass) | 290.0 s |
| In all; the card's memory, most | 352 s; 14.7 GB | 339 s; 14.7 GB |

diffusers was not run at that size: its 80 passes stream the transformer from the CPU each time.

The parts, checked on their own first (`qwen_check vae`, `text`, `pass`):

| Part | diffuse-rs | Against the reference |
|---|---:|---|
| The autoencoder, 512 x 384 | encode 69 ms, decode 35 ms | the latents 0.31 % of rms; the picture decoded 44.2 dB from diffusers' |
| The picture prepared for the vision tower (Lanczos, bicubic) | | 0.06 % of rms from the processor's (worst 0.015); the 283 token ids the same |
| The vision tower (32 blocks) and the language model (28 layers, 283 tokens) | 35 ms, 123 ms | blocks 0 to 8 within 1.2 %; see above against floats |
| A pass, 32 x 32 tokens of noise and of picture, 200 of text | 713 ms (980 the first time), 48.1 TFLOPS | 1.83 % of rms (worst 0.516); diffusers' streamed pass 64.8 s |

## 18 December 2026, latest (LTX-2.5 SDR to HDR: 768 x 512 x 49 in 72 s against its makers' pipeline's 274 s; 241 frames in fused windows hold their exposure)

Quadro RTX 6000, driver 581.42; Lightricks/LTX-2.5 at `69ecadd4`, the IC-LoRA Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-
HDR at `d634dfb6` (`ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors`, SHA-256 `0b39eac0...`, and its scene embedding
`...-scene-emb.safetensors`, `63c03987...`; the LTX-2.x Community License); their code at `c3a7efb1`
(`HDRICLoraPipeline` with `keyframe_strength=None`, their `--no-keyframes`, the convolutional autoencoder, their CPU
offload) driven by `scripts/reference/ltx_ref.py hdr`. The source: `ref/guide49.mp4` (768 x 512, 49 frames, 24 a
second), read as display-referred sRGB.

| 768 x 512, 49 frames, seed 10 | diffuse-rs (`ltx_check hdr-run`, `make_hdr`) | the makers' |
|---|---:|---:|
| A step (2688 tokens of the clip, 2688 of the source, no sound) | 3.47 s | 26.8 s (streamed from the CPU) |
| The pipeline, loads included | 71.7 s | 273.9 s |
| The card's memory, most | 16.0 GB | 12.0 GB (the weights in the CPU's memory) |
| Apart in ACEScct codes | 32.81 dB (seed 11: 32.76) | |
| Mean code | 0.2862 (seed 11: 0.2868) | 0.2847 |

The noise is not theirs; another seed of ours lands as far from their frames, so what is left is the noise's. The
parts on their inputs:

| Part | Against the makers' code |
|---|---|
| The source in ACEScct, encoded (bf16 in, 0.90 s) | 1.28 % (rms) from their float32 encode; the same bytes encoded as SDR are 36.8 % away |
| A pass, video only, with the LoRA and the scene embedding (their latents at step 6) | 1.81 % of rms (the 8 bits); 3.39 s |
| The decoder's last numbers in floats (`ltx_check decode` on the evening's fox) | 58.6 dB from their float32 decode (their bf16 55.1); the bytes path unchanged at 52.6 dB, 699 ms |

`diffuse hdr` itself on that clip cropped to 750 x 500 and 45 frames (padded to 768 x 512 x 49 and cropped back): 75.3
s with the HLG master (HEVC Main 10, BT.2020, ARIB STD-B67, limited range, as ffprobe reads it) and 45 EXRs ffmpeg
reads (ACEScg luminance up to 53.5; 1 % of pixels above 1).

A long clip, `ref/long.mp4` (241 frames), whole (as the makers' pipeline samples it) and in windows of 49 frames
sharing 24 fused at every step (`--tile-frames 49 --frame-overlap 24`: 7 windows, a window every 32 frames). Exposure
as the long-video study measured it (mean log2 of the HDR luminance less that of the source's linear luminance, over
the source's mid-tones; `scripts/reference/hdr_long_metrics.py`):

| 768 x 512, 241 frames | whole | fused windows |
|---|---:|---:|
| In all | 272.4 s, 18.4 GB | 295.0 s, 16.0 GB |
| Exposure, first 24 frames to last 24 | +0.542 to +0.491 (-0.051 stops) | +0.544 to +0.525 (-0.018) |
| Frame-to-frame change, median; at the windows' starts, most | 0.0092; 0.0197 (2.1x) | 0.0105; 0.0155 (1.5x) |
| Apart from the whole run | | 39.96 dB in ACEScct; 0.043 stops of exposure on average, 0.152 at most |

No step at the windows' starts: the change there is the clip's own (the whole run's at the same frames is as large).

## 18 December 2026, late (LTX-2.5 with an IC-LoRA: Refine-Details at 768 x 512 x 49 in 130 s against its makers' pipeline's 347 s)

Quadro RTX 6000, driver 581.42; Lightricks/LTX-2.5 at `69ecadd4`, the IC-LoRA Lightricks/LTX-2.5-22b-IC-LoRA-Refine-
Details at `92ff7368` (`ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors`, SHA-256 `771a84f7...`, rank 128 on the
video's attentions and feed-forward of all 48 blocks; the LTX-2.x Community License); their code at `c3a7efb1`
(`ICLoraPipeline`, their CPU offload) driven by `scripts/reference/ltx_ref.py iclora`. The guide: 49 frames of a 768
x 512 clip this engine made (`ref/guide49.mp4`); the prompt Refine-Details' card gives (`ref/refine_prompt.txt`).

| 768 x 512, 49 frames, Refine-Details at 1.0, the guide at 1.0 | diffuse-rs (`diffuse video --stages 1`) | the makers' (one stage, `resolution_divisor=1`) |
|---|---:|---:|
| The guide encoded | 6.9 s (with the encoder's load) | |
| A step (2688 tokens of the clip, 2688 of the guide, 51 of sound) | 4.0 s | 30.3 s (streamed from the CPU) |
| In all | 129.7 s | 347.0 s |
| The card's memory, most | 21.7 GB | 13.1 GB (the weights in the CPU's memory) |
| PSNR to the guide, detail (mean square Laplacian; the guide's 749.5) | 24.98 dB, 891.6 | 24.72 dB, 922.8 |
| Their default two stages (the guide on the first, at half the size) | 118.1 s; 15.19 dB, 881.7 | 271.0 s; 15.23 dB, 910.4 |

The noise is not theirs, so the clips are compared with the guide rather than with each other: both follow it alike,
and both add detail. The two-stage recipe drifts from the guide on both sides, the second stage running without it,
which is why Refine-Details is run as one stage.

The parts, against the makers' code on the same inputs (`ltx_check`):

| Part | diffuse-rs | Against the makers' code |
|---|---:|---|
| The video encoder, 49 frames of 768 x 512 | 0.83 s | 0.80 % (rms) from their float32 encode; their bf16 0.82 % |
| The tiled encode, 15 tiles of 256 pixels sharing 128 | 2.1 s | 0.55 % from theirs over the same tiles; both 6.69 % from the whole encode |
| A pass with the LoRA and the guide (their latents at steps 0 and 5) | 4.0 s | 2.1 % of rms (the 8 bits); 80 % without the LoRA and the guide |
| A plain pass, 672 and 2688 tokens (the evening's checks again) | 0.69 s, 1.86 s | 5.2 %, 2.3 %: unchanged |

The guide's tokens sit at the clip's places in their dump too (the same start and end on every axis), and their
denoise mask is 1 on the clip's tokens and 0 on the guide's, as the engine lays them out.

Tiled: 1536 x 1024, 49 frames, Refine-Details in windows of 1024 x 576 (4 windows: two across and two down, which
share 128 pixels, as the makers' pinned split allows no cell in three windows) in 320.2 s, a step of 4 windows 26 s,
the card at 22.0 GB; from the guide scaled up (lanczos; detail 82.7), detail 341.6 at 23.8 dB from it.

## 18 December 2026, night (LTX-2.5 sampled in tiles: 49 frames in 8 tiles in 120 s against its makers' tiled pipeline's 429 s; 1536 x 1024 x 121 in 288 s)

The machine, weights, code and prompt of the section below. Their tiled pipeline is `TiledDiffusionModel`
(`ltx-pipelines/utils/tiled_diffusion.py`) over their `DistilledPipeline`, with CPU offload. `ltx_ref.py --tile
5,12,16,2,4,8` sets its tiles: the first stage tiled in time only, 5 latent frames sharing 2; the second also across,
12 x 16 cells sharing 4 x 8, which makes 8 tiles. Ours used the same tiles: `diffuse video --tile 512x384
--tile-overlap 256x128 --tile-frames 33 --frame-overlap 16`.

| 49 frames of 768 x 512, the second stage in 8 tiles | diffuse-rs (seed 10) | the makers' tiled pipeline (seed 10) |
|---|---:|---:|
| In all | 119.7 s (a second-stage step 6.7 s, 0.84 s a tile) | 429 s |
| The card's memory, most above the desktop's | 21.3 GB | 8.9 GB (its weights in the CPU's memory) |

Against their tiled run, part by part (`ltx_check run --tile 5,12,16,2,4,8`):

- Each step from their latents: the denoised video 1.6 to 11.7 % of rms apart (the 8 bits; 1.4 to 7.5 % untiled).
  The error is no larger in the later tile in time, and the frames where tiles blend are closer.
- The sound: 0.5 to 4.8 %.
- The whole run with their noise: the last video latent 0.28 of rms from theirs (0.36 untiled), the frames at
  PSNR 25.2 dB (21.8 untiled).

The tiled decoder against the whole one on the same latent:

- In 18 tiles (4 latent frames and 8 x 12 cells, each sharing 1 to 2 with the next): 38.6 dB. The first frame is
  at 50.2 dB, so the seams across are negligible; most of the gap is where time tiles meet (37.1 dB at frame 24).
- In 8 tiles sharing 2 cells each way: 36.7 dB.

Sizes one pass does not hold. Their pipeline was not run at these sizes: with CPU offload it would take most of
an hour per clip.

| Clip | Tiles | Sampled (with the load) | Decoded | In all | Card's memory |
|---|---|---:|---:|---:|---:|
| 1536 x 1024, 121 frames, `--tile 768x512` | second stage 9 | 219.8 s | 36.1 s (6 tiles) | 287.7 s | 21.9 GB |
| 768 x 512, 241 frames, `--tile-frames 97` | 3 in time, both stages | 129.4 s | 18.7 s (2 tiles) | 171.4 s | 21.3 GB |

In the 241-frame clip the change from frame to frame stays even across the joins (6 to 8 of 255). In the large
clip, nothing shows where tiles meet.

**Found on the way:** in the 1536 x 1024 clip, every frame from the tenth on came out as noise. The decoder's last
convolution over a 768 x 768 x 121 tile had 71 156 blocks of rows in one dispatch. The device takes at most 65 535
along that axis, and the driver ran the call partly without an error. Blocks past the limit are now folded into the
third axis (`Gemm::groups`; `gemm_race` checks a folded product of 70 001 blocks against two smaller ones, bit for
bit). A plan with a call too large for the device is now refused when it loads, so this cannot fail silently again.
`ltx_check decoder-size` puts that decoder at 0.4 of 255 rms from a 768 x 512 one on every frame.

## 18 December 2026, evening (LTX-2.5 distilled: 49 frames of 768 x 512 with sound in 98 s against its makers' pipeline's 203 s)

Quadro RTX 6000, driver 581.42, 36 threads, 64 GB of memory, the files on a Samsung 980 (NVMe); Lightricks/LTX-2.5
at `69ecadd4` (the LTX-2.x Community License), the split files its makers' distilled pipeline reads, each checked
against its published SHA-256; their code (Lightricks/LTX-2 at `c3a7efb1`, 24 November 2026, Apache-2.0) under
PyTorch 2.10.0+cu128, driven by `scripts/reference/ltx_ref.py`. Their `DistilledPipeline` does not fit this card
with its bf16 weights (42 GB of transformer, 26 GB of text encoder): it runs with their own CPU offload
(`OffloadMode.CPU`, the weights streamed from memory). The engine holds the transformer in 8 bits (a scale for
every 128 numbers, packed as it loads). The prompt (37 tokens): `ref/fox.txt`, a fox running through snow at dusk.

| 49 frames of 768 x 512 at 24 a second, 11 steps | diffuse-rs (`diffuse video`, seed 10) | the makers' pipeline (seed 10) |
|---|---:|---:|
| The prompt (Gemma 4 loaded and run, the connectors) | 20.2 s | |
| The transformer loaded (42 GB read and packed to 8 bits) | 43.0 s | |
| 8 steps at 384 x 256, the upsampler, 3 steps at 768 x 512 | 22.5 s (passes of 0.69 s, then 1.87 s) | |
| Both decoders loaded, and the decoding | 11.7 s (the decoding 0.7 s, the sound 0.09 s) | |
| In all | 97.5 s | 203.4 s |
| The card's memory, most above the desktop's | 21.0 GB | 8.8 GB (its weights in the CPU's memory) |

The time is loading: the passes are 11 s of it. Neither file fits the system's cache beside the other (64 GB), so
each run reads 68 GB from the disk; the 8-bit weights are read on a thread of their own beside the packing
(18.9 s of reading, 27.2 of packing on 8 threads, 10.4 of sending to the card; one after the other, 54 s).

The parts, each against the makers' code on the same inputs (`ltx_check`):

| Part | diffuse-rs | Against the makers' code |
|---|---:|---|
| A transformer pass, 672 video tokens and 51 of sound | 686 ms | each step's denoised latents from their latents: 1.4 to 7.5 % of rms apart (the 8 bits; 0.4 to 1.4 % for the sound) |
| A pass, 2688 video tokens and 51 of sound | 1870 ms | 1.3 to 5.1 % (1.9 to 6.1 before the fix below) |
| The sampler (ancestral Euler, both stages' noising) | | from their latents and noise: 1 348 992 numbers of 1 348 992 the same |
| The latent upsampler, 7 x 8 x 12 to 7 x 16 x 24 | 47 ms | 0.037 of rms from the f32 result (their bf16 0.039) |
| The video decoder, 49 frames of 768 x 512 | 697 ms | PSNR 52.6 dB against f32 (their bf16 55.1; the f32 result cut to bytes 53.0) |
| The sound: decoder, vocoder, bandwidth extension (96 480 samples at 48 kHz) | 72 ms on the card, 18 on the CPU | the spectrogram 52.6 dB; the vocoders from their spectrograms 66.4 dB (16 kHz) and 69.1 dB (the extension) |

Each 16 kHz sample depends on the decoder's bf16 rounding more than on anything else: their bf16 decoder's sound
is 17.9 dB from their f32 decoder's, ours 17.6 dB; their log-mel spectrograms 32.7 dB, ours 32.4.

The whole run with their noise draws (`ltx_check run`): the 8-bit products' differences, compounded over 11
steps of an ancestral sampler, leave the last video latent 0.36 of rms from theirs and the frames at PSNR 21.8 dB
(the same scene, the fox at another point of its stride); with a scale for every 32 numbers (`--group 32`, 1.7
GB more), 23.8 dB.

**Found on the way:** runs of the second stage gave other results each time. The panels of a product (blocks of
outputs sized for the cache) did not divide the 32 blocks across, and the last panel's 4 spare workgroups were
moved back onto the last block: a product adding to its stream in place added its sums to the last 128 columns
up to five times whenever those workgroups did not run at the same moment, which at 2688 rows they often did
not. Panels now divide the blocks (`Gemm::cached`, `gemm_race`); two runs now give the same bytes at every stage,
and with no spare workgroups Ideogram 4.6 dev's step went from 1639 to 1600 ms (same card, same prompt, seed 1).

## 18 December 2026, morning (Ideogram 4.6 dev: a 1024 x 1024 picture in 28 s against its makers' code's 264 s)

Quadro RTX 6000, driver 581.42; ideogram-ai/Ideogram-4.6-dev at `3293483f` (published 1 December 2026, updated
9 December; the Ideogram Non-Commercial Model Agreement), `text_encoder/`, `transformer/` and `vae/`, each file
checked against its published SHA-256; the makers' code (ideogram-oss/ideogram4.6 at `8d4685de`, 9 December
2026, Apache-2.0) under PyTorch 2.10.0+cu128 and transformers 5.15.0, driven by
`scripts/reference/ideogram_ref.py`. Their pipeline holds its three models at once (35 GB), more than this card
has: the script puts them on the card in turn, as `diffuse image` does, and runs the rest of their `__call__` as
written. No magic prompt on either side (their `--no-magic-prompt`). The prompt: "A red fox asleep on a mossy
stone wall at dawn, mist in the valley behind, 85 mm photograph" (32 tokens; the engine's Qwen3 tokenizer gives
the same ids as theirs).

| 1024 x 1024, seed 1, 12 steps | diffuse-rs (`diffuse image --model ideogram`) | the makers' code |
|---|---:|---:|
| The text encoder loaded, and the prompt read | 3.3 s | 40.6 s |
| The transformer loaded | 3.8 s | 81.5 s |
| 12 steps | 19.7 s (1639 ms a step) | 138.3 s (11 522 ms a step) |
| The decoder loaded, and the decoding | 0.3 s | 2.4 s |
| In all | 28.1 s | 263.7 s |
| The card's memory, most above the desktop's | 18.2 GB | 23.1 GB (24.0 of the card's 24.6 GB in use) |

The parts, each against the same computed in f32 (`ideogram_check` against `ideogram_ref.py states`, `pass` and
`exact`; the f32 runs make each layer f32 on the card in turn):

| Part | diffuse-rs | PyTorch, bf16 | Error, diffuse-rs / PyTorch |
|---|---:|---:|---|
| The prompt's 13 states (Qwen3-VL-8B's text tower, 36 layers) | 70 ms | 2040 ms | the last state (rms 19.0) 0.272 / 0.549; the ten middle ones (rms 37 to 40) 0.45 to 0.53 / 0.81 to 0.90 |
| A pass at 512 x 512 (1024 picture tokens and the prompt's 32) | 346 ms | 2573 ms | 0.01736 / 0.01754 (velocity of rms 0.954) |
| A pass at 1024 x 1024 (4096 and 32) | 1608 ms (51 TFLOPS) | 11 522 ms (a step in the pipeline) | |
| 12 steps at 1024 x 1024 from the same noise and states: the final latents | 19.6 s | 138.3 s | 0.084 / 0.143 (rms 1.062); 0.156 apart |

- The two pictures are 6.3 levels rms apart and the same picture by eye; their final latents through the engine's
  decoder are 0.31 levels from their own picture. The schedule's 13 times are theirs to the bit (the inverse of the
  normal distribution by Wichura's AS241, the points as `torch.linspace` makes them in floats).
- The engine's encoder holds 13.4 GB of the card (the text tower only, the embedding table read on the CPU);
  theirs 17.1 GB with the vision tower. Ready in 4.3 s, 2.7 of it the weights; theirs loaded in 10.5 s.
- What a 1024 x 1024 pass spends (the pass without each kind of call, settled): the attention and its layer 568
  ms of 1624, the queries, keys and values 240 ms (74 TFLOPS), the gated MLP 415 ms (77), its second layer 230 ms
  (69). The attention is the slow part: 34 of them over 4128 tokens are 10.7 TFLOP, at about 20 TFLOPS.
- **Heads of 256.** Ideogram's heads are twice the width of every model's before. The kernel's matrices a whole
  head wide spill (`attn_bench`, 18 heads of 256, 4133 tokens: 17.5 to 18.5 ms keeping a running largest score,
  as slow as two parts of 128 that compute the scores twice; 36 heads of 128, the same work, 11.4 ms). With the
  softmax bounded by the learnt scales (every block's scores under 50 but block 27's, 71.2: a shift of 1.22) a
  whole head takes 13.8 ms, and the pass 1608 ms instead of 1707 (the velocity's error 0.01736 against 0.01656
  unbounded, PyTorch's 0.01754). Wider workgroups (512 threads) give wrong results or run slower.

## 18 December 2026, early morning (ACE Music V1 Flash whole: a 40 s song in 21 to 26 s and 3.0 GB against its makers' pipeline's 68 to 74 s and 9.6 GB)

Quadro RTX 6000, driver 581.42; ACE-Music/ACE-Music-V1-Flash at `24af681c` (published 11 December 2026, the ACE
Music v1 Flash Community License; "ACE Music", https://acemusic.ai), `lm/`, `dit/` and `decoder/`; the makers'
code at `929bfb75` under PyTorch 2.10.0+cu128 and Triton 3.6.0. Their language model by their own runtime for
NVIDIA without vLLM, `nanovllm` (Triton kernels, the step captured as a CUDA graph), which packs the layers'
products to 4 bits as it loads unless told otherwise (`Int4Linear`: groups of 64 along a row, a scale the largest
magnitude over 7, codes rounded to even). `diffuse music` packs them the same way (`gemv::pack_int4`, from the
file's bf16 as the weights load, on 8 threads), and `--lm-bits 16` keeps them as published.

**The language model** (`ace_lm` against `scripts/reference/ace_lm_ref.py` and `ace_lm_nanovllm.py`): the music
stage's prompt (288 tokens) and 256 of the makers' music tokens fed one at a time, the logits over the music
stage's rows judged against the makers' model in f32 at 17 places (rms 4.56); a step settled; then 256 tokens
drawn with the makers' sampling, the scores read back and the draw made on the CPU each token.

| | logits against f32 | the likeliest token as f32's | a step, settled | a token drawn | ready |
|---|---:|---:|---:|---:|---:|
| Transformers (PyTorch), bf16 | 0.03316 | | | 71.8 ms | |
| the makers' `nanovllm`, bf16 | 0.03235 | 15 of 16 | | 9.13 ms (no draw) | 7.5 s |
| diffuse-rs, bf16 (`--lm-bits 16`) | 0.02852 | 17 of 17 | 7.78 ms | 8.40 ms (0.37 the draw) | 1.6 s |
| the makers' `nanovllm`, 4 bits (their default) | 0.61245 | 11 of 16 | | 4.37 ms (no draw) | 7.8 to 9.8 s |
| diffuse-rs, 4 bits (the default) | 0.61392, 0.05811 from theirs | 14 of 17 | 4.96 ms | 5.50 ms (0.37 the draw) | 2.0 s |

At 4 bits the model is twenty times further from f32 than at 16, theirs and ours alike: packing it is the makers'
choice, kept as the default because their songs are made so; `--lm-bits 16` is the published model. In isolation
their 4-bit runtime is still ahead of ours by about 15 % (4.37 ms against 5.0 without the draw); in their
pipeline, where the DiT shares the card, a music token takes them 10.5 ms. The plan's stage scores the 248 077
tokens before the music ones: a step 6.29 ms settled, 7.66 ms a token drawn (0.50 of it the draw).

What moved a step: the step recorded once and run again with the token in and the scores out in the same
submission (`Gpu::repeat_plan`: 10.6 to 9.34 ms a token); top-k before the softmax (the draw 0.56 to 0.34 ms); a
norm folded into the bf16 product after it (8.48 to 8.01 ms a step; at 4 bits the fold made the product twice as
slow, 0.0546 ms against 0.0262 for the MLP's pair, and the norm stays a call of its own); the recurrence's state
kept a column after another so that a subgroup's reads are side by side (its 24 calls 0.532 to 0.208 ms of a
step); the convolution's memory moved after every channel is read. The 4-bit products read 470 to 540 GB/s of the
card's 672 (the MLP's pair 539, the DeltaNet's projection 515, the down projection 472); a 4-bit weight unpacked
to bf16 for a prompt's products, 12288 x 2048 in 0.122 ms, every number the same as the CPU's. What a kind of call
costs among the others, the step without it (`--without`): the 64 norms 0.72 ms, the 24 convolutions 0.49, the
24 attention visits' three calls 0.53.

**A whole song** (`diffuse music` against `python -m acemusic.generate --backend pytorch --lm-backend nanovllm`,
run by `makers_song.py` on the machine): the same caption and lyrics, 40 s asked. The card's memory is what
`nvidia-smi` saw at most during the run, less what the desktop held before (913 MiB). Their pipeline runs the
language model and the audio models in two processes at once and renders each window as its tokens arrive.

| | diffuse-rs | the makers' pipeline |
|---|---:|---:|
| The run, start to written file | 21.0 to 25.8 s (seeds 8, 9, 10) | 67.9 to 74.4 s |
| The card's memory at most | 3.0 GB | 9.6 GB |
| Models ready | language model 2.1 to 2.4 s, encoders 1.2, DiT 1.4, decoder 1.3 (one after another) | language model 9.8 s, DiT 10.2 to 10.4, decoder 0.6 (two processes) |
| The plan | 210 tokens drawn in 1.9 s | 161 and 14 tokens in 3.1 and 2.8 s |
| 1000 music tokens (40.0 s) | 5.9 s (171 a second) | 10.5 s (95 a second, the DiT running too) |
| The DiT's two windows (768 and 488 frames) | 3.55 s (1.40 of it ready) and 1.65 | 18.5 and 13.0 s |
| Decoding | 3.0 s | 3.6 to 3.9 and 0.6 s |

Seed 7 stopped itself at 873 tokens (34.9 s): 19.4 s and 2.9 GB. At bf16, the evening before these changes, the
same request (998 tokens) took 23.0 s.

The song of seed 10 against the makers' DiT, decoder and master (`scripts/reference/ace_song_check.py`, given our
plan, codes and condition): the first window off their f32 by 0.00343 (their bf16 0.00343), the second by 0.00242
(0.00312), the samples by 0.000321, 55.4 dB below the music (their f16 0.000487); the master (BS.1770 loudness to
-16 LUFS, a gain of -4.218 dB, their soft clip, 24 bits) the same to the bit.

## 18 December 2026, late night (ACE Music V1 Flash's DiT: a pass in 58 ms against 476, a window of 32 passes in 1.9 s against 15.7)

Quadro RTX 6000, driver 581.42; ACE-Music/ACE-Music-V1-Flash at `24af681c` (published 11 December 2026, the ACE
Music v1 Flash Community License; "ACE Music", https://acemusic.ai), `dit/`; the makers' `AceMusicFlashDiT` from
their repository at `929bfb75`, run as it is (its Gated DeltaNet on PyTorch, no fla kernels on Windows; attention
by `sdpa`; its text encoders in bf16, `ACEMUSIC_ENCODER_BITS=0`) under PyTorch 2.10.0+cu128 and transformers 5.15.0
(`scripts/reference/ace_dit_ref.py`; `ace_dit` on its file).

One request (a caption, short lyrics, 30 s, 120 bpm, "4", C major, en: 75 prompt and 53 lyric tokens, both the
same as the makers' tokenizer gives), 768 frames of random music tokens and value (seed 5): 898 tokens through the
DiT's 24 layers. Judged against the makers' code in f32 (no TF32):

| | diffuse-rs | PyTorch, bf16 |
|---|---:|---:|
| The prompt encoder's states against f32 (rms 3.96) | 0.0373 | 0.0458 |
| The lyric encoder's states against f32 (rms 0.287) | 0.00124 | 0.00149 |
| A pass at t = 0.6 against f32 (rms 1.26) | 0.01158 | 0.01119 |
| A window, 16 midpoint intervals (32 passes), from our own states, against f32 (rms 0.469) | 0.0035 | 0.0029 |
| A pass, settled | 57.8 ms (44 TFLOPS of 2.52 TFLOP) | 476.0 ms |
| The window | 1.91 s (0.28 to 0.31 s of it the time rows, made on the CPU) | 15.69 s |
| An encoder's run | 13 to 14 ms | |
| Ready, the weights read and folded | 1.4 s | |

The makers' seeded noise (Threefry2x32 and the inverse error function, as MLX draws it) made in Rust: 97 745 of
98 304 numbers the same to the bit, the others one step of the last digit apart (2.4e-7).

The pass's runs alone (`--parts`, first version 70.6 ms): the gated MLP 16.4 ms (66 TFLOPS), the Gated DeltaNet's
recurrence 15.4, its projection 10.2 (53 TFLOPS), the MLP's down projection and sum 9.5, attention 4.9. The
recurrence walks the 898 tokens one after another, so it is latency, not arithmetic: a subgroup of 32 threads
holds some columns of a head's 128 x 128 state and makes two sums over the rows a token.

| The recurrence's 18 runs | ms |
|---|---:|
| 2 columns a subgroup, each sum on its own (first version), 8 tokens read ahead | 15.0 |
| the same, 1 / 4 / 8 / 16 columns | 18.2 / 27.3 / 34.7 / 80.8 |
| the columns' sums made together, each exchange halving what a thread holds: 2 columns, 1 ahead | 12.5 |
| the same, 4 columns 4 ahead (kept) | 8.3 |
| the same, 4 columns 8 ahead / 2 columns 8 ahead / 8 columns 4 ahead | 11.9 / 9.6 / 10.7 |
| 4 columns 4 ahead, its input held in f16 instead of f32 | 8.4 |

Attention in blocks of 64 queries instead of 128 (enough workgroups at 900 tokens): 4.9 to 4.2 ms. The norms'
rows held in the threads, read once: 1.0 ms each kind. A pass 70.6 to 58 ms. FLUX.2's, Qwen3's and Z-Image's checks
(`series.ps1`) unchanged by the attention and RoPE kernels' new cases.

## 18 December 2026, night (ACE Music V1 Flash's audio decoder: a 5.1 s chunk in 104 ms against 108 compiled and 186)

Quadro RTX 6000, driver 581.42; ACE-Music/ACE-Music-V1-Flash at `24af681c` (published 11 December 2026, the ACE
Music v1 Flash Community License; "ACE Music", https://acemusic.ai), `decoder/`; the makers' model code from their
repository at `929bfb75` (`audio_decoder_model.py`, loaded as their `audio_decoder.py` loads it) under PyTorch
2.10.0+cu128 (`scripts/reference/ace_decoder_ref.py`; `ace_decode` on its file).

Normal latents (seed 0, then 1000 frames of seed 1). The makers' pipeline runs the network in f16 on a GPU, its
inverse STFT in f32; both are judged against the network in f32 (no TF32):

| | diffuse-rs | PyTorch, f16 |
|---|---:|---:|
| A chunk of 128 frames (5.1 s), the network, settled | 104.4 ms (48 TFLOPS of 4.96 TFLOP) | 186.0 ms; compiled (TorchInductor, the pipeline's default) 107.6 ms |
| The spectra against f32 (rms 4.18) | 0.0082 | 0.0152 |
| The wave against f32 (rms 0.103) | 0.00019 | 0.00035 |
| A song of 1000 frames (40 s), 11 chunks, against f32 (rms 0.110) | 0.00020 | 0.00035 |
| The song decoded | 1.36 s (1.13 on the card; the inverse STFT, 0.29 s on 8 threads, beside it) | |
| Ready, the weights read and converted | 1.3 s | |

First written, the network was 4 times further from f32 than PyTorch's f16 (spectra 0.063): this driver's
conversion to f16 cuts toward zero, as its conversion to bf16 does. Rounded to the nearest in the kernel (as bf16
already was), it is half PyTorch's error. Keeping the 7 x 7 head's 98 taps as floats instead of f16 changed
nothing (0.00822 against 0.00823).

The network's runs alone (`--parts`): the transposed convolutions' phases 60 to 78 TFLOPS, the 3 x 3 ones 77 to
84, the projections 43 to 52; the Snake activations, the phases put in place and the head's taps gathered (memory
alone) 26 ms of the 102.

## 18 December 2026, evening (convolutions as one rolled walk: FLUX's decoders 1.7 times faster, the upscale 11.1 s)

The same card and driver. A 3 x 3 convolution walked its sum nine times, once a pixel of the window, each walk
channels / 64 blocks long (2 at 128 channels, 8 at 512). As one walk of 9 x channels / 64 blocks, the window's
pixel worked out from the count, rolled (`ksr_tile --parts`, each run alone, the least of three):

| Convolution (`ksr_tile --parts`) | Nine walks | One walk, unrolled | One walk, rolled |
|---|---:|---:|---:|
| 128 to 128 channels, 1024 x 1024 (decoder, 7 runs) | 109 ms (20 TFLOPS) | 107 ms (21) | 30 ms (74) |
| 256 to 256, 512 x 512 (decoder, 7 runs) | 88 ms (25) | 78 ms (29) | 29 ms (78) |
| 512 to 512, 256 x 256 (decoder, 7 runs) | 46 ms (47) | 29 ms (74) | 27 ms (80) |
| 512 to 512, 128 x 128 (decoder, 10 runs) | 17 ms (45) | 12 ms (66) | 10 ms (74) |
| 256 to 128, 1024 x 1024 (decoder, 1 run) | 33 ms (37) | 53 ms (23) | 15 ms (81) |

The results are the same to the last digit (`ksr_tile`'s errors against f32 unchanged). Taken where the device's
measurement keeps uneven walks rolled (`Gpu::rolled_walks`, this card); a card that unrolls them keeps the nine
walks, not measured again here.

| | Before | After |
|---|---:|---:|
| FLUX.2's decoder, 1024 x 1024 (the series' `decode 1024`; error 0.00153 both) | 462 ms | 269 ms |
| FLUX.2's decoder, 960 x 960 | 398 ms | 232 ms |
| FLUX.1's encoder, a 1024 x 1024 tile (`ksr_tile`) | 267 ms | 165 ms |
| FLUX.1's decoder, a 1024 x 1024 tile | 462 ms | 271 ms |
| Kandinsky ImageSR, a tile through all three | 1496 ms | 1225 ms |
| `diffuse upscale` 512 x 512 to 2048 x 2048 (5.19 levels rms from f32 both) | 13.8 s | 11.1 s (15.0 s from the command) |

## 18 December 2026, later (Kandinsky ImageSR 2.0 in 13.8 s: the softmax shifted, results read through cached memory)

The same card, files and picture as the section below. Two changes:

- The learnt scales bound Kandinsky's attention scores at 73.2, over the 70 under which the softmax needs no
  largest score. Weights `exp(score - 3.2)` keep that softmax (the shift cancels in the division): the attention
  alone (`attn_bench --heads 20 --tokens 4096 --walk 8 --narrow 32 --tile 256,128,64`) 6.97 ms as it was, 4.17
  ms bounded, 4.01 ms bounded and shifted by 3.2.
- A result read back went through memory the driver writes combined, which the CPU reads slowly: the decoder's
  33 MB of picture took 172 ms past its 462 on the card. Read through memory the CPU caches: 40 ms.

| `ksr_tile`, settled | Before | After |
|---|---:|---:|
| The transformer on the card | 750 ms (54 TFLOPS) | 696 ms (59 TFLOPS) |
| The decoder, called (filling, running, reading) | 635 ms | 499 ms |
| The tile through all three | 1694 ms | 1496 ms |
| The whole tile's error against f32 (PyTorch bf16: 0.00574) | 0.00556 | 0.00557 |

The whole picture (`diffuse upscale`, 512 x 512 to 2048 x 2048): 13.8 s (was 15.5), 17.7 s from the command;
5.19 levels rms from the f32 picture as before, 3.34 from PyTorch's bf16 one.

The rest of the time on the card, run by run (`ksr_tile --parts`, each the least of three): the transformer's
attention 244 ms of 725 (35 TFLOPS before the shift), its products 64 to 76 TFLOPS; the encoder's and decoder's
convolutions over 128 channels at 1024 x 1024 at 20 to 22 TFLOPS (183 ms of the two), over 256 at 512 x 512 at
25, over 512 at 45 to 48; the 1024 x 1024 attention of one head of 512 59 ms in each (23 TFLOPS).

## 18 December 2026 (Kandinsky ImageSR 2.0: a picture four times larger in 15.5 s against PyTorch's 45 and 79)

Quadro RTX 6000, driver 581.42; kandinskylab/Kandinsky-ImageSR-2.0 at `124c46de` (published 24 November 2026; the
transformer MIT, the bundled FLUX.1 autoencoder Apache-2.0); its makers' pipeline package `kandinsky_image_sr`
1.1.1 under diffusers 0.39.0 and PyTorch 2.10.0+cu128 (`scripts/reference/ksr_ref.py`).

A tile of 1024 x 1024 at x4, creativity 4 (t = 0.244), the first tile of the 512 x 512 Z-Image fox
(`ksr_tile` on a `ksr_ref.py tile` file). Each part starts from the bf16 pipeline's own input to it and is
judged against the same part in f32 (an f32 attention: the package's rounds queries and keys to bf16 always):

| Part | diffuse-rs, settled | PyTorch, bf16, settled | Error, diffuse-rs / PyTorch |
|---|---:|---:|---|
| Bicubic 256 to 1024 (CPU) | | | identical to PyTorch's |
| FLUX.1's encoder, 1024 x 1024 to 128 x 128 | 267 ms | 753 ms | 0.582 / 0.587 (rms 4.32) |
| The transformer, 4096 tokens, 50 blocks (40.8 TFLOP) | 761 ms (54 TFLOPS) | 6083 ms | 0.0791 / 0.0822 (rms 1.77) |
| FLUX.1's decoder, 128 x 128 to 1024 x 1024 | 462 ms | 1754 ms | 0.00060 / 0.00059 (rms 0.693) |
| The tile through all three | 1700 ms (210 of them on the CPU) | 8741 ms | 0.00556 / 0.00574 (rms 0.692) |

The encoder's mean is 14 % off f32 on both sides: FLUX.1's encoder in bf16 is that far from itself.

The whole picture, 512 x 512 to 2048 x 2048 (9 tiles), creativity 4 (`diffuse upscale`; `ksr_ref.py image`
and `image32`), each side's time a second run:

| | diffuse-rs, bf16 | PyTorch, bf16 (the pipeline as published) | PyTorch, f32 |
|---|---:|---:|---:|
| The upscaling | 15.5 s (encoder 2.4, transformer 6.9, decoder 4.2 on the card) | 79.2 s | 45.4 s |
| In all, from the command | 19.6 s (2.8 s ready) | | |
| Card memory | 7.7 GB of weights + 2.5 GB written | 14.9 GB at most in tensors | 18.8 GB |
| Against the f32 picture | 5.19 levels rms (33.8 dB) | 5.23 levels rms (33.8 dB) | |

On this Turing card PyTorch's f32 is faster than its bf16: its bf16 attention has no fast kernel before
Ampere. The two bf16 pictures are 3.34 levels rms apart (37.7 dB), closer to each other than either is to f32;
by eye they are the same picture.

## 17 December 2026 (Z-Image from a prompt to a picture: 28 s against diffusers' 192)

Quadro RTX 6000, driver 581.42; Z-Image at `04cc4abb` as in the section below; Qwen3-4B as ComfyUI ships it
(`qwen_3_4b.safetensors`, the same tensors as Z-Image's `text_encoder`, 18 compared byte for byte); diffusers
0.39.0, transformers 5.15.0, PyTorch 2.10.0+cu128.

The parts, each against the same computed in f32:

| Part | diffuse-rs | PyTorch, bf16 | Error, diffuse-rs / PyTorch |
|---|---:|---:|---|
| The prompt's states (Qwen3-4B to layer 35, 512 tokens; `qwen3_states` on a `qwen3_states.py ... z-image` file) | 67 ms | 566 ms (all 36 layers, as the pipeline runs it) | 0.475 / 0.450 of the prompt's 32 tokens (rms 51.95) |
| FLUX.1's decoder, 64 x 64 latents to 512 x 512 (`klein_decode` on a `zimage_decode.py` file) | 106 ms | 392 ms | 0.00222 / 0.00236 (rms 0.786) |

The padding's states (Z-Image reads none of them) are further off on both sides (0.92 / 1.10 of rms 15.2):
the check judges the prompt's tokens alone for Z-Image. The decoder holds 94 MB of weights and writes 352 MB;
diffusers' held 180 MB and took 1506 MB more at its peak.

From the prompt "A red fox asleep on a mossy stone wall at dawn, mist in the valley behind, 85 mm photograph",
50 guided steps at 5 (the pipeline's defaults), seed 1, each model loaded in turn (`diffuse image --model
z-image`; `scripts/reference/zimage_image.py` for diffusers, which takes the prompt's states from
transformers as ZImagePipeline's encode_prompt does):

| 512 x 512 | diffuse-rs | diffusers |
|---|---:|---:|
| The text encoder loaded, and the prompt read | 2.1 s in all | 5.5 + 1.4 s |
| The transformer (and decoder) loaded | 2.7 s | 7.1 s |
| 50 guided steps | 22.2 s (442 ms a step) | 177.6 s with the decoding |
| In all | 27.9 s | 191.6 s |
| Card memory while sampling | 11.7 GB of weights + 0.2 GB written | 13.5 GB at most in tensors |

At 1024 x 1024 (4096 image tokens): 50 guided steps in 105.4 s, 2114 ms a step, 114.1 s in all. Both
pictures show the prompt; the engine's noise is drawn by its own generator, so a seed is not the same picture
as diffusers'.

## 17 December 2026 (Z-Image on its published weights; products that are not whole eights of blocks)

Z-Image (base) from `Tongyi-MAI/Z-Image` at `04cc4abb` (created 23 January 2026, Apache-2.0): the transformer's
two shards (9 973 727 144 and 2 336 146 728 bytes) checked against the published SHA-256 and loaded as they are.
Quadro RTX 6000, driver 581.42, PyTorch 2.10.0+cu128 with diffusers 0.39.0 (`ZImageTransformer2DModel`,
`ZImagePipeline`), `scripts/reference/zimage_ref.py` and `zimage_pass`. The prompts' states are made up (4 x a
normal draw; the empty prompt 9 tokens, the prompt 40), so these check the transformer and the sampling, not a
picture. Errors against the same computed in f32 on the CPU.

| 512 x 512 (1024 image tokens), both prompts | diffuse-rs | PyTorch, bf16 |
|---|---:|---:|
| A guided pass (two passes), settled | 455 ms (60 TFLOPS) | 3503 ms |
| Its error (velocities of rms 1.400) | 0.02409 | 0.02895 |
| 4 guided steps at 5 (shift 6), the whole sampling | 1.77 s | 14.49 s |
| Their latents' error (rms 1.372) | 0.708 | 0.838 |
| Card memory | 11 738 MB of weights + 199 MB written | 12 690 MB at most in tensors |

- The prompts' path (the caption's norm and layer, the context refiner) runs once a prompt (4.7 ms) and is
  copied into the stream at each step; diffusers computes it again at every step.
- The sampling's large errors are the guidance (5 times the difference of two passes) on made-up states
  amplifying each side's rounding; diffuse-rs ends nearer the f32 sampling than PyTorch does, and its two
  samplings gave the same latents.

**Products that are not whole eights of blocks.** The first run took 1104 ms a pass, the products at 20 to 25
TFLOPS where FLUX's run at 60 to 75 on this card. `gemm_bench` (2304 rows x 3840 outputs, 128 threads on a tile
of 128 x 128 x 64) by inner size: 2560, 3072, 3584, 4096, 5120 and 7680 at 63 to 68 TFLOPS; 3328, 3840 and 4352
at 24. Fast exactly when the walk is a multiple of 8 blocks of 64 (the same as the attention's keys above). The
walk's bounds are constants and the driver unrolls it; with `LoopControl::DontUnroll` 3840 runs at 69 TFLOPS and
4096 at 72, but 10240 (160 blocks) falls from 74 to 59. 256 threads on the same tile avoid the cliff too (58)
but are slower everywhere else; splitting the walk into whole eights and the rest gave 50. So a walk that is not
whole eights stays rolled, on cards where that measures at least a third faster when the device is opened
(`Gpu::rolled_walks`, a product 3840 deep both ways: here it is, 0.99 against 2.81 ms); elsewhere the kernels
are as they were. Z-Image's pass went from 1104 to 455 ms; every other check of the series ran as before (their
products are whole eights).

## 17 December 2026 (FLUX 3 Image Klein on its published weights)

The published weights, downloaded to the Quadro RTX 6000's machine at pinned versions and checked against the
published SHA-256: `black-forest-labs/flux-3-image-klein` at `3b767ff9` (11 097 404 512 bytes) and
`black-forest-labs/flux-3-image-klein-base` at `617a4602` (11 076 957 072 bytes), both released 15 October
2026. The engine loaded both as they are. The prompt's states are still made up (4 x a normal draw, 240 tokens:
the text encoder, Qwen3-VL-4B, is not written yet), so these check the transformer, not a picture.
Driver 581.42, PyTorch 2.10.0+cu128, `klein3_pass.py` and `klein3_pass`; errors against the same in f32:

| | PyTorch, bf16 | diffuse-rs | error: diffuse-rs; PyTorch | diffuse-rs against PyTorch |
|---|---:|---:|---:|---:|
| distilled, one pass, 1024 x 1024 | 6341 ms | 714 ms (60 TFLOPS) | 0.01887; 0.01998 | 0.01471 |
| base, two passes (a guided step), 1024 x 1024 | 12947 ms | 1469 ms (58 TFLOPS) | 0.02632; 0.02565 | 0.01173 |
| distilled, sampled in 1 step, 512 x 512 | | 0.18 s | 0.15632; 0.16426 | 0.07372 |
| distilled, 2 steps | | 0.36 s | 0.33210; 0.32825 | 0.16262 |
| distilled, 4 steps | 6.29 s | 0.73 s | 0.46179; 0.41345 | 0.24933 |
| base, 4 steps guided at 4 | 12.56 s | 1.46 s | 0.73118; 0.72766 | 0.61171 |

A single pass agrees with PyTorch closely. Samplings move far from f32 on both sides, further with every step
and furthest with guidance, and the engine stays where PyTorch's bf16 does (its error 0.95 to 1.12 times
PyTorch's). `klein3_pass` calls the 4-step samplings WRONG because its bound (an error under half the latents'
size) assumes a sampling that bf16 can follow; on these made-up prompt states PyTorch's own bf16 sampling is
45 % and 79 % of the latents' size from f32. The check is left as it is until it runs on a real prompt's
states.

The scores' bound the learnt scales give is 513 (`SingleBlock::score_bound`): the published weights take the
attention that keeps its largest score, not the bounded one.

## 17 December 2026 (FLUX 3 Image Klein's transformer, on random weights; attention walks its keys in eights)

**What was added.** FLUX 3 Image Klein's transformer as a plan (`flux3::Klein3`): 5 blocks for the image's
tokens and 5 for the text's, each attending within itself, then 28 over both, 3072 wide, 24 heads. Its block
is FLUX.2's single-stream block number for number, so it runs on the same six kernels; what is new is the
layout (who attends to whom, a modulation for each kind of token) and the loading: the file's six tensors a
block are joined into the two layers the kernels read, four one after another and two side by side
(`Plan::weights_beside`).

**Checked without the published weights.** The weights sit behind a licence to accept on Hugging Face, and the
logins saved on the test machines have expired. So `scripts/reference/klein3_pass.py make` builds the published
model's own class (`src/flux3/dit.py` of black-forest-labs/flux-3-image-klein at `bfc8889`) with random weights
and saves them in the file's layout: 357 tensors and 5 538 458 368 numbers for the base model, 359 and
5 548 681 984 for the one distilled to jump, files of 11 076 957 000 and 11 097 404 440 bytes against the
published 11 076 957 072 and 11 097 404 512 (72 bytes of header apart). The queries' and keys' scales are drawn
between 2 and 3.5 and the modulations made four times larger, so that the attention is sharp (scores up to
139) and the gates matter. `klein3_pass` then runs a pass on the card and compares it with the same class
under PyTorch, in bf16 and in f32. What this does not check: the published weights' own numbers (their scores'
bound, their sizes), the text encoder, the sampling.

Quadro RTX 6000, driver 581.42, PyTorch 2.10.0+cu128 (which has no cuDNN attention for this card: the reference
runs PyTorch's own choice of kernel). One pass, 240 text tokens; errors are against the same pass in f32:

| | PyTorch, bf16 | PyTorch, halves | diffuse-rs, bf16 | error: diffuse-rs; PyTorch bf16 | memory: diffuse-rs; PyTorch (tensors at most) |
|---|---:|---:|---:|---:|---:|
| distilled, 1024 x 1024 (4096 image tokens) | 6449 ms | 849 ms | 726 ms (59 TFLOPS) | 0.01988; 0.02098 | 9543 MB; 15511 MB (bf16), 11763 MB (halves) |
| distilled, 512 x 512 | 1525 to 1537 ms | | 195 to 196 ms | 0.01928; 0.02039 | 9360 MB; 11234 MB |
| base, 512 x 512, two passes of 160 text tokens | 2813 ms | | 362 to 364 ms | 0.01103; 0.01152 | |

- The engine's memory is 9265 MB of weights, 13 MB of inputs and 265 MB written at 1024 x 1024.
- The timestep and the landing time are 0.5 and 0.25: a thousand times each is a number bf16 holds. With 0.75
  the reference's bf16 pass rounds 750 before taking its sines and its f32 pass does not; both bf16 results
  were then 0.241 from the f32 one and 0.024 from each other, which measures the timestep's rounding and
  nothing else.

**A whole sampling, against the published loop** (`src/flux3/sampling.py`: jumps of one pass for the distilled
model, Euler steps of two passes guided at 4 for the base; schedule alpha 16 as published, 4 steps from the
same noise; `klein3_pass.py sample`, then `klein3_pass` on the file it writes). 512 x 512, the same random
weights; errors are of the final latents against the same loop in f32:

| | PyTorch 2.10, bf16 (a second sampling) | diffuse-rs (first; second) | error: diffuse-rs; PyTorch | diffuse-rs against PyTorch |
|---|---:|---:|---:|---:|
| distilled, 240 text tokens | 6.13 s, 1534 ms a step | 0.74 s; 0.73 s (184 ms a step) | 0.19574; 0.19577 | 0.02134 |
| base, two passes of 160 text tokens | 11.34 s, 2836 ms a step | 1.41 s; 1.42 s (354 ms a step) | 0.44959; 0.44970 | 0.06011 |

The two samplings in one program give the same latents. The errors are large on both sides because the
random weights' modulations were made four times larger: four steps of a sharp random model move far from
where f32 goes, and they move the same way in both engines.

**Attention was 2.5 times slower at this size than at FLUX.2's.** The first run of the 1024 x 1024 pass took
926 to 934 ms, slower than PyTorch's halves. `klein3_pass --parts` (every run alone, summed by kernel and
size) put 416 of 945 ms in the 28 attentions over 4336 tokens, at 16 TFLOPS, where the 5 over 4096 tokens ran
at 36. `attn_bench` on the kernel alone (24 heads, blocks of 128 queries and 64 keys, ms an attention):

| tokens (blocks of 64 keys) | 4096 (64) | 4112 (65) | 4160 (65) | 4224 (66) | 4336 (68) | 4480 (70) | 4608 (72) | 4864 (76) | 5120 (80) | 5376 (84) | 5632 (88) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| largest score kept | 6.65 | 27.85 | 27.74 | 10.37 | 16.24 | 16.13 | 8.25 | 20.35 | 11.28 | 24.52 | 12.49 |
| scores bounded | 5.04 | 5.78 | | 6.11 | 6.86 | 7.83 | 6.28 | | | | |
| largest score kept, walk in eights | | 7.54 | 7.55 | | 8.03 | | 8.27 | | | | |
| scores bounded, walk in eights | | 5.74 | 5.72 | | 6.17 | | 6.31 | | | | |

The kernel is fast exactly where the number of key blocks is a multiple of 8: the driver unrolls the loop over
the keys by eights, and the blocks left over cost up to four times the whole walk when the kernel keeps a
running largest score (three matrices live across the loop instead of two). FLUX.2 Klein never showed it: its
512 text tokens make 1024 x 1024 a multiple of 512, and its scores are bounded.

**The fix** (`Attention::walk`): the walk is a whole number of eight blocks, the keys past the last seen by no
query, as the keys past the last in a block already were. The buffer of keys and values goes on to the end of
the last block walked (up to 511 rows more; `Plan::zeros_from` makes them zeros when the plan is loaded, since
a weight of nothing times not-a-number is not a number). At most seven blocks of work are added, 6 % at 4336
tokens, for a loop two to four times faster. The 1024 x 1024 pass: 926 ms before, 726 ms after (the 28
attentions 416 ms, then 192), the same result to the last digit printed.

After it, on this card, a 1024 x 1024 pass is 221 ms of attention (34 TFLOPS), 189 ms of the MLP's first layer
(85), 148 ms of second layers (69), 113 ms of queries, keys and values (71) and 22 ms of the kernels between
them.

**Owed: the first machine.** Its card was busy with other work, so none of this section is measured on it. At
1024 x 1024 FLUX.2 Klein's attention is the same loop there (4608 tokens are a whole number of eights); at
other sizes it now walks up to seven blocks more, and whether that driver gains from it as this one does, or
pays for it, is to be measured (`attn_bench --walk 1` against `--walk 8`).

**Everything else still right on this card** after the change (`series.ps1`, each run alone on a quiet card, no
driver error): the text encoder 51.6 ms (0.228), FLUX.2 Klein distilled 2.18 s at 1024 x 1024 (0.243) and
1.99 to 2.00 s at 960 x 960 (0.263), the decoder 456 ms and 396 ms (0.00153, 0.00148), a block of 256 tokens.

## 17 December 2026 (a second card, a Quadro RTX 6000; who rounds to bf16)

A second test machine: a Quadro RTX 6000 (2018's generation, 24 GB, limited to 260 W), driver 581.42,
Windows 11, a Xeon W-2295. It is a desk machine: the card also holds a desktop (0.9 GB), and every run waited
for a quiet card (under 15 % use, three readings in a row). The prompt, the weight files (the distilled model's
has the same SHA-256) and the reference files are those of the section below; the references were written by
PyTorch on the first machine. PyTorch on this one is 2.10.0+cu128.

**What the card offers** (`probe`). Its matrix units multiply bf16 (16 x 16 x 16, bf16 by bf16 into floats)
and halves, and the second extension holds matrices by workgroups of up to 256 threads, as on the first
machine. It has no 8-bit floats, which no model's kernel uses. The engine's kernels ran on it as they were.

**Its driver cuts where the other rounds.** The text encoder's states came out wrong on this card (error
1.173 against the states in f32, PyTorch's bf16 0.316) with every kernel right against the CPU. The cause:
this driver's conversion of a float to bf16 drops the low bits (toward zero) where the first machine's gives
the nearest bf16. `rows_check` now measures it: of 524288 numbers written by a sampling's step, 261735 were not
the nearest bf16, and of a product's 65536 results (each a single product of two bf16, which a float holds
whole) all 65536 were the float cut and 34491 the nearest. A number cut is 0.2 % too small on average; Qwen3's
stream is written 54 times on the way to its last state, with no norm after it, so its states were 7 to 8 %
off. FLUX.2 Klein's transformer ends with a norm and stayed right (0.328 against PyTorch's 0.356).

- The kernels now can round by themselves (`Kb::nearest`: the nearest bf16 as a float, by the float's bits,
  before the conversion, which then drops nothing). With it the text encoder is right on this card: error
  0.228, and the sampling from the engine's own states 0.243.
- It costs 4 % of a step here: 521 to 522 ms a step with the driver's conversion alone, 538 to 547 with the
  kernels' rounding; of a 4608-token block's 21.9 and 23.1 ms, attention takes 6.02 and 6.96.
- So it is a setting of each kernel, given when the device takes the kernel (a specialization constant), and
  the device decides it by measuring: at opening it runs a step and a small product with the kernels' rounding
  off and compares with the nearest (`Caps::bf16_nearest`, printed by `probe`). `probe` with the measurement
  takes 0.25 to 0.32 s in all on this machine.
- On the first machine (driver 621.61) the measurement says the driver gives the nearest, the kernels'
  rounding stays off and every result is the number it was: the distilled sampling 0.70 to 0.77 s with error
  0.27845, the text encoder 19.5 ms with 0.225, a pass of the base model 163.2 ms with 0.0149, the decoder 66
  to 71 ms with 0.00153, all right, no driver error.
- Forced on there (`DIFFUSE_ROUND=kernel`) it costs nothing measurable (0.70 to 0.71 s, 164 ms a step) and
  moves the results within what two bf16 computations differ by, either way: the distilled sampling to 0.232,
  the text encoder's padding tokens from 0.225 to 0.266, a pass of the base model to 0.0153, four guided steps
  of the base model from 0.194 to 0.232 (PyTorch's 0.186). The one difference in what is computed: an
  attention's weights are then rounded before they are summed for the softmax. It stays off where the driver
  rounds, so that machine's numbers are the ones already published.
- Tried first, without effect on this driver: the two ways SPIR-V has of asking for it, the execution mode
  `RoundingModeRTE 16` (which the driver lists as supported) and the decoration `FPRoundingMode RTE` on the
  conversion. The numbers were cut all the same.
- `DIFFUSE_ROUND=driver` or `=kernel` says who rounds whatever was measured: a way to look, not a setting.

**FLUX.2 Klein 4B, distilled, 1024 x 1024** (512 text and 4096 image tokens, 4 steps), the published loop under
PyTorch timed twice in one program (`KLEIN_SAMPLE_TIME_ONLY=1`), in bf16 as the pipeline is published and in
halves (`KLEIN_SAMPLE_TYPE=float16`), the type this generation of card is usually run in:

| | the 4 steps, s | a step, ms | the card's memory |
|---|---:|---:|---:|
| PyTorch 2.10, bf16 | 20.74; 20.76 (a second sampling: 21.02) | 5190 to 5255 | 20147 MB at most in tensors (both models) |
| PyTorch 2.10, halves | 2.78 (a second sampling: 2.65) | 662 to 695 | 15800 MB at most in tensors (both models) |
| **diffuse-rs, bf16** | **2.15 to 2.19** (again on the loaded model: 2.16 to 2.20) | 537 to 547 (65 to 66 TFLOPS) | 7687 to 7699 MB by the driver's count (5237 MB while the prompt is read) |

The final latents are 0.243 from the sampling in f32 (PyTorch's bf16 on the first machine: 0.356); the halves'
were not checked.

- The text encoder: 50.0 to 51.2 ms settled (56 to 57 TFLOPS), error 0.228 (PyTorch's bf16 0.316).
- The decoder, 1024 x 1024: 453 ms (25 TFLOPS), error 0.00153 (PyTorch's bf16 0.00264); its kernels took 8.4 s
  to compile the first time.
- `diffuse image`, a prompt to a PNG: 7.7 s in all (the prompt read in 1.9 s, the 4 steps in 2.20 s). The
  picture was looked at: the fox on its wall.

**No added memory, no stall, no reset on this card.** `card_memory --steps 20 --rounds 2`, 22 s of sampling in
one program: the driver's count stayed at 7698 to 7699 MB against 7684 MB of the engine's buffers, every step
took 536 to 545 ms with none slow, and no run of the day on this machine logged a driver error. The three open
problems of the section below (the driver's 6 GB blocks, the stalls, the resets) are so far the first
machine's alone: its card, its driver (621.61) or the pair.

## 17 December 2026 (a picture from a prompt; the distilled model; memory measured; stalls and four resets)

The same machine and driver (621.61) as the sections below, the card to itself for every run (a guard waits
for a free card before each; nothing reads the card's sensors while a run is timed). Prompt: "A red fox asleep
on a mossy stone wall at dawn, mist in the valley behind, 85 mm photograph".

**The distilled model.** FLUX.2 Klein 4B (black-forest-labs/FLUX.2-klein-4B, revision
`e7b7dc27f91deacad38e78976d1f2b499d76a294`, `flux-2-klein-4b.safetensors` of 7751105712 bytes, SHA-256
`ec3d4e733a771f61c052fb4856c48b336c55eaf2c65487c2a1faeb9bbda7a343`; Apache-2.0, released January 2026)
samples in 4 steps without guidance, one pass a step.
`KLEIN_SAMPLE_DISTILLED=1 scripts/reference/klein_sample.py` runs the published loop (`denoise`) under PyTorch;
`klein_sample ... --again` samples twice on the loaded transformer and wants the same latents both times.

| 1024 x 1024 (4096 image tokens) | diffuse-rs | PyTorch 2.10 |
|---|---:|---:|
| **The 4 steps, s** | **0.69; 0.70; 0.69** (again on the loaded model: 0.70; 0.70; 0.69) | **1.22; 1.31; 1.23; 1.23** |
| A step, ms | 172 to 174 (158 to 159 of it the kernels, 219 to 220 TFLOPS) | 306 to 326 |
| Final latents against the f32 sampling (rms 1.003) | 0.278 | 0.356 |
| From the command's start to the final latents, s | 5.5 to 6.0 | not timed |

| 960 x 960 (3600 image tokens, not a multiple of 128) | diffuse-rs | PyTorch 2.10 |
|---|---:|---:|
| The 4 steps, s | 0.64 (209 TFLOPS) | 1.17 |
| Final latents against the f32 sampling (rms 1.008) | 0.255 | 0.238 |

**The base model again**, with the pipeline as a library (`klein`): 16.76, 16.78, 16.78 and 17.99 s for the 50
steps (198 to 213 TFLOPS), PyTorch 22.50 and 22.84 (twice). One run beside a script reading the card's sensors
every second took 23.96 s; it is left out, and nothing reads them during a run any more.

**The decoder** (`klein_decode` against `scripts/reference/klein_decode.py`, the published autoencoder in bf16
and in f32 on the reference sampling's latents):

| | diffuse-rs | PyTorch 2.10, bf16 |
|---|---:|---:|
| 1024 x 1024: a decoding, ms (settled) | 66.4 to 69.9 (170 TFLOPS) | 144.5 to 145.1 |
| error against the decoding in f32 (rms 0.622), and the worst number | 0.00153; 0.0252 | 0.00264; 0.0494 |
| memory | 94 MB of weights, 1400 MB written | 182 MB held, 2185 MB more at the peak |
| 960 x 960: a decoding, ms | 62.1 to 65.1 | 125.2 to 125.4 |
| error against the decoding in f32 (rms 0.636), and the worst number | 0.00148; 0.0293 | 0.00215; 0.0645 |
| memory written | 1231 MB | 1921 MB more at the peak |

- 134 runs of 44 kernels, 11.3 TFLOP for a 1024 x 1024 picture. The driver compiles a size's kernels in 8.7 to
  10.1 s the first time it sees them and the decoder is ready in 1.3 to 1.4 s after that: the first picture at
  a new size waits for it (17.3 s in all for a first 1280 x 720 against 7.9 s at a size already seen).
- `image_check` checks the decoder's kernels one by one against the CPU (13 cases).

**The command.** `diffuse image "<prompt>" -o fox.png --models <folders>`, distilled model, 1024 x 1024: 7.9 s
in all (the prompt read 2.6 s after the start, the 4 steps 0.69 s). `--count 3`: three pictures in 10.4 s.
`--model klein-base --size 832x1216 --steps 20`: the steps 6.49 s. `klein_image` with the base model's 50
steps: 23.5 s from the command's start to the PNG. The pictures were looked at: a fox asleep on a mossy wall
in each, no seam, no block pattern.

**Memory, measured.** Until this section the memory "on the card" was the sum of the plan's buffers. It is now
read three ways that agree: the engine's own count of its buffers (`Gpu::held`), the driver's count for the
process (`VK_EXT_memory_budget`, `Gpu::on_card`) and Windows' (`GPU Process Memory`, dedicated usage).
`card_memory` follows the first two through a load, a rest and two samplings.

| | the engine's buffers | the driver's count |
|---|---:|---:|
| The device open, nothing loaded | 0 | 6 MB |
| The text encoder loaded | 5237 MB | 5250 MB |
| The transformer loaded, base (two passes) / distilled (one) | 7985 / 7672 MB | 7996 / 7683 MB |
| The same after some seconds of sampling | 7985 / 7672 MB | 14013 / 13720 MB |
| Everything freed, the device still open | 0 | 6018 to 6024 MB |
| PyTorch while it samples (both models on the card), Windows' count | | 18472 MB |

- The engine holds what the plan says. The driver adds 6010 to 6017 MB of the card to the process once work is
  sustained, in one piece, and keeps it until the program ends.
- It is the same size whatever is loaded: the text encoder alone, read over and over, gets it too (5250 MB,
  then 11261 after 88 prompts in 12 s). So it is the driver's own, not a copy of anything of the engine's.
- It comes with sustained work, not with time alone: one step then 14 s of rest, twice, never got it; a
  sampling of 14 steps (2.4 s) did not; 36 steps (6 s) did every time, at step 10, at step 32, or 1.5 s after
  the last step. The program's working set grows by 70 to 170 MB at the same moment.
- Speed is the same before and after (6.26 and 6.36 s for the same 36 steps).
- What it is for is not known. A guess, not tested: the room in which the driver saves a compute program's
  state when it gives the card to another program for a moment. PyTorch's process does not show such a step
  (15.8 GB with both models loaded, 18.5 GB while it samples).
- So, by Windows' count, a sampling holds 14.0 GB with diffuse-rs and 18.5 GB with PyTorch's pipeline; the
  section below said 8.0 against 16.5, which were the plan's buffers and PyTorch's own count.
- A second block comes sometimes: three programs of the ten or so traced ended with two (19958 to 19974 MB
  held, 12258 to 12278 MB left with everything freed), the two blocks at once or 12 s apart.
- At the moment a block comes, Windows' System process uses the card's copy engine for a tenth of a second (as
  it does when the weights' buffers are made): the block is new memory being cleared, not something moved.
- Windows counts the engine's work on the card's "3D" engine, the one the desktop is drawn on. The driver
  offers a queue family that computes and does not draw (family 2 of 6); work sent there is counted on the same
  engine, ran at the same speed (6.34 and 6.12 s against 6.26 and 6.09) and got the same blocks.

**Slowed runs.** `card_memory --steps 30 --rounds 6` samples six times over on one loaded transformer, with a
rest between. Not slowed, the 30 steps take 5.10 to 5.25 s. One such program took 8.84, 5.10, 7.25, 8.11, 7.41
and 10.74 s, with no other program on the card (looked at right after: none, the card at 51 degrees), and the
next one 8.88 and 5.25 s before it was reset. Both had two of the driver's blocks from their tenth or eleventh step on. The
samplings of 23.96 and 26.2 s set aside above and below (a script reading sensors, another session's job) may
have been this instead.

**What a slowed run is: stalls.** With each step timed (`Sampled::steps`), then each dispatch
(`DIFFUSE_SUBMIT=1` makes every dispatch its own submission and `card_memory` names those of 30 ms and more):

- The usual step keeps its time (161 to 164 ms); a few steps in a row take far longer and come back in stairs:
  1206 then 271 ms; 1440; 897; 1763, 607, 816, 364; 1256, 971, 801, 625, 438. Five of the six programs whose
  steps were timed had such an episode in their first sampling, 1 to 2 s after the driver's blocks came; some
  had more later.
- In an episode every product on the matrix units is 10 to 40 times slower, whatever the layer, and the times
  come down in stairs from one block to the next: the MLP's first layer (3.4 ms as a rule) 131, 130, 96, 95,
  75, 75, 45, 46, 45 ms; the second 63, 62, 62, 46, 47, 46, 46, 37 ms. The kernels between the products do
  not show among the slow ones.
- The card is not holding itself back: read five times a second through an episode, its clock stayed at 2250
  to 2310 MHz, its use at 95 to 100 %, its power at 300 to 316 W (the limit is 300), 46 to 47 degrees, and no
  reason for a lower clock but the power limit's (no thermal, hardware or power-brake slowdown). Outside an
  episode the same trace reads 2000 MHz, 60 to 71 % and 240 to 285 W. So in an episode the card works at full
  power and the products advance a thirtieth as fast.
- No other program uses the card meanwhile (Windows' counters: this program on the 3D engine at 80 to 109 %,
  nothing else), and its memory does not move (dedicated and shared as before).
- The same sampling, the same numbers, a second time in the same program most often has no episode: it is
  not the data.
- Tried, and without effect on the blocks or the stalls: the resident ComfyUI stopped (13 MB on the card
  instead of 546); a step cut into submissions of 8 dispatches, or of 1 (the usual step goes from 161 to 162
  and to 191 to 198 ms); the queue asked for at high priority (`VK_KHR_global_priority`); the compute-only
  queue family; the kernels compiled with the driver asked not to optimise them (the same 161 ms a step, and
  the driver's count went from 13715 to 19965 MB as before).

**Four resets.** Two samplings of the base model (50 guided steps) ended with the driver resetting the card's
engine, at 06:31:30 and 06:58:05, and so did two programs sampling the distilled model over and over, at
07:27:42 and 07:48:34, each in its third sampling (`nvlddmkm` event 153, "Error occurred on GPUID", with Windows' live kernel event 141, an
engine that did not answer in time). The run stops with "the GPU did not finish the run"; the
machine, the desktop and the other programs on the card carry on, and every run after each reset was right.

- Seven 50-step samplings ran between 06:26 and 06:58; the second and the seventh were reset, the first some
  12 s in. No single run of the distilled model's 4 steps, the text encoder or the decoder was, nor the 20-step
  base sampling: the resets came to programs that held the card busy for 10 s and more.
- The card reports no memory error (no remapped row, none pending) and sat at 33 to 47 degrees between runs.
- The first reset came beside the script reading the sensors every second, the second with nothing beside it.
- The log holds the same event at 23:46 and 02:08 the night before and at 05:11 (the moment another session's
  job came onto the card beside a run); what was running at the first two was not noted.
- Windows resets an engine that does not answer for 2 s, and the stalls above reach 1.8 s for a step: a reset
  is most likely a stall that lasted longer. The blocks come first, the stalls after them, the resets in
  programs that had both; what the driver does in a stall is not known. The kernels that lost the device in
  the sweeps of 16 and 17 December (below) ran "10 to 30 times slower" first: the same figure.
- Not tried, because they change the machine: the driver before (595.79), Windows' hardware GPU scheduling,
  another machine with the same card. Runs of more than a few seconds on this one stopped at the fourth reset.

## 17 December 2026 (a whole sampling: 50 guided steps in 17 to 19 s against PyTorch's 23)

The same machine and driver as the sections below. FLUX.2 Klein 4B (base) is sampled as its makers publish it
(black-forest-labs/flux2, `sampling.py`): 50 steps at guidance 4, each step two passes of the transformer (the
empty prompt's and the prompt's) on the same latents, the schedule moved towards the noise by the image's size.
`scripts/reference/klein_sample.py` runs that loop under PyTorch 2.10.0+cu130 in bf16 on noise it draws, then
the same in f32 (the text encoder included), and writes the noise, the timesteps and both results.
`klein_sample <qwen weights> <klein weights> <reference>` makes the two prompts' states with the engine's text
encoder, frees it, loads the transformer and samples from the same noise: 512 text and 4096 image tokens (a
1024 x 1024 image), the prompt of the section below.

| | diffuse-rs | PyTorch 2.10 |
|---|---:|---:|
| **The 50 steps, s** | **17.35; 17.68; 18.10; 18.27; 18.80; 19.04** | **22.88; 22.88; 22.94; 23.09** |
| A step (two passes and the update), ms | 347 to 381 | 458 to 462 |
| Final latents against the f32 sampling (rms 0.930) | 0.333 | 0.378 |
| The same after 4 steps (rms 0.798) | 0.194 | 0.186 |
| On the card while sampling, MB | 7372 of weights + 554 written + 58 given | 15143 of weights (both models) + 1328 at the peak; 17840 reserved |
| The two prompts' states, ms | 177 to 189 (the encoder's first runs) | 3186 (its first calls) |
| From the command's start to the final latents, s | 22.8 to 23.2 | not timed (loading the two models' weights took it 17 to 26 s in the sections below) |

- The sampling takes 76 to 83 % of PyTorch's time. 18.80, 19.04 and 17.35 s were taken in turn with PyTorch's
  22.88, 22.88 and 22.94, one after the other on a card equally warm; the others alone after a rest.
- A step is one submission: the two passes as a batch (the layers run over both passes' rows at once, the
  attentions a pass at a time), then a kernel that moves the latents along the guided prediction and writes the
  next step's input. Every step's timestep vector and step in time are on the card before the first step, bound
  by offset at each run: nothing is read or written between steps, and the result is read once at the end.
  With the update on the CPU a step cost 25 ms more than its kernels; it now costs 8.
- A step's kernels take 339 to 373 ms where one pass alone takes 163: a sampling holds the card at its 300 W
  limit for 18 s, not 2, and it slows further as it warms. PyTorch's times do not move with it. What the card
  does in a long run (clock, power, temperature) is the next thing to measure.
- **How right.** Guidance multiplies by four what rounding to bf16 does to a pass, and fifty steps compound it:
  both engines end 36 to 41 % of the latents' size away from the f32 sampling, and 29 % from each other. So
  "right" here is not a distance from f32 but being no further from it than the reference's own bf16 is (a
  quarter more allowed); diffuse-rs is nearer at 50 steps (it keeps the latents in f32 between steps, where the
  reference keeps them in bf16) and about as near at 4. Sampling from the reference's states instead of the
  engine's own (`--their-states`) gives 0.350 at 50 steps and 0.173 at 4. What these distances mean in pixels
  waits for the VAE.
- Memory: PyTorch's script keeps both models on the card, as the published pipeline does when there is room;
  diffuse-rs frees the text encoder (5197 MB) before it loads the transformer, which costs 1.7 s. The memory
  figures on the diffuse-rs side are the plan's buffers, not a measurement: the section above measures, and
  finds 6.0 GB more held by the driver.
- The guided step's kernel alone is checked against the CPU by `rows_check`.
- One diffuse-rs run of 26.2 s and one reference run are left out: another session's job came onto the card
  beside them (the guard that waits for a free GPU took a pause in that job for a free card; it now also looks
  at the memory held and the processes on the card).

## 17 December 2026 (FLUX.2 Klein's text encoder: the prompt's states in 19 ms against PyTorch's 87)

The same machine and driver as the sections below, settled, the GPU otherwise idle. The text encoder is
Qwen3-4B (`qwen_3_4b.safetensors`, 398 tensors in bf16), the language model FLUX.2 Klein 4B reads its prompt
through: a part of that model, not a choice of this project (it is older than the twelve months asked of a
model chosen). The reference is `transformers` 5.0.0's Qwen3 under PyTorch 2.10.0+cu130 on the same weights,
called as the published pipeline calls it (black-forest-labs/flux2, `text_encoder.py`): the prompt in Qwen3's
chat template without thinking, padded to 512 tokens, the states after layers 9, 18 and 27 joined.
`scripts/reference/qwen3_states.py` writes the ids, the states and the same in f32; `qwen3_states <weights>
<reference>` makes the ids with the engine's tokenizer and runs the encoder as a plan of 243 kernel runs
(8 kernels compiled). The prompt: "A red fox asleep on a mossy stone wall at dawn, mist in the valley behind,
85 mm photograph" (36 tokens).

| | diffuse-rs | PyTorch 2.10, transformers 5.0 |
|---|---:|---:|
| **The encoder, settled, ms** | **19.4; 19.4; 20.5** | **86.8; 89.0; 91.3** |
| Layers run | 27 | 36 |
| Error against the same in f32, all 512 tokens (states of rms 14.96) | 0.225 (worst 59.5) | 0.316 (worst 135.8) |
| Error against the same in f32, the prompt's 36 tokens (rms 55.96) | 0.199 | 0.447 |
| Weights on the card, MB | 5197 | 7726 |
| Written by the encoder, MB | 37 | 133 at its peak |
| Weights from the file to the card, s | 1.5 | 6.6; 10.3; 11.4; 11.6 |
| Kernels compiled, first time / later, s | 1.65 / 0.01 | |

- The ids are the reference's. The states are right, and closer to the f32 states than PyTorch's bf16.
- The encoder takes 22 % of the reference's time. The states Klein reads end at layer 27, so the plan runs 27
  layers and loads neither the last nine, nor the embedding table (the prompt's 512 rows are gathered on the
  CPU), nor the last norm: 2.5 GB less on the card. The reference pipeline runs all 36; had it stopped at 27 it
  would take about three quarters of its time (not measured: cutting `transformers`' model short changed its
  results).
- One reference run gave 467 ms with the machine busy elsewhere; three others 87 to 91.
- New in the kernels for this model: a norm by the root mean square with learnt weights; RoPE pairing a head's
  halves; keys and values shared by four heads of queries; a causal attention that stops walking the keys at the
  block's last query, with the prompt's length read from a buffer when it runs (a kernel does not depend on the
  prompt); a product ending with a plain sum. Its scores are not bounded (the learnt scales allow 1867), so the
  softmax keeps its largest score.
- The products run at 147 TFLOPS here against 213 in the transformer: 512 rows are four tiles deep.

## 17 December 2026 (loading: the model ready in 2.3 s; a second image size)

The same machine, driver, model and reference as the section below. `klein_pass` now compiles a plan's kernels
on a thread each, through a cache of what the driver made of them kept on disk by card and driver
(`%LOCALAPPDATA%\diffuse-rs`, or `DIFFUSE_CACHE`), and fills the weights half a gigabyte at a time: eight
threads read the file straight into memory the card copies from. `scripts/reference/klein_pass.py` times
PyTorch's loading: the modules made, then `safetensors.torch.load_file(..., device="cuda")`, its fastest way,
and the tensors handed to the model as they are. The weight file was in the system's cache on both sides.

| Loading FLUX.2 Klein 4B's transformer | diffuse-rs | PyTorch 2.10 |
|---|---:|---:|
| Buffers allocated (161) | 0.13 to 0.17 s | |
| Kernels compiled (22), first time at a size | 2.5 s | |
| Kernels compiled, any later run | 0.01 s | |
| 7.4 GB of weights from the file to the card | 1.8 to 2.1 s (3.7 to 4.3 GB/s) | 10.1; 14.6 s |
| The model's modules made | | 27.0; 29.2 s |

- Before this, the same loading took 14.2 s for the kernels (one after another, the first time the driver saw
  them) and 11.3 s for the weights (a tensor at a time through a staging buffer made for each).
- Of the 1.9 s for the weights, 1.1 s is reading the file through the system's cache and 0.8 s the card's
  copies. Threads reading: 4: 2.40 s; 8: 1.81 to 2.11; 16: 1.94; 32: 2.39. Past the system's cache (`--direct`)
  the test machine's disk gives 1.7 GB/s: 4.5 s.
- A kernel holds its sizes, so a new image size compiles its kernels once (2.5 s), then never again.
- PyTorch's 27 to 29 s making modules is the reference code initialising 4 billion weights it then replaces;
  code that skips the initialisation avoids it, so the comparison that holds is the weights' 10 to 15 s.

**A second size**, 256 text and 2304 image tokens (768 x 768), `klein_pass.py ... 256 48`:

| | diffuse-rs | PyTorch 2.10 |
|---|---:|---:|
| The pass, settled, ms | 87.5; 87.7 (203 TFLOPS) | 109.2 |
| Error against the same pass in f32 (result of rms 0.601) | 0.0116 (worst 0.057) | 0.0145 (worst 0.074) |
| Written by the pass, MB | 163 | 377 at its peak |

The pass takes 80 % of PyTorch's time at this size against 74 % at 1024 x 1024 (162.3 to 163.8 ms in seven more
runs today, against 218.1 and 219.6): attention, where the lead is largest, is a smaller part of it.

## 17 December 2026 (FLUX.2 Klein's whole transformer, on the model's weights: three quarters of PyTorch's time)

RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB), driver 621.61, Windows, the GPU otherwise idle (checked
before every run), settled. The model is FLUX.2 Klein 4B base (`flux-2-klein-base-4b.safetensors`, 149 tensors in
bf16, published in January 2026). The reference is the published model's own code (black-forest-labs/flux2,
`src/flux2/model.py`) under PyTorch 2.10.0+cu130, in bf16 as it is run.

**One pass of the transformer** (what a sampler's step costs): 512 text tokens and 4096 image tokens (a
1024 x 1024 image), seeded latents and prompt states, timestep 0.5. `scripts/reference/klein_pass.py` writes
the inputs, PyTorch's result and the same pass in f32; `klein_pass <weights> <reference>` runs the pass as a
plan of 203 kernel runs (22 kernels compiled) in one submission:

| | diffuse-rs | PyTorch 2.10 |
|---|---:|---:|
| **The pass, settled, ms** | **163.3** (213 TFLOPS over its 34.8 TFLOP of products) | **219.6** |
| Error against the same pass in f32 (result of rms 0.616) | 0.0149 (worst 0.114) | 0.0148 (worst 0.082) |
| Weights on the card, MB | 7372 | 7402 with the inputs |
| Written by the pass, MB | 283 | 670 at its peak |
| Held from the card in all, MB | 7666 (its buffers) | 8680 reserved |

| Part of the pass | ms | kernel runs |
|---|---:|---:|
| the timestep's modulations, text and image into tokens | 0.65 | 6 |
| 5 two-stream blocks | 33.55 | 75 |
| 20 single-stream blocks | 128.54 | 120 |
| the last norm and layer | 0.13 | 2 |

- The pass takes 74 % of PyTorch's time (1.35 times as fast), and is as close to the f32 pass as PyTorch's bf16
  is. The two bf16 results are as far from each other (0.0154) as each is from f32.
- Beside the weights, the whole pass writes ten buffers of the tokens' size (283 MB) whatever the number of
  blocks: 42 % of what PyTorch allocates at its peak.
- Every attention's scores stay under 67.7 by the model's learnt scales, so the softmax keeps no largest score.
- Not fast yet: making the buffers and compiling the kernels took 14.2 s, and copying the weights to the card
  11.3 s. PyTorch's loading was not timed. (Both since done: the section above.)

**One block on the model's weights.** `scripts/reference/klein_block.py` runs single-stream block N in PyTorch
(bf16, and in doubles rounded nowhere); `klein_block <weights> <reference> --block N` compares:

| Block, tokens | result rms | diffuse-rs against doubles | PyTorch bf16 against doubles | ms settled |
|---|---:|---:|---:|---:|
| 0, 1024 | 1.551 | 0.0038 (worst 0.070) | 0.0071 (worst 0.162) | 1.54 |
| 13, 4608 | 1.473 | 0.0035 (worst 0.044) | 0.0062 (worst 0.097) | 6.52 |

A block is twice as close to the unrounded block as PyTorch's: its kernels round to bf16 in fewer places.

**The block with its gate.** The model's block ends with `input + gate * result`, the gate one of the timestep's
three modulations; the benchmark's block lacked it until today. The second layer's product now ends with it
(`Gemm::plus`). `block_bench --reps 10 [--bounded]` and `scripts/reference/torch_block.py`, random weights,
4608 tokens:

| | diffuse-rs | PyTorch 2.10 |
|---|---:|---:|
| The block, settled, ms | 6.55 (bounded scores: 6.50) | 8.40 |
| second layer, gate and sum, ms | 1.67 | 1.33 + 0.09 |

With `--tokens 256` against the CPU in doubles: error 0.0008 (worst 0.016) of results of rms 1.74. The split of
a block by kernel is taken from runs cut short after each kernel, which the driver's transient (below) sometimes
spoils: one run in three gave a kernel a negative time. To be replaced by each kernel timed alone.

## 17 December 2026 (the activation and the sum inside the products: 41 % of PyTorch's memory)

The same machine, driver and day as the section below. The block's first layer is now two products: one for the
queries, keys and values (9216 outputs), and one for the MLP that holds a pair of tiles of sums, the two halves
of a gated pair 9216 rows apart in the weights, and writes `silu(first) * second` straight into the second
layer's input. The second layer's sums start from the block's input instead of 0. Six kernels instead of seven;
the first layer's 170 MB of MLP halves and the second layer's own result are never written.
`block_bench --reps 10 [--bounded]`, three runs:

| | diffuse-rs | PyTorch 2.10 |
|---|---:|---:|
| **The block, settled, ms** | **6.53; 6.60** (bounded scores: **6.53**) | **8.39** |
| The block, fresh, ms | 5.91; 5.99 | 7.76 |
| Written by the block, MB | 243 | 594 at its peak |
| Held from the card in all, MB | 506 | 1136 reserved |

| ms, settled | any scores | scores bounded |
|---|---:|---:|
| norm, shift and scale | 0.04; 0.03 | 0.04 |
| first layer: queries, keys, values (261 GFLOP) | 1.13; 1.15 | 1.14 |
| queries and keys, norm and RoPE | 0.10 | 0.10 |
| attention | 1.29; 1.30 | 1.22 |
| first layer: the MLP, gated (522 GFLOP) | 2.33 | 2.35 |
| second layer, plus the input (348 GFLOP) | 1.68; 1.73 | 1.71 |

- The block takes 78 to 79 % of PyTorch's time (1.27 to 1.28 times as fast) and writes 41 % of the memory.
- The products run at 224 to 228 TFLOPS for the first layer, the activation included, and 205 for the second,
  against PyTorch's 275. The second runs slower in the block than alone (1.54 ms).
- With `--tokens 256` against the CPU in doubles: error 0.0014 (worst 0.016) of results of rms 1.87 when the CPU
  rounds to bf16 where these kernels do, and 0.0051 when it rounds as often as the reference implementation
  (the MLP's two halves and the second layer's result as well). The kernels round less often, so they are the
  closer of the two to the unrounded block.

## 17 December 2026 (the weights in panels: a block in four fifths of PyTorch's time)

RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB), driver 621.61, Windows, the GPU otherwise idle (checked
before every run), settled unless said. PyTorch 2.10.0+cu130 in the same session.

A block of results of a product reads its rows of the input and its rows of the weights whole. Computed row
after row of blocks, as before, the first layer of FLUX.2 Klein read all 170 MB of its weights from memory once
for each of its 36 blocks of rows: the cache holds the 28 MB of input but not the weights. Computed in panels of
a few blocks of outputs down all the rows, the panel's weights stay cached and the input is read 27 times
instead. `gemm_bench --m 4608 --n 27648 --k 3072 --only bf16 --tile 128,128,128,64 --panel 0,1,2,4,8,16,32,64`
(results in floats; 783 GFLOP):

| Blocks of outputs a panel (weights a panel) | ms settled | TFLOPS | ms fresh |
|---|---:|---:|---:|
| the whole width (170 MB) | 4.752 | 165 | 3.623 |
| 1 (0.8 MB) | 3.383 | 231 | 3.008 |
| 2 | 3.385 | 231 | 3.001 |
| 4 | 3.376 | 232 | 3.006 |
| 8 (6 MB) | 3.379 | 232 | 3.013 |
| 16 (12.6 MB) | 3.491 | 224 | 3.113 |
| 32 | 3.543 | 221 | 3.143 |
| 64 (50 MB) | 4.005 | 195 | 3.578 |

- Fresh, the product now runs at 261 TFLOPS, the rate PyTorch's ran at fresh on the first day (262).
- Written as bf16 the same product takes the same time (3.35 ms, fresh 3.03): the 16-bit store costs nothing.
- At 16896 tokens (a 2048 x 2048 image; 2870 GFLOP): 17.37 ms with the whole width (165 TFLOPS), 12.80 in
  panels of 8 (224), although the input (104 MB) no longer fits the cache. Bands of rows on top of the panels
  were slower (13.64), and are not kept.
- The second layer (12288 numbers a row, 3072 outputs: 113 MB of input, 75 MB of weights) is not helped: 1.543
  ms with the whole width, 1.60 to 1.62 in panels of 1 to 8. Panels halve its reading only.
- `Gemm::cached` chooses: panels of 6 MB of weights where the weights do not stay cached and panels cut the
  reading to a quarter or less. It picks 8 for the first layer and none for the second and for the 3072 x 3072
  product.
- Other tiles with panels, on the first layer: 256 threads on 128 x 128 x 64, 3.55 ms; 128 on 128 x 128 x 32,
  3.53; 128 on 1 x 2 of 128 x 64 x 64, 3.45; 256 on 256 x 128 x 32, 3.45; 256 on 128 x 256 x 32, 3.48. The tile
  of 128 x 128 x 64 on 128 threads stays the best.

The whole block (`block_bench --reps 10 [--bounded]`, three runs; PyTorch's as in the section of the same day
below, run between them):

| ms | diffuse-rs, any scores | diffuse-rs, scores bounded | PyTorch |
|---|---:|---:|---:|
| **The block, settled** | **6.63; 6.72** | **6.60** | **8.39** |
| The block, fresh | 6.03; 6.11 | 6.00 | 7.76 |
| norm, shift and scale | 0.03 | 0.03 | 0.18 |
| first layer, 3072 to 27648 | 3.35; 3.40 | 3.39 | 2.84 |
| queries and keys, norm and RoPE | 0.11; 0.09 | 0.11 | 1.36 |
| attention | 1.15; 1.43 | 1.39 | 2.51 |
| gated activation (PyTorch: and joining it to the attention's result) | 0.38; 0.11 | 0.06 | 0.47 |
| second layer, 12288 to 3072 | 1.69; 1.73 | 1.72 | 1.35 |
| sum with the input | 0.00 | 0.00 | 0.06 |

- The block takes 79 to 80 % of PyTorch's time settled (1.25 to 1.27 times as fast), 77 to 79 % fresh.
- The products are still where it loses: 5.1 ms against 4.2. PyTorch's run at 275 TFLOPS settled, these at 205
  to 235.
- The split by kernel is the least of five runs of each chain, and wanders by a few tenths between the
  attention and its neighbours from run to run; the block's own time does not.
- With `--tokens 256` the chain still matches the CPU: error 0.0013 (worst 0.016) of results of rms 1.87.

Memory of the card, the same block:

| MB | diffuse-rs | PyTorch |
|---|---:|---:|
| Weights and input | 263 | 276 |
| Written by the block (PyTorch: the most it holds above its weights and input) | 432 | 594 |
| Held from the card in all (PyTorch: reserved by its allocator) | 695 | 1136 |

- diffuse-rs's figure is the sum of its buffers: the normed input, the first layer's result (255 MB), the second
  layer's input, its result, the block's result. Neither figure counts what the driver holds for a process.

## 17 December 2026 (driver 621.61 against 595.79)

The same machine, the same day, the same script before and after its driver was changed from 595.79 to NVIDIA's
Vulkan developer beta 621.61 (of 11 December 2026; the notes of its branch say "Improve cooperative matrix
performance and correctness"). Each benchmark alone, the GPU checked free before it, settled unless said; several
numbers in a cell are several runs.

| ms | 595.79 | 621.61 |
|---|---:|---:|
| The block, any scores (`block_bench --reps 10`) | 7.81; 8.06 | 7.88; 8.08; 7.90; 8.16 |
| The block, scores bounded (`--bounded`) | 7.67 | 7.91; 7.99; 7.69 |
| The block, fresh | 6.27 to 6.56 | 6.65 to 6.78 |
| PyTorch 2.10.0+cu130, the same block, settled | 8.40 | 8.30 |
| The first layer in the block | 4.49; 4.64; 4.70 | 4.73 to 4.95; 4.56 |
| The second layer in the block | 1.55 to 1.60 | 1.47 to 1.69; 1.02 once |
| Attention alone, any scores (`attn_bench --tile 256,128,64 --narrow 32`) | 2.129 | 1.085 |
| Attention alone, scores bounded | 1.085 | 1.023 |
| The product 4096 x 3072 x 3072 (`gemm_bench --only bf16 --tile 128,128,128,64`) | 0.329 (235 TFLOPS) | 0.345 (224 TFLOPS) |
| norm, shift and scale (`rows_check --reps 50`) | 0.036 | 0.029 |
| gated activation | 0.172 | 0.164 |
| queries and keys, norm and RoPE | 0.070 | 0.066 |

- Every result is as right as before: the same errors against the CPU, to the last digit shown.
- The new driver does not multiply faster. The block is where it was, and so is its weak point, the first
  layer's product.
- Against PyTorch on the same driver the block is 2 to 7 % faster settled (7.69 to 8.16 ms against 8.30), run
  to run: the lead is small and the runs' spread is as wide as the lead.
- Attention with any scores now runs at the speed of the bounded kind (240 TFLOPS). On 595.79 it had taken 1.28
  to 2.13 ms from one run to the next, never explained; that spread is gone.
- The first two blocks run after the install took 26.5 and 18.9 ms fresh (the driver filling its caches); the
  times above are from the runs after.
- New and not understood on 621.61: the chain that stops after the queries' and keys' kernel (norm, first layer,
  that kernel) takes 66 ms longer than the same chain followed by the attention, in every run. The block is not
  affected, but its split by kernel, taken as differences between chains, is unusable for those two rows.
- Not understood on either driver: the first layer's product alone, timed after the slow subgroup tilings of the
  same `gemm_bench` run, took 8.4 ms (595.79) and 9.7 ms (621.61), against 3.45 ms fresh on its own the day
  before and 4.5 to 4.9 ms settled inside the block.
- The bound on a tile is tighter than first written. A sweep of the workgroup tiles on the first layer's product
  lost the device at 256 threads on 256 x 256 (which had run 12 ms on the smaller product, 36 times the best).
  With 256 sums a thread every tile ran 7 to 35 times slower than the best; 64 threads with more than 256 bytes
  of staged operands each ran 3 to 34 times slower. A tile fits when a thread's share is at most 128 sums and
  256 bytes of staged operands; `gemm_bench` now sweeps only those.

## 17 December 2026 (a whole block of FLUX.2 Klein)

RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB), driver 595.79, Windows, the GPU otherwise idle
(checked before every run). The single-stream block of FLUX.2 Klein 4B with random weights, 4608 tokens of 3072
(a 1024 x 1024 image with its 512 text tokens), bf16, 1392 GFLOP of products: the norm with the timestep's
shift and scale, the first layer (3072 to 27648), queries and keys normed and turned (RoPE), attention, the
gated activation, the second layer (12288 to 3072), the sum with the input. Seven kernels in one submission:
`cargo run --release -p diffuse-vk --example block_bench -- --reps 10 [--bounded]`. With `--tokens 256` the
same chain is compared with the block computed on the CPU in doubles: error 0.0013 (worst 0.016) of results of
rms 1.87, the rounding to bf16, with either softmax.

The reference: PyTorch 2.10.0+cu130, the block written from the published model (`layer_norm`, `linear`, the
norms and RoPE in floats, `scaled_dot_product_attention`, `silu`), the same sizes, timed the same way; its
kernels are timed inside the settled block, the device waited for after each.

| ms | diffuse-rs, any scores | diffuse-rs, scores bounded | PyTorch |
|---|---:|---:|---:|
| **The block, settled** | **7.79** | **7.66** | **8.40** |
| The block, fresh | 6.46 | 6.28 | 7.78 |
| norm, shift and scale | 0.04 | 0.05 | 0.16 |
| first layer, 3072 to 27648 | 4.50 | 4.62 | 2.85 |
| queries and keys, norm and RoPE | 0.10 | 0.13 | 1.33 |
| attention | 1.50 | 1.23 | 2.53 |
| gated activation (PyTorch: and joining it to the attention's result) | 0.22 | 0.21 | 0.47 |
| second layer, 12288 to 3072 | 1.56 | 1.58 | 1.36 |
| sum with the input | 0.03 | 0.05 | 0.06 |

- The block is 8 to 10 % faster than PyTorch settled, 20 to 24 % fresh. That is the first measure of a real
  block and it is a small lead, not a revolution yet.
- The kernels between the products are 2 to 13 times as fast (0.4 ms in all against 2.0), and attention 1.7 to
  2 times. They write
  each number once, where it is next read: queries, keys and values are read by the attention from the first
  layer's rows, and its result is written into the second layer's input.
- The products are where it loses: 6.1 ms against 4.2. Settled, PyTorch's run at 275 TFLOPS and these at 175
  to 225; fresh, the gap was 10 % (the first section below). This is now most of the block's time and the first
  thing to win back.

The product of the first layer alone (4608 x 3072 times 27648 outputs, 783 GFLOP, results in floats, fresh,
`gemm_bench --m 4608 --n 27648 --k 3072 --reps 20 --workgroup --only bf16 --tile ...`):

| Threads: tiles a workgroup, of rows x outputs x depth | ms | TFLOPS |
|---|---:|---:|
| 128: one of 128 x 128 x 64 | 3.45 | 227 |
| 128: 1 x 2 of 128 x 64 x 64 | 3.38 | 231 |
| 128: 2 x 2 of 64 x 64 x 64 | 3.66 | 214 |
| 256: 1 x 4 of 128 x 64 x 64 | 3.97 | 197 |
| 128: one of 128 x 64 x 64 | 4.78 | 164 |
| 256: one of 128 x 128 x 64 | 4.98 | 157 |
| 128: one of 128 x 128 x 32 | 5.50 | 142 |
| 128: one of 64 x 128 x 64 | 5.59 | 140 |
| 256: 2 x 2 of 128 x 64 x 64 | 5.50 | 142 |
| 256: 2 x 1 of 128 x 128 x 64 | 6.08 | 129 |
| 256: 1 x 2 of 128 x 128 x 64 | 8.56 | 92 |
| 128: 1 x 2 of 128 x 128 x 64 | 25.7 | 30 |
| 256: 2 x 2 of 128 x 128 x 64 | 34.5 | 23 |

- Several tiles in a workgroup, sharing their loads, win nothing: what bounds a workgroup is the sums its
  threads hold in all (128 floats a thread at 128 threads), however they are cut.
- Written as bf16 instead of floats (as the block does) the same product took 4.2 to 4.4 ms alone, and 4.5 to
  4.6 settled in the block.
- The second layer alone (12288 deep, 3072 outputs, fresh): 1.375 ms, 253 TFLOPS.

The kernels between the products alone (`--example rows_check -- --reps 50`, 4608 tokens, each checked against
the CPU on 48 rows or 400 heads; errors of 0.17 % of the results' size, the rounding to bf16):

| | ms | GB/s read and written |
|---|---:|---:|
| norm, shift and scale (3072 a token) | 0.037 | 1512 |
| gated activation (18432 to 9216 a token) | 0.171 | 1486 |
| queries and keys, norm and RoPE (in place, 6144 a token) | 0.073 | 1557 |

## 17 December 2026 (attention in one kernel)

RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB), driver 595.79, Windows, the GPU otherwise idle
(checked before every run). One attention of the size of FLUX.2 Klein's at 1024 x 1024: 24 heads, 4608 tokens
(4096 of image, 512 of text) of 128 numbers, queries, keys and values given, 260.9 GFLOP (two products of
tokens x tokens x 128 a head). Random numbers in -1 to 1 and a scale of `4 / sqrt(128)`, which gives weights as
uneven as a model's. `cargo run --release -p diffuse-vk --example attn_bench -- --reps 100 --tile 256,128,64
--narrow 32 [--bounded] [--elem f16]`: 100 attentions in one submission; 48 rows of the result (6144 numbers)
compared with a softmax made on the CPU in doubles.

The reference: PyTorch 2.10.0+cu130, the same sizes and scale, best of 5 runs of 20, taken minutes apart.

| | ms an attention | TFLOPS | Error (rms; worst) of results of rms 0.0195 |
|---|---:|---:|---|
| PyTorch `scaled_dot_product_attention`, bf16; half | 2.183; 2.221 | 119.5; 117.5 | |
| PyTorch product, `softmax`, product, bf16; half | 4.672; 4.694 | 55.9; 55.6 | |
| diffuse-rs, bf16, scores bounded | 1.113; 1.110 | 234.4; 235.0 | 0.00005; 0.00024 |
| diffuse-rs, half, scores bounded | 1.117 | 233.5 | 0.00001; 0.00003 |
| diffuse-rs, bf16, any scores | 1.282; 1.297 | 203.5; 201.2 | 0.00004; 0.00032 |
| diffuse-rs, bf16, any scores, the usual scale (`--sharp 1`) | 1.484 | 175.8 | 0.00002; 0.0001 (of 0.009) |
| diffuse-rs, half, any scores | 2.044 | 127.7 | 0.00001; 0.00004 |

- With bounded scores the kernel runs at the speed of the bare product (235 TFLOPS against 237): the softmax
  costs nothing measurable, and an attention takes half of PyTorch's time (1.97 times as fast).
- "Scores bounded" is exact, not an approximation: when the model norms its queries and keys, as the current
  image models do, `|score| <= scale x |q| x |k|` is known when the weights load, and under 70 the softmax needs
  no largest score (`exp` of a score and the sums fit a float). Here the bound is 45.
- For any scores (a running largest score, and what was summed rescaled when it grows) it is 1.5 to 1.7 times as
  fast as PyTorch in bf16. Its time moved between runs of the same kernel (1.28 to 1.48 ms; 1.47 on a run of 5),
  and in halves it was no faster than PyTorch (2.04 ms): not understood yet.
- The errors are the rounding of the result to 16 bits (a bf16 holds 8 bits of mantissa).

What the kernel may hold (each tiling tried alone, 5 attentions; `threads: queries x keys` a block):

| Tiling | Per-query numbers held in | ms, scores bounded | ms, any scores |
|---|---|---:|---:|
| 256: 128 x 64 | 32 columns | 1.111 | 1.468 |
| 256: 128 x 32 | 32 | 1.122 | |
| 256: 128 x 64 | 64 | 1.361 | |
| 256: 64 x 64 | 32 | 1.589 | |
| 256: 128 x 128 | 32 | 11.671 | |
| 128: 64 x 64 | 32 | 1.257 | 1.570 |
| 128: 64 x 64 | 16 | | 2.063 |
| 128: 64 x 64 | 64 (as many as the scores) | 1.322 | 5.386 |
| 128: 64 x 32 | 32 | 1.220 | |
| 128: 32 x 64 | 32 | 1.644 | |
| 128: 128 x 64 | 32 | 28.982 | 13.911 |
| 128: 64 x 128 | 32 | 17.717 | |
| 128: 128 x 128 | 32 | 5.024 | |
| 64: 64 x 64 | 32 | 20.620 | |

- The bound is the same as the product's: a thread's share of each matrix of sums. Half a query's 128 sums a
  thread (64 numbers) and a quarter of a block of scores (32) run at full speed; twice either falls off the
  cliff (5 to 29 ms). Nothing was lost or wrong past the bound, only slow.
- The largest score and the weights' sum are one number a query, held as a matrix whose rows repeat it. Held as
  wide as the scores they cost 3.4 times the time (5.39 ms against 1.57); 32 columns is the best, 16 is slower.
- Reading the queries again at every block of keys (`--reload`) instead of holding them: slower with narrow
  per-query matrices (1.35 against 1.11 ms).

## 16 December 2026 (the matrix product on the tensor cores)

RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB), driver 595.79, Windows, the GPU otherwise idle.
One product of the size of a transformer layer's: `A` 4096 x 3072 (tokens x width) times `W` 3072 x 3072
(outputs x width, as the weight files hold it), 77.3 GFLOP. `cargo run --release -p diffuse-vk --example
gemm_bench -- --reps 200 --workgroup --only <kind> --tile <threads,rows,cols,depth>`: 200 products in one
submission, timed by the machine's clock around the submission; 400 results of each run compared with sums
made on the CPU in doubles (the four corners and 396 places at random).

The reference: PyTorch 2.10.0+cu130 (CUDA 13.0), an installation already on the machine, the same sizes, best
of 5 runs of 200 products.

| | ms a product | TFLOPS |
|---|---:|---:|
| PyTorch `linear`, half | 0.299 | 258.6 |
| PyTorch `linear`, bf16 | 0.295 | 262.1 |
| PyTorch `a @ w.t()`, half; bf16 | 0.328; 0.322 | 235.9; 239.8 |
| PyTorch `linear`, float; float with TF32 | 1.778; 0.647 | 43.5; 119.4 |

diffuse-rs, the best tiling of each kind (two runs each):

| Numbers (A x W, sums) | Tiling | ms a product | TFLOPS | Error (rms; worst) of results of rms 18 (10 for 8-bit) |
|---|---|---:|---:|---|
| bf16 x bf16, float | workgroup of 128, tile 128 x 128, 64 deep | 0.326 | 237.5; 236.1 | 0.0001; 0.0002 |
| half x half, float | the same | 0.335 | 230.6; 230.4 | 0.0001; 0.0002 |
| half x half, half | workgroup of 128, tile 128 x 128, 32 deep | 0.320 | 241.2; 238.8 | 0.038; 0.28 |
| 8-bit x 8-bit, half | workgroup of 128, tile 128 x 128, 64 deep | 0.170 | 454.9; 461.9 | 0.016; 0.07 |
| 8-bit x 8-bit, float | workgroup of 128, tile 128 x 128, 128 deep | 0.177 | 437.7; 437.9 | 0; 0 |

- At equal precision (bf16, sums in floats) the product is at 90 % of PyTorch's `linear`. PyTorch's is at
  the card's limit for 16-bit numbers; what is left is in how the driver stages the loads.
- 8-bit floats (4 bits of exponent, 3 of mantissa: the "fp8" of scaled 8-bit weight files) multiply 1.7 times
  as fast as PyTorch's bf16. Both operands must be 8-bit: the driver lists no product of halves by 8-bit
  numbers, so the activations are converted too. That changes the result and is an approximate mode.
- Sums kept in halves lose precision over a long row (an error of 0.2 % of the results' size here) for 4 %
  more speed in halves: not worth having. With 8-bit operands the half sums are 5 % faster.

What a kernel may hold, found by a sweep of 49 tilings a kind (`--workgroup`, 20 products each):

- By subgroup (32 threads, tiles of 16 x 16, what every GPU with cooperative matrices offers), the best is
  4 x 4 tiles with float sums (89 TFLOPS in bf16 and in halves; 136 in 8-bit) or 4 x 8 with half sums (135 in
  halves, 142 in 8-bit). One tile a subgroup: 35 (44 in 8-bit). With more tiles than the registers hold (32 of
  float sums, 64 of half sums in halves) the product falls to 6 to 8 TFLOPS, 37 in one case.
- By workgroup (NVIDIA's second extension: the driver cuts a tile of chosen sides into the units' own and
  stages the loads through shared memory), 128 threads and a tile of 128 x 128 is the best in every kind; 256
  threads on the same tile 7 % slower, 64 threads on 64 x 128 (in halves) 10 % slower.
- (Tightened on 17 December to 128 sums and 256 bytes of staged operands a thread: see the first section.)
  A tile fits when a thread's share of the sums is at most 256 numbers and the staged operands
  (`(rows + cols) x depth` numbers) at most 40 KB. Past either bound the kernels ran 10 to 30 times slower
  (9 TFLOPS), and the largest tried (64 threads, 256 x 256, 128 deep) lost the device. `gemm_bench` leaves
  those out.

What the driver lists on this card (`--example probe`): products of 16 x 16 tiles of halves (sums in halves or
floats), bf16 (floats), 8-bit floats of both layouts (halves or floats, 32 deep), 8-bit integers (32-bit sums,
32 deep); by workgroup of 32 to 256 threads with sides up to 1024; reductions, conversions between uses,
per-element functions, tensor addressing and block loads, all offered. One binding covers 4 GB at most.
