# A check of a song `diffuse music --keep <folder>` made with ACE Music V1 Flash ("ACE Music", https://acemusic.ai)
# against its makers' own pipeline (the code repository's `acemusic` package, the folder holding it given as `code`).
# Not part of the engine: it needs PyTorch, transformers (with Qwen3.5), safetensors, scipy and numpy.
#   python ace_song_check.py <ACE-Music-V1-Flash folder> <code folder> <kept folder> <song.wav> [packages folder]
# (The makers' condition names the lyrics' language with py3langid when the plan names none: the packages folder
# can hold it.)
# Each of the song's windows sampled again by the makers' DiT (`generate`, the same codes, condition, seed and the
# overlap the engine held), in bf16 (as they run it on a GPU) and in f32 (no TF32): the engine is right where it is
# off f32 by at most 1.5 times what bf16 is. Then the engine's windows decoded by their decoder (f16, as they run
# it, and f32) through their `Timeline`, against the engine's samples; then their `write_wav` master of the
# engine's samples against the engine's file, sample for sample.
import os, sys, math, wave, tempfile, torch, numpy as np
from pathlib import Path

os.environ["ACEMUSIC_ENCODER_BITS"] = "0"
os.environ["ACEMUSIC_COMPILE"] = "0"
folder, code, kept, wav_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
sys.path.insert(0, code)
if len(sys.argv) > 5:
    sys.path.insert(0, sys.argv[5])
from acemusic.backend.pytorch.dit import AceMusicFlashDiT
from acemusic.timeline import Timeline, SAMPLES_PER_FRAME

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

lines = dict(line.split(" ", 1) if " " in line else (line, "") for line in (kept / "song.txt").read_text(encoding="utf-8").splitlines())
seed = int(lines["seed"])
codes = [int(c) for c in lines["codes"].split()]
spans = [tuple(int(v) for v in w.split("-")) for w in lines["windows"].split()]
windows = [np.fromfile(kept / f"window{i}.f32", "<f4").reshape(-1, 128) for i in range(len(spans))]
number = lambda v: int(v) if v.isdigit() else v or None
condition = dict(
    caption=lines["caption"],
    lyrics=(kept / "lyrics.txt").read_text(encoding="utf-8"),
    duration_seconds=float(lines["duration"]),
    bpm=number(lines["bpm"]),
    timesignature=lines["timesignature"] or None,
    keyscale=lines["keyscale"] or None,
    vocal_language=lines["language"] or None,
)
print(f"{len(codes)} codes, windows {spans}, seed {seed}")


def off(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2))), float(np.sqrt(np.mean(b**2)))


right = True
# The DiT, window by window, each given the overlap the engine held.
dit = AceMusicFlashDiT(folder / "dit", "cuda")
song = np.zeros((0, 128), np.float32)
made = {}
for kind in ("bf16", "f32"):
    if kind == "f32":
        dit.model.float()
        for embed, tower in dit.encoders.values():
            embed.float()
            tower.float()
        for cache in dit.text_cache.values():
            cache.clear()
    made[kind] = []
    # The song's latents as the engine had stitched them before each window.
    stitched = np.zeros((0, 128), np.float32)
    for (start, end), ours in zip(spans, windows):
        reference = stitched[start:]
        with torch.inference_mode():
            result, _ = dit.generate(codes[start:end], condition, reference, seed=seed, redo=min(len(reference), 16), steps=16)
        made[kind].append(result.float().cpu().numpy())
        stitched = np.concatenate([stitched[:start], ours])
for i, ours in enumerate(windows):
    error, rms = off(ours, made["f32"][i])
    reference, _ = off(made["bf16"][i], made["f32"][i])
    good = error <= 1.5 * reference
    right &= good
    print(f"window {spans[i]}: rms {rms:.4f}; diffuse-rs off f32 by {error:.5f}, PyTorch bf16 by {reference:.5f}: {'right' if good else 'WRONG'}")
del dit
torch.cuda.empty_cache()

# The decoder through the timeline, on the engine's windows.
from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

ours = np.fromfile(kept / "song.f32", "<f4").reshape(-1, 2)
streamed = {}
for kind, half in (("f16", "1"), ("f32", "0")):
    os.environ["ACEMUSIC_DECODER_HALF"] = half
    decoder = AceMusicFlashAudioDecoder(folder / "decoder", "cuda")
    timeline = Timeline(16, fixed_window=True)
    pieces = []
    for (start, end), latent in zip(spans, windows):
        window = timeline.next_window(len(codes), True)
        assert (window.start, window.end) == (start, end), f"the makers' window is {window}"
        first = timeline.committed - start * SAMPLES_PER_FRAME
        pcm = decoder.decode(latent, start_sample=first).float().cpu().numpy()
        _, piece = timeline.accept(window, latent, pcm, pcm_start=first, codec_tail=0)
        pieces.append(piece)
    _, rest = timeline.finish()
    streamed[kind] = np.concatenate(pieces + [rest])
    del decoder
    torch.cuda.empty_cache()
assert len(streamed["f32"]) == len(ours), f"{len(ours)} samples, the makers' {len(streamed['f32'])}"
error, rms = off(ours, streamed["f32"])
reference, _ = off(streamed["f16"], streamed["f32"])
good = error <= 1.5 * reference
right &= good
print(f"the samples: rms {rms:.4f}; diffuse-rs off f32 by {error:.6f} ({20 * math.log10(rms / error):.1f} dB), PyTorch f16 by {reference:.6f}: {'right' if good else 'WRONG'}")

# The master, on the engine's samples.
from acemusic.audio_output import write_wav

with tempfile.TemporaryDirectory() as temp:
    theirs_path = Path(temp) / "master.wav"
    gain = write_wav(ours, theirs_path)
    read = lambda p: np.frombuffer(wave.open(str(p)).readframes(1 << 31), np.uint8).reshape(-1, 3)
    to_int = lambda b: (b[:, 0].astype(np.int32) | b[:, 1].astype(np.int32) << 8 | b[:, 2].astype(np.int32) << 16) << 8 >> 8
    theirs, mine = to_int(read(theirs_path)), to_int(read(wav_path))
assert theirs.shape == mine.shape, f"{mine.shape} samples, the makers' {theirs.shape}"
worst = int(np.abs(theirs - mine).max())
good = worst <= 2
right &= good
print(f"the master: a gain of {20 * math.log10(gain):.3f} dB; {np.mean(theirs != mine) * 100:.3f} % of samples differ, by {worst} in 2^23 at most: {'right' if good else 'WRONG'}")
print("right" if right else "WRONG")
