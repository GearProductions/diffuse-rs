# A reference for ACE Music V1 Flash's DiT (ACE-Music/ACE-Music-V1-Flash, `dit/`) from its makers' own code (the
# code repository's `acemusic` package, the folder holding it given as `code`): `AceMusicFlashDiT` as their audio
# worker builds it. Not part of the engine: it needs PyTorch, transformers (with Qwen3.5) and safetensors.
#   python ace_dit_ref.py <dit folder> <code folder> <out.safetensors> [frames] [seed]
# A fixed condition (caption, metadata, lyrics) and random music tokens for `frames` frames (seeded). Kept, in bf16
# (as the makers run it on a GPU) and in f32 (no TF32): the condition's token ids; the two text encoders' states;
# one pass of the DiT at t = 0.6 on a random state; a whole window sampled as `generate` samples it (the default
# midpoint sampler, 16 intervals, 32 passes, the window's noise from the seed). Then the bf16 pass and the window
# timed settled.
import os, sys, time, math, torch, numpy as np
from pathlib import Path
from safetensors.torch import save_file

# The encoders as the file has them (the makers quantize them to 4 bits when bitsandbytes is installed), and the
# network as it is (no TorchInductor, their default for the DiT).
os.environ["ACEMUSIC_ENCODER_BITS"] = "0"
os.environ["ACEMUSIC_COMPILE"] = "0"
folder, code, out_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
frames = int(sys.argv[4]) if len(sys.argv) > 4 else 768
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 5
sys.path.insert(0, code)
from acemusic.backend.pytorch.dit import AceMusicFlashDiT
from acemusic.backend.pytorch.dit_noise import seeded_noise
from acemusic.lm.conditions import Condition, format_condition

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
condition = dict(
    caption="An upbeat synth-pop song with bright female vocals, punchy drums and a warm analog bass line.",
    lyrics="[verse]\nCity lights are calling out my name\nEvery corner hums a different flame\n\n[chorus]\nWe run, we run into the night\nHolding on, holding on so tight",
    duration_seconds=30,
    bpm=120,
    timesignature="4",
    keyscale="C major",
    vocal_language="en",
)

dit = AceMusicFlashDiT(folder, "cuda")
print(f"the GDN runs on {dit.gdn_backend}, its convolution on {dit.conv_backend}")
texts = format_condition(Condition(**condition))
ids = [dit.tokenizer(t, add_special_tokens=False, truncation=True, max_length=n).input_ids for t, n in zip(texts, (512, 2048))]
g = torch.Generator().manual_seed(seed)
tokens = torch.randint(0, 32768, (frames,), generator=g)
value = torch.randn(frames, 128, generator=g)
when = 0.6
noise = seeded_noise(768, seed)[:frames]


@torch.inference_mode()
def one_pass(prompt, lyric):
    # `generate`'s velocity at one time, on a window of `frames` frames, none of them locked.
    device = dit.device
    source = dit.silence.repeat(math.ceil(frames / len(dit.silence)), 1)[:frames]
    mask = torch.ones(frames, dtype=torch.long, device=device)
    return dit.model(value.to(device), source, mask, tokens.to(device), torch.tensor([when], device=device), prompt, lyric).float()


@torch.inference_mode()
def window():
    result, _ = dit.generate(tokens.tolist(), condition, np.zeros((0, 128), np.float32), seed=seed, steps=16)
    return result.float()


def settled(f, seconds=2.0):
    # Runs for `seconds`, then the median of 5.
    torch.cuda.synchronize()
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        f()
        torch.cuda.synchronize()
    times = []
    for _ in range(5):
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return sorted(times)[2] * 1e3


out = {"ids.prompt": torch.tensor(ids[0]), "ids.lyric": torch.tensor(ids[1]), "tokens": tokens, "value": value, "noise": noise}
results = {}
for kind in ("bf16", "f32"):
    if kind == "f32":
        dit.model.float()
        for embed, tower in dit.encoders.values():
            embed.float()
            tower.float()
        for cache in dit.text_cache.values():
            cache.clear()
    with torch.inference_mode():
        (prompt, lyric), _ = dit._conditions(condition)
    passed = one_pass(prompt, lyric)
    sampled = window()
    results[kind] = (prompt.float(), lyric.float(), passed, sampled)
    out.update({f"prompt.{kind}": prompt[0].float().cpu(), f"lyric.{kind}": lyric[0].float().cpu(),
                f"pass.{kind}": passed.cpu(), f"window.{kind}": sampled.cpu()})
    if kind == "bf16":
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            pass_ms = settled(lambda: one_pass(prompt, lyric))
        window_ms = settled(window, 0.0)
        print(f"bf16: a pass {pass_ms:.1f} ms settled; a window of 32 passes {window_ms:.0f} ms; "
              f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB at most")
save_file({k: v.contiguous() for k, v in out.items()}, out_path)


def off(a, b):
    return (a - b).pow(2).mean().sqrt().item(), b.pow(2).mean().sqrt().item()


names = ("prompt states", "lyric states", "the pass", "the window")
for name, a, b in zip(names, results["bf16"], results["f32"]):
    error, rms = off(a, b)
    print(f"{name}: rms {rms:.4f}, bf16 off f32 by {error:.5f}")
print(f"{len(ids[0])} prompt tokens, {len(ids[1])} lyric tokens, {frames} frames")
