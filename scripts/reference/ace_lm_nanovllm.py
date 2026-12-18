# ACE Music V1 Flash's language model ("ACE Music", https://acemusic.ai) as its makers run it by default on a
# Windows or Linux PC with an NVIDIA card and no vLLM: `NanoVLLMRunner` (the code repository's
# `acemusic/backend/pytorch/nanovllm`: its own Triton kernels, a CUDA graph replayed for each token), with the linear
# layers packed to `bits` (4, their default; 8; or 16, the weights as they are). Not part of the engine: it needs
# PyTorch and Triton.
#   python ace_lm_nanovllm.py <lm folder> <code folder> <ace_lm_ref.safetensors> <bits> [out.safetensors]
# The music stage's prompt of the reference (`ace_lm_ref.py`) prefilled, then its music tokens fed one at a time
# (teacher forced), the logits over the music stage's vocabulary judged against the reference's f32 at its places;
# then the tokens fed again, timed: a token's step, its scores' head and the scores read back, as a sampler needs.
# Kept (with `out`): the logits over the music tokens at those places, for `ace_lm --theirs`.
import os, sys, time, torch
from pathlib import Path
from safetensors import safe_open

folder, code, ref_path, bits = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
os.environ["ACEMUSIC_NANOVLLM_BITS"] = bits
sys.path.insert(0, code)
from acemusic.backend.pytorch.nanovllm import NanoVLLMRunner

with safe_open(ref_path, framework="pt") as f:
    prefix = f.get_tensor("ids.music_prefix").tolist()
    music = f.get_tensor("ids.music").tolist()
    places = f.get_tensor("places").tolist()
    f32 = f.get_tensor("logits.f32")
END_OF_TEXT, IM_END, MUSIC, VOCAB = 248044, 248046, 248077, 280845
vocabulary = [END_OF_TEXT, IM_END] + list(range(MUSIC, VOCAB))
begun = time.perf_counter()
runner = NanoVLLMRunner(folder, device="cuda")
runner.set_vocabulary(vocabulary)
ready = time.perf_counter() - begun
print(f"nanovllm, linear layers at {runner.bits} bits, flash attention {runner.flash}: ready in {ready:.2f} s")


def run(timed):
    kept = []
    logits = runner.prefill(prefix)
    runner.capture()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i, token in enumerate(music):
        if len(prefix) - 1 + i in places:
            kept.append(logits.float().cpu())
        logits = runner.decode(token)
        if timed:
            logits.float().cpu()
    torch.cuda.synchronize()
    took = time.perf_counter() - start
    return kept, took


run(False)
kept, took = run(True)
per = took / len(music)
print(f"{len(music)} tokens fed one at a time: {per * 1e3:.2f} ms a token ({1 / per:.0f} a second), the scores read back each time")
# Against f32, over the music rows: the runner's columns from its third, the reference's (the whole vocabulary) from
# the first music id.
ours = torch.stack(kept)[:, 2:]
theirs = f32[: len(kept), MUSIC:]
error = (ours - theirs).square().mean().sqrt().item()
rms = theirs.square().mean().sqrt().item()
agree = (ours.argmax(1) == theirs.argmax(1)).sum().item()
if len(sys.argv) > 5:
    from safetensors.torch import save_file

    save_file({"logits": ours.contiguous()}, sys.argv[5], metadata={"bits": str(runner.bits)})
print(f"the logits at {len(kept)} places, of rms {rms:.4f}: off f32 by {error:.5f}; the likeliest token the same as f32's at {agree} of {len(kept)}")
