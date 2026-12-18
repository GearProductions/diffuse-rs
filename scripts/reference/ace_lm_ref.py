# A reference for ACE Music V1 Flash's language model (ACE-Music/ACE-Music-V1-Flash, `lm/`) from its makers' own
# code (the code repository's `acemusic` package, the folder holding it given as `code`): their portable runtime
# (`AceMusicFlashTransformersLM`, the looped Qwen3.5 on stock Transformers, the one that runs on Windows). Not part
# of the engine: it needs PyTorch, transformers (with Qwen3.5) and safetensors.
#   python ace_lm_ref.py <lm folder> <code folder> <out.safetensors> [music tokens] [seed]
# A fixed request (caption, lyrics, 120 bpm, 30 s, no score). Its plan sampled as their stages sample it (the tempo
# written first, their default sampling), then `music` music tokens after it. Kept: the token ids of each stage's
# prefix and output; the logits of the sequence (the music stage's prefix and its tokens) taken whole, teacher
# forced, at the last place of the prefix and every 16th place after, in bf16 (as they run it) and in f32 (no
# TF32); the loop's starting table's first rows. Then their decoding timed: the plan stage, the music stage.
import os, sys, time, json, torch
from pathlib import Path
from safetensors.torch import save_file

folder, code, out_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
music = int(sys.argv[4]) if len(sys.argv) > 4 else 256
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 5
sys.path.insert(0, code)
from acemusic.backend.pytorch.lm_transformers import AceMusicFlashTransformersLM, load_looped_model
from acemusic.lm import contract
from acemusic.options import SAMPLING_DEFAULTS

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
caption = "An upbeat synth-pop song with bright female vocals, punchy drums and a warm analog bass line."
lyrics = "[verse]\nCity lights are calling out my name\nEvery corner hums a different flame\n\n[chorus]\nWe run, we run into the night\nHolding on, holding on so tight"

lm = AceMusicFlashTransformersLM(folder, device="cuda", dtype="bfloat16")
lm.sampling = SAMPLING_DEFAULTS
user = contract.prepare_user_prompt(caption, lyrics)
chat = contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false")
never = Path(out_path + ".never")


def run(stage, prefix, ids, limit, seed):
    state = {"stage": stage, "prefix": prefix, "ids": list(ids), "music_tokens": []}
    torch.cuda.synchronize()
    start = time.perf_counter()
    stop = lm.sample(state, seed=seed, limit=limit, cancel=never, emit=lambda *a, **k: None)
    torch.cuda.synchronize()
    return state, stop, time.perf_counter() - start


plan_prefix = lm.encode(chat)
plan_start = lm.encode("<think>\nbpm: 120\n")
plan, stop, plan_s = run("plan", plan_prefix, plan_start, 1024, seed)
plan_text, complete = contract.extract_cot(lm.decode(plan["ids"] + ([] if stop[1] != lm.think_id or plan["ids"][-1] == lm.think_id else [lm.think_id])))
print(f"the plan ({len(plan['ids']) - len(plan_start)} tokens sampled in {plan_s:.2f} s, complete {complete}):\n{plan_text}")
music_prefix = lm.encode(chat + plan_text + "\n\n")
sampled, stop, music_s = run("music", music_prefix, [], music, seed + 1)
ids = sampled["ids"]
# The decoding alone: one token's run (its prefill) taken off.
_, _, one_s = run("music", music_prefix, [], 1, seed + 1)
per_token = (music_s - one_s) / max(len(ids) - 1, 1)
print(f"{len(music_prefix)} prefix tokens; {len(ids)} music tokens in {music_s:.2f} s: the prefill and the first {one_s * 1e3:.0f} ms, then {per_token * 1e3:.1f} ms a token ({1 / per_token:.1f} a second)")

sequence = music_prefix + ids
places = [len(music_prefix) - 1] + list(range(len(music_prefix) - 1 + 16, len(sequence), 16))
table = lm.model.loop_injection.initial_state[: len(sequence) + 64].float().cpu()


def forced(model):
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([sequence], device="cuda"), use_cache=False).logits[0]
    return logits[places].float().cpu()


bf16 = forced(lm.model)
torch.cuda.synchronize()
start = time.perf_counter()
forced(lm.model)
torch.cuda.synchronize()
forced_s = time.perf_counter() - start
lm.close()
del lm
torch.cuda.empty_cache()
model, _ = load_looped_model(folder, device="cuda", dtype=torch.float32)
model.to("cuda")
f32 = forced(model)
error = (bf16 - f32).square().mean().sqrt().item()
print(f"the sequence's logits ({len(sequence)} tokens, {len(places)} places kept) of rms {f32.square().mean().sqrt():.4f}: bf16 off f32 by {error:.5f}; teacher forced in {forced_s * 1e3:.0f} ms")
out = {
    "ids.plan_prefix": torch.tensor(plan_prefix),
    "ids.plan": torch.tensor(plan["ids"]),
    "ids.music_prefix": torch.tensor(music_prefix),
    "ids.music": torch.tensor(ids),
    "places": torch.tensor(places),
    "logits.bf16": bf16.contiguous(),
    "logits.f32": f32.contiguous(),
    "table": table.to(torch.bfloat16).contiguous(),
}
meta = {"plan": plan_text, "plan_s": str(plan_s), "music_s": str(music_s), "one_s": str(one_s), "per_token_ms": str(per_token * 1e3), "forced_ms": str(forced_s * 1e3)}
save_file(out, out_path, metadata=meta)
print(json.dumps(meta))
