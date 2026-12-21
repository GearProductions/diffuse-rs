# The weights ComfyUI makes of a model and LoRAs, for `lora_check`: its own loader, name matching and merge, on the CPU.
#
#   python lora_ref.py <ComfyUI folder, or packages;ComfyUI> <model.safetensors | folder of shards> <lora.safetensors[:strength],...> <out.safetensors> [blocks]
#
# Written in f32 under the names of the model's own file; where ComfyUI keeps a layer's queries, keys and values as one
# and the file as three (Z-Image), each third is written apart. With a number of blocks, only the first so many of each
# kind are merged: ComfyUI counts a model's blocks in its file, and a large one is then read in seconds.
import faulthandler
import json
import os
import re
import sys
from pathlib import Path

comfy, model, loras, out = sys.argv[1:5]
blocks = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
sys.argv = [sys.argv[0], "--cpu", "--disable-dynamic-vram"]
for folder in reversed(comfy.split(";")):  # (its packages, if they are in a folder of their own, first)
    sys.path.insert(0, folder)
import torch

faulthandler.enable()
torch.set_num_threads(12)
from safetensors.torch import save_file
import comfy.lora
import comfy.sd


def load(path):
    # (Read tensor by tensor: the library maps the whole file, which Windows counts as memory in use.)
    types = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    kept = {}
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        for name, t in json.loads(f.read(size)).items():
            if name != "__metadata__" and all(int(n) < blocks for n in re.findall(r"(?:blocks|layers|refiner)[._](\d+)[._]", name)):
                (start, end), dtype = t["data_offsets"], types[t["dtype"]]
                f.seek(8 + size + start)
                kept[name] = torch.frombuffer(bytearray(f.read(end - start)), dtype=dtype).reshape(t["shape"])
    return kept


files = sorted(Path(model).glob("*.safetensors")) if Path(model).is_dir() else [Path(model)]
state = {}
for f in files:
    state.update(load(f))
names = set(state)
patcher = comfy.sd.load_diffusion_model_state_dict(dict(state), model_options={"dtype": torch.bfloat16})
kept = [patcher]  # (one let go of takes its weights with it)
for text in loras.split(","):
    path, _, strength = text.rpartition(":")
    path, strength = (path, float(strength)) if len(path) > 1 else (text, 1.0)
    patcher, _ = comfy.sd.load_lora_for_models(patcher, None, load(path), strength, 0)
    kept.append(patcher)
own = patcher.model.state_dict()
written = {}
renamed = [("all_final_layer.2-1.", "final_layer."), ("all_x_embedder.2-1.", "x_embedder.")]
for key, patches in patcher.patches.items():
    merged = comfy.lora.calculate_weight(patches, own[key].float(), key, intermediate_dtype=torch.float32)
    name = key.removeprefix("diffusion_model.")
    for theirs, ours in renamed:
        if name.startswith(ours) and name not in names:
            name = theirs + name.removeprefix(ours)
    if name in names:
        written[name] = merged
    elif name.endswith("attention.qkv.weight"):
        for part, third in zip("qkv", merged.chunk(3)):
            written[name.replace("qkv", f"to_{part}")] = third
    elif name.replace("attention.out", "attention.to_out.0") in names:
        written[name.replace("attention.out", "attention.to_out.0")] = merged
    else:
        raise SystemExit(f"{name} is not a name of the file's")
save_file({k: v.contiguous().clone() for k, v in written.items()}, out)
print(f"{len(written)} weights changed, written to {out}", flush=True)
os._exit(0)  # (its own hooks fail as Python ends)
