"""A reference for FLUX 3 Image Klein from its makers' own code (black-forest-labs/flux-3-image-klein, `src/flux3`: the
folder that holds the `flux3` package is named by FLUX3_CODE) and ComfyUI's text encoder (a checkout named by COMFY).
Writes inputs and results to a safetensors file for the flux3_check example to compare with. Not part of the engine: it
needs PyTorch, and the weights, which are behind a licence to accept.

  python flux3_ref.py states  <models folder> <out.safetensors> "a prompt"
      the ids of the prompt and of the empty prompt, padded as the transformer reads them, and their states (tokens x
      20480), computed in f32
  python flux3_ref.py pass    <models folder> <states.safetensors> <out.safetensors> <distilled|base> [WxH] [reference.png ...]
      one pass of the transformer on seeded latents half way through the sampling, in bf16 as the makers run it and
      again in f32, with the pictures given as references (prepared and encoded by the makers' code)
  python flux3_ref.py picture <models folder> <states.safetensors> <out.safetensors> <distilled|base> [WxH] [steps] [reference.png ...]
      the makers' sampling from seeded noise (distilled: 16 jumps; base: 50 steps, guidance 4), in bf16 and again in
      f32; the latents each ends with, and bf16's decoded by the makers' autoencoder in f32

The makers round a step's time and its sines and cosines to bf16; the f32 runs are given the same rounded ones."""
import contextlib, os, sys, time

import torch
from safetensors.torch import load_file, save_file

mode, folder = sys.argv[1], sys.argv[2]
rest = sys.argv[3:]
dev, bf16, f32 = "cuda", torch.bfloat16, torch.float32
FILES = {"distilled": "flux3-image-klein-bf16.safetensors", "base": "flux3-image-klein-base-bf16.safetensors"}


def found(name):
    for at, _, files in os.walk(folder):
        if name in files:
            return os.path.join(at, name)
    raise SystemExit(f"{name} is not under {folder}")


def states(out, prompt):
    sys.argv = sys.argv[:1]
    sys.path.insert(0, os.environ["COMFY"])
    import comfy.sd
    clip = comfy.sd.load_clip([found("qwen3vl_4b_bf16.safetensors")], clip_type=comfy.sd.CLIPType.FLUX3, model_options={"dtype": f32})
    saved = {}
    for text, start in [(prompt, ""), ("", "empty.")]:
        tokens = clip.tokenize(text)
        cond = clip.encode_from_tokens(tokens)
        saved[f"{start}exact"] = cond[0].float().cpu().contiguous()
        saved[f"{start}ids"] = torch.tensor([t[0] for t in next(iter(tokens.values()))[0]], dtype=torch.int32)
        print(f"{start or 'the prompt'}: {tuple(cond.shape)}, {int((saved[f'{start}ids'] == 151643).sum())} of them padding")
    save_file(saved, out)


if mode == "states":
    states(rest[0], rest[1])
    sys.exit(0)

sys.path.insert(0, os.environ["FLUX3_CODE"])
import flux3.dit as dit
import flux3.pipeline as pipeline
from flux3.autoencoder import AutoEncoder, latent_ids
from flux3.checkpoint import load_checkpoint
from flux3.sampling import timesteps
from PIL import Image

# (The makers force cuDNN's attention; any exact one gives the same sums.)
dit.sdpa_kernel = lambda backend: contextlib.nullcontext()
embedding = dit.timestep_embedding
dit.timestep_embedding = lambda t: embedding(t.to(bf16)).to(t.dtype)

given, out, which = load_file(rest[0]), rest[1], rest[2]
rest = rest[3:]
width, height = map(int, rest.pop(0).split("x")) if rest and "x" in rest[0] and rest[0][0].isdigit() else (1024, 1024)
steps = int(rest.pop(0)) if mode == "picture" and rest and rest[0].isdigit() else (16 if which == "distilled" else 50)
rows, cols = height // 16, width // 16
flow = which == "distilled"
autoencoder = load_checkpoint(AutoEncoder(), found("flux2-vae.safetensors"), dev, f32)
saved = {"size": torch.tensor([height, width], dtype=torch.int32)}

cond = None
if rest:
    # As the makers' command prepares them: one alone fitted and padded, several cut to the grid.
    pictures = [Image.open(p) for p in rest]
    prepared = [pipeline.prepare_reference(pictures[0])[0]] if len(pictures) == 1 else [pipeline.prepare_multi_reference(p) for p in pictures]
    tokens, ids = [], []
    for i, picture in enumerate(prepared):
        t, place = autoencoder.encode(pipeline.to_tensor(picture).to(dev))
        place = pipeline.scaled_ids(place)
        place[:, 3] = -(1 + i)
        tokens.append(t)
        ids.append(place)
        saved[f"ref.{i}.picture"] = torch.from_numpy(__import__("numpy").array(picture))
        saved[f"ref.{i}.tokens"] = t.cpu().contiguous()
    cond = (torch.cat(tokens), torch.cat(ids))


def text(name):
    context = given[name].to(dev)
    places = torch.arange(context.shape[0], device=dev)
    return context, torch.stack([torch.zeros_like(places)] * 3 + [places], dim=-1)


def packed(contexts, x, dtype):
    place = pipeline.scaled_ids(latent_ids(rows, cols, dev))
    pack = pipeline.pack([[text(name), cond, (x, place)] for name in contexts])
    pack.data = {m: (v.float() if m == "image" else v.to(bf16).to(dtype)) for m, v in pack.data.items()}
    pack.timesteps = {m: v.to(dtype) for m, v in pack.timesteps.items()}
    return pack


def run(model, pack, t, target, dtype):
    pack.timesteps["image"].fill_(t)
    with torch.inference_mode(), torch.autocast("cuda", dtype=bf16, enabled=dtype == bf16):
        return model(pack, timesteps_ref=torch.full((pack.num_samples,), target, device=dev) if flow else None).float()


schedule = timesteps(steps, 16.0)
x = torch.randn((rows * cols, 128), generator=torch.Generator().manual_seed(7)).to(bf16).float()
saved |= {"x": x, "schedule": schedule.double()}
x = x.to(dev)
for dtype, name in [(bf16, "out"), (f32, "exact")]:
    with torch.device("meta"):
        model = dit.DiT(flow)
    model = load_checkpoint(model, found(FILES[which]), dev, dtype).eval()
    if mode == "pass":
        at = steps // 2
        saved |= {"t": torch.tensor([schedule[at].item(), schedule[at + 1].item()])}
        pack = packed(["exact"], x, dtype)
        result = run(model, pack, schedule[at].item(), schedule[at + 1].item(), dtype)
        if dtype == bf16:
            torch.cuda.synchronize(); begun = time.time()
            for _ in range(3):
                run(model, pack, schedule[at].item(), schedule[at + 1].item(), dtype)
            torch.cuda.synchronize(); print(f"a pass in bf16: {(time.time() - begun) / 3 * 1e3:.0f} ms")
    else:
        result = x
        for now, after in zip(schedule[:-1].tolist(), schedule[1:].tolist()):
            if flow:
                v = run(model, packed(["exact"], result, dtype), now, after, dtype)
            else:
                empty, prompt = run(model, packed(["empty.exact", "exact"], result, dtype), now, after, dtype).chunk(2)
                v = empty + 4.0 * (prompt - empty)
            result = result + (after - now) * v
    saved[name] = result.cpu().contiguous()
    del model
    torch.cuda.empty_cache()
print(f"{mode}: rms {saved['exact'].square().mean().sqrt():.4f}; bf16 from f32, rms {(saved['out'] - saved['exact']).square().mean().sqrt():.5f}")
if mode == "picture":
    for name in ["out", "exact"]:
        picture = pipeline.to_pil(autoencoder.decode(saved[name].to(dev), latent_ids(rows, cols, dev)))
        picture.save(out.replace(".safetensors", f"_{name}.png"))
        saved[f"picture.{name}"] = torch.from_numpy(__import__("numpy").array(picture))
save_file({k: v.contiguous() for k, v in saved.items()}, out)
