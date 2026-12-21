"""A reference for Krea 2 (Comfy-Org/Krea-2's files) from its makers' own model code (krea-ai/krea-2, `mmdit.py`: the
folder named by KREA_CODE) and ComfyUI's text encoder and autoencoder (a checkout named by COMFY). Writes inputs and
results to a safetensors file for the krea2_check example to compare with. Not part of the engine: it needs PyTorch.

  python krea2_ref.py states  <models folder> <out.safetensors> "a prompt"
      the ids of the prompt and of the empty prompt, and the 12 states of each that the transformer reads (without the
      template's opening), in bf16 as ComfyUI makes them and again computed in f32
  python krea2_ref.py pass    <models folder> <states.safetensors> <out.safetensors> <raw|turbo> [height] [width] [t]
      one pass of the transformer on seeded picture tokens at time t, in bf16 and again in f32
  python krea2_ref.py picture <models folder> <states.safetensors> <out.safetensors> <raw|turbo> [height] [width] [steps]
      the makers' sampling from seeded noise (Turbo 8 steps without guidance; Raw guided by 3.5), in bf16 and again in
      f32; the latents each ends with, and bf16's decoded by ComfyUI's autoencoder

The transformer's blocks go through the card one at a time, so that f32 (52 GB) fits any card."""
import math, os, sys, time

os.environ["TORCHDYNAMO_DISABLE"] = "1"  # (the makers compile their norms)
import torch
import torch.nn.functional as F
from einops import rearrange
from safetensors import safe_open
from safetensors.torch import load_file, save_file

mode, folder = sys.argv[1], sys.argv[2]
rest = sys.argv[3:]
dev, bf16, f32 = "cuda", torch.bfloat16, torch.float32


def found(name):
    for at, _, files in os.walk(folder):
        if name in files:
            return os.path.join(at, name)
    raise SystemExit(f"{name} is not under {folder}")


def comfy():
    sys.argv = sys.argv[:1]
    sys.path.insert(0, os.environ["COMFY"])
    import comfy.sd, comfy.utils
    return comfy


class Model:
    """The makers' SingleStreamDiT in one type, its blocks loaded from the file as they run (kept on the card in
    bf16)."""

    def __init__(self, which, dtype):
        sys.path.insert(0, os.environ["KREA_CODE"])
        import mmdit
        # (The makers force cuDNN's attention; any exact one gives the same sums.)
        mmdit.attention = lambda q, k, v, mask=None, scale=None, gqa=False: rearrange(
            F.scaled_dot_product_attention(q, k.repeat_interleave(q.shape[1] // k.shape[1], 1), v.repeat_interleave(q.shape[1] // v.shape[1], 1),
                                           attn_mask=mask), "B H L D -> B L (H D)")
        self.m, self.dtype = mmdit, dtype
        config = mmdit.SingleMMDiTConfig(features=6144, tdim=256, txtdim=2560, heads=48, kvheads=12, multiplier=4, layers=28, patch=2,
                                         channels=16, txtheads=20, txtkvheads=20, txtlayers=12)
        with torch.device("meta"):
            net = mmdit.SingleStreamDiT(config)
        self.blocks, net.blocks = net.blocks, torch.nn.ModuleList()
        self.file = safe_open(found(f"krea2_{which}_bf16.safetensors"), "pt", device=dev)
        names = list(self.file.keys())
        read = lambda n: self.file.get_tensor(n).to(dtype)
        net.load_state_dict({n: read(n) for n in names if not n.startswith("blocks.")}, assign=True)
        self.net, self.read, self.names, self.kept = net.eval(), read, names, {}

    def weights(self, n):
        if n in self.kept:
            return self.kept[n]
        start = f"blocks.{n}."
        state = {k[len(start):]: self.read(k) for k in self.names if k.startswith(start)}
        if self.dtype == bf16:
            self.kept[n] = state
        return state

    @torch.no_grad()
    def __call__(self, img, context, t, rows, cols):
        """`forward`, step by step, without the padding (every token is one)."""
        net, m = self.net, self.m
        img, context = img.to(self.dtype), context.to(self.dtype)
        x = net.first(img)
        t = net.tmlp(m.temb(t, 256, device=dev, dtype=self.dtype))
        tvec = net.tproj(t)
        txt = net.txtmlp(net.txtfusion(context, mask=None))
        ids = torch.zeros((rows, cols, 3), device=dev)
        ids[..., 1] = torch.arange(rows, device=dev)[:, None]
        ids[..., 2] = torch.arange(cols, device=dev)[None, :]
        pos = torch.cat((torch.zeros(1, txt.shape[1], 3, device=dev), ids.reshape(1, -1, 3)), 1)
        freqs = net.posemb(pos)
        x = torch.cat((txt, x), 1)
        for n, block in enumerate(self.blocks):
            block.load_state_dict(self.weights(n), assign=True)
            x = block(x, tvec, freqs, None)
            if self.dtype != bf16:
                block.to("meta")
        return net.last(x, t)[:, txt.shape[1]:].float()


def noise(rows, cols, seed):
    """The picture's tokens of a seeded latent, as the makers patch it (each channel's 2 x 2 pixels in turn)."""
    latent = torch.randn(1, 16, 2 * rows, 2 * cols, generator=torch.Generator().manual_seed(seed)).to(bf16)
    return rearrange(latent, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2).float().to(dev)


def context(file, which):
    """(1, tokens, 12, 2560)."""
    return torch.stack([file[f"{which}.{n}"] for n in range(12)], 1)[None].to(dev)


if mode == "states":
    out, prompt = rest[0], rest[1]
    comfy = comfy()
    saved = {}
    for dtype, name in [(bf16, "states"), (f32, "exact")]:
        clip = comfy.sd.load_clip([found("qwen3vl_4b_bf16.safetensors")], clip_type=comfy.sd.CLIPType.KREA2, model_options={"dtype": dtype})
        for text, start in [(prompt, ""), ("", "empty.")]:
            tokens = clip.tokenize(text)
            begun = time.time()
            cond = clip.encode_from_tokens(tokens)
            print(f"{name}{start}: {tuple(cond.shape)} in {time.time() - begun:.2f} s")
            states = cond[0].reshape(cond.shape[1], 12, 2560)
            for n in range(12):
                saved[f"{start}{name}.{n}"] = states[:, n].contiguous().cpu().to(dtype)
            ids = [t[0] for t in next(iter(tokens.values()))[0]]
            saved[f"{start}ids"] = torch.tensor(ids, dtype=torch.int32)
        del clip
    save_file(saved, out)
    print(f"{len(saved['ids'])} ids, {saved['states.0'].shape[0]} read")
elif mode == "pass":
    states, out, which = load_file(rest[0]), rest[1], rest[2]
    height = int(rest[3]) if len(rest) > 3 else 512
    width = int(rest[4]) if len(rest) > 4 else height
    time_at = float(rest[5]) if len(rest) > 5 else 0.75
    rows, cols = height // 16, width // 16
    x, t = noise(rows, cols, 7), torch.tensor([time_at], device=dev)
    given = context(states, "states")
    saved = {"x": x[0].cpu().contiguous(), "t": t.cpu(), "size": torch.tensor([height, width], dtype=torch.int32)}
    for dtype, name in [(bf16, "out"), (f32, "exact")]:
        model = Model(which, dtype)
        v = model(x, given, t, rows, cols)
        saved[name] = v[0].cpu().contiguous()
        print(name, "rms", v.square().mean().sqrt().item())
        del model
        torch.cuda.empty_cache()
    print("bf16 from f32, rms", (saved["out"] - saved["exact"]).square().mean().sqrt().item())
    save_file(saved, out)
elif mode == "picture":
    states, out, which = load_file(rest[0]), rest[1], rest[2]
    height = int(rest[3]) if len(rest) > 3 else 1024
    width = int(rest[4]) if len(rest) > 4 else height
    steps = int(rest[5]) if len(rest) > 5 else (8 if which == "turbo" else 52)
    rows, cols = height // 16, width // 16
    mu = 1.15 if which == "turbo" else 0.5 + (rows * cols - 256) * 0.65 / (6400 - 256)
    ts = torch.linspace(1, 0, steps + 1)
    ts = (math.exp(mu) / (math.exp(mu) + (1.0 / ts - 1.0))).tolist()
    start = noise(rows, cols, 1)
    saved = {"noise": start[0].cpu().contiguous(), "times": torch.tensor(ts), "size": torch.tensor([height, width], dtype=torch.int32)}
    given, empty = context(states, "states"), context(states, "empty.states")
    for dtype, name in [(bf16, "latents"), (f32, "exact")]:
        model, img = Model(which, dtype), start
        for now, after in zip(ts[:-1], ts[1:]):
            t = torch.tensor([now], device=dev)
            v = model(img, given, t, rows, cols)
            if which == "raw":
                v = v + 3.5 * (v - model(img, empty, t, rows, cols))
            img = img + (after - now) * v
        saved[name] = img[0].cpu().contiguous()
        del model
        torch.cuda.empty_cache()
    print("bf16's latents from f32's, rms", (saved["latents"] - saved["exact"]).square().mean().sqrt().item(), "of", saved["exact"].square().mean().sqrt().item())
    comfy = comfy()
    import comfy.latent_formats
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(found("qwen_image_vae.safetensors")))
    latent = rearrange(saved["latents"][None], "b (h w) (c ph pw) -> b c (h ph) (w pw)", ph=2, pw=2, h=rows, w=cols)[:, :, None]
    picture = vae.decode(comfy.latent_formats.Wan21().process_out(latent)).reshape(height, width, 3)
    saved["picture"] = (picture.clamp(0, 1) * 255).round().to(torch.uint8).cpu().contiguous()
    save_file(saved, out)
    from PIL import Image
    Image.fromarray(saved["picture"].numpy()).save(out.replace(".safetensors", ".png"))
else:
    raise SystemExit(__doc__)
