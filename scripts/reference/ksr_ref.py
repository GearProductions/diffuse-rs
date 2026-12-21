# A reference for Kandinsky ImageSR 2.0 (kandinskylab/Kandinsky-ImageSR-2.0) from its makers' own pipeline package
# (`kandinsky_image_sr` 1.1.1, the wheel's folder given as `package`). Not part of the engine: it needs PyTorch,
# diffusers and safetensors.
#   python ksr_ref.py tile  <model folder> <package folder> <input.png> <out.safetensors> [factor] [creativity]
#   python ksr_ref.py image <model folder> <package folder> <input.png> <out.png> [factor] [creativity]
#   python ksr_ref.py image32 ...                    the same in f32
#   python ksr_ref.py flash <Flash's folder> <package folder, 1.2.0> <input.png> <out.safetensors> [factor] [creativity]
#   python ksr_ref.py compare <a.png> <b.png>        how far apart two pictures are
# `tile`: the picture's first tile through the pipeline in bf16 as it runs, each part's result kept, and the same
# again in f32 (each part on the bf16 path's input, and the whole tile on its own), for the ksr_tile example to
# compare with. The f32 attention is plain SDPA in f32 (the package's rounds queries and keys to bf16 always).
# `flash`: Kandinsky ImageSR 2.0 Flash over the whole picture, in bf16 as it runs and in f32: the latents, the velocity
# (the f32 one from the bf16 path's latents) and the result, for the flash_check example.
# `image`: the whole picture through the pipeline, timed on a second run, written as a PNG.
import sys, time, torch
import torch.nn.functional as F

if sys.argv[1] == "compare":
    import numpy as np
    from PIL import Image
    a, b = (np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) for p in sys.argv[2:4])
    assert a.shape == b.shape, f"{a.shape} against {b.shape}"
    d = a - b
    rms = np.sqrt((d * d).mean())
    print(f"{a.shape[1]} x {a.shape[0]}: apart by {rms:.3f} levels rms (PSNR {20 * np.log10(255 / max(rms, 1e-9)):.1f} dB), "
          f"{np.abs(d).max():.0f} at most, {(np.abs(d) > 8).mean() * 100:.3f} % of numbers more than 8 apart")
    sys.exit(0)

mode, folder, package, inp, out_path = sys.argv[1:6]
factor = int(sys.argv[6]) if len(sys.argv) > 6 else 4
creativity = int(sys.argv[7]) if len(sys.argv) > 7 else 4
sys.path.insert(0, package)
from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.image_processor import image_to_tensor
import diffusers.models.transformers.transformer_kandinsky as K

dev, bf16 = "cuda", torch.bfloat16


def load(kind):
    pipe = KandinskyImageSRPipeline.from_pretrained(folder, torch_dtype=kind).to(dev)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def predict(pipe, latents, t, index, kind):
    """The transformer's velocity, as `_infer_tiles` calls it (under autocast for bf16; plain for f32)."""
    hidden = latents.permute(0, 2, 3, 1).unsqueeze(1).to(kind)
    _, _, h, w = latents.shape
    pos = (torch.arange(1, device=dev), torch.arange(h // 2, device=dev), torch.arange(w // 2, device=dev))
    model = pipe.transformer
    if kind == bf16:
        with torch.autocast("cuda", dtype=bf16):
            out = model(hidden_states=hidden, encoder_hidden_states=None, timestep=torch.full((1,), t * 1000.0, device=dev),
                        pooled_projections=None, visual_rope_pos=pos, text_rope_pos=None, return_dict=False,
                        baked_timestep_indices=index)
        out = out[0] if isinstance(out, tuple) else out
    else:
        out = f32_forward(model, hidden, pos, index)
    return out.squeeze(1).permute(0, 3, 1, 2).float()


def f32_forward(model, hidden, pos, index):
    """The model's forward without its check for bf16 autocast."""
    time_embed = model.time_embed_table.index_select(0, index)
    x = model.visual_embeddings(hidden)
    shape = x.shape[:-1]
    rope = model.visual_rope_embeddings(shape, pos, (1.0, 1.0, 1.0))
    x, rope = K.fractal_flatten(x, rope, shape, block_mask=False)
    for block in model.visual_transformer_blocks:
        x = block(x, time_embed, rope, None, index)
    x = K.fractal_unflatten(x, shape, block_mask=False)
    return model.out_layer(x, None, time_embed)


def f32_attention(self, attn, hidden_states, encoder_hidden_states=None, rotary_emb=None, sparse_params=None):
    q, k, v = attn.to_query(hidden_states), attn.to_key(hidden_states), attn.to_value(hidden_states)
    shape = q.shape[:-1]
    q, k, v = (x.reshape(*shape, attn.num_heads, -1) for x in (q, k, v))
    q, k = attn.query_norm(q.float()), attn.key_norm(k.float())
    turn = lambda x: (rotary_emb * x.reshape(*x.shape[:-1], -1, 1, 2)).sum(dim=-1).reshape(*x.shape)
    q, k = turn(q), turn(k)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.float().transpose(1, 2)).transpose(1, 2)
    return attn.out_layer(o.flatten(-2, -1))


def flash_f32(model, hidden, indices):
    """`fast.predict` with every number in f32."""
    from kandinsky_image_sr import fast
    h, w = hidden.size(2) // 2, hidden.size(3) // 2
    x = model.visual_embeddings(hidden).reshape(1, h * w, 2560)
    rope = fast._rope(h, w, x.device)
    turn = lambda t, norm: (rope * F.rms_norm(t, (128,), norm.weight, eps=norm.eps).unflatten(-1, (64, 2)).unsqueeze(-2)).sum(-1).flatten(-2)
    normed = lambda x, shift, scale: F.layer_norm(x, (2560,)) * (1 + scale) + shift
    for i, block in enumerate(model.visual_transformer_blocks):
        if i == 35:
            x = x + model.bridge(x) + model.bridge_bias
        m = block.visual_modulation_table.index_select(0, indices).float().view(1, 1, -1).chunk(6, -1)
        a = block.self_attention
        q, k, v = (p.reshape(1, h * w, -1, 128) for p in a.qkv(normed(x, m[0], m[1])).chunk(3, -1))
        q, k = turn(q, a.query_norm), turn(k, a.key_norm)
        y = fast.neighborhood_sdpa(*(t.unflatten(1, (h, w)) for t in (q, k, v)), min(31, h, w) - (1 - min(31, h, w) % 2))
        x = x + m[2] * a.out_layer(y.reshape(1, h * w, -1)) + block.xattn_bias_table.index_select(0, indices).view(1, 1, -1)
        x = x + m[5] * block.feed_forward(normed(x, m[3], m[4]))
    return model.out_layer(x.reshape(1, 1, h, w, 2560), None, model.time_embed_table.index_select(0, indices))


if mode == "flash":
    from safetensors.torch import save_file
    from kandinsky_image_sr import fast
    device, tensors = torch.device(dev), {}
    image = image_to_tensor(inp)
    kept = {}
    with torch.inference_mode():
        for kind, name in ((bf16, "bf16"), (torch.float32, "exact")):
            pipe = load(kind)
            t = pipe._resolve_timestep(factor, None, creativity)
            index = pipe.transformer._timestep_indices(torch.tensor([t * 1000.0])).to(dev)
            if kind == bf16:
                velocity = lambda lq: ((lq - type(pipe)._predict_latents(pipe, lq, t, device, index)) / t)
            else:
                velocity = lambda lq: flash_f32(pipe.transformer, lq.permute(0, 2, 3, 1).unsqueeze(1), index).squeeze(1).permute(0, 3, 1, 2)
            whole = lambda lq: kept.setdefault("latents." + name, lq) - t * kept.setdefault("own." + name, velocity(lq))
            pipe._predict_latents = lambda lq, *a: whole(lq)
            tensors["picture." + name] = fast.run_flash(pipe, image, factor, t, index, device, 1024, 0.25)[0]
            del pipe._predict_latents
            tensors["velocity." + name] = velocity(kept["latents.bf16"])[0]
            if kind == bf16:
                pipe(inp, upscale_factor=factor, creativity=creativity, output_type="pt")
                torch.cuda.synchronize(); start = time.perf_counter()
                pipe(inp, upscale_factor=factor, creativity=creativity, output_type="pt")
                torch.cuda.synchronize(); print(f"the pipeline in bf16, a second run: {time.perf_counter() - start:.3f} s", flush=True)
            del pipe
            torch.cuda.empty_cache()
    tensors |= {"low": (image[0] * 255).round().to(torch.uint8).permute(1, 2, 0), "latents.bf16": kept["latents.bf16"][0], "latents.exact": kept["latents.exact"][0]}
    save_file({k: v.contiguous().cpu() if v.dtype == torch.uint8 else v.float().contiguous().cpu() for k, v in tensors.items()}, out_path,
              metadata={"factor": str(factor), "t": repr(t)})
    print(f"written: {out_path}", {k: tuple(v.shape) for k, v in tensors.items()})
    sys.exit(0)

if mode in ("image", "image32"):
    # In f32 (`image32`): the same pipeline with f32 weights, f32 attention and the forward without its check.
    exact = mode == "image32"
    if exact:
        K.Kandinsky5AttnProcessor.__call__ = f32_attention
        from kandinsky_image_sr import KandinskyImageSRBakedTransformer3DModel as Baked
        Baked.forward = lambda self, hidden_states, *a, visual_rope_pos=None, baked_timestep_indices=None, **k: (
            f32_forward(self, hidden_states, visual_rope_pos, baked_timestep_indices),)
    pipe = load(torch.float32 if exact else bf16)
    with torch.inference_mode():
        pipe(inp, upscale_factor=factor, creativity=creativity, output_type="pt")
        torch.cuda.synchronize(); start = time.perf_counter()
        out = pipe(inp, upscale_factor=factor, creativity=creativity, output_type="pt").images
        torch.cuda.synchronize(); took = time.perf_counter() - start
    t = pipe._resolve_timestep(factor, None, creativity)
    print(f"x{factor} at creativity {creativity} (t = {t}): {took:.2f} s on a second run (torch {torch.__version__}); "
          f"{torch.cuda.max_memory_allocated() >> 20} MB at most in tensors; output {out.shape[-1]} x {out.shape[-2]}")
    from kandinsky_image_sr.image_processor import tensor_to_pil
    tensor_to_pil(out).save(out_path)
    print(f"written: {out_path}")
    sys.exit(0)

from safetensors.torch import save_file

image = image_to_tensor(inp)
lq = 1024 // factor
low = image[:, :, :lq, :lq].contiguous()
pixels = (F.interpolate(low, size=(1024, 1024), mode="bicubic", align_corners=False) if factor != 1 else low).clamp(0.0, 1.0)


tensors = {"low": low[0], "pixels": pixels[0]}
with torch.inference_mode():
    pipe = load(bf16)
    t = pipe._resolve_timestep(factor, None, creativity)
    index = pipe.transformer._timestep_indices(torch.tensor([t * 1000.0])).to(dev)
    mean = pipe.vae.encode((pixels * 2.0 - 1.0).to(dev, bf16)).latent_dist.mode().float()
    latents = mean * float(pipe.vae.config.scaling_factor)
    velocity = predict(pipe, latents, t, index, bf16)
    corrected = latents - t * velocity
    decoded = pipe._decode(corrected)
    whole = pipe._infer_tiles(pixels, t, torch.device(dev), index)
    # Timed: the tile's three parts, settled (two runs first), the median of five.
    def timed(f):
        for _ in range(2):
            f()
        times = []
        for _ in range(5):
            torch.cuda.synchronize(); start = time.perf_counter(); f(); torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        return sorted(times)[2] * 1e3
    enc = timed(lambda: pipe._encode(pixels, torch.device(dev)))
    tra = timed(lambda: predict(pipe, latents, t, index, bf16))
    de = timed(lambda: pipe._decode(corrected))
    til = timed(lambda: pipe._infer_tiles(pixels, t, torch.device(dev), index))
    print(f"PyTorch bf16 (torch {torch.__version__}), a tile of 1024 at t = {t}: encoder {enc:.1f} ms, transformer {tra:.1f} ms, "
          f"decoder {de:.1f} ms; the tile through all three {til:.1f} ms; {torch.cuda.max_memory_allocated() >> 20} MB at most in tensors")
    tensors.update({"mean.bf16": mean[0], "latents": latents[0], "velocity.bf16": velocity[0], "corrected": corrected[0],
                    "decoded.bf16": decoded[0], "tile.bf16": whole[0]})
    del pipe
    torch.cuda.empty_cache()

    K.Kandinsky5AttnProcessor.__call__ = f32_attention
    pipe = load(torch.float32)
    mean32 = pipe.vae.encode((pixels * 2.0 - 1.0).to(dev)).latent_dist.mode().float()
    velocity32 = predict(pipe, latents, t, index, torch.float32)
    decoded32 = pipe._decode(corrected)
    latents32 = mean32 * float(pipe.vae.config.scaling_factor)
    whole32 = pipe._decode(latents32 - t * predict(pipe, latents32, t, index, torch.float32))
    tensors.update({"mean.exact": mean32[0], "velocity.exact": velocity32[0], "decoded.exact": decoded32[0], "tile.exact": whole32[0]})
    for part in ("mean", "velocity", "decoded", "tile"):
        a, b = tensors[f"{part}.bf16"], tensors[f"{part}.exact"]
        print(f"{part}, of rms {b.pow(2).mean().sqrt().item():.4f}: bf16 against f32 {(a - b).pow(2).mean().sqrt().item():.5f}")

save_file({k: v.float().cpu().contiguous() for k, v in tensors.items()}, out_path,
          metadata={"factor": str(factor), "creativity": str(creativity), "t": str(t)})
print(f"written: {out_path}")
