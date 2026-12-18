# A reference for Ideogram 4.6 dev (ideogram-ai/Ideogram-4.6-dev), from its makers' own code
# (ideogram-oss/ideogram4.6, `src` on the path: the folder named by IDEOGRAM_CODE, by default
# ref/ideogram_code/src). Each model is put on the card in turn, as a card of 24 GB needs: the makers' pipeline
# holds all three at once. Writes inputs and results to a safetensors file for the ideogram_check example to
# compare with. Not part of the engine: it needs PyTorch, transformers and safetensors.
#   python ideogram_ref.py states  <model folder> <out.safetensors> "a prompt"
#       the prompt's ids and the 13 states the transformer reads, in bf16 as the pipeline makes them and again
#       computed in f32 (each layer made f32 on the card in turn)
#   python ideogram_ref.py pass    <model folder> <states.safetensors> <out.safetensors> [height] [width] [t]
#       one pass of the transformer on seeded picture tokens at time t, in bf16 and again in f32
#   python ideogram_ref.py picture <model folder> <out.safetensors> "a prompt" [height] [width] [seed]
#       the whole pipeline as the makers' __call__ runs it (no magic prompt), the models in turn, with the time
#       each part takes; the states, the noise, the final latents and the picture (also written as a PNG)
#   python ideogram_ref.py exact   <model folder> <picture.safetensors> <out.safetensors> [height] [width]
#       the same sampling (a picture file's states and noise) computed in f32: its final latents
import gc, os, sys, time, torch
from types import SimpleNamespace
from safetensors.torch import save_file, load_file

sys.path.insert(0, os.environ.get("IDEOGRAM_CODE", "ref/ideogram_code/src"))
from ideogram4 import pipeline_ideogram4_6 as pipe_module
from ideogram4.pipeline_ideogram4_6 import (Ideogram4_6Pipeline, Ideogram4_6PipelineConfig, _load_qwen3_vl,
                                           _load_subfolder_state_dict, _build_transformer, _load_autoencoder,
                                           check_sizes)
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config
from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals
from ideogram4.constants import LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR, INPUT_IMAGE_LATENT_INDICATOR, QWEN3_VL_ACTIVATION_LAYERS

mode, folder = sys.argv[1], sys.argv[2]
dev, bf16 = torch.device("cuda"), torch.bfloat16
config = Ideogram4_6PipelineConfig(weights_repo=folder)


def synced():
    torch.cuda.synchronize()
    return time.perf_counter()


def free():
    gc.collect()
    torch.cuda.empty_cache()


def bare_pipeline(**parts):
    """The makers' pipeline object without loading anything: its methods run on whichever parts are given."""
    pipe = Ideogram4_6Pipeline.__new__(Ideogram4_6Pipeline)
    pipe.config, pipe.device, pipe.dtype = config, dev, bf16
    shift, scale = pipe_module.get_latent_norm()
    pipe.latent_shift, pipe.latent_scale = shift.to(dev), scale.to(dev)
    pipe.conditional_transformer = SimpleNamespace(config=Ideogram4_6Config())
    for name, value in parts.items():
        setattr(pipe, name, value)
    return pipe


def states_of(pipe, inputs):
    """The 13 states as `_encode_text` makes them, unstacked: (taps, tokens, 4096) of the prompt's rows."""
    indicator = inputs["indicator"]
    attention_mask = (indicator == LLM_TOKEN_INDICATOR).to(torch.long)
    pos_2d = inputs["text_position_ids"][..., 0].contiguous()
    with torch.no_grad():
        selected = pipe._get_qwen3_vl_embeddings(inputs["token_ids"], attention_mask, pos_2d)
    keep = attention_mask[0].bool()
    return torch.stack([s[0][keep] for s in selected])


def exact_states(pipe, inputs):
    """The same in f32: each decoder layer made f32 on the card in turn (8B in f32 is more than the card holds)."""
    lm = pipe.text_encoder.language_model
    token_ids, indicator = inputs["token_ids"], inputs["indicator"]
    attention_mask = (indicator == LLM_TOKEN_INDICATOR).to(torch.long)
    pos_2d = inputs["text_position_ids"][..., 0].contiguous()
    embeds = lm.embed_tokens(token_ids).float()
    position_ids = pos_2d[None, ...].expand(4, pos_2d.shape[0], -1)
    mask = pipe_module.create_causal_mask(config=lm.config, inputs_embeds=embeds, attention_mask=attention_mask,
                                          past_key_values=None, position_ids=position_ids[0])
    lm.rotary_emb.float()
    cos_sin = lm.rotary_emb(embeds, position_ids[1:])
    captured, hidden = {}, embeds
    for i, layer in enumerate(lm.layers):
        layer.float()
        hidden = layer(hidden, attention_mask=mask, position_ids=position_ids[0], past_key_values=None, position_embeddings=cos_sin)
        layer.to(bf16)
        if i in QWEN3_VL_ACTIVATION_LAYERS:
            captured[i] = hidden
    keep = attention_mask[0].bool()
    return torch.stack([captured[i][0][keep] for i in QWEN3_VL_ACTIVATION_LAYERS])


def encoder():
    tokenizer, text_encoder = _load_qwen3_vl(folder, dev, bf16, tokenizer_subfolder=config.tokenizer_subfolder,
                                             text_encoder_subfolder=config.text_encoder_subfolder)
    return tokenizer, text_encoder


def transformer():
    state = _load_subfolder_state_dict(folder, "transformer", "diffusion_pytorch_model")
    model = _build_transformer(Ideogram4_6Config(), state, dev, bf16)
    del state
    return model


def sequence(tokens, height, width):
    """The pipeline's sequence for a prompt of `tokens` tokens and no reference: the prompt, then the picture."""
    grid_h, grid_w = height // 16, width // 16
    h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
    w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
    image_pos = torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1) + pipe_module.IMAGE_POSITION_OFFSET
    text_pos = torch.arange(tokens)
    position_ids = torch.cat([torch.stack([text_pos] * 3, dim=1), image_pos])[None].to(dev)
    img = grid_h * grid_w
    indicator = torch.cat([torch.full((tokens,), LLM_TOKEN_INDICATOR), torch.full((img,), OUTPUT_IMAGE_INDICATOR)])[None].to(dev)
    return position_ids, indicator, torch.ones_like(indicator), img


def streamed_f32(model):
    """The model computing in f32, each block made f32 on the card as it runs (18.5 GB in f32 is more than the
    card holds)."""
    layers, model.layers = model.layers, torch.nn.ModuleList()
    model.float()
    model.rotary_emb.inv_freq = model.rotary_emb.inv_freq.float()

    class Streamed(torch.nn.Module):
        def __init__(self, block):
            super().__init__()
            self.block = block

        def forward(self, *a, **k):
            self.block.float()
            result = self.block(*a, **k)
            self.block.to(bf16)
            return result

    model.layers = torch.nn.ModuleList([Streamed(b) for b in layers])
    return model


def features(states, cond_len):
    """`_encode_text`'s result from the prompt's 13 states: (1, cond_len, 53248) f32, the taps last."""
    stacked = states.permute(1, 2, 0).reshape(states.shape[1], -1).float()
    return stacked[None].to(dev)


with torch.inference_mode():
    if mode == "states":
        out_path, prompt = sys.argv[3], sys.argv[4]
        start = time.perf_counter()
        tokenizer, text_encoder = encoder()
        loaded = time.perf_counter() - start
        pipe = bare_pipeline(text_tokenizer=tokenizer, text_encoder=text_encoder)
        inputs = pipe._build_inputs([prompt], [[]], height=512, width=512)
        states = states_of(pipe, inputs)
        begun = synced()
        for _ in range(3):
            states_of(pipe, inputs)
        took = (synced() - begun) / 3
        tokens = int(states.shape[1])
        print(f"the encoder loaded in {loaded:.1f} s; {tokens} tokens read in {took * 1e3:.0f} ms (bf16, torch {torch.__version__}); "
              f"{torch.cuda.max_memory_allocated() >> 20} MB at most in tensors")
        exact = exact_states(pipe, inputs)
        ids = inputs["token_ids"][0][inputs["indicator"][0] == LLM_TOKEN_INDICATOR]
        tensors = {"ids": ids.to(torch.int32).cpu()}
        for n in range(13):
            tensors[f"states.{n}"] = states[n].cpu().contiguous()
            tensors[f"exact.{n}"] = exact[n].float().cpu().contiguous()
        save_file(tensors, out_path)
    elif mode == "pass":
        states_path, out_path = sys.argv[3], sys.argv[4]
        height = int(sys.argv[5]) if len(sys.argv) > 5 else 512
        width = int(sys.argv[6]) if len(sys.argv) > 6 else height
        t_value = float(sys.argv[7]) if len(sys.argv) > 7 else 0.3
        saved = load_file(states_path)
        states = torch.stack([saved[f"states.{n}"] for n in range(13)])
        tokens = states.shape[1]
        start = time.perf_counter()
        model = transformer()
        loaded = time.perf_counter() - start
        position_ids, indicator, segment_ids, img = sequence(tokens, height, width)
        gen = torch.Generator().manual_seed(2026)
        x = torch.randn(1, img, 128, generator=gen).to(bf16).float()
        llm = torch.zeros(1, tokens + img, 13 * 4096, device=dev)
        llm[:, :tokens] = features(states, tokens)
        packed = torch.cat([torch.zeros(1, tokens, 128), x], dim=1).to(dev)
        ref = torch.zeros(1, tokens + img, 512, device=dev)
        t = torch.full((1,), t_value, device=dev)
        args = dict(llm_features=llm, x=packed, ref_latents=ref, t=t, position_ids=position_ids, segment_ids=segment_ids, indicator=indicator)
        out = model(**args)[0, tokens:]
        begun = synced()
        for _ in range(3):
            model(**args)
        took = (synced() - begun) / 3
        print(f"the transformer loaded in {loaded:.1f} s; a pass in bf16: {took * 1e3:.0f} ms ({tokens} prompt tokens + {img} picture "
              f"tokens, torch {torch.__version__}); {torch.cuda.max_memory_allocated() >> 20} MB at most in tensors")
        # The same in f32, a block at a time on the card.
        model = streamed_f32(model)
        exact = model(**{k: (v.float() if v.is_floating_point() else v) for k, v in args.items()})[0, tokens:]
        save_file({"x": x[0].contiguous(), "t": t.cpu(), "out": out.float().cpu().contiguous(), "exact": exact.float().cpu().contiguous()}, out_path)
    elif mode == "picture":
        out_path, prompt = sys.argv[3], sys.argv[4]
        height = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
        width = int(sys.argv[6]) if len(sys.argv) > 6 else height
        seed = int(sys.argv[7]) if len(sys.argv) > 7 else 1
        began = time.perf_counter()
        check_sizes(None, height=height, width=width, config=config)
        tokenizer, text_encoder = encoder()
        pipe = bare_pipeline(text_tokenizer=tokenizer, text_encoder=text_encoder)
        inputs = pipe._build_inputs([prompt], [[]], height=height, width=width)
        llm_features = pipe._encode_text(inputs["token_ids"], inputs["text_position_ids"], inputs["indicator"])
        states = states_of(pipe, inputs)
        torch.cuda.synchronize()
        encoded = time.perf_counter() - began
        pipe.text_encoder = text_encoder = None
        free()
        start = time.perf_counter()
        pipe.conditional_transformer = transformer()
        loaded = time.perf_counter() - start
        # The makers' __call__ from here on, as it is written.
        schedule = get_schedule_for_resolution((height, width), known_mean=1.25, std=2.25, alpha=0.25)
        num_steps = 12
        step_intervals = make_step_intervals(num_steps).to(dev)
        cond_len, latent_dim = inputs["cond_len"], 128
        generator = torch.Generator(device=dev)
        generator.manual_seed(seed)
        z = torch.randn(1, inputs["num_image_tokens"], latent_dim, dtype=torch.float32, device=dev, generator=generator)
        noise = z.clone()
        cond_z_padding = torch.zeros(1, cond_len, latent_dim, dtype=torch.float32, device=dev)
        times = []
        begun = synced()
        for i in range(num_steps - 1, -1, -1):
            t_val = float(schedule(step_intervals[i + 1].unsqueeze(0)).item())
            s_val = float(schedule(step_intervals[i].unsqueeze(0)).item())
            times.append(t_val)
            t = torch.full((1,), t_val, dtype=torch.float32, device=dev)
            packed_z = torch.cat([cond_z_padding, z], dim=1)
            out = pipe.conditional_transformer(llm_features=llm_features, x=packed_z, ref_latents=inputs["ref_latents"], t=t,
                                               position_ids=inputs["position_ids"], segment_ids=inputs["segment_ids"],
                                               indicator=inputs["indicator"])
            z = z + out[:, cond_len:] * (s_val - t_val)
        times.append(s_val)
        sampled = synced() - begun
        peak = torch.cuda.max_memory_allocated() >> 20
        pipe.conditional_transformer = None
        free()
        start = time.perf_counter()
        pipe.autoencoder = _load_autoencoder(os.path.join(folder, config.autoencoder_filename), dev, bf16)
        image = pipe._decode(z, grid_h=inputs["grid_h"], grid_w=inputs["grid_w"])[0]
        torch.cuda.synchronize()
        decoded = time.perf_counter() - start
        total = time.perf_counter() - began
        print(f"{height}x{width}, {states.shape[1]} prompt tokens, seed {seed}: the prompt read {encoded:.1f} s (the encoder loaded with it); "
              f"the transformer loaded {loaded:.1f} s; 12 steps {sampled:.1f} s ({sampled / 12 * 1e3:.0f} ms a step); "
              f"decoder loaded and decoding {decoded:.1f} s; {total:.1f} s in all; {peak} MB at most in tensors (torch {torch.__version__})")
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(height, width, 3)
        ids = inputs["token_ids"][0][inputs["indicator"][0] == LLM_TOKEN_INDICATOR].to(torch.int32).cpu()
        tensors = {"ids": ids, "noise": noise[0].cpu().contiguous(), "latents": z[0].cpu().contiguous(), "picture": pixels.clone(),
                   "times": torch.tensor(times, dtype=torch.float32)}
        for n in range(13):
            tensors[f"states.{n}"] = states[n].cpu().contiguous()
        save_file(tensors, out_path)
        image.save(os.path.splitext(out_path)[0] + ".png")
    elif mode == "exact":
        picture_path, out_path = sys.argv[3], sys.argv[4]
        height = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
        width = int(sys.argv[6]) if len(sys.argv) > 6 else height
        saved = load_file(picture_path)
        states = torch.stack([saved[f"states.{n}"] for n in range(13)])
        tokens = states.shape[1]
        position_ids, indicator, segment_ids, img = sequence(tokens, height, width)
        model = streamed_f32(transformer())
        llm = torch.zeros(1, tokens + img, 13 * 4096, device=dev)
        llm[:, :tokens] = features(states, tokens)
        ref = torch.zeros(1, tokens + img, 512, device=dev)
        schedule = get_schedule_for_resolution((height, width), known_mean=1.25, std=2.25, alpha=0.25)
        step_intervals = make_step_intervals(12).to(dev)
        z = saved["noise"][None].to(dev)
        began = synced()
        for i in range(11, -1, -1):
            t_val = float(schedule(step_intervals[i + 1].unsqueeze(0)).item())
            s_val = float(schedule(step_intervals[i].unsqueeze(0)).item())
            t = torch.full((1,), t_val, dtype=torch.float32, device=dev)
            packed = torch.cat([torch.zeros(1, tokens, 128, device=dev), z], dim=1)
            out = model(llm_features=llm, x=packed, ref_latents=ref, t=t, position_ids=position_ids, segment_ids=segment_ids, indicator=indicator)
            z = z + out[:, tokens:] * (s_val - t_val)
        print(f"12 steps in f32: {synced() - began:.1f} s")
        save_file({"latents": z[0].cpu().contiguous()}, out_path)
    else:
        sys.exit(f"{mode}: states, pass, picture or exact")
