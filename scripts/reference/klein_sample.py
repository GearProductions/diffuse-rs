# A reference for a whole sampling of FLUX.2 Klein 4B (base): the prompt through Qwen3-4B under `transformers`,
# then the published model's code (black-forest-labs/flux2, src/flux2/model.py) through its guided sampling loop
# (sampling.py's `get_schedule` and `denoise_cfg`, copied below: that file does not load alone), in bf16 as the
# pipeline runs it. Writes the noise, the prompts' states, the timesteps, the final latents and the same sampling
# in f32 to a safetensors file for the klein_sample example to compare with, and times it. Not part of the
# engine: it needs PyTorch, transformers, einops and safetensors.
#   python klein_sample.py <flux2's model.py> <klein weights> <qwen_3_4b weights> <Qwen3-4B's tokenizer folder>
#                          <out.safetensors> [steps] [image side in tokens] [prompt]
# With KLEIN_SAMPLE_TIME_ONLY=1 in the environment it times the sampling twice (the first includes what PyTorch
# sets up at its first use of the card) and writes nothing: for timings taken in turn with the engine's, the card
# as warm for one as for the other. KLEIN_SAMPLE_TYPE=float16 then times it in halves instead of bf16: what a card
# without bf16 on its matrix units (an RTX 20) is run in.
# With KLEIN_SAMPLE_DISTILLED=1 the weights are the distilled model's (flux-2-klein-4b.safetensors) and the
# sampling is sampling.py's `denoise`: one pass a step with the prompt's states, no guidance; give it 4 steps.
import importlib.util, math, os, sys, time, torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

spec = importlib.util.spec_from_file_location("flux2_model", sys.argv[1])
flux2 = importlib.util.module_from_spec(spec)
sys.modules["flux2_model"] = flux2
spec.loader.exec_module(flux2)
klein_path, qwen_path, tokenizer_dir, out_path = sys.argv[2:6]
steps = int(sys.argv[6]) if len(sys.argv) > 6 else 50
side = int(sys.argv[7]) if len(sys.argv) > 7 else 64
prompt = sys.argv[8] if len(sys.argv) > 8 else "A red fox asleep on a mossy stone wall at dawn, mist in the valley behind, 85 mm photograph"
guidance, img, dt, dev, LENGTH = 4.0, side * side, getattr(torch, os.environ.get("KLEIN_SAMPLE_TYPE", "bfloat16")), "cuda", 512
distilled = bool(os.environ.get("KLEIN_SAMPLE_DISTILLED"))
torch.zeros(1, device=dev)

# The text encoder, as scripts/reference/qwen3_states.py makes it.
tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
config = Qwen3Config(vocab_size=151936, hidden_size=2560, intermediate_size=9728, num_hidden_layers=36, num_attention_heads=32,
                     num_key_value_heads=8, head_dim=128, max_position_embeddings=40960, rms_norm_eps=1e-6, rope_theta=1000000.0,
                     hidden_act="silu", attention_bias=False)
with torch.device("meta"):
    encoder = Qwen3Model(config)
encoder.load_state_dict({k.removeprefix("model."): v for k, v in load_file(qwen_path, device=dev).items()}, strict=True, assign=True)
encoder.rotary_emb = type(encoder.rotary_emb)(config=config)
encoder = encoder.to(dev).eval()

def states(m, texts):
    out = []
    for text in texts:
        wrapped = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(wrapped, return_tensors="pt", padding="max_length", truncation=True, max_length=LENGTH).to(dev)
        hidden = m(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states
        out.append(torch.cat([hidden[k] for k in (9, 18, 27)], dim=-1))
    return torch.cat(out, dim=0)

# The transformer, its modules made without memory: the file's tensors become the weights as they are.
with torch.device("meta"):
    model = flux2.Flux2(flux2.Klein4BParams())
model.load_state_dict(load_file(klein_path, device=dev), strict=True, assign=True)
model = model.to(dev, dt).eval()

# sampling.py's schedule.
def compute_empirical_mu(image_seq_len, num_steps):
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)

def get_schedule(num_steps, image_seq_len):
    mu = compute_empirical_mu(image_seq_len, num_steps)
    timesteps = torch.linspace(1, 0, num_steps + 1)
    return (math.exp(mu) / (math.exp(mu) + (1 / timesteps - 1) ** 1.0)).tolist()

# sampling.py's `denoise_cfg`, without reference images: txt is cat([the empty prompt's, the prompt's]).
def denoise_cfg(model, img, img_ids, txt, txt_ids, timesteps, guidance):
    img = torch.cat([img, img], dim=0)
    img_ids = torch.cat([img_ids, img_ids], dim=0)
    for t_curr, t_prev in zip(timesteps[:-1], timesteps[1:]):
        t_vec = torch.full((img.shape[0],), t_curr, dtype=img.dtype, device=img.device)
        pred = model(x=img, x_ids=img_ids, timesteps=t_vec, ctx=txt, ctx_ids=txt_ids, guidance=None)
        pred_uncond, pred_cond = pred.chunk(2)
        pred = pred_uncond + guidance * (pred_cond - pred_uncond)
        pred = torch.cat([pred, pred], dim=0)
        img = img + (t_prev - t_curr) * pred
    return img.chunk(2)[0]

# sampling.py's `denoise`, without reference images (Klein has no guidance embedding: its guidance input is unused).
def denoise(model, img, img_ids, txt, txt_ids, timesteps, guidance):
    for t_curr, t_prev in zip(timesteps[:-1], timesteps[1:]):
        t_vec = torch.full((img.shape[0],), t_curr, dtype=img.dtype, device=img.device)
        pred = model(x=img, x_ids=img_ids, timesteps=t_vec, ctx=txt, ctx_ids=txt_ids, guidance=None)
        img = img + (t_prev - t_curr) * pred
    return img

sample = denoise if distilled else denoise_cfg
prompts = [prompt] if distilled else ["", prompt]

gen = torch.Generator(device="cpu").manual_seed(2026)
noise = torch.randn(1, img, 128, generator=gen)
one = torch.arange(1)
x_ids = torch.cartesian_prod(one, torch.arange(side), torch.arange(side), one).float()[None].to(dev)
ctx_ids = torch.cartesian_prod(one, one, one, torch.arange(LENGTH)).float()[None].repeat(len(prompts), 1, 1).to(dev)
timesteps = get_schedule(steps, img)

def sync():
    torch.cuda.synchronize()

with torch.no_grad():
    sync(); start = time.perf_counter()
    ctx = states(encoder, prompts).to(dt)
    sync(); encoded = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    held = torch.cuda.memory_allocated()
    sync(); start = time.perf_counter()
    out = sample(model, noise.to(dt).to(dev), x_ids, ctx, ctx_ids, timesteps, guidance)
    sync(); sampled = time.perf_counter() - start
    peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.memory_reserved()
    if os.environ.get("KLEIN_SAMPLE_TIME_ONLY"):
        print(f"the sampling: {sampled:.2f} s, {sampled / steps * 1e3:.1f} ms a step ({steps} steps, {dt}, torch {torch.__version__})")
        sync(); start = time.perf_counter()
        sample(model, noise.to(dt).to(dev), x_ids, ctx, ctx_ids, timesteps, guidance)
        sync(); again = time.perf_counter() - start
        print(f"a second sampling: {again:.2f} s, {again / steps * 1e3:.1f} ms a step; {torch.cuda.max_memory_allocated() >> 20} MB at most in tensors")
        sys.exit(0)
    # The same in f32, the text encoder included: what both engines approximate.
    encoder = encoder.float()
    ctx_exact = states(encoder, prompts)
    del encoder
    torch.cuda.empty_cache()
    model = model.float()
    exact = sample(model, noise.to(dev), x_ids, ctx_exact, ctx_ids, timesteps, guidance)

size = exact.pow(2).mean().sqrt().item()
err = (out.float() - exact).pow(2).mean().sqrt().item()
how = "distilled, " + str(steps) + " steps without guidance" if distilled else f"base, {steps} steps at guidance {guidance}"
print(f"FLUX.2 Klein 4B {how}, {LENGTH} text + {img} image tokens, torch {torch.__version__}, {torch.cuda.get_device_name(0)}")
print(f"the prompts' states ({len(prompts)}): {encoded * 1e3:.0f} ms (the first calls of the encoder)")
print(f"the sampling: {sampled:.2f} s, {sampled / steps * 1e3:.1f} ms a step")
print(f"memory: {held / 2**20:.0f} MB of weights (both models) and inputs, {(peak - held) / 2**20:.0f} MB more at the peak, {reserved / 2**20:.0f} MB held by PyTorch")
print(f"final latents rms {size:.4f}; PyTorch in bf16 against f32: error {err:.5f}")
save_file({"noise": noise[0], "ctx": ctx.cpu(), "timesteps": torch.tensor(timesteps, dtype=torch.float64), "out": out[0].cpu(), "exact": exact[0].cpu()},
          out_path, metadata={"prompt": prompt, "guidance": str(guidance), "side": str(side), "passes": str(len(prompts))})
