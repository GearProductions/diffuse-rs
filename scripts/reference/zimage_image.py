# Z-Image from a prompt to a picture with diffusers' own pipeline, for comparing the engine's `diffuse image
# --model z-image` with: the prompt through Qwen3-4B under transformers (the pipeline's encode_prompt), then
# ZImagePipeline's sampling and FLUX.1's decoder, each model on the card in turn as the engine does it (the three
# together do not fit 24 GB beside what PyTorch keeps). Times each part. Not part of the engine.
#   python zimage_image.py <qwen_3_4b.safetensors> <tokenizer folder> <Z-Image folder> <out.png> [prompt] [side] [steps] [guidance]
import sys, time, torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImagePipeline, ZImageTransformer2DModel

qwen, tok_dir, folder, out = sys.argv[1:5]
prompt = sys.argv[5] if len(sys.argv) > 5 else "A red fox asleep on a mossy stone wall at dawn, mist in the valley behind, 85 mm photograph"
side = int(sys.argv[6]) if len(sys.argv) > 6 else 512
steps = int(sys.argv[7]) if len(sys.argv) > 7 else 50
guidance = float(sys.argv[8]) if len(sys.argv) > 8 else 5.0
dev, dt = "cuda", torch.bfloat16
sync = torch.cuda.synchronize
times = {}

start = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(tok_dir)
config = Qwen3Config(vocab_size=151936, hidden_size=2560, intermediate_size=9728, num_hidden_layers=36, num_attention_heads=32,
                     num_key_value_heads=8, head_dim=128, max_position_embeddings=40960, rms_norm_eps=1e-6, rope_theta=1000000.0,
                     hidden_act="silu", attention_bias=False)
with torch.device("meta"):
    encoder = Qwen3Model(config)
encoder.load_state_dict({k.removeprefix("model."): v for k, v in load_file(qwen, device=dev).items()}, strict=True, assign=True)
encoder.rotary_emb = type(encoder.rotary_emb)(config=config)
encoder = encoder.to(dev).eval()
sync(); times["text encoder loaded"] = time.perf_counter() - start


def encode(text):
    # As ZImagePipeline's encode_prompt: the template with thinking, 512 tokens at most, the state after layer 35
    # of the prompt's own tokens.
    wrapped = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    inputs = tokenizer([wrapped], padding="max_length", max_length=512, truncation=True, return_tensors="pt").to(dev)
    states = encoder(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask.bool(), output_hidden_states=True).hidden_states[-2]
    return states[0][inputs.attention_mask[0].bool()]


with torch.inference_mode():
    start = time.perf_counter()
    positive, negative = encode(prompt), encode("")
    sync(); times["the prompt read"] = time.perf_counter() - start
del encoder
torch.cuda.empty_cache()

start = time.perf_counter()
transformer = ZImageTransformer2DModel.from_pretrained(f"{folder}/transformer", torch_dtype=dt).to(dev)
vae = AutoencoderKL.from_pretrained(f"{folder}/vae", torch_dtype=dt).to(dev)
scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, use_dynamic_shifting=False, shift=6.0)
pipe = ZImagePipeline(scheduler=scheduler, vae=vae, text_encoder=None, tokenizer=None, transformer=transformer)
pipe.set_progress_bar_config(disable=True)
sync(); times["transformer and decoder loaded"] = time.perf_counter() - start

with torch.inference_mode():
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    image = pipe(prompt_embeds=[positive], negative_prompt_embeds=[negative], height=side, width=side, num_inference_steps=steps,
                 guidance_scale=guidance, generator=torch.Generator(dev).manual_seed(1)).images[0]
    sync(); times[f"{steps} guided steps and the decoding"] = time.perf_counter() - start
image.save(out)
print(f"Z-Image with diffusers {__import__('diffusers').__version__}, torch {torch.__version__}, {torch.cuda.get_device_name(0)}: {side} x {side}, {len(positive)} prompt tokens")
for what, took in times.items():
    print(f"  {what}: {took:.1f} s")
print(f"  {torch.cuda.max_memory_allocated() >> 20} MB at most in tensors during the sampling")
print(f"written: {out}")
