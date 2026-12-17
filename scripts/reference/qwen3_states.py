# A reference for FLUX.2 Klein's text encoder: Qwen3-4B under `transformers`, on the model's weights, in bf16,
# called as the published pipeline calls it (black-forest-labs/flux2, src/flux2/text_encoder.py: the prompt in
# the chat template without thinking, padded to 512 tokens, the states after layers 9, 18 and 27 joined). Writes
# the ids, the states and the same in f32 to a safetensors file for the qwen3_states example to compare with,
# and times the encoder. Not part of the engine: it needs PyTorch, transformers and safetensors.
#   python qwen3_states.py <qwen_3_4b.safetensors> <the tokenizer's folder> <out.safetensors> [prompt] [z-image]
# With `z-image`, as Z-Image's pipeline calls it instead (diffusers' pipeline_z_image.py): the template with
# thinking, the state after layer 35 alone (`hidden_states[-2]`), of which Z-Image reads the prompt's tokens.
# The tokenizer's folder is Qwen/Qwen3-4B's own (its chat template is what wraps the prompt): not this
# repository's assets, whose tokenizer_config.json carries an older model's template beside the same vocabulary.
import statistics, sys, time, torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

weights, tokenizer_dir, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
prompt = sys.argv[4] if len(sys.argv) > 4 else "A red fox asleep on a mossy stone wall at dawn, mist in the valley behind, 85 mm photograph"
z_image = len(sys.argv) > 5 and sys.argv[5] == "z-image"
dt, dev, LAYERS, LENGTH = torch.bfloat16, "cuda", [35] if z_image else [9, 18, 27], 512

tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=z_image)
inputs = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=LENGTH)
ids, mask = inputs["input_ids"].to(dev), inputs["attention_mask"].to(dev)

# Qwen3-4B's sizes, as its weight file has them.
config = Qwen3Config(vocab_size=151936, hidden_size=2560, intermediate_size=9728, num_hidden_layers=36, num_attention_heads=32,
                     num_key_value_heads=8, head_dim=128, max_position_embeddings=40960, rms_norm_eps=1e-6, rope_theta=1000000.0,
                     hidden_act="silu", attention_bias=False)
torch.zeros(1, device=dev)
# The modules made without memory or initial values (which take ten minutes for 4 billion weights on the CPU):
# the file's tensors become the weights as they are.
with torch.device("meta"):
    model = Qwen3Model(config)
start = time.perf_counter()
state = {k.removeprefix("model."): v for k, v in load_file(weights, device=dev).items()}
model.load_state_dict(state, strict=True, assign=True)
del state
# (The rotation's frequencies are no weights: made again, with memory this time.)
model.rotary_emb = type(model.rotary_emb)(config=config)
model = model.to(dev).eval()
torch.cuda.synchronize()
loaded = time.perf_counter() - start
assert next(model.parameters()).dtype == dt and next(model.parameters()).is_cuda
frequency = model.rotary_emb.inv_freq[1].item()
assert abs(frequency - 1e6 ** (-2 / 128)) < 1e-6, frequency

def states(m):
    out = m(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
    return torch.cat([out.hidden_states[k] for k in LAYERS], dim=-1)[0]

def settled(fn):
    def run():
        torch.cuda.synchronize(); start = time.perf_counter()
        for _ in range(3):
            fn()
        torch.cuda.synchronize(); return (time.perf_counter() - start) * 1e3 / 3
    start = time.perf_counter()
    while time.perf_counter() - start < 2.0:
        run()
    return statistics.median(run() for _ in range(5))

with torch.no_grad():
    torch.cuda.reset_peak_memory_stats()
    held = torch.cuda.memory_allocated()
    out = states(model)
    torch.cuda.synchronize()
    peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.memory_reserved()
    whole = settled(lambda: states(model))
    model = model.float()
    exact = states(model)

count = int(mask.sum().item())
size = exact.pow(2).mean().sqrt().item()
err = (out.float() - exact).pow(2).mean().sqrt().item()
print(f"Qwen3-4B as {'Z-Image' if z_image else 'FLUX.2 Klein'}'s text encoder, {count} tokens of prompt in {LENGTH}, transformers {__import__('transformers').__version__}, torch {torch.__version__}")
print(f"loading: {loaded:.2f} s for the weights to the card")
print(f"the encoder: {whole:.2f} ms settled, as the pipeline runs it: all 36 layers, of which the states need {max(LAYERS)}")
print(f"memory: {held / 2**20:.0f} MB of weights, {(peak - held) / 2**20:.0f} MB more at the peak, {reserved / 2**20:.0f} MB held by PyTorch")
print(f"states rms {size:.4f}; PyTorch in bf16 against f32: error {err:.5f}")
save_file({"ids": ids[0].cpu(), "mask": mask[0].cpu(), "states": out.cpu(), "exact": exact.cpu()}, out_path, metadata={"prompt": prompt, "model": "z-image" if z_image else "klein"})
