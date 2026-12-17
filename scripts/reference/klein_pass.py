# A reference for one whole pass of FLUX.2 Klein 4B's transformer: the published model's own code
# (black-forest-labs/flux2, src/flux2/model.py) on the model's weights, in bf16 as it is run, on seeded inputs.
# Writes the inputs, the result, and the same pass in f32 (what both engines approximate) to a safetensors file
# for the klein_pass example to compare with, and times the pass. Not part of the engine: it needs PyTorch,
# einops and safetensors, and runs on the machine that holds the weights.
#   python klein_pass.py <flux2's model.py> <weights.safetensors> <out.safetensors> [text tokens] [image side in tokens]
import importlib.util, statistics, sys, time, torch
from safetensors.torch import load_file, save_file

spec = importlib.util.spec_from_file_location("flux2_model", sys.argv[1])
flux2 = importlib.util.module_from_spec(spec)
sys.modules["flux2_model"] = flux2
spec.loader.exec_module(flux2)
weights, out_path = sys.argv[2], sys.argv[3]
txt = int(sys.argv[4]) if len(sys.argv) > 4 else 512
side = int(sys.argv[5]) if len(sys.argv) > 5 else 64
img, dt, dev = side * side, torch.bfloat16, "cuda"

torch.zeros(1, device=dev)  # CUDA started before anything is timed
start = time.perf_counter()
model = flux2.Flux2(flux2.Klein4BParams())
made = time.perf_counter() - start
# The weights straight to the card, the fastest way safetensors has, then handed to the model as they are.
start = time.perf_counter()
state = load_file(weights, device=dev)
model.load_state_dict(state, strict=True, assign=True)
del state
model = model.to(dev).eval()
torch.cuda.synchronize()
loaded = time.perf_counter() - start
assert next(model.parameters()).dtype == dt and next(model.parameters()).is_cuda

gen = torch.Generator(device="cpu").manual_seed(4321)
x = torch.randn(1, img, 128, generator=gen).to(dt).to(dev)
ctx = torch.randn(1, txt, 7680, generator=gen).to(dt).to(dev)
# A token's place: time, row, column, position in the text. 0.5 and its 1000 times are whole in bf16, so that
# the f32 pass sees the timestep the bf16 pass sees.
one = torch.arange(1)
x_ids = torch.cartesian_prod(one, torch.arange(side), torch.arange(side), one).float()[None].to(dev)
ctx_ids = torch.cartesian_prod(one, one, one, torch.arange(txt)).float()[None].to(dev)
timestep = 0.5
t = torch.full((1,), timestep, dtype=dt, device=dev)

def sync():
    torch.cuda.synchronize()

with torch.no_grad():
    torch.cuda.reset_peak_memory_stats()
    held = torch.cuda.memory_allocated()
    out = model(x, x_ids, t, ctx, ctx_ids, None)
    sync()
    peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.memory_reserved()
    # Settled: the median of five runs after two seconds of the same work.
    reps = 3
    def run():
        sync(); start = time.perf_counter()
        for _ in range(reps):
            model(x, x_ids, t, ctx, ctx_ids, None)
        sync(); return (time.perf_counter() - start) * 1e3 / reps
    start = time.perf_counter()
    while time.perf_counter() - start < 2.0:
        run()
    ms = statistics.median(run() for _ in range(5))
    vec = model.time_in(flux2.timestep_embedding(t, 256))
    model = model.float()
    exact = model(x.float(), x_ids, t.float(), ctx.float(), ctx_ids, None)

size = exact.pow(2).mean().sqrt().item()
err = (out.float() - exact).pow(2).mean().sqrt().item()
print(f"FLUX.2 Klein 4B, {txt} text + {img} image tokens, torch {torch.__version__}, {torch.cuda.get_device_name(0)}")
print(f"loading: {made:.2f} s to make the model's modules, {loaded:.2f} s for the weights to the card")
print(f"the pass: {ms:.2f} ms settled")
print(f"memory: {held / 2**20:.0f} MB of weights and inputs, {(peak - held) / 2**20:.0f} MB more at the peak, {reserved / 2**20:.0f} MB held by PyTorch")
print(f"result rms {size:.4f}; PyTorch in bf16 against f32: error {err:.5f}")
save_file({
    "x": x[0].cpu(), "ctx": ctx[0].cpu(), "places": torch.cat((ctx_ids[0], x_ids[0])).cpu(),
    "timestep": torch.tensor([timestep]), "vec": vec[0].cpu(), "out": out[0].cpu(), "exact": exact[0].cpu(),
}, out_path)
