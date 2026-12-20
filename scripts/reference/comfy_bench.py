# Times a ComfyUI workflow as ComfyUI runs it: a ComfyUI checkout started as a server on this machine only, the
# workflow (API format) posted once cold, every model read from the disk, then `runs` times warm, with only the
# seed changed (ComfyUI keeps the models and the prompt's encoding, as a user's session does). Each run's time is
# ComfyUI's own (from its execution's start to its success); its log goes to <out>.log. Not part of the engine.
#   python -s comfy_bench.py <comfyui folder> <models.yaml> <workflow.json> <seed node>:<input> <out.json> [runs] [port]
# <models.yaml> is ComfyUI's extra_model_paths.yaml: where the model files are. The pictures go to <out>-files.
# COMFY_BENCH_ARGS: more of ComfyUI's own options, as one string (for example "--fast").
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

comfy, paths, workflow_path, seed_at, out = sys.argv[1:6]
paths = str(Path(paths).resolve())
runs = int(sys.argv[6]) if len(sys.argv) > 6 else 3
port = int(sys.argv[7]) if len(sys.argv) > 7 else 8199
node, field = seed_at.split(":")
workflow = json.loads(Path(workflow_path).read_text())
work = Path(out).resolve().with_suffix("")
folder = Path(str(work) + "-files")
for sub in ("output", "input", "temp", "user"):
    (folder / sub).mkdir(parents=True, exist_ok=True)
log = open(str(work) + ".log", "w")
# A portable ComfyUI's Python puts its own ComfyUI folder on the path (its ._pth file), and would import that one
# and its custom nodes in place of the checkout's: the path is set to the checkout alone before main.py runs. No
# custom nodes, no bytecode written: nothing outside the checkout and <out>-files is written. COMFY_BENCH_PATH (folders
# written as a PATH is) goes first: packages the checkout needs newer than the Python's own, installed apart.
comfy = str(Path(comfy).resolve())
extra = [p for p in os.environ.get("COMFY_BENCH_PATH", "").split(os.pathsep) if p]
arguments = ["main.py", "--listen", "127.0.0.1", "--port", str(port), "--disable-auto-launch", "--disable-all-custom-nodes",
             "--extra-model-paths-config", paths, "--output-directory", str(folder / "output"),
             "--input-directory", str(folder / "input"), "--temp-directory", str(folder / "temp"),
             "--user-directory", str(folder / "user")] + os.environ.get("COMFY_BENCH_ARGS", "").split()
launch = (
    "import sys, runpy\n"
    f"home = {comfy!r}\n"
    f"sys.path = [home] + {extra!r} + [p for p in sys.path if not p.rstrip('\\\\/').lower().endswith('comfyui')]\n"
    f"sys.argv = {arguments!r}\n"
    "runpy.run_path('main.py', run_name='__main__')\n"
)
server = subprocess.Popen([sys.executable, "-s", "-B", "-c", launch], cwd=comfy, stdout=log, stderr=subprocess.STDOUT,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
base = f"http://127.0.0.1:{port}"


def ask(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as answer:
        return json.loads(answer.read())


try:
    started = time.time()
    while True:
        try:
            ask("/system_stats")
            break
        except OSError:
            if server.poll() is not None or time.time() - started > 300:
                raise SystemExit(f"ComfyUI did not start; see {work}.log")
            time.sleep(1)
    print(f"ComfyUI up in {time.time() - started:.1f} s")
    results = []
    for run in range(runs + 1):
        workflow[node]["inputs"][field] = 1 + run
        posted = time.time()
        prompt_id = ask("/prompt", {"prompt": workflow})["prompt_id"]
        while True:
            history = ask(f"/history/{prompt_id}")
            if prompt_id in history and history[prompt_id].get("status", {}).get("completed") is not None:
                break
            if server.poll() is not None:
                raise SystemExit(f"ComfyUI stopped; see {work}.log")
            time.sleep(0.2)
        status = history[prompt_id]["status"]
        stamps = {name: data.get("timestamp") for name, data in status.get("messages", [])}
        if status.get("status_str") != "success":
            raise SystemExit(f"run {run}: {status}")
        took = (stamps["execution_success"] - stamps["execution_start"]) / 1000
        kind = "cold" if run == 0 else "warm"
        print(f"run {run} ({kind}): {took:.2f} s (posted to done {time.time() - posted:.2f} s)")
        results.append({"run": run, "kind": kind, "seconds": took})
    Path(out).write_text(json.dumps({"workflow": workflow_path, "runs": results}, indent=1))
finally:
    server.terminate()
    try:
        server.wait(30)
    except subprocess.TimeoutExpired:
        server.kill()
