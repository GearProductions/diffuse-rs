# The regression suite: every model's check against its reference, its speed and its pictures, on a test machine,
# against the numbers recorded there before. Not part of the engine; Python's standard library and ssh only.
#
#   python scripts/regress.py <machine> [--record] [--only a,b] [--build]
#
# <machine> is a key of tests/regress/machines.json (not in the repository: how to reach each test machine, where
# its models and reference files are; tests/regress/machines.example.json shows the form). The checks are in
# tests/regress/suite.json, each a few lines of bash run on the machine through its GPU guard, after the files it
# names are found there. What a check says is read from its output:
#
#   - "WRONG" anywhere, or a non-zero exit: it fails;
#   - every "diffuse-rs   error <x>" (the engine's distance from the reference in f32, in order): `error 1`, `error 2`...,
#     and the check's own `errors` (a name and a pattern whose first group is a distance): fail when above the
#     recorded one by more than 2 %; its `scores` (decibels: higher is better) when lower by more than 0.5 %;
#   - the check's own `times` (a name and a pattern whose first group is milliseconds or seconds): fail when slower
#     than recorded by more than its `slower` (6 % unless said);
#   - every "sha256 <digest> <name>" line (pictures, sounds): fail when not the recorded digest, bit for bit.
#
# --record writes what was measured as the machine's baseline (tests/regress/baseline-<machine>.json), for a
# change that moves the numbers on purpose; say so in its commit. Faster or more accurate than recorded is said,
# and is not a failure: record it once it holds.
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

here = Path(__file__).resolve().parent.parent
folder = here / "tests" / "regress"
QUIET = re.compile(r"post-quantum|store now, decrypt later|upgraded|^\*\*")
ERROR = re.compile(r"^\s*diffuse-rs\s+error\s+([0-9.eE+-]+|NaN|inf)", re.M)
DIGEST = re.compile(r"^sha256 ([0-9a-f]{64}) (\S+)", re.M)


def remote(machine, command, timeout):
    """One command on the machine; its output, without ssh's warnings, and its exit code."""
    try:
        done = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", machine["ssh"], command],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout} s", 124
    lines = [l for l in (done.stdout + done.stderr).splitlines() if not QUIET.search(l)]
    return "\n".join(lines), done.returncode


def upload(machine, text, to):
    """A script onto the machine: through ssh's input where its shell is bash, by scp where it is PowerShell."""
    data = text.replace("\r\n", "\n").encode()
    if machine.get("shell", "bash") == "bash":
        subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", machine["ssh"], f"mkdir -p $(dirname {to}) && cat > {to}"],
                       input=data, check=True, capture_output=True)
    else:
        with tempfile.NamedTemporaryFile("wb", suffix=".sh", delete=False) as f:
            f.write(data)
        try:
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", f.name, f"{machine['ssh']}:{to}"], check=True, capture_output=True)
        finally:
            Path(f.name).unlink()


def measure(check, output):
    """What a check's output says: its errors, times and digests."""
    found = {}
    for i, m in enumerate(ERROR.finditer(output), 1):
        found[f"error {i}"] = float(m.group(1))
    # (Each pattern's first match; every match where the pattern names more than one, numbered.)
    for kind in ("time", "error", "score"):
        for name, pattern in check.get(kind + "s", {}).items():
            for i, m in enumerate(re.finditer(pattern, output, re.M), 1):
                found[f"{kind} {name}" + (f" {i}" if i > 1 else "")] = float(m.group(1))
    for m in DIGEST.finditer(output):
        found[f"sha256 {m.group(2).lstrip('*')}"] = m.group(1)
    return found


def judge(check, now, before):
    """(failures, betters, news): what moved against the recorded numbers."""
    failures, betters, news = [], [], []
    slower = check.get("slower", 0.06)
    for key, value in now.items():
        if key not in before:
            news.append(f"{key} = {value}")
            continue
        was = before[key]
        if key.startswith("sha256"):
            if value != was:
                failures.append(f"{key}: not the recorded output")
        elif key.startswith("error"):
            if not value <= was * 1.02 + 1e-6:
                failures.append(f"{key}: {value:.5g}, recorded {was:.5g}")
            elif value < was * 0.98:
                betters.append(f"{key}: {value:.5g}, recorded {was:.5g}")
        elif key.startswith("score"):
            if not value >= was - 0.005 * abs(was):
                failures.append(f"{key}: {value:.5g}, recorded {was:.5g}")
            elif value > was + 0.005 * abs(was):
                betters.append(f"{key}: {value:.5g}, recorded {was:.5g}")
        elif key.startswith("time"):
            if value > was * (1 + slower):
                failures.append(f"{key}: {value:.4g}, recorded {was:.4g} ({100 * (value / was - 1):+.1f} %)")
            elif value < was * (1 - slower):
                betters.append(f"{key}: {value:.4g}, recorded {was:.4g} ({100 * (value / was - 1):+.1f} %)")
    for key in before:
        if key not in now:
            failures.append(f"{key}: not said any more")
    return failures, betters, news


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("machine")
    parser.add_argument("--record", action="store_true", help="write what is measured as the machine's baseline")
    parser.add_argument("--only", help="the checks to run, by name, comma-separated")
    parser.add_argument("--build", action="store_true", help="build the checks there first (scripts/remote.sh)")
    args = parser.parse_args()

    machines = json.loads((folder / "machines.json").read_text(encoding="utf-8"))
    machine = machines[args.machine]
    suite = json.loads((folder / "suite.json").read_text(encoding="utf-8"))
    baseline_path = folder / f"baseline-{args.machine}.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    only = set(args.only.split(",")) if args.only else None
    checks = [c for c in suite["checks"] if (only is None or c["name"] in only) and args.machine in c["machines"]]
    if only and len(checks) != len(only):
        sys.exit(f"no such checks for {args.machine}: {sorted(only - {c['name'] for c in checks})}")
    variables = machine["vars"]

    if args.build:
        env = {"DIFFUSE_REMOTE": machine["ssh"], **({"DIFFUSE_REMOTE_BASH": machine["bash"]} if machine.get("bash") else {})}
        # (On Windows, Git's bash: the bash on the PATH may be WSL's, which knows neither these paths nor ssh's keys.)
        git_bash = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git" / "bin" / "bash.exe"
        bash = str(git_bash) if os.name == "nt" and git_bash.exists() else "bash"
        built = subprocess.run([bash, (here / "scripts" / "remote.sh").as_posix(), *suite["build"]], env={**os.environ, **env})
        if built.returncode:
            sys.exit("the build failed")

    root = machine["root"]
    results, failed, skipped = {}, [], []
    for check in checks:
        name = check["name"]
        missing = [v for v in check.get("needs", []) if v not in variables]
        if missing:
            print(f"-- {name}: skipped, the machine names no {', '.join(missing)}")
            skipped.append(name)
            continue
        # The check's lines in a shell that stops at the first that fails, its exit said after it (the GPU guard
        # that runs the script does not pass it on).
        lines = [f"cd {root}"] + [f"export {k}={json.dumps(v)}" for k, v in variables.items()]
        lines += ["(", "set -eo pipefail", check["run"], ")", 'echo "check exit $?"']
        # (Where the shell is PowerShell, scp writes the script by its Windows path and bash runs it by its own.)
        script = f"{root}/regress/{name}.sh"
        upload(machine, "\n".join(lines) + "\n", f"{machine.get('upload_root', root)}/regress/{name}.sh")
        began = time.time()
        output, code = remote(machine, machine["run"].format(name=name, script=script), check.get("timeout", 900))
        took = time.time() - began
        if "GPU busy: not run" in output:
            print(f"-- {name}: not run, the card is busy")
            failed.append(name)
            continue
        now = measure(check, output)
        results[name] = now
        failures = []
        exited = re.search(r"^check exit (\d+)", output, re.M)
        if not exited or exited.group(1) != "0":
            failures.append(f"exit {exited.group(1) if exited else '(none said; ssh ' + str(code) + ')'}")
        errors = re.search(r"driver errors during this: (\d+)", output)
        if errors and errors.group(1) != "0":
            failures.append(f"driver errors: {errors.group(1)}")
        if re.search(r"\bWRONG\b|OTHER LATENTS|NOT the reference", output):
            failures.append("the check says WRONG")
        moved, betters, news = judge(check, now, baseline.get(name, {}))
        # Slower and nothing else: run once more, each time its faster run's (a test machine's other work, a
        # card still at its idle clocks, slows one run; a regression slows both).
        if moved and not failures and all(m.startswith("time") for m in moved):
            print(f"   ({name}: slower than recorded, run again)")
            again, _ = remote(machine, machine["run"].format(name=name, script=script), check.get("timeout", 900))
            second = measure(check, again)
            if "GPU busy: not run" not in again and not re.search(r"\bWRONG\b", again):
                now = {k: min(v, second.get(k, v)) if k.startswith("time") else v for k, v in now.items()}
                results[name] = now
                moved, betters, news = judge(check, now, baseline.get(name, {}))
        # (Recorded on purpose, what moved is said, and is not a failure.)
        if args.record:
            moved, news = [], [f"moved, {m}" for m in moved] + news
        failures += moved
        verdict = "FAILED" if failures else "ok"
        print(f"-- {name}: {verdict} ({took:.0f} s; {len(now)} numbers)")
        for f in failures:
            print(f"     ! {f}")
        for b in betters:
            print(f"     + {b}")
        for n in news:
            print(f"     new: {n}")
        log = here / "out" / "regress" / f"{args.machine}-{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(output, encoding="utf-8")
        if failures:
            failed.append(name)
            print(f"     its output: {log}")

    if args.record:
        recorded = {**baseline, **{k: v for k, v in results.items() if k not in failed}}
        new = baseline_path.with_suffix(".json.new")
        new.write_text(json.dumps(recorded, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        new.replace(baseline_path)
        print(f"recorded: {baseline_path} ({len(results) - len([f for f in failed if f in results])} checks)")
    ran = len(checks) - len(skipped)
    print(f"{ran - len(failed)} of {ran} checks ok" + (f"; failed: {', '.join(failed)}" if failed else "") + (f"; skipped: {', '.join(skipped)}" if skipped else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
