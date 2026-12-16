#!/usr/bin/env bash
# Runs a cargo command on the GPU test machine, on a copy of this working tree.
#
#   DIFFUSE_REMOTE=user@host scripts/remote.sh run --release -p diffuse-vk --example probe
#
# The tree (tracked or not, .gitignore respected) is copied to <root>/src there, and built into <root>/target:
# never into a CI runner's folders. DIFFUSE_REMOTE_ROOT moves the root (default C:/diffuse-rs-dev). The remote shell
# is Git Bash. Nothing GPU-heavy belongs on a workstation whose GPU drives its display; that is what this is for.
set -euo pipefail
: "${DIFFUSE_REMOTE:?set DIFFUSE_REMOTE to the test machine (user@host)}"
root="${DIFFUSE_REMOTE_ROOT:-/c/diffuse-rs-dev}"
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here"
command -v tar >/dev/null && command -v ssh >/dev/null && command -v git >/dev/null || { echo "tar, ssh and git are needed" >&2; exit 1; }
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR)
# The files git knows or would add: the tree without build output, weights or editor folders.
git ls-files -z --cached --others --exclude-standard |
    tar czf - --null -T - |
    ssh "${ssh_opts[@]}" "$DIFFUSE_REMOTE" "mkdir -p $root/src.new && tar xzf - -C $root/src.new && rm -rf $root/src.old && { [ ! -d $root/src ] || mv $root/src $root/src.old; } && mv $root/src.new $root/src"
quoted=""
for a in "$@"; do quoted+=" $(printf '%q' "$a")"; done
ssh "${ssh_opts[@]}" "$DIFFUSE_REMOTE" "cd $root/src && CARGO_TARGET_DIR=$root/target cargo$quoted"
