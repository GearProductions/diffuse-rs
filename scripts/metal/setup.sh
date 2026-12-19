#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
if [ "$(uname -sm)" != 'Darwin arm64' ]; then
    echo 'Build the Metal backend in a native Apple Silicon shell.' >&2
    exit 1
fi
if ! command -v cargo >/dev/null 2>&1 && [ -f "$HOME/.cargo/env" ]; then
    . "$HOME/.cargo/env"
fi
cargo build --target-dir target/metal --release -p diffuse-cli
scripts/metal/diffuse gpu
