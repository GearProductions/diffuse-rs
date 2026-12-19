#!/bin/sh
# Fetch only the public files read by the two Rust importers and the adapters.
set -eu
cd "$(dirname "$0")/../.."
case "${1-}" in
    images|adapters|ltx) selection=$1 ;;
    *) echo "Usage: $0 images|adapters|ltx" >&2; exit 2 ;;
esac

verify() {
    actual=$(openssl dgst -sha256 -r "$1")
    if [ "${actual%% *}" != "$2" ]; then
        echo "SHA-256 mismatch for $1. Check the file and move it aside before retrying." >&2
        exit 1
    fi
}

while read -r pack sha size name; do
    case "$selection/$pack" in
        images/klein) source=mflux-community/flux2-klein-4b-mflux-bf16/resolve/45572819c402470e3b675e075015512a324055c3 ;;
        images/z-image) source=mflux-community/z-image-base-mflux-bf16/resolve/9176635a16e4ef773b7722a609a9540679ae1934 ;;
        adapters/adapters) source=alibaba-pai/Z-Image-Fun-Lora-Distill/resolve/f9a4db417ab7d8c1c5ffa9c0f03bdd72ae4a070c ;;
        ltx/ltx) source=reverie-studio/ltx-2.5-mlx-q4-distilled/resolve/b5f30d7f061f3ba1ff6e6d1695a31ff778127aa9 ;;
        *) continue ;;
    esac
    file="models/$pack/$name"
    echo "$file"
    if [ -f "$file" ]; then
        verify "$file" "$sha"
        continue
    fi
    mkdir -p "$(dirname "$file")"
    if [ ! -f "$file.part" ] || [ "$(wc -c <"$file.part")" -lt "$size" ]; then
        curl --fail --location --retry 4 --continue-at - --output "$file.part" "https://huggingface.co/$source/$name"
    fi
    verify "$file.part" "$sha"
    mv "$file.part" "$file"
done <scripts/metal/weights.txt
