#!/bin/sh
# Fetch the public packs for the Rust importers, adapters or upscalers.
set -eu
cd "$(dirname "$0")/../.."
case "${1-}" in
    images|adapters|ltx|diffusion|flash|4b|moss) selection=$1 ;;
    *) echo "Usage: $0 images|adapters|ltx|diffusion|flash|4b|moss" >&2; exit 2 ;;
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
        ltx/ltx|diffusion/diffusion) source=reverie-studio/ltx-2.5-mlx-q4-distilled/resolve/b5f30d7f061f3ba1ff6e6d1695a31ff778127aa9 ;;
        flash/native/Kandinsky-ImageSR-2.0-Flash) source=kandinskylab/Kandinsky-ImageSR-2.0-Flash/resolve/18fa6a871d88c80bc02c92cfe36e8d8eaf98bff6 ;;
        4b/native/Kandinsky-ImageSR-2.0) source=kandinskylab/Kandinsky-ImageSR-2.0/resolve/8282a763d733ca85c05ec239f0b8056b8248c0bd ;;
        moss/native/MOSS-Image-SFT) source=OpenMOSS-Team/MOSS-Image-SFT/resolve/f972bd4b4b9e3852133cc5da954d87bc32cd8fb9 ;;
        *) continue ;;
    esac
    if [ "$pack" = diffusion ]; then pack=ltx; fi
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
