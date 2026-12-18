"""Exposure over a long HDR render, as the zip's hdr_metrics.py measures it, and how far two renders are apart.

usage: python -s -I hdr_long_metrics.py <source.mp4> <width> <height> <frames> <exr dir> [<other exr dir>] [--joins 49,81,...]
Per frame: expo = mean log2(HDR luma) - mean log2(SDR linear luma) over the SDR mid-tones (0.08 < gray < 0.85);
its frame-to-frame change (flicker), at the joins against elsewhere; with a second render, the two apart in ACEScct.
"""
import subprocess
import sys

import numpy as np

src, w, h, n, exr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
other = sys.argv[6] if len(sys.argv) > 6 and not sys.argv[6].startswith("--") else None
joins = [int(j) for j in sys.argv[sys.argv.index("--joins") + 1].split(",")] if "--joins" in sys.argv else []


def raw(args, dtype, shape):
    out = subprocess.run(["ffmpeg", "-loglevel", "error", *args, "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=dtype).reshape(shape)


sdr = raw(["-i", src, "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24"], np.uint8, (n, h, w, 3))


def hdr(folder):
    a = raw(["-i", f"{folder}/frame_%05d.exr", "-f", "rawvideo", "-pix_fmt", "gbrpf32le"], "<f4", (n, 3, h, w))
    return np.clip(np.nan_to_num(np.stack([a[:, 2], a[:, 0], a[:, 1]], axis=-1)), 0, None)


def acescct(x):
    x = np.maximum(x, 1e-10)
    return np.where(x <= 0.0078125, 10.5402377416545 * x + 0.0729055341958355, (np.log2(x) + 9.72) / 17.52)


def expo(lin):
    out = []
    for t in range(n):
        s = sdr[t].astype(np.float32) / 255.0
        g = 0.299 * s[..., 0] + 0.587 * s[..., 1] + 0.114 * s[..., 2]
        sl = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
        ys = 0.2126 * sl[..., 0] + 0.7152 * sl[..., 1] + 0.0722 * sl[..., 2]
        y = 0.2722287 * lin[t, ..., 0] + 0.6740818 * lin[t, ..., 1] + 0.0536895 * lin[t, ..., 2]
        mid = (g > 0.08) & (g < 0.85)
        out.append(float(np.log2(y[mid] + 1e-4).mean() - np.log2(ys[mid] + 1e-4).mean()))
    return np.array(out)


def report(name, lin):
    e = expo(lin)
    jump = np.abs(np.diff(e))  # jump[t-1]: frame t-1 to t
    at = [jump[j - 1] for j in joins if 0 < j < n]
    rest = np.delete(jump, [j - 1 for j in joins if 0 < j < n])
    print(f"{name}: expo mean {e.mean():+.3f}, first 24 {e[:24].mean():+.3f}, last 24 {e[-24:].mean():+.3f} (drift {e[-24:].mean() - e[:24].mean():+.3f} stops)")
    print(f"    frame-to-frame change: median {np.median(rest):.4f}, 99th {np.percentile(rest, 99):.4f}, largest {rest.max():.4f}"
          + (f"; at the joins {', '.join(f'{x:.4f}' for x in at)} (largest {max(at) / np.median(rest):.1f}x the median)" if at else ""))
    p999 = np.percentile(lin.max(axis=-1), 99.9)
    print(f"    p99.9 of max(R,G,B) {p999:.2f}; above 1: {(lin.max(axis=-1) > 1).mean() * 100:.2f} %")
    return e


a = hdr(exr)
ea = report(exr, a)
if other:
    b = hdr(other)
    eb = report(other, b)
    d = acescct(a) - acescct(b)
    psnr = [-10 * np.log10((d[t] ** 2).mean()) for t in range(n)]
    print(f"apart in ACEScct: {-10 * np.log10((d ** 2).mean()):.2f} dB; by 24 frames: {' '.join(f'{np.mean(psnr[t:t + 24]):.1f}' for t in range(0, n, 24))}")
    print(f"exposure apart: mean {np.abs(ea - eb).mean():.3f} stops, largest {np.abs(ea - eb).max():.3f}")
