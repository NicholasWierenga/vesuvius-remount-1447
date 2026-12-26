"""Run frozen local Reader v3, with reproducible single-view and mirror controls."""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch
from reader import Reader


def robust_lut(hist):
    """Exact quantiles for a byte patch, including interpolated order statistics."""
    gray = np.arange(256, dtype=np.float64)

    def percentile(v, h, q):
        pos = q * (int(h.sum()) - 1)
        a = int(pos)
        i, j = np.searchsorted(np.cumsum(h), [a, int(np.ceil(pos))], side="right")
        return v[i] + (pos - a) * (v[j] - v[i])

    lo, median, hi = [percentile(gray, hist, p) for p in (0.01, 0.5, 0.99)]
    clipped = np.clip(gray, np.float32(lo), np.float32(hi))
    dev = np.abs(clipped - median)
    idx = dev.argsort()
    spread = 1.4826 * percentile(dev[idx], hist[idx], 0.5)
    if spread < 1e-6:
        mean = np.average(gray, weights=hist)
        spread = np.sqrt(np.average((gray - mean) ** 2, weights=hist))
        if spread < 1e-6:
            spread = (hi - lo) * 0.5 if hi - lo >= 2e-6 else 1.0
    return ((clipped - median) / spread).astype(np.float32)


def starts(length, size):
    if length < size:
        raise ValueError("Panel must cover the tile")
    return sorted(set(range(0, length - size + 1, size // 2)) | {length - size})


def model(path):
    m = Reader(path).requires_grad_(False).eval().cuda()
    m.stem.to(memory_format=torch.channels_last_3d)
    m.flat.to(memory_format=torch.channels_last)
    return m


@torch.inference_mode()
def predict(m, stack, size=384, offset=0, mirror=True, batch=1, views=None):
    d, h, w = stack.shape
    center = d // 2 + offset
    if center < 8 or center + 8 >= d or stack.dtype != np.uint8:
        raise ValueError("Need 17 in-bounds uint8 planes")
    volume = stack[center - 8 : center + 9]
    positions = list(itertools.product(starts(h, size), starts(w, size)))
    hann = torch.hann_window(size, periodic=False)
    weight = torch.outer(hann, hann)
    weight = (weight / weight.max()).clamp_min(0.001).cuda()
    axes = ((), (-2,), (-1,), (-2, -1))
    if views is None:
        views = (0, 1, 2, 3) if mirror else (0,)
    layers = len(views)
    result = torch.zeros((layers, h, w), device="cuda")
    norm = torch.zeros((h, w), device="cuda")
    for k in range(0, len(positions), batch):
        tiles = positions[k : k + batch]
        a = np.stack([volume[:, y : y + size, x : x + size] for y, x in tiles])
        lut = np.stack([robust_lut(np.bincount(t.ravel(), minlength=256)) for t in a])
        index = torch.from_numpy(a).cuda().long()
        inputs = torch.from_numpy(lut).cuda().gather(1, index.flatten(1)).view_as(index)
        channels = []
        for flip in (axes[i] for i in views):
            with torch.autocast("cuda", dtype=torch.float16):
                p = m(inputs.flip(flip))
            channels.append(p.float().sigmoid().flip(flip))
        values = torch.stack(channels)
        for i, (y, x) in enumerate(tiles):
            result[:, y : y + size, x : x + size] += values[:, i] * weight
            norm[y : y + size, x : x + size] += weight
    result = (result / norm).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite network response")
    return result


def run(args):
    torch.cuda.set_per_process_memory_fraction(0.70)
    torch.set_num_threads(2)
    m = model(args.weights)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.stack:
        stack = np.load(path, mmap_mode="r")
        for size, offset in itertools.product(args.size, args.offset):
            dest = args.out / f"{path.stem}-{size}-{offset}.npy"
            if dest.exists():
                continue
            t = time.time()
            raw = predict(m, stack, size, offset, batch=args.batch)
            tmp = dest.with_suffix(".tmp.npy")
            np.save(tmp, raw)
            tmp.replace(dest)
            print(
                dest,
                raw.shape,
                "range",
                raw.min(),
                raw.max(),
                f"{time.time() - t:.2f}s",
                "GPU peak reserved",
                torch.cuda.max_memory_reserved() // 2**20,
                "MiB",
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("stack", nargs="+", type=Path)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--size", type=int, nargs="+", default=[384])
    p.add_argument("--offset", type=int, nargs="+", default=[0])
    run(p.parse_args())
