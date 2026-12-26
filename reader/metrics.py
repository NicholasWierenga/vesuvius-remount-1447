"""Certainty-masked, tie-aware panel statistics and paired spatial resampling."""

from pathlib import Path

import numpy as np
from PIL import Image
from render import PANELS


def labels(folder, panel):
    y, x, h, w = PANELS[panel]

    def crop(stem):
        with Image.open(Path(folder) / panel[:4] / "labels" / (stem + ".png")) as im:
            return np.asarray(im.crop((x, y, x + w, y + h)).convert("L"))

    return crop("inklabels") > 127, crop("mask") > 0


def quantize(score):
    if not np.isfinite(score).all():
        raise ValueError("Predictions must be finite")
    return np.uint8(np.clip(score * 255, 0, 255))


def histograms(ink, mask, score, block=256):
    if ink.shape != mask.shape or score.shape != mask.shape or score.dtype != np.uint8:
        raise ValueError("Need matched 2-D images and uint8 scores")
    blocks = []
    for i in range(0, ink.shape[0], block):
        for j in range(0, ink.shape[1], block):
            cut = np.s_[i : i + block, j : j + block]
            m = mask[cut]
            if m.any():
                ids = score[cut][m].astype(np.int32) + 256 * ink[cut][m].astype(
                    np.int32
                )
                blocks.append(np.bincount(ids, minlength=512).reshape(2, 256))
    if not blocks:
        raise ValueError("No supervised pixels")
    return np.asarray(blocks)


def measures(hist):
    neg, pos = np.moveaxis(np.asarray(hist, dtype=np.float64), -2, 0)
    n, p = neg.sum(-1), pos.sum(-1)
    if np.any((n == 0) | (p == 0)):
        raise ValueError("Need both classes")
    auc = ((np.cumsum(neg, -1) - neg * 0.5) * pos).sum(-1) / (n * p)
    tp = np.cumsum(pos[..., ::-1], -1)
    fp = np.cumsum(neg[..., ::-1], -1)
    ap = (pos[..., ::-1] * tp / np.maximum(1, tp + fp)).sum(-1) / p
    cutoff = np.argmax(tp >= 0.80 * p[..., None], axis=-1)
    fa80 = np.take_along_axis(fp, cutoff[..., None], axis=-1)[..., 0] / n
    return np.stack((auc, ap, fa80), -1)


def bootstrap(h, seed=0, draws=2000):
    # Shared deterministic resampling for every method in a panel.
    rng = np.random.default_rng(seed)
    n = len(h)
    ids = rng.integers(n, size=(draws, n))
    counts = np.zeros((draws, n), dtype=np.float64)
    np.add.at(counts, (np.arange(draws)[:, None], ids), 1)
    return measures((counts @ h.reshape(n, -1)).reshape(-1, 2, 256))


def summarize(ink, mask, prediction):
    h = histograms(ink, mask, quantize(prediction))
    return measures(h.sum(0))
