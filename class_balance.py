"""How balanced is the prior? Run: python class_balance.py /tmp/ip_data/<prior>.tif

For each band: the share of pixels where it is the prior's top class, and its mean
probability after per-pixel normalisation. Reads in strips, so memory stays small.
"""

import sys

import numpy as np
import rasterio
from rasterio.windows import Window

NAMES = ["Developed", "Cropland", "Grass/Shrub", "Tree Cover", "Water", "Wetland", "Ice/Snow", "Barren"]

with rasterio.open(sys.argv[1]) as src:
    top = np.zeros(src.count, dtype=np.int64)
    mean = np.zeros(src.count)
    total = 0
    for r0 in range(0, src.height, 512):
        h = min(512, src.height - r0)
        a = src.read(window=Window(0, r0, src.width, h)).astype(np.float32)  # (bands, h, width)
        top += np.bincount(a.argmax(0).ravel(), minlength=src.count)
        a /= np.clip(a.sum(0, keepdims=True), 1e-6, None)
        mean += a.sum(axis=(1, 2))
        total += h * src.width

print(f"{'band':>4s} {'name':14s} {'top-class share':>16s} {'mean prob':>10s}")
for i in range(len(top)):
    name = NAMES[i] if i < len(NAMES) else f"band_{i}"
    print(f"{i:4d} {name:14s} {top[i] / total:16.4f} {mean[i] / total:10.4f}")