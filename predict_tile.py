"""Run a trained model over a whole NAIP raster and write georeferenced outputs.

    python predict_tile.py --ckpt <.../last.ckpt> --naip <naip.tif> [--prior <prior.tif>] \
        [--out-dir <local folder>] [--copy-to <persistent folder>]

Writes (all on the NAIP's grid and CRS):
  q_probs.tif     per-class probabilities of the model q, float32, one band per class
  q_class.tif     most likely class per pixel (0..n-1; 255 where NAIP is nodata)
  r_probs.tif, r_class.tif   the same for r = z(q) * prior, only with --prior. Here z is
                  computed from the class totals of the WHOLE tile, not per batch.
  quicklook.png   downsampled NAIP | q | r side by side

Windows are processed a batch at a time, so memory stays small however big the tile is.
Works on local disk (/tmp) and, at the end, copies everything to <archive>/predictions/<run name>
(the archive is found from the checkpoint path; override with --copy-to).
"""

import argparse
import importlib
import os
import shutil
import sys
import time

import matplotlib
import numpy as np
import rasterio
import torch
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.windows import Window

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--naip", required=True)
ap.add_argument("--prior", default=None, help="also compute r = z(q) * prior (same grid as the NAIP)")
ap.add_argument("--out-dir", default=None, help="local working folder (default /tmp/ip_out/<run name>)")
ap.add_argument("--copy-to", default=None, help="default: <archive>/predictions/<run name>, found from the checkpoint path")
ap.add_argument("--archive-dir", default="/data-store/iplant/home/emilynagamoto/CIRES_IRP", help="used only if the checkpoint is not under <archive>/runs/<name>/output")
ap.add_argument("--window", type=int, default=256, help="model input size; each window yields window-2*pad new pixels")
ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--image-scale", type=float, default=255.0)
ap.add_argument("--prior-smooth", type=float, default=1e-4, help="same as prior_smoothing_constant in training")
ap.add_argument("--trainers-dir", default="./qr_for_landcover/trainers")
ap.add_argument("--task-module", default="naip_lcmap_learnonprior")
ap.add_argument("--task-class", default="PriorSegmentationTask")
ap.add_argument("--threads", type=int, default=2)
args = ap.parse_args()

ckpt_dir = os.path.dirname(os.path.abspath(args.ckpt))
parts = ckpt_dir.split(os.sep)
if len(parts) >= 4 and parts[-1] == "output" and parts[-3] == "runs":  # <archive>/runs/<name>/output
    run_name, archive = parts[-2], os.sep.join(parts[:-3])
else:
    run_name, archive = os.path.basename(ckpt_dir), args.archive_dir
out_dir = args.out_dir or os.path.join("/tmp/ip_out", run_name)
copy_to = args.copy_to or os.path.join(archive, "predictions", run_name)

torch.set_num_threads(args.threads)
os.makedirs(out_dir, exist_ok=True)

sys.path.insert(0, args.trainers_dir)
Task = getattr(importlib.import_module(args.task_module), args.task_class)
device = "cuda" if torch.cuda.is_available() else "cpu"
task = Task.load_from_checkpoint(args.ckpt, map_location=device).to(device).eval()
n, pad = task.hparams.n_classes, task.pad
inner = args.window - 2 * pad
assert inner > 0, "--window must be larger than twice the crop"


def grid(h, w, step):
    return [(r, c, min(step, h - r), min(step, w - c)) for r in range(0, h, step) for c in range(0, w, step)]


naip = rasterio.open(args.naip)
H, W = naip.height, naip.width
base = dict(driver="GTiff", height=H, width=W, crs=naip.crs, transform=naip.transform,
            tiled=True, blockxsize=256, blockysize=256, compress="deflate", BIGTIFF="IF_SAFER")
paths = {k: os.path.join(out_dir, k + ".tif") for k in ("q_probs", "q_class", "r_probs", "r_class")}

# ---- pass 1: q for every window --------------------------------------------------------
totals = np.zeros(n, dtype=np.float64)  # per-class sum of q over valid pixels, for z
wins = grid(H, W, inner)
t0 = time.time()
with rasterio.open(paths["q_probs"], "w", count=n, dtype="float32", predictor=3, **base) as qd, \
        rasterio.open(paths["q_class"], "w", count=1, dtype="uint8", nodata=255, **base) as qc:
    for i in range(0, len(wins), args.batch_size):
        chunk = wins[i:i + args.batch_size]
        x = np.stack([
            naip.read(window=Window(c - pad, r - pad, args.window, args.window), boundless=True, fill_value=0)
            for r, c, h, w in chunk
        ])
        xt = torch.from_numpy(x.astype(np.float32) / args.image_scale).to(device)
        with torch.no_grad():
            q = task._crop(task(xt)).cpu().numpy()  # (B, n, inner, inner)
        for (r, c, h, w), qi, xi in zip(chunk, q, x):
            qi = qi[:, :h, :w]
            ok = xi[:, pad:pad + h, pad:pad + w].sum(0) > 0  # False where NAIP is nodata
            totals += (qi * ok).sum(axis=(1, 2))
            cls = np.where(ok, qi.argmax(0), 255).astype(np.uint8)
            win = Window(c, r, w, h)
            qd.write(qi.astype(np.float32), window=win)
            qc.write(cls[None], window=win)
        if (i // args.batch_size) % 10 == 0:
            print(f"q: {min(i + args.batch_size, len(wins))}/{len(wins)} windows, {time.time() - t0:.0f} s", flush=True)
print("class totals of q over the tile:", np.round(totals / totals.sum(), 4))

# ---- pass 2: r = z(q) * prior, with z from the whole tile ------------------------------
if args.prior:
    prior = rasterio.open(args.prior)
    assert (prior.height, prior.width) == (H, W) and prior.transform == naip.transform, "prior must be on the NAIP grid"
    assert prior.count == n, f"prior has {prior.count} bands but the model has {n} classes"
    z_den = np.clip(totals, 1e-12, None)[:, None, None]
    with rasterio.open(paths["q_probs"]) as qs, rasterio.open(paths["q_class"]) as qcs, \
            rasterio.open(paths["r_probs"], "w", count=n, dtype="float32", predictor=3, **base) as rd, \
            rasterio.open(paths["r_class"], "w", count=1, dtype="uint8", nodata=255, **base) as rc:
        for r, c, h, w in grid(H, W, 512):
            win = Window(c, r, w, h)
            q = qs.read(window=win)
            ok = qcs.read(1, window=win) != 255
            p = np.nan_to_num(prior.read(window=win).astype(np.float32))
            p = p / np.clip(p.sum(0, keepdims=True), 1e-12, None)  # same preprocessing as the datamodule
            p = p + args.prior_smooth
            p = p / p.sum(0, keepdims=True)
            rr = (q / z_den) * p
            rr = rr / np.clip(rr.sum(0, keepdims=True), 1e-12, None)
            rd.write(rr.astype(np.float32), window=win)
            rc.write(np.where(ok, rr.argmax(0), 255).astype(np.uint8)[None], window=win)
    print("r written")

# ---- quick look ------------------------------------------------------------------------
step = max(1, max(H, W) // 900)
oh, ow = H // step, W // step
rgb = naip.read([1, 2, 3], out_shape=(3, oh, ow), resampling=Resampling.average)
panels = [("NAIP", np.clip(np.moveaxis(rgb, 0, -1) / args.image_scale, 0, 1))]
lut = np.vstack([task.palette, np.zeros((256 - n, 3))])  # 255 (nodata) is drawn black
for key, title in (("q_class", "q (model)"), ("r_class", "r = z(q) * prior")):
    if key == "r_class" and not args.prior:
        continue
    with rasterio.open(paths[key]) as s:
        panels.append((title, lut[s.read(1, out_shape=(oh, ow), resampling=Resampling.nearest)]))
fig, axs = plt.subplots(1, len(panels), figsize=(6 * len(panels), 7.5))
for ax, (title, img) in zip(np.atleast_1d(axs), panels):
    ax.imshow(img, interpolation="none")
    ax.set_title(title)
    ax.axis("off")
fig.legend(handles=[Patch(facecolor=task.palette[i], edgecolor="gray", label=nm) for i, nm in enumerate(task.class_names)],
           loc="lower center", ncol=min(n, 8), frameon=False)
fig.subplots_adjust(bottom=0.08)
fig.savefig(os.path.join(out_dir, "quicklook.png"), dpi=110, bbox_inches="tight")
print("quicklook.png written")

if copy_to:
    os.makedirs(copy_to, exist_ok=True)
    for name in [*(os.path.basename(p) for p in paths.values()), "quicklook.png"]:
        src_path = os.path.join(out_dir, name)
        if os.path.exists(src_path):
            shutil.copy2(src_path, copy_to)
    print("copied to", copy_to)
