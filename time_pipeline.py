"""Time each stage of the training pipeline on its own, to find the bottleneck.

Run from ~/data-store/implicit-posterior:
    python time_pipeline.py --naip /tmp/ip_data/<naip>.tif --prior /tmp/ip_data/<prior>.tif

Stage 1: raw rasterio window reads (also prints the file layout: tiled? compressed?)
Stage 2: torchgeo dataset access through your PriorDataModule
Stage 3: one forward + backward step of the FCN on random data on the GPU
"""

import argparse
import os
import random
import sys
import time

import rasterio
import torch
from rasterio.windows import Window

ap = argparse.ArgumentParser()
ap.add_argument("--naip", required=True)
ap.add_argument("--prior", required=True)
ap.add_argument("--patch-size", type=int, default=128)
ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--num-filters", type=int, default=128)
ap.add_argument("--n-classes", type=int, default=8)
ap.add_argument("--datamodule-dir", default="./qr_for_landcover/datamodules")
ap.add_argument("--scripts-dir", default="./qr_for_landcover/scripts")
args = ap.parse_args()
P = args.patch_size


def timed(fn, n):
    out = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return out


def report(name, ts):
    rest = sorted(ts[1:])
    print(f"  {name:34s} first = {ts[0] * 1000:9.1f} ms   median of rest = {rest[len(rest) // 2] * 1000:9.1f} ms")


print(f"CPUs: visible={os.cpu_count()} usable={len(os.sched_getaffinity(0))} torch threads={torch.get_num_threads()}")

print("\nStage 1: raw rasterio reads")
for label, path in (("naip", args.naip), ("prior", args.prior)):
    with rasterio.open(path) as src:
        keys = ("width", "height", "count", "dtype", "tiled", "blockxsize", "blockysize", "compress", "interleave")
        print(" ", label, {k: src.profile.get(k) for k in keys})

        def read(src=src):
            c, r = random.randint(0, src.width - P), random.randint(0, src.height - P)
            src.read(window=Window(c, r, P, P))

        report(f"read {label} window", timed(read, 21))

print("\nStage 2: torchgeo dataset access")
sys.path.insert(0, args.datamodule_dir)
from naip_lcmap_datamodule import PriorDataModule  # noqa: E402
from torchgeo.samplers import RandomPatchSampler  # noqa: E402

dm = PriorDataModule(pairs={"t": {"naip": args.naip, "prior": args.prior}}, train_splits=["t"],
                     patch_size=P, patches_per_tile=21, batch_size=21, num_workers=0)
dm.setup("fit")
t = time.perf_counter()
queries = list(RandomPatchSampler(dm.train_dataset, size=P, length=21))
print(f"  sampler: 21 queries in {(time.perf_counter() - t) * 1000:.1f} ms")
it = iter(queries)
report("dataset[query]", timed(lambda: dm.train_dataset[next(it)], 21))

print("\nStage 3: GPU")
if torch.cuda.is_available():
    sys.path.insert(0, args.scripts_dir)
    from fcn import FCN_modified  # noqa: E402

    torch.backends.cudnn.benchmark = True
    model = FCN_modified(in_channels=4, classes=args.n_classes, num_filters=args.num_filters, log_outputs=False).cuda()
    opt = torch.optim.Adam(model.parameters())
    x = torch.rand(args.batch_size, 4, P, P, device="cuda")

    def step():
        opt.zero_grad()
        model(x).mean().backward()
        opt.step()
        torch.cuda.synchronize()

    report(f"fwd+bwd, batch {args.batch_size}", timed(step, 6))
else:
    print("  no GPU visible")