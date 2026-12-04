"""Where do the ~1.4 s per torchgeo sample go? Also compares the two rasters' georeferencing.

Run from ~/data-store/implicit-posterior:
    python profile_getitem.py --naip /tmp/ip_data/<naip>.tif --prior /tmp/ip_data/<prior>.tif
"""

import argparse
import cProfile
import pstats
import sys

import rasterio
from torchgeo.samplers import RandomPatchSampler

ap = argparse.ArgumentParser()
ap.add_argument("--naip", required=True)
ap.add_argument("--prior", required=True)
ap.add_argument("--patch-size", type=int, default=128)
ap.add_argument("--datamodule-dir", default="./qr_for_landcover/datamodules")
args = ap.parse_args()

for label, path in (("naip", args.naip), ("prior", args.prior)):
    with rasterio.open(path) as s:
        print(f"{label:6s} crs={s.crs} res={s.res} shape={s.shape}\n       transform={tuple(s.transform)[:6]}\n       bounds={tuple(s.bounds)}")

sys.path.insert(0, args.datamodule_dir)
from naip_lcmap_datamodule import PriorDataModule  # noqa: E402

dm = PriorDataModule(pairs={"t": {"naip": args.naip, "prior": args.prior}}, train_splits=["t"],
                     patch_size=args.patch_size, patches_per_tile=5, batch_size=5, num_workers=0)
dm.setup("fit")
ds = dm.train_dataset
queries = list(RandomPatchSampler(ds, size=args.patch_size, length=5))
ds[queries[0]]  # warm-up, not profiled

profiler = cProfile.Profile()
profiler.enable()
for q in queries[1:]:
    ds[q]
profiler.disable()
print("\nTop calls by cumulative time, 4 samples:")
pstats.Stats(profiler).sort_stats("cumulative").print_stats(18)