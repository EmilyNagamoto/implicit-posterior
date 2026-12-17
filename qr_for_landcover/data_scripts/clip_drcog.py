"""Reproject and clip a raster onto the exact pixel grid of a reference GeoTIFF.

Install once:  pip install rasterio numpy
Run:           python match_raster.py
"""
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.coords import disjoint_bounds

# ---------- EDIT THESE ----------
REF_PATH = "/home/jovyan/data-store/data/iplant/home/emilynagamoto/NAIP_LCMAP/eldorado_co_m_3910506_nw_13_1_20110730_20111004_image.tif"        # raster to match
SRC_PATH = "/home/jovyan/data-store/data/iplant/home/emilynagamoto/DRCOG/LULC_2020_DRCOG.tif"    # raster to change
OUT_PATH = "/home/jovyan/data-store/data/iplant/home/emilynagamoto/DRCOG/LULC_2020_DRCOG_clipped_eldorado.tif"
RESAMPLING = Resampling.nearest
OUT_NODATA = None             # None = use source nodata, or pick one automatically
MASK_TO_REF = True            # also blank pixels that are NoData in the reference
# --------------------------------


def describe(name, ds):
    units = ds.crs.units_factor[0] if ds.crs else "unknown"
    print(f"\n{name}\n  CRS: {ds.crs}\n  units: {units}\n  pixel size: {ds.res}"
          f"\n  width x height: {ds.width} x {ds.height}\n  bounds: {tuple(ds.bounds)}"
          f"\n  bands: {ds.count}, dtype: {ds.dtypes[0]}, nodata: {ds.nodata}")


with rasterio.open(SRC_PATH) as src, rasterio.open(REF_PATH) as ref:
    describe("SOURCE", src)
    describe("REFERENCE", ref)

    # Pre-checks
    if src.crs is None or ref.crs is None:
        raise SystemExit("STOP: a file has no CRS defined. Find the correct CRS first.")
    src_in_ref = transform_bounds(src.crs, ref.crs, *src.bounds, densify_pts=21)
    if disjoint_bounds(src_in_ref, tuple(ref.bounds)):
        raise SystemExit("STOP: the rasters do not overlap. Check that both CRS are correct.")

    dtype = src.dtypes[0]
    nodata = OUT_NODATA if OUT_NODATA is not None else src.nodata
    if nodata is None:
        nodata = -9999 if np.issubdtype(np.dtype(dtype), np.signedinteger) and dtype != "int8" \
            or dtype.startswith("float") else int(np.iinfo(dtype).max)
        print(f"\nSource has no NoData value; using {nodata}. Make sure it is not a real value.")

    profile = dict(driver="GTiff", crs=ref.crs, transform=ref.transform,
                   width=ref.width, height=ref.height, count=src.count, dtype=dtype,
                   nodata=nodata, tiled=True, blockxsize=512, blockysize=512,
                   compress="deflate", BIGTIFF="IF_SAFER")

    # The virtual warp does reprojection + clipping + alignment in one step
    with WarpedVRT(src, crs=ref.crs, transform=ref.transform, width=ref.width,
                   height=ref.height, resampling=RESAMPLING, src_nodata=src.nodata,
                   nodata=nodata, warp_mem_limit=256) as vrt, \
         rasterio.open(OUT_PATH, "w", **profile) as out:
        windows = [w for _, w in out.block_windows(1)]
        valid = 0
        print()
        for i, window in enumerate(windows, 1):
            data = vrt.read(window=window)
            if MASK_TO_REF:
                data[:, ref.dataset_mask(window=window) == 0] = nodata
            out.write(data, window=window)
            first = data[0]
            valid += np.count_nonzero(~np.isnan(first) if np.isnan(nodata) else first != nodata)
            if i % 20 == 0 or i == len(windows):
                print(f"  {i}/{len(windows)} blocks ({100 * i / len(windows):.0f}%)", flush=True)

# Post-checks: reopen what was actually written to disk
with rasterio.open(OUT_PATH) as out, rasterio.open(REF_PATH) as ref:
    describe("OUTPUT", out)
    checks = {
        "CRS matches": out.crs == ref.crs,
        "units match": out.crs.units_factor == ref.crs.units_factor,
        "width and height match": out.shape == ref.shape,
        "pixel size matches": np.allclose(out.res, ref.res),
        "grid origin/transform matches": out.transform.almost_equals(ref.transform),
        "bounds match": np.allclose(out.bounds, ref.bounds),
        "output contains data": valid > 0,
    }
    print()
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\n  Valid pixels (band 1): {100 * valid / (out.width * out.height):.1f}%")

    # Quick value check on a downsampled copy
    scale = max(1, max(out.shape) // 1000)
    small = out.read(1, masked=True, out_shape=(max(1, out.height // scale),
                                                 max(1, out.width // scale)))
    if small.count():
        print(f"  Sampled min/max: {small.min()} / {small.max()}")

    if not all(checks.values()):
        raise SystemExit("Some checks FAILED.")
    print("\nAll checks passed.")