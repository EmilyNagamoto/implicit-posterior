import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, from_bounds
import sys
import os
from importlib import reload
import time
import rasterio
import torch as T
from torchvision.transforms import GaussianBlur

here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(here, "..", "scripts"))
import landcover_definitions as lc

sys.path.append('../scripts')
import util
from general_prior_calculation import calculate_prior_preblurred

cyverse = True
if cyverse:
    use_gpu = True
    pairs_path = '/data-store/iplant/home/emilynagamoto/NAIP_LCMAP/'
else: 
    use_gpu = False
    pairs_path = 'C:/Users/emna9376/OneDrive - UCB-O365/CIRES_IRP/naip_lcmap_pairs/'

if use_gpu:
    device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
else:
    device = T.device('cpu')

# -------------------------------------------------------------------
# path to files / config
# -------------------------------------------------------------------

# -----------------------------------------------------------------------
# hand-coded target distribution (for now)
# -----------------------------------------------------------------------
lcmap_codes = [0, 1, 2, 3, 4, 5, 6, 7, 8]
lcmap_names = ["NoData", "Developed", "Cropland", "Grass/Shrub", "Tree Cover",
               "Water", "Wetland", "Ice/Snow", "Barren"]

targets = ["NoData", "Developed", "Cropland", "Grass/Shrub", "Tree Cover",
               "Water", "Wetland", "Ice/Snow", "Barren"]  

# rows = targets, cols = LCMAP classes
## first pass just use basic for the same classes where it is 90% the same class but then some fuzziness for the 10%
recipes = {
    #                 nodata develop  crop  grass  tree  water  wetland  ice  barren
    "NoData":         [0.99,  0.01,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00],
    "Developed":      [0.00,  0.90,  0.05,  0.00,  0.00,  0.00,  0.00,  0.00,  0.05],
    "Cropland":       [0.00,  0.00,  0.90,  0.05,  0.05,  0.00,  0.00,  0.00,  0.00],
    "Grass/Shrub":    [0.00, 0.00,  0.05,  0.90,  0.05,  0.00,  0.00,  0.00,  0.00],
    "Tree Cover":     [0.00, 0.00,  0.05,  0.05,  0.90,  0.00,  0.00,  0.00,  0.00],
    "Water":          [0.00, 0.00,  0.00,  0.00,  0.00,  0.90,  0.05,  0.00,  0.05],
    "Wetland":        [0.00, 0.00,  0.00,  0.05,  0.00,  0.05,  0.90,  0.00,  0.00],
    "Ice/Snow":       [0.00, 0.00,  0.05,  0.00,  0.00,  0.00,  0.00,  0.90,  0.05],
    "Barren":         [0.00, 0.00,  0.05,  0.05,  0.00,  0.00,  0.00,  0.00,  0.90],
}

# helper function to split tile into 4 quadrants

def split_tif_into_quadrants(input_tif, output_dir):
    """
    Split a GeoTIFF into four quadrants, preserving spatial metadata.

    Parameters
    ----------
    input_tif : str
        Path to the original GeoTIFF.
    output_dir : str
        Directory where the four quadrant TIFFs will be saved.

    Returns
    -------
    dict
        Dictionary containing the paths to the four output quadrants.
    """

    os.makedirs(output_dir, exist_ok=True)

    quadrants = {}

    with rasterio.open(input_tif) as src:

        # Get raster dimensions
        height = src.height
        width = src.width

        # Calculate quadrant dimensions
        half_height = height // 2
        half_width = width // 2

        # Define quadrant windows
        windows = {
            "top_left": Window(0, 0, half_width, half_height),
            "top_right": Window(half_width, 0, width - half_width, half_height),
            "bottom_left": Window(0, half_height, half_width, height - half_height),
            "bottom_right": Window(half_width, half_height,
                                  width - half_width, height - half_height)
        }

        # Copy original metadata
        profile = src.profile.copy()

        # Save each quadrant
        for label, window in windows.items():

            # Read quadrant data
            data = src.read(window=window)

            # Update transform and dimensions
            quadrant_profile = profile.copy()
            quadrant_profile.update({
                "height": int(window.height),
                "width": int(window.width),
                "transform": src.window_transform(window)
            })

            # Output filename
            output_path = os.path.join(
                output_dir,
                f"{os.path.splitext(os.path.basename(input_tif))[0]}_{label}.tif"
            )

            # Write quadrant
            with rasterio.open(output_path, "w", **quadrant_profile) as dst:
                dst.write(data)

            quadrants[label] = output_path

    return quadrants


# helper function to put the 4 quadrants back together
def stitch_quadrants(reference, out_dir, top_left, top_right, bottom_left, bottom_right):
    """
    Put raster quadrants back together into one full-tile GeoTIFF without holding it in memory.
    The reference raster defines the output grid (size, CRS, transform). Each quadrant is placed
    by its own georeferencing, so it doesn't matter how the quadrants were cut, only that they sit
    on the reference's pixel grid. Quadrants are copied in strips of 512 rows, so memory use stays
    at a few MB. 
    If quadrants overlap, later ones overwrite earlier ones in the overlap.
    """
    with rasterio.open(reference) as ref:
        H, W, crs, transform = ref.height, ref.width, ref.crs, ref.transform
    with rasterio.open(top_left) as q0:
        count, dtype, nodata = q0.count, q0.dtypes[0], q0.nodata

    profile = dict(driver="GTiff", height=H, width=W, count=count, dtype=dtype, crs=crs, transform=transform,
               nodata=nodata, tiled=True, blockxsize=512, blockysize=512, compress="deflate",
               interleave="pixel", BIGTIFF="IF_SAFER")

    with rasterio.open(out_dir, "w", **profile) as dst:
        for path in [top_left, top_right, bottom_left, bottom_right]:
            with rasterio.open(path) as q:
                assert q.crs == crs, f"{path}: CRS differs from the reference"
                assert (q.count, q.dtypes[0]) == (count, dtype), f"{path}: band count or dtype differs from the first quadrant"
                win = from_bounds(*q.bounds, transform=transform)
                col, row = round(win.col_off), round(win.row_off)
                assert abs(win.col_off - col) < 1e-3 and abs(win.row_off - row) < 1e-3, f"{path}: not aligned to the reference pixel grid"
                assert (round(win.width), round(win.height)) == (q.width, q.height), f"{path}: pixel size differs from the reference"
                print(f"{path}: placing {q.width} x {q.height} at column {col}, row {row}", flush=True)
                for r0 in range(0, q.height, 512):
                    h = min(512, q.height - r0)
                    dst.write(q.read(window=Window(0, r0, q.width, h)), window=Window(col, row + r0, q.width, h))
    print("wrote", out_dir)


# helper function to wait until the files are ready to be stitched!!
def wait_until_readable(paths, timeout=900, interval=10):
    """Wait until every file opens and all of its blocks can be read; raise after `timeout` seconds."""
    start = time.time()
    pending = list(paths)
    while pending:
        failed = {}
        for p in pending:
            try:
                with rasterio.open(p) as s:
                    for _, w in s.block_windows(1):
                        s.read(window=w)          # a truncated file fails here
            except Exception as e:
                failed[p] = str(e)[:70]
        pending = list(failed)
        if not pending:
            return
        if time.time() - start > timeout:
            raise RuntimeError(f"Still unreadable after {timeout} s: {failed}")
        print(f"waiting on {len(pending)} file(s), e.g. {os.path.basename(pending[0])}: {failed[pending[0]]}", flush=True)
        time.sleep(interval)


# helper functions - adjusted from make_priors_chesapeake.py

def compile_and_save_one_hot_lcmap_cc(lcmap_fp, remap_to_idx=True):
    # this creates lookup table for lcmap codes and positions 
    if remap_to_idx:
        lcmap = lc.map_raw_lc_to_idx['lcmap'][rasterio.open(lcmap_fp).read()[0]]
    else:
        lcmap = rasterio.open(lcmap_fp).read()[0]
        
    num_classes = len(lc.lc_colors['lcmap'])
    lcmap_onehot = np.zeros((num_classes, lcmap.shape[0],lcmap.shape[1]))
    for c in range(num_classes):
        lcmap_onehot[c][lcmap == c] = 1

    prof_out = rasterio.open(lcmap_fp).profile.copy()
    prof_out['count'] = num_classes
    
    lcmap_fp_out = lcmap_fp.replace('lcmap_', 'lcmap_onehot_')
    print(lcmap_fp_out)
    
    with rasterio.open(lcmap_fp_out, 'w', **prof_out) as f:
        f.write(lcmap_onehot)



def compile_and_save_one_blurred_hot_lcmap_cc(lcmap_onehot_fp,
                                              blur_kernel_size=101,
                                              blur_sigma=51,
                                              device=T.device('cuda:0')):
    
    blur = GaussianBlur(blur_kernel_size, blur_sigma)

    with rasterio.open(lcmap_onehot_fp) as src:
        prof_out = src.profile.copy()
        data = src.read()                      # (C, H, W)

    out = np.empty(data.shape, dtype=np.uint8)
    with T.no_grad():
        for c in range(data.shape[0]):
            ch = T.from_numpy(data[c:c+1]).to(device).float()
            ch = blur(ch).clamp_(0, 1)
            out[c] = (ch * 255.).byte().cpu().numpy()[0]
            del ch
    T.cuda.empty_cache()

    lcmap_fp_out = lcmap_onehot_fp.replace(
        'lcmap_onehot',
        f'lcmap_onehot_blurred_kernelsize_{blur_kernel_size}_sigma_{blur_sigma}')
    prof_out.update(dtype='uint8')
    print(lcmap_fp_out)
    with rasterio.open(lcmap_fp_out, 'w', **prof_out) as f:
        f.write((out).astype(np.uint8))


def make_and_save_priors_cc(tiles, 
                            dir_this, label, #wind_w, wind_h,
                            version, 
                            cooc_matrix,
                            plot_mapping_matrix=False):

    # by default use OSM
    ignore_osm = False
    ignore_buildings = False
    spatial_smooth = True
    
    #these index values are what they are for LCMAP
    road_idx_cc = 1
    building_idx_cc = 1
    water_idx_cc = 5
        
    if (version == 'from_cooccurrences_101_31_no_osm_no_buildings') | (version == 'from_drcog_101_31_no_osm_no_buildings'):
        lcmap_blur_kernelsize = 101
        lcmap_blur_sigma = 31
        ignore_osm = True
        ignore_buildings = True
            
    else:
        print(f'version {version} not understood')
        return
    
    print(version)
    if spatial_smooth: print(lcmap_blur_sigma)
    else: print("not performing spatial smooth")
        
        
    if plot_mapping_matrix:
        plt.figure()
        plt.imshow(nlcd_mapping_matrix)
        plt.title('mapping matrix being used');
        plt.show()
        
    for i,tile_id in enumerate(tiles):
        print(i, tile_id)
        t1 = time.time()

        if spatial_smooth:
            # note this assumes that you've made this blurred input already.
            lcmap_fp = f'{dir_this}/{tile_id}_lcmap_onehot_blurred_kernelsize_' + \
                            f'{lcmap_blur_kernelsize}_sigma_{lcmap_blur_sigma}_{label}.tif'
            
        else:
            lcmap_fp = f'{dir_this}/{tile_id}_lcmap_onehot_{label}.tif'
        print(lcmap_fp)
        
        #by default these will get ignored
        roads_fp = f'{dir_this}/m_{tile_id}_roads.tif'
        buildings_fp = f'{dir_this}/m_{tile_id}_buildings.tif'
        waterways_fp = f'{dir_this}/m_{tile_id}_waterways.tif'
        waterbodies_fp = f'{dir_this}/m_{tile_id}_waterbodies.tif'
        
        if not ignore_buildings:
            buildings = rasterio.open(buildings_fp).read()[0]
            
        if not ignore_osm:
            roads = rasterio.open(roads_fp).read()[0]
            waterways = rasterio.open(waterways_fp).read()[0]
            waterbodies = rasterio.open(waterbodies_fp).read()[0]
            water = np.maximum(waterways, waterbodies)
            water = np.maximum(waterbodies, util.blur(waterways,waterways_preblur_radius)==1)

        # blur water
        if not ignore_osm:
            roads = util.bag_from_numpy(roads.astype('float'),radius=roads_bag_radius)
            water = util.bag_from_numpy(water.astype('float'),radius=water_bag_radius)
            
        if not ignore_buildings:
            buildings = util.bag_from_numpy(buildings.astype('float'),radius=buildings_bag_radius)

        
        #win = Window(col_off=0, row_off=0, width=wind_w, height=wind_h)
        #sl = win.toslices()
        
        with rasterio.open(lcmap_fp) as lcmap_preblurred:
            blurred = lcmap_preblurred.read()#window=win)
            prof_out = lcmap_preblurred.profile.copy()
           # prof_out.update(height=int(win.height), width=int(win.width),
           #         transformcmap_preblurred.window_transform(win))
            shape = (prof_out["height"], prof_out["width"])
            
            if ignore_buildings:
                print('ignoring buildings')
                buildings_win = np.zeros(shape, dtype=np.float32)
            
            if ignore_osm:
                print('ignoring roads, and water')
                roads_win = np.zeros(shape, dtype=np.float32)
                water_win = np.zeros(shape, dtype=np.float32)

            prior_this_5 = calculate_prior_preblurred(blurred,
                                              roads_win, buildings_win, water_win,
                                              cooc_matrix, road_idx=road_idx_cc,
                                              building_idx=building_idx_cc,
                                              water_idx=water_idx_cc)
        
            # if ignore_buildings:
            #     print('ignoring buildings')
            #     buildings = np.zeros(lcmap_preblurred.shape[1:])
            
            # if ignore_osm:
            #     print('ignoring roads, and water')
            #     roads = np.zeros(buildings.shape)
            #     water = np.zeros(buildings.shape)
                
            # # using the same script from previous - general_prior_calculation.py
            # prof_out = lcmap_preblurred.profile.copy()
            # prior_this_5 = calculate_prior_preblurred(lcmap_preblurred.read(),
            #                                     roads,
            #                                     buildings,
            #                                     water,
            #                                     cooc_matrix,
            #                                     road_idx = road_idx_cc,
            #                                     building_idx = building_idx_cc,
            #                                     water_idx = water_idx_cc)
        
        # now exclude nodata classes from the prior
        prior_this = prior_this_5[1:]
        
        # write this prior
        prof_out['count'] = prior_this.shape[0]
        with rasterio.open(f'{dir_this}/{tile_id}_prior_{version}_{label}.tif', 'w', **prof_out) as f:
            f.write((prior_this*255.).astype(np.uint8))

        t2 = time.time()
        print(t2-t1, ' seconds')



if __name__ == "__main__":
 
    drcog = True
    if drcog:
        path_cooc = "/home/jovyan/data-store/implicit-posterior/qr_for_landcover/compute_priors/cooccurrence_matrices/lcmap_drcog/"
        cooc_matrix_file1 = np.load(path_cooc+"avg_lcmap_eldorado_train_label_cooccurrences.npy") # to be changed to be more modular when needed
        version = 'from_drcog_101_31_no_osm_no_buildings'
    else: 
        M = pd.DataFrame(recipes, index=targets)[lcmap_names]   
        M.columns = lcmap_codes   
        ## load hand coded matrix
        cooc_matrix_file1 = M.to_numpy()    
        version = 'from_cooccurrences_101_31_no_osm_no_buildings'
                                    
    ## COME BACK: will need to set this up to be more modular/ take in OTHER input (config? arg?)
    file1_firename = 'eldorado'
    lcmap_file1 = pairs_path +  'eldorado_lcmap.tif'
    naip_file1 = pairs_path + 'eldorado_co_m_3910506_nw_13_1_20110730_20111004_image.tif'
    
    ## 0. split BOTH LCMAP into 4 quadrants!
    lcmap_fp = f'{pairs_path}{file1_firename}_lcmap.tif'
    quadrant_files = split_tif_into_quadrants(lcmap_fp, pairs_path)
    # naip_files = split_tif_into_quadrants(naip_file1, pairs_path) 
    ##^^ don't need to do this anymore because I stitch the prior back together

    ## now everything is done for all 4 quadrats:
    for label, tif_path in quadrant_files.items():
        print(f"Processing {label}...")

        ## 1. save the onehot LCMAP and blurred onehot_LCMAP
        ## save onehot lcmap
        compile_and_save_one_hot_lcmap_cc(tif_path) 

        ## rename file
        lcmap_fp_onehot = tif_path.replace('lcmap_','lcmap_onehot_')
        print (lcmap_fp_onehot)
        ## save blurred lcmap
        compile_and_save_one_blurred_hot_lcmap_cc(lcmap_fp_onehot,
                                         blur_kernel_size=101,
                                         blur_sigma=31,
                                         device=device) 

        ## 2. make the priors
        ## where to find this data
        tiles = [file1_firename]
        #wind_w = 10030  # full cols (for now, I need to come back and edit the function to NOT take a window)
        #wind_h = 12250  # full rows (for now, I need to come back and edit the function to NOT take a window)
        make_and_save_priors_cc(tiles,  
                        pairs_path, label, #wind_w, wind_h,
                        version,  
                        cooc_matrix_file1,
                        plot_mapping_matrix=False)

    ## stich the 4 prior tiles back together!
    reference = naip_file1
    out_dir = pairs_path+file1_firename+'_prior_'+version+'.tif'
    top_left = pairs_path+file1_firename+'_prior_'+version+'_top_left.tif'
    top_right = pairs_path+file1_firename+'_prior_'+version+'_top_right.tif'
    bottom_left = pairs_path+file1_firename+'_prior_'+version+'_bottom_left.tif'
    bottom_right = pairs_path+file1_firename+'_prior_'+version+'_bottom_right.tif'

    wait_until_readable([top_left, top_right, bottom_left, bottom_right])
    stitch_quadrants(reference, out_dir, top_left, top_right, bottom_left, bottom_right)




    