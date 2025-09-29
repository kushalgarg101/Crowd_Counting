# import os
# import glob
# import numpy as np
# from PIL import Image
# import matplotlib.pyplot as plt
# import scipy
# import scipy.io as io
# from scipy.ndimage import gaussian_filter
# from scipy.spatial import KDTree
# import warnings

# def gaussian_filter_density(img, points):
#     """
#     Generate a density map for one image using adaptive Gaussian kernels.

#     Args:
#         img: numpy array HxW(xC) or PIL image converted to array
#         points: numpy array of shape (N,2) or list like [[col,row], ...]
#                 expected coordinate order is (x, y) or (col, row)

#     Returns:
#         density: numpy array shape (H, W), dtype float32, sum ~= number of points
#     """
#     # ensure numpy array and shapes
#     img_arr = np.array(img)
#     if img_arr.ndim == 3:
#         h, w = img_arr.shape[0], img_arr.shape[1]
#     else:
#         h, w = img_arr.shape

#     img_shape = [h, w]
#     print(f"Shape of current image: {img_shape}. Totally need generate {len(points)} gaussian kernels.")
#     density = np.zeros((h, w), dtype=np.float32)
#     gt_count = len(points)
#     if gt_count == 0:
#         return density

#     # Build KDTree of points (use leafsize as before)
#     leafsize = 2048
#     pts = np.array(points, dtype=np.float32)
#     # If pts are shape (N,2) but are nested in weird extra dims, try to squeeze
#     if pts.ndim > 2:
#         pts = pts.reshape(-1, 2)

#     # Safety: filter invalid points
#     valid_mask = (pts[:,0] >= 0) & (pts[:,0] < w) & (pts[:,1] >= 0) & (pts[:,1] < h)
#     if not np.all(valid_mask):
#         warnings.warn(f"{np.sum(~valid_mask)} points out of image bounds and will be skipped.")
#         pts = pts[valid_mask]
#         gt_count = len(pts)
#         if gt_count == 0:
#             return density

#     # KDTree and neighbor distances
#     tree = KDTree(pts.copy(), leafsize=leafsize)
#     k_neighbors = min(4, gt_count)
#     distances, locations = tree.query(pts, k=k_neighbors)

#     # generate density
#     for i, pt in enumerate(pts):
#         x = int(round(pt[0]))
#         y = int(round(pt[1]))
#         if x < 0 or x >= w or y < 0 or y >= h:
#             continue
#         pt2d = np.zeros((h, w), dtype=np.float32)
#         pt2d[y, x] = 1.0

#         if gt_count > 1:
#             # distances[i][0] is 0.0 (self); take next neighbors present
#             if k_neighbors >= 4:
#                 sigma = (distances[i][1] + distances[i][2] + distances[i][3]) * 0.1
#             else:
#                 # if fewer neighbors, average available neighbor dists (skip self at index 0)
#                 if distances.ndim == 1:
#                     # only a single distance available (unlikely here)
#                     sigma = distances[i] * 0.1 if distances[i] > 0 else max(h,w)/4.0
#                 else:
#                     # mean of neighbors excluding self
#                     neighbor_dists = distances[i][1:]
#                     sigma = np.mean(neighbor_dists) * 0.1 if len(neighbor_dists) > 0 else max(h,w)/4.0
#         else:
#             # single point fallback sigma
#             sigma = max(h, w) / 4.0

#         if sigma <= 0:
#             sigma = 1.0

#         density += gaussian_filter(pt2d, sigma, mode='constant')
#     print('done.')
#     return density


# def process_and_save_filters(root_dir=r"D:\\crowd_counts\\data\\ShanghaiTech", part_b=False, overwrite=False):
#     """
#     Regenerate density maps from .mat ground-truth files and save .npy
#     Ensures density map has same HxW as corresponding image and filename derived from .mat.
#     """

#     part_A_train = os.path.join(root_dir, 'part_A', 'train_data', 'images')
#     part_A_test = os.path.join(root_dir, 'part_A', 'test_data', 'images')

#     part_B_train, part_B_test = None, None
#     if part_b:
#         part_B_train = os.path.join(root_dir, 'part_B', 'train_data', 'images')
#         part_B_test = os.path.join(root_dir, 'part_B', 'test_data', 'images')

#     path_sets = [part_A_train, part_A_test, part_B_train, part_B_test]

#     for path in path_sets:
#         if path is None or not os.path.exists(path):
#             continue

#         parent_dir = os.path.dirname(path)  # parent of images (train_data/test_data)
#         density_maps_dir = os.path.join(parent_dir, 'density_maps')
#         os.makedirs(density_maps_dir, exist_ok=True)

#         img_paths = sorted(glob.glob(os.path.join(path, '*.jpg')) + glob.glob(os.path.join(path, '*.png')))

#         for img_path in img_paths:
#             try:
#                 # derive corresponding mat path by replacing directory and prefix
#                 # typical ShanghaiTech layout: images/IMG_1.jpg -> ground-truth/GT_IMG_1.mat
#                 mat_path = img_path.replace(os.path.sep + 'images' + os.path.sep, os.path.sep + 'ground-truth' + os.path.sep)
#                 mat_path = mat_path.replace('IMG_', 'GT_IMG_').rsplit('.', 1)[0] + '.mat'

#                 if not os.path.exists(mat_path):
#                     # try alternate mat name patterns (fallback)
#                     base = os.path.basename(img_path)
#                     img_id = ''.join([c for c in base if c.isdigit()])
#                     candidate = os.path.join(os.path.dirname(mat_path), f'GT_IMG_{img_id}.mat')
#                     if os.path.exists(candidate):
#                         mat_path = candidate
#                     else:
#                         print(f"No .mat file found for image {img_path}. Skipping.")
#                         continue

#                 mat = io.loadmat(mat_path)

#                 # extract points robustly (try common fields)
#                 points = None
#                 # ShanghaiTech typical structure:
#                 try:
#                     points = mat["image_info"][0, 0][0, 0][0]
#                 except Exception:
#                     # try some other common keys
#                     if 'annPoints' in mat:
#                         points = mat['annPoints']
#                     elif 'points' in mat:
#                         points = mat['points']
#                     else:
#                         # search nested dict for arrays of coords
#                         for k, v in mat.items():
#                             if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] == 2:
#                                 points = v
#                                 break
#                 if points is None:
#                     print(f"Couldn't parse points from mat {mat_path}. Keys: {list(mat.keys())}")
#                     continue

#                 # ensure points shape is (N, 2) and in (x,y) or (col,row) order
#                 pts = np.array(points, dtype=np.float32)
#                 if pts.ndim == 3:
#                     pts = pts.reshape(-1, 2)
#                 if pts.shape[1] != 2:
#                     pts = pts.T

#                 # load image (PIL -> numpy)
#                 img = Image.open(img_path).convert('RGB')
#                 img_arr = np.array(img)

#                 # compute density map using the points and image size
#                 den = gaussian_filter_density(img_arr, pts)

#                 # Save using the mat base filename to keep naming consistent
#                 mat_base = os.path.basename(mat_path)  # e.g. GT_IMG_1.mat
#                 out_name = os.path.splitext(mat_base)[0] + '.npy'  # GT_IMG_1.npy
#                 out_path = os.path.join(density_maps_dir, out_name)

#                 if os.path.exists(out_path) and not overwrite:
#                     print(f"Skipping (exists): {out_path}")
#                     continue

#                 np.save(out_path, den.astype(np.float32))

#                 print(f"Saved density: {out_path} | img_shape: {img_arr.shape[:2]} | dens_shape: {den.shape} | count:{den.sum():.3f}")
#             except Exception as e:
#                 print(f"Error processing {img_path}: {e}")
#                 continue


# if __name__ == "__main__":
#     # usage: change root_dir as needed; set overwrite=True to regenerate even if npy exists
#     process_and_save_filters(root_dir=r"D:\\crowd_counts\\data\\ShanghaiTech", part_b=False, overwrite=True)


# generate_density_maps_parallel.py
import os
import glob
import numpy as np
from PIL import Image
import scipy.io as io
from scipy.ndimage import gaussian_filter
from scipy.spatial import KDTree
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# -------------------------
# Core density generator
# -------------------------
def gaussian_filter_density(img, points):
    """
    Generate a density map for one image using adaptive Gaussian kernels.

    Args:
        img: numpy array HxW(xC) or PIL image converted to array
        points: numpy array of shape (N,2) or list like [[col,row], ...]
                expected coordinate order is (x, y) or (col, row)

    Returns:
        density: numpy array shape (H, W), dtype float32, sum ~= number of points
    """

    img_arr = np.array(img)
    if img_arr.ndim == 3:
        h, w = img_arr.shape[0], img_arr.shape[1]
    else:
        h, w = img_arr.shape

    density = np.zeros((h, w), dtype=np.float32)
    pts = np.array(points, dtype=np.float32).reshape(-1, 2) if points is not None else np.zeros((0,2), dtype=np.float32)
    gt_count = len(pts)

    if gt_count == 0:
        return density

    # filter out-of-bounds
    valid_mask = (pts[:,0] >= 0) & (pts[:,0] < w) & (pts[:,1] >= 0) & (pts[:,1] < h)
    pts = pts[valid_mask]
    gt_count = len(pts)
    if gt_count == 0:
        return density

    tree = KDTree(pts.copy(), leafsize=2048)
    k_neighbors = min(4, gt_count)
    distances, locations = tree.query(pts, k=k_neighbors)

    for i, pt in enumerate(pts):
        x = int(round(pt[0])); y = int(round(pt[1]))
        if x < 0 or x >= w or y < 0 or y >= h:
            continue
        pt2d = np.zeros((h, w), dtype=np.float32)
        pt2d[y, x] = 1.0

        if gt_count > 1:
            if k_neighbors >= 4:
                sigma = (distances[i][1] + distances[i][2] + distances[i][3]) * 0.1
            else:
                neighbor_dists = distances[i][1:] if distances.ndim > 1 else np.array([distances[i]])
                sigma = np.mean(neighbor_dists) * 0.1 if len(neighbor_dists) > 0 else max(h,w)/4.0
        else:
            sigma = max(h, w) / 4.0

        if sigma <= 0:
            sigma = 1.0

        density += gaussian_filter(pt2d, sigma, mode='constant')
    return density.astype(np.float32)

# -------------------------
# Worker: runs in subprocess
# -------------------------
def process_single_file(job):
    """
    job: tuple (img_path, mat_path, out_path, overwrite)
    Returns (out_path, success, message)
    """
    img_path, mat_path, out_path, overwrite = job
    try:
        if os.path.exists(out_path) and not overwrite:
            return (out_path, True, "exists, skipped")

        # load mat
        if not os.path.exists(mat_path):
            return (out_path, False, f".mat not found: {mat_path}")

        mat = io.loadmat(mat_path)

        # robustly extract points
        points = None
        try:
            # ShanghaiTech typical:
            points = mat["image_info"][0, 0][0, 0][0]
        except Exception:
            # fallbacks
            if 'annPoints' in mat:
                points = mat['annPoints']
            elif 'points' in mat:
                points = mat['points']
            else:
                # search for best candidate
                for k, v in mat.items():
                    if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] == 2:
                        points = v
                        break

        if points is None:
            return (out_path, False, f"couldn't parse points from {mat_path}; keys: {list(mat.keys())}")

        pts = np.array(points, dtype=np.float32)
        if pts.ndim == 3:
            pts = pts.reshape(-1, 2)
        if pts.shape[1] != 2:
            pts = pts.T

        # load image
        img = Image.open(img_path).convert('RGB')
        img_arr = np.array(img)

        den = gaussian_filter_density(img_arr, pts)

        # ensure parent folder exists
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.save(out_path, den.astype(np.float32))
        return (out_path, True, f"saved (img_shape={img_arr.shape[:2]}, dens_shape={den.shape}, count={den.sum():.3f})")
    except Exception as e:
        return (out_path, False, f"error: {e}")


# -------------------------
# Main: Prepare jobs and parallelize
# -------------------------
def build_jobs(root_dir, part_b=False, overwrite=False, pattern_img_exts=('.jpg','.png','.jpeg')):
    part_A_train = os.path.join(root_dir, 'part_A', 'train_data', 'images')
    part_A_test = os.path.join(root_dir, 'part_A', 'test_data', 'images')
    part_B_train, part_B_test = None, None
    if part_b:
        part_B_train = os.path.join(root_dir, 'part_B', 'train_data', 'images')
        part_B_test = os.path.join(root_dir, 'part_B', 'test_data', 'images')

    paths = [part_A_train, part_A_test, part_B_train, part_B_test]
    jobs = []

    for img_folder in paths:
        if img_folder is None or not os.path.exists(img_folder):
            continue

        parent_dir = os.path.dirname(img_folder)
        density_maps_dir = os.path.join(parent_dir, 'density_maps')
        os.makedirs(density_maps_dir, exist_ok=True)

        # list image files
        img_files = []
        for ext in pattern_img_exts:
            img_files.extend(sorted(glob.glob(os.path.join(img_folder, f'*{ext}'))))
        img_files = sorted(img_files)

        for img_path in img_files:
            # derive mat path using typical ShanghaiTech pattern
            mat_path = img_path.replace(os.path.sep + 'images' + os.path.sep, os.path.sep + 'ground-truth' + os.path.sep)
            mat_path = mat_path.replace('IMG_', 'GT_IMG_').rsplit('.', 1)[0] + '.mat'

            # fallback: attempt numeric id based mat if not exists
            if not os.path.exists(mat_path):
                base = os.path.basename(img_path)
                img_id = ''.join([c for c in base if c.isdigit()])
                candidate = os.path.join(os.path.dirname(mat_path), f'GT_IMG_{img_id}.mat')
                if os.path.exists(candidate):
                    mat_path = candidate

            out_name = os.path.splitext(os.path.basename(mat_path))[0] + '.npy'
            out_path = os.path.join(density_maps_dir, out_name)
            jobs.append((img_path, mat_path, out_path, overwrite))
    return jobs


def run_parallel(root_dir, part_b=False, overwrite=False, num_workers=None):
    jobs = build_jobs(root_dir, part_b=part_b, overwrite=overwrite)
    if len(jobs) == 0:
        print("No jobs found. Check your root_dir and dataset layout.")
        return

    if num_workers is None:
        num_workers = os.cpu_count() or 4

    print(f"Will process {len(jobs)} images using {num_workers} workers...")
    results = []
    # Use ProcessPoolExecutor to parallelize CPU-heavy work
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        future_to_job = {executor.submit(process_single_file, job): job for job in jobs}
        if tqdm is not None:
            for fut in tqdm(as_completed(future_to_job), total=len(future_to_job)):
                job = future_to_job[fut]
                try:
                    res = fut.result()
                except Exception as e:
                    res = (job[2], False, f"uncaught exception: {e}")
                results.append(res)
        else:
            for fut in as_completed(future_to_job):
                job = future_to_job[fut]
                try:
                    res = fut.result()
                except Exception as e:
                    res = (job[2], False, f"uncaught exception: {e}")
                results.append(res)

    # summary
    success = [r for r in results if r[1]]
    failed = [r for r in results if not r[1]]
    print(f"Done. Successes: {len(success)}. Failures: {len(failed)}.")
    if len(failed) > 0:
        print("Failed examples (first 10):")
        for f in failed[:10]:
            print(f)
    # optionally print a few success logs
    for s in success[:5]:
        print(s)
    return results


# -------------------------
# CLI
# -------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Parallel density-map generator for ShanghaiTech-like layout.")
    parser.add_argument("--root_dir", type=str, default=r"D:\crowd_counts\data\ShanghaiTech",
                        help="root folder that contains part_A and part_B subfolders")
    parser.add_argument("--part_b", action='store_true', help="include part_B")
    parser.add_argument("--overwrite", action='store_true', help="overwrite existing .npy files")
    parser.add_argument("--workers", type=int, default=None, help="number of worker processes (default = CPU count)")
    args = parser.parse_args()

    run_parallel(root_dir=args.root_dir, part_b=args.part_b, overwrite=args.overwrite, num_workers=args.workers)