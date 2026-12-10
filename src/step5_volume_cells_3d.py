"""
Step 5 - Build a real 3D volume from the image stack and detect cells
directly in 3D, then view the whole thing as a see-through volume with
detected cells shown solid white.

This is different from judging one flat image at a time: here, the
real + interpolated images are combined into one solid 3D block of
numbers, and cells are searched for directly in that block. A real
cell has actual volume, so it should show up as a consistent blob
across several neighboring depths -- not just one image -- which is
more reliable than judging a single 2D picture on its own.

Calibration (why this isn't guesswork): the depth axis (Z) is already
in real micrometers, because it's built using L, the same real-um
spacing control from the 3D viewer. The image width/height (X/Y) are
calibrated here too, using the confirmed device: Heidelberg HRT3 with
Rostock Cornea Module, a fixed 400um x 400um field of view over
384x384 pixels -- a standard, published value for this specific
device (not a guess), giving 1.0417 micrometers per pixel. Depth (L)
and X/Y (1.0417um/pixel) don't start out equal, so all three axes are
resampled onto one shared grid -- a fixed voxel size in real
micrometers (2.0um by default, tunable with --voxel-size-um) -- so a
step in any direction represents the same real-world distance. With
every axis now expressed in the same real-world unit, cell shapes and
sizes found in the 3D search are true proportions, not stretched or
squashed by mismatched units. The 2um default is deliberately coarser
than the native 1.0417um/pixel X/Y resolution: a 4-15um-radius cell is
still clearly resolvable at 2um/voxel, and using the native resolution
for the whole volume instead makes it needlessly huge (tens of
millions of extra voxels) for no gain in what's actually detectable.

The pipeline, in order:
  1. Load & order     - same filename parsing and depth ordering as
                         the rest of this project.
  2. Interpolate       - same classical linear interpolation used in
                         the 3D viewer (see frontend_app.py), filling
                         gaps between real depths according to L.
  3. Stack into a volume - every frame (real + interpolated) combined
                         into one 3D block (depth, height, width).
  4. Make it isotropic - depth is spaced by L micrometers, but X/Y are
                         spaced by 1.0417 micrometers/pixel -- these
                         don't match by default. All three axes are
                         resampled (classical linear resampling, not
                         AI) onto one shared real-um voxel grid so a
                         step in any direction represents the same
                         real distance everywhere.
  5. 3D blob detection - Laplacian-of-Gaussian (a classical, well-
                         established scale-space method, not AI, here
                         extended to 3D): checks a range of real cell
                         sizes directly across the whole block and
                         keeps whatever responds like a real 3D blob.
                         The sensitivity cutoff can be a manually-set
                         --threshold-rel, or computed automatically per
                         volume with --auto-threshold (Otsu's method,
                         classical, not AI, not a guess -- see
                         compute_auto_threshold below).
  6. Build white cells - every detection becomes a solid sphere of
                         "cell" voxels in its own mask, matching the
                         block's shape -- a real 3D-connected object,
                         not a flat circle on one image.
  7. View              - the original block is shown as a translucent
                         (see-through) volume; the cell mask is drawn
                         on top as solid white and fully opaque, so
                         cells stand out clearly inside the transparent
                         tissue.

Usage:
    python src/step5_volume_cells_3d.py <folder_with_selected_images>
    python src/step5_volume_cells_3d.py <folder> --L 10 --min-radius-um 4 --max-radius-um 15

Nothing here changes the original image files on disk, and nothing is
hidden: every stage prints what it did (frame count, volume shape,
real um-per-voxel, number of cells found) before the view opens.
"""

import argparse
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import zoom
from skimage.feature import blob_log
from skimage.filters import threshold_otsu
from PIL import Image
import napari

from frontend_app import parse_folder, linear_interpolate_stack, load_excluded


# Heidelberg HRT3 / Rostock Cornea Module: fixed 400um x 400um field of
# view over a 384x384 pixel frame -- confirmed as the device used here.
NATIVE_UM_PER_PIXEL = 400.0 / 384.0  # ~1.0417

# The grid the volume is resampled to before detection. Real cells here
# are searched for in the 4-15um radius range, so a much finer grid than
# this (like the native 1.0417um/pixel) resolves them just as well but
# costs far more time/memory for no real benefit -- 2um keeps a 4um-radius
# cell about 4 voxels across (still clearly resolvable) while keeping the
# whole volume small enough to search in seconds, not minutes.
DEFAULT_VOXEL_SIZE_UM = 2.0


def build_volume(frames):
    """Stacks the ordered list of real+interpolated 2D frames (as
    produced by linear_interpolate_stack) into one solid 3D block:
    shape (depth, height, width)."""
    images = [f["image"] for f in frames]
    return np.stack(images, axis=0)


def make_isotropic(volume: np.ndarray, z_step_um: float,
                    native_xy_um_per_pixel: float = NATIVE_UM_PER_PIXEL,
                    target_voxel_um: float = DEFAULT_VOXEL_SIZE_UM):
    """Resamples ALL THREE axes onto one common grid (target_voxel_um),
    so a step in any direction of the returned block represents the same
    real-world distance. Classical resampling (linear interpolation), not
    AI. Depth usually needs to be made FINER (it starts coarser, spaced by
    L) while X/Y usually get made COARSER (they start finer, at
    1.0417um/pixel) -- both meet at the same target grid.
    """
    z_zoom = z_step_um / target_voxel_um
    xy_zoom = native_xy_um_per_pixel / target_voxel_um
    zoom_factors = (z_zoom, xy_zoom, xy_zoom)
    if all(abs(f - 1.0) < 1e-6 for f in zoom_factors):
        return volume, target_voxel_um
    resampled = zoom(volume.astype(np.float64), zoom_factors, order=1)
    return np.clip(resampled, 0, 255).astype(np.uint8), target_voxel_um


def compute_auto_threshold(volume: np.ndarray, um_per_voxel: float,
                            min_radius_um: float = 4.0, max_radius_um: float = 15.0,
                            num_sigma: int = 8):
    """Computes a detection cutoff automatically FROM THIS VOLUME'S OWN
    DATA, using Otsu's method -- a classical, well-established technique
    (not AI, not a guess) that finds the natural split point between two
    populations in a histogram. No manually picked number is involved.

    To make this a genuine stand-in for blob_log's own "threshold"
    setting (not just a similar-looking number), this recomputes the
    exact same scale-space "how strongly does this look like a blob"
    response that blob_log builds internally (see skimage's own source
    for blob_log: response = -gaussian_laplace(image, sigma) * sigma**2,
    taking the strongest response across the same range of candidate
    cell sizes). Otsu is then applied to that response, not to the raw
    image -- so the cutoff it finds is in the right units to hand
    straight back to blob_log as an absolute threshold.

    Returns that absolute threshold value.
    """
    vol_float = volume.astype(np.float64) / 255.0
    min_sigma = (min_radius_um / um_per_voxel) / np.sqrt(3)
    max_sigma = (max_radius_um / um_per_voxel) / np.sqrt(3)
    sigma_list = np.linspace(min_sigma, max_sigma, num_sigma)

    strongest_response = None
    for s in sigma_list:
        response = -ndi.gaussian_laplace(vol_float, s) * (s ** 2)
        strongest_response = response if strongest_response is None else np.maximum(strongest_response, response)

    positive_responses = strongest_response[strongest_response > 0]
    if positive_responses.size == 0:
        return 0.0
    return float(threshold_otsu(positive_responses))


def detect_cells_3d(volume: np.ndarray, um_per_voxel: float,
                     min_radius_um: float = 4.0, max_radius_um: float = 15.0,
                     threshold_rel: float = 0.15, auto_threshold: bool = False):
    """3D Laplacian-of-Gaussian blob detection -- a classical scale-
    space method (not AI), extended to all three dimensions at once,
    so a detection must be consistent across neighboring depths, not
    just one flat image.

    auto_threshold=True switches from the manually-set threshold_rel to
    a cutoff computed automatically from this volume's own data (see
    compute_auto_threshold above) -- no number to pick by hand, and it
    adapts fresh to every image/patient.

    Returns an (N, 4) array of (z, y, x, radius), all in voxel units
    (the block is isotropic, so one real-um radius range converts to
    one consistent voxel range on every axis).
    """
    vol_float = volume.astype(np.float64) / 255.0
    min_sigma = (min_radius_um / um_per_voxel) / np.sqrt(3)
    max_sigma = (max_radius_um / um_per_voxel) / np.sqrt(3)

    if auto_threshold:
        auto_t = compute_auto_threshold(volume, um_per_voxel, min_radius_um, max_radius_um)
        print(f"  Auto threshold (Otsu, computed from this volume): {auto_t:.5f}")
        blob_kwargs = dict(threshold=auto_t, threshold_rel=None)
    else:
        # blob_log has its OWN separate absolute cutoff ("threshold",
        # default 0.2) alongside threshold_rel, and by its own documented
        # rule uses whichever of the two is stricter. Leaving "threshold"
        # at its default silently overrides threshold_rel whenever the
        # default is the larger (stricter) of the two -- exactly what was
        # happening here before. Passing threshold=None turns that hidden
        # absolute floor off, so threshold_rel is genuinely the only thing
        # controlling sensitivity, as intended.
        blob_kwargs = dict(threshold=None, threshold_rel=threshold_rel)

    blobs = blob_log(vol_float, min_sigma=min_sigma, max_sigma=max_sigma,
                      num_sigma=8, overlap=0.3, **blob_kwargs)
    if len(blobs):
        blobs = blobs.copy()
        blobs[:, 3] = blobs[:, 3] * np.sqrt(3)  # sigma -> true radius (voxels)
    return blobs


def build_cell_mask(volume_shape, blobs):
    """Marks every voxel inside each detected blob's radius as True --
    the literal 'adding pixels to form the cell' step. The result is a
    real 3D-connected white shape per detected cell.

    Only touches a small box around each blob's own center (its radius,
    rounded up by one voxel), instead of comparing every voxel in the
    whole volume against every blob -- same result, but the cost no
    longer multiplies by the number of cells found, which is what made
    this step so slow on the real data (hundreds of full-volume passes).
    """
    mask = np.zeros(volume_shape, dtype=bool)
    D, H, W = volume_shape
    for z, y, x, r in blobs:
        r_ceil = int(np.ceil(r))
        z0, z1 = max(0, int(z - r_ceil)), min(D, int(z + r_ceil) + 1)
        y0, y1 = max(0, int(y - r_ceil)), min(H, int(y + r_ceil) + 1)
        x0, x1 = max(0, int(x - r_ceil)), min(W, int(x + r_ceil) + 1)
        zz, yy, xx = np.mgrid[z0:z1, y0:y1, x0:x1]
        d2 = (zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2
        mask[z0:z1, y0:y1, x0:x1] |= d2 <= r ** 2
    return mask


def build_cell_labels(volume_shape, blobs):
    """Same idea as build_cell_mask, but instead of one shared True/False
    mask (every cell painted the same solid white, indistinguishable from
    its neighbors), each detected blob gets its OWN unique whole number
    (1, 2, 3, ...). This is what lets each cell be shown, selected, and
    inspected individually in the viewer, instead of as one undivided
    white blob.

    Blobs are painted in the order blob_log returned them, later ones on
    top where two happen to overlap -- a minor, rare edge case, not a
    systematic bias, since detect_cells_3d already merges/removes
    significantly overlapping detections (overlap=0.3) before this runs.
    """
    labels = np.zeros(volume_shape, dtype=np.int32)
    D, H, W = volume_shape
    for i, (z, y, x, r) in enumerate(blobs):
        cell_id = i + 1  # 0 is reserved for "no cell" in a napari Labels layer
        r_ceil = int(np.ceil(r))
        z0, z1 = max(0, int(z - r_ceil)), min(D, int(z + r_ceil) + 1)
        y0, y1 = max(0, int(y - r_ceil)), min(H, int(y + r_ceil) + 1)
        x0, x1 = max(0, int(x - r_ceil)), min(W, int(x + r_ceil) + 1)
        zz, yy, xx = np.mgrid[z0:z1, y0:y1, x0:x1]
        d2 = (zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2
        sub = labels[z0:z1, y0:y1, x0:x1]
        sub[d2 <= r ** 2] = cell_id
    return labels


def verify_cell_labels(labels: np.ndarray, n_expected: int):
    """Checks that every one of the n_expected detected cells is ACTUALLY
    present in the 3D labels volume -- not just claimed by the printed
    count. This is a real, mechanical check, not a promise: build_cell_labels
    paints later blobs on top of earlier ones, so if two detected cells
    overlap heavily, the earlier one's voxels can end up entirely covered
    by the later one -- that cell would still be counted in "N cells
    detected", but would have ZERO voxels in the volume, meaning it is
    invisible and can't be selected in the 3D view or the report, despite
    being part of the reported total.

    Returns (n_present, missing_ids) -- n_present is how many of the
    expected IDs actually have at least one voxel; missing_ids lists any
    that don't (empty if everything checks out).
    """
    present_ids = set(int(v) for v in np.unique(labels) if v != 0)
    expected_ids = set(range(1, n_expected + 1))
    missing_ids = sorted(expected_ids - present_ids)
    return len(present_ids), missing_ids


def compute_depth_zone_densities(blobs: np.ndarray, volume_shape, um_per_voxel: float):
    """Splits the volume into 3 equal depth bands -- anterior, mid,
    posterior -- and reports how many cells and how dense (cells per
    mm3) each band is.

    Why: published papers (e.g. Patel et al. 2001) say density is NOT
    the same at every depth in the cornea -- it's highest near the
    anterior (front) and lower toward the posterior (back). That's a
    real, checkable pattern. If our own detected cells show that same
    "more anterior, less posterior" shape, it's a good, independent sign
    the detection is behaving sensibly -- with no need for a manual
    reference count. If it doesn't, that's useful too: it may point to a
    problem (e.g. dimmer images at depth causing missed cells) rather
    than a true biological difference.

    Assumes Z=0 is the anterior (shallowest) end and Z=max is the
    posterior (deepest) end, which is the normal convention for depth
    scans starting at the corneal surface -- worth double-checking
    against your own imaging protocol if the result looks backwards.

    Returns a list of 3 dicts, anterior first, each with: zone name,
    its Z range in real micrometers, its cell count, its own volume in
    mm3, and its density in cells/mm3.
    """
    depth_voxels, height_voxels, width_voxels = volume_shape
    zone_names = ["Anterior", "Mid", "Posterior"]
    edges = np.linspace(0, depth_voxels, 4)  # 3 equal bands: [0,e1), [e1,e2), [e2,end]

    zone_area_mm2 = (height_voxels * um_per_voxel / 1000.0) * (width_voxels * um_per_voxel / 1000.0)
    z_centers = blobs[:, 0] if len(blobs) else np.array([])

    results = []
    for i, name in enumerate(zone_names):
        z_lo, z_hi = edges[i], edges[i + 1]
        in_zone = (z_centers >= z_lo) & (z_centers < z_hi if i < 2 else z_centers <= z_hi)
        count = int(in_zone.sum())
        zone_depth_mm = (z_hi - z_lo) * um_per_voxel / 1000.0
        zone_volume_mm3 = zone_area_mm2 * zone_depth_mm
        density = count / zone_volume_mm3 if zone_volume_mm3 > 0 else 0.0
        results.append({
            "zone": name,
            "z_range_um": (z_lo * um_per_voxel, z_hi * um_per_voxel),
            "count": count,
            "volume_mm3": zone_volume_mm3,
            "density_per_mm3": density,
        })
    return results


def compute_depth_zone_brightness(volume: np.ndarray):
    """Checks whether some depths are simply dimmer/lower-contrast than
    others -- a plain, simple explanation for a low cell count at one
    depth that has nothing to do with biology. Splits the volume into
    the SAME 3 equal depth bands as compute_depth_zone_densities
    (anterior/mid/posterior), and for each one reports the average pixel
    brightness (0-255) and the standard deviation (how much contrast/
    variation there is -- a very flat, low-contrast image also makes it
    hard for the detector to find real cells, even if it isn't dim).

    Why this matters: the cell detector (blob_log) responds to LOCAL
    brightness differences, not absolute brightness -- so a genuinely
    dim or flat zone can hide real cells from it, making that zone look
    artificially sparse in compute_depth_zone_densities even though the
    same number of cells may really be there.

    Returns a list of 3 dicts, anterior first, each with: zone name, its
    Z range in voxels, mean brightness, and brightness std-dev.
    """
    depth_voxels = volume.shape[0]
    zone_names = ["Anterior", "Mid", "Posterior"]
    edges = np.linspace(0, depth_voxels, 4)
    results = []
    for i, name in enumerate(zone_names):
        z_lo, z_hi = int(edges[i]), int(edges[i + 1])
        zone_slice = volume[z_lo:z_hi]
        results.append({
            "zone": name,
            "z_range_voxels": (z_lo, z_hi),
            "mean_brightness": float(zone_slice.mean()) if zone_slice.size else 0.0,
            "std_brightness": float(zone_slice.std()) if zone_slice.size else 0.0,
        })
    return results


def compute_depth_zone_frame_composition(frames, total_depth_um: float):
    """Checks whether one depth zone is built mostly from REAL captured
    photos or mostly from computer-INTERPOLATED (blended) ones.

    Why this matters even though brightness can look identical: an
    interpolated frame is a smooth per-pixel blend of the two real
    photos around it (see linear_interpolate_stack in frontend_app.py).
    That blending keeps the average brightness about the same, but
    softens edges and reduces local contrast -- and the cell detector
    (blob_log) looks for sharp local contrast, not average brightness.
    So a zone with a much higher share of interpolated frames can genuinely
    under-detect real cells there, even when compute_depth_zone_brightness
    shows no difference.

    frames is the same real+interpolated list build_volume() was given
    (each with "z_um" and "is_real"); total_depth_um is the final
    volume's full depth in real micrometers (matches the same 3 equal
    bands used everywhere else in this file).

    Returns a list of 3 dicts, anterior first, each with: zone name,
    real frame count, interpolated frame count, and percent real.
    """
    zone_names = ["Anterior", "Mid", "Posterior"]
    edges = np.linspace(0, total_depth_um, 4)
    results = []
    for i, name in enumerate(zone_names):
        z_lo, z_hi = edges[i], edges[i + 1]
        in_zone = [f for f in frames
                   if z_lo <= f["z_um"] < z_hi or (i == 2 and f["z_um"] <= z_hi)]
        n_real = sum(1 for f in in_zone if f["is_real"])
        n_interp = len(in_zone) - n_real
        total = len(in_zone)
        pct_real = (100.0 * n_real / total) if total else 0.0
        results.append({
            "zone": name,
            "n_real": n_real,
            "n_interpolated": n_interp,
            "pct_real": pct_real,
        })
    return results


def compute_real_frame_gaps(frames, top_n: int = 5):
    """Lists the biggest gaps between one real captured image and the
    next, in real micrometers -- directly showing WHERE in depth the
    real-image coverage is weakest.

    Why this matters here: a big gap means a long stretch of depth with
    no real photo nearby, so confirm_only-style filtering removes every
    detected cell in that whole stretch at once. In a rotated 3D view,
    depth often maps roughly to a left-right (or diagonal) direction on
    screen, so a big real-image gap can look like a whole region of the
    view being "emptied out" -- that's this, not an arbitrary left/right
    cut.

    Returns a list of up to top_n dicts (largest gap first), each with:
    gap_um, and the z_um of the real image on each side of the gap.
    """
    real_zs = sorted(f["z_um"] for f in frames if f["is_real"])
    if len(real_zs) < 2:
        return []
    gaps = [{"gap_um": b - a, "from_z_um": a, "to_z_um": b}
            for a, b in zip(real_zs, real_zs[1:])]
    gaps.sort(key=lambda g: g["gap_um"], reverse=True)
    return gaps[:top_n]


def compute_cell_clustering_near_real_frames(blobs: np.ndarray, frames, um_per_voxel: float,
                                              band_half_width_um: float = 5.0):
    """Directly tests the visual observation that detected cells cluster
    in bands at the depths of real captured images, with gaps at the
    interpolated depths in between -- rather than being spread evenly
    through the whole 3D volume.

    Method: draws a small +/- band_half_width_um window around every
    REAL image's own depth, and checks what fraction of detected cells
    fall inside one of those windows. Then compares that to what
    fraction WOULD be expected if cells were spread uniformly through
    depth (just the total width of all the windows added up, divided by
    the whole depth range) -- a plain, no-assumptions baseline. If the
    real fraction is much higher than that baseline, cells really are
    clustering near real images, not spread evenly.

    Returns a dict with: band_half_width_um, pct_cells_near_real (actual),
    pct_expected_if_uniform (baseline), and n_cells_total.
    """
    real_z_positions = sorted(f["z_um"] for f in frames if f["is_real"])
    n_cells = len(blobs)
    if not real_z_positions or n_cells == 0:
        return {"band_half_width_um": band_half_width_um, "pct_cells_near_real": 0.0,
                "pct_expected_if_uniform": 0.0, "n_cells_total": n_cells}

    cell_z_um = blobs[:, 0] * um_per_voxel
    near_real = np.zeros(len(cell_z_um), dtype=bool)
    for rz in real_z_positions:
        near_real |= np.abs(cell_z_um - rz) <= band_half_width_um
    pct_actual = 100.0 * near_real.sum() / n_cells

    all_z = [f["z_um"] for f in frames]
    total_depth_um = max(all_z) - min(all_z) if len(all_z) > 1 else 1.0
    # Merge overlapping bands so double-covered depth isn't counted twice.
    intervals = sorted((rz - band_half_width_um, rz + band_half_width_um) for rz in real_z_positions)
    merged_width = 0.0
    cur_lo, cur_hi = intervals[0]
    for lo, hi in intervals[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            merged_width += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    merged_width += cur_hi - cur_lo
    pct_expected = 100.0 * min(merged_width, total_depth_um) / total_depth_um if total_depth_um > 0 else 0.0

    return {
        "band_half_width_um": band_half_width_um,
        "pct_cells_near_real": pct_actual,
        "pct_expected_if_uniform": pct_expected,
        "n_cells_total": n_cells,
    }


def filter_confirmed_cells(blobs: np.ndarray, frames, um_per_voxel: float,
                            band_half_width_um: float = 5.0):
    """Gives you a cell count that does NOT depend on any outside paper --
    it is derived only from your own data.

    We already proved two things about this pipeline: (1) interpolated
    (fake, blended) frames are smoother than real ones, so the detector
    misses real cells there, and (2) detected cells measurably cluster
    near real image depths as a result. That means a detection is only
    as trustworthy as the real image evidence backing it up: a cell
    found right where you actually photographed the tissue is solid
    evidence; a cell found in the middle of a stretch of purely
    interpolated frames is much shakier -- it might be real, or it might
    be an artifact of the smoothing.

    This function keeps only the "confirmed" cells: those within
    band_half_width_um of an actual real captured image (same band used
    in compute_cell_clustering_near_real_frames, so the two stay
    consistent). This "confirmed count" is the most defensible number
    this pipeline can produce without a manual expert count -- every
    single one of these cells sits right next to real, unfabricated
    image data.

    Returns (confirmed_blobs, confirmed_mask) -- confirmed_blobs is the
    filtered (N', 4) array, confirmed_mask is the boolean array (length
    N, matching the original blobs) marking which ones were kept, so
    it can also be used to filter labels/points elsewhere if needed.
    """
    real_z_positions = sorted(f["z_um"] for f in frames if f["is_real"])
    n_cells = len(blobs)
    if not real_z_positions or n_cells == 0:
        return blobs[:0], np.zeros(n_cells, dtype=bool)

    cell_z_um = blobs[:, 0] * um_per_voxel
    confirmed_mask = np.zeros(n_cells, dtype=bool)
    for rz in real_z_positions:
        confirmed_mask |= np.abs(cell_z_um - rz) <= band_half_width_um
    return blobs[confirmed_mask], confirmed_mask


def crop_cell_thumbnail(volume: np.ndarray, z: float, y: float, x: float, r: float,
                         pad_factor: float = 1.6, min_pad_voxels: int = 3):
    """Cuts out a small 2D picture of just ONE detected cell, instead of
    the whole crowded 3D scene. Takes a small box around the cell's own
    center (padded a bit past its radius, so the whole cell plus a little
    context around it is visible), then flattens that box's OWN depth
    range down to a single 2D image by keeping the brightest voxel in
    each column (a maximum-intensity projection) -- the same classical
    idea used for the tissue/cell layers in the 3D view, just applied to
    one small local crop instead of the entire volume. This is what
    makes it possible to actually look at one cell at a time.
    """
    D, H, W = volume.shape
    pad = max(int(np.ceil(r * pad_factor)), min_pad_voxels)
    z0, z1 = max(0, int(round(z - pad))), min(D, int(round(z + pad)) + 1)
    y0, y1 = max(0, int(round(y - pad))), min(H, int(round(y + pad)) + 1)
    x0, x1 = max(0, int(round(x - pad))), min(W, int(round(x + pad)) + 1)
    sub = volume[z0:z1, y0:y1, x0:x1]
    if sub.size == 0:
        return np.zeros((2 * pad + 1, 2 * pad + 1), dtype=np.uint8)
    return sub.max(axis=0)


def crop_cell_pointcloud(volume: np.ndarray, z: float, y: float, x: float, r: float,
                          um_per_voxel: float, pad_factor: float = 1.8, min_pad_voxels: int = 3,
                          intensity_percentile: float = 65.0, max_points: int = 220):
    """Cuts out the REAL local 3D data around one cell -- not a flattened
    picture -- as a small list of (dx, dy, dz, brightness) points, in real
    micrometers relative to that cell's own center. This is what a
    genuinely 3D per-cell view needs: the actual bright voxels this cell
    was detected from, not just a fitted sphere shape.

    Two filters are applied together, so every point shown is both bright
    AND actually inside this cell: (1) only the brighter voxels in the
    crop are kept (above their own local percentile, so it adapts to this
    cell's own brightness rather than one fixed number for every cell) --
    this is what shows the cell's real shape instead of a solid,
    uninformative block; (2) only voxels within this cell's own detected
    radius r are kept -- the exact same sphere boundary build_cell_mask
    and build_cell_labels use elsewhere to decide which voxels belong to
    this cell, so a bright neighboring cell or structure just outside
    that boundary (the crop box itself is padded wider than r, purely for
    cropping convenience) can never show up as if it were part of this
    cell. If that still leaves more than max_points, an evenly-spaced
    subset is kept so every cell's data stays small enough to embed
    directly in the HTML page, no matter how many cells there are in
    total.
    """
    D, H, W = volume.shape
    pad = max(int(np.ceil(r * pad_factor)), min_pad_voxels)
    z0, z1 = max(0, int(round(z - pad))), min(D, int(round(z + pad)) + 1)
    y0, y1 = max(0, int(round(y - pad))), min(H, int(round(y + pad)) + 1)
    x0, x1 = max(0, int(round(x - pad))), min(W, int(round(x + pad)) + 1)
    sub = volume[z0:z1, y0:y1, x0:x1]
    if sub.size == 0:
        return []

    cutoff = np.percentile(sub, intensity_percentile)
    zz, yy, xx = np.mgrid[z0:z1, y0:y1, x0:x1]
    within_cell = (zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2 <= r ** 2
    mask = (sub >= max(cutoff, 1)) & within_cell  # skip pure background (0) even if the percentile lands on it
    if not mask.any():
        mask = within_cell & (sub >= sub.max() * 0.5)  # fallback for a very flat/dim crop
    if not mask.any():
        mask = within_cell  # last resort: still only this cell's own sphere, unfiltered by brightness

    dz = (zz[mask].astype(np.float64) - z) * um_per_voxel
    dy = (yy[mask].astype(np.float64) - y) * um_per_voxel
    dx = (xx[mask].astype(np.float64) - x) * um_per_voxel
    brightness = sub[mask].astype(np.float64)

    n = len(brightness)
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points).astype(int)
        dz, dy, dx, brightness = dz[idx], dy[idx], dx[idx], brightness[idx]

    b_lo, b_hi = brightness.min(), brightness.max()
    if b_hi > b_lo:
        b_norm = (brightness - b_lo) / (b_hi - b_lo)
    else:
        b_norm = np.ones_like(brightness) * 0.7

    return [(round(float(a), 1), round(float(b), 1), round(float(c), 1), round(float(d), 2))
            for a, b, c, d in zip(dx, dy, dz, b_norm)]


def thumbnail_to_base64_png(thumb: np.ndarray, min_display_px: int = 96):
    """Turns a small cropped array into a base64-encoded PNG string that
    can be dropped straight into an HTML <img> tag with no separate image
    files to keep track of -- the whole report, pictures included, is one
    self-contained file. Raw crops are often only a handful of pixels
    across (a 4um-radius cell is tiny), so this also enlarges small
    crops with nearest-neighbor scaling (no smoothing/guessing of detail
    that isn't there) purely so they're not too small to see on screen.
    """
    img = Image.fromarray(thumb.astype(np.uint8), mode="L")
    if max(img.width, img.height) < min_display_px:
        scale = max(1, min_display_px // max(img.width, img.height))
        img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_xlsx_bytes(header, rows, sheet_name: str = "Cells", highlight_rows=None):
    """Builds a minimal but real Excel .xlsx file (one sheet: a header
    row, then one row per entry) entirely in memory, using only
    Python's standard library (zipfile + XML text) -- no openpyxl or other
    extra install needed. Numbers are written as real numeric cells, so
    they can be sorted, summed, or plotted in Excel straight away instead
    of being stuck as text.

    highlight_rows: an optional set of 0-based indices into `rows` (NOT
    counting the header) to paint with a yellow "warning" fill -- used to
    flag cells truncated by the edge of the imaged depth range, the same
    rows highlighted yellow in the HTML report.
    """
    import zipfile
    from xml.sax.saxutils import escape

    highlight_rows = highlight_rows or set()

    def col_letter(i):
        s = ""
        i += 1
        while i:
            i, rem = divmod(i - 1, 26)
            s = chr(65 + rem) + s
        return s

    def cell_xml(ref, value, style_idx=0):
        style_attr = f' s="{style_idx}"' if style_idx else ""
        if isinstance(value, (int, float, np.integer, np.floating)):
            return f'<c r="{ref}"{style_attr}><v>{value}</v></c>'
        return f'<c r="{ref}"{style_attr} t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'

    sheet_rows = []
    for r_i, row in enumerate([header] + list(rows)):
        style_idx = 1 if (r_i > 0 and (r_i - 1) in highlight_rows) else 0
        cells = "".join(cell_xml(f"{col_letter(c_i)}{r_i + 1}", v, style_idx) for c_i, v in enumerate(row))
        sheet_rows.append(f'<row r="{r_i + 1}">{cells}</row>')

    sheet_xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                 '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" '
                 'activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
                 f'<sheetData>{"".join(sheet_rows)}</sheetData></worksheet>')
    files = {
        "[Content_Types].xml":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/xl/styles.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
            '</Types>',
        "_rels/.rels":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>',
        "xl/workbook.xml":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets><sheet name="{escape(sheet_name[:31])}" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet1.xml"/>'
            '<Relationship Id="rId2" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
            'Target="styles.xml"/></Relationships>',
        "xl/styles.xml":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
            '<font><sz val="11"/><name val="Calibri"/><color rgb="FF9C6500"/></font></fonts>'
            '<fills count="3"><fill><patternFill patternType="none"/></fill>'
            '<fill><patternFill patternType="gray125"/></fill>'
            '<fill><patternFill patternType="solid"><fgColor rgb="FFFFEB9C"/>'
            '<bgColor indexed="64"/></patternFill></fill></fills>'
            '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
            '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
            '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" '
            'applyFont="1" applyFill="1"/></cellXfs>'
            '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
            '</styleSheet>',
        "xl/worksheets/sheet1.xml": sheet_xml,
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


def generate_cell_report(volume: np.ndarray, blobs: np.ndarray, um_per_voxel: float,
                          output_path, patient_label: str = "", zone_stats=None,
                          brightness_stats=None, frame_composition=None,
                          clustering_stats=None, confirmed_count=None,
                          confirmed_density=None):
    """Builds one self-contained HTML page listing every detected cell
    INDIVIDUALLY: one row per cell, with a small cropped picture of just
    that cell, its own real-world position/radius/estimated volume, and a
    "View in 3D" button that opens a small rotatable 3D view of just that
    cell's real local voxel data (drag with the mouse to rotate) -- not a
    flat picture, and not the whole crowded 3D scene either, just that one
    cell on its own. This is a direct answer to three separate problems
    with only having the napari viewer: (1) with hundreds/thousands of
    cells all shown at once and packed close together, individual cells
    are hard to make out purely by eye there, (2) the viewer has no table
    of numbers to read, save, or hand to a supervisor, and (3) even the
    per-cell picture is flattened (a 2D projection) -- the 3D view fixes
    that last part specifically.

    The 3D view is drawn with plain HTML5 canvas and a small amount of
    hand-written rotation math -- no external library, no internet
    connection needed to open this file later. Only one 3D view is ever
    active at a time (it redraws when a different cell's button is
    clicked), so the page stays fast no matter how many cells are in the
    table.

    Nothing here is invented -- every picture, every point in the 3D
    view, and every number comes directly from the real volume and from
    detect_cells_3d's own output.
    """
    # The volume only covers the depth range that was actually photographed
    # (from the shallowest to the deepest REAL image); z=0 here is that
    # shallowest edge. A cell whose full sphere doesn't fit inside
    # [0, total_depth_um] was only partly photographed -- some of it sits
    # in tissue that was never imaged, so its area/surface/volume below are
    # a real, geometry-based underestimate of the true cell, not a bug.
    total_depth_um = volume.shape[0] * um_per_voxel
    rows = []
    xlsx_rows = []
    all_points = {}
    edge_row_indices = set()
    n_edge_cells = 0
    min_vol_um3 = max_vol_um3 = None
    min_vol_is_edge = max_vol_is_edge = False
    for i, (z, y, x, r) in enumerate(blobs):
        cell_id = i + 1
        thumb = crop_cell_thumbnail(volume, z, y, x, r)
        b64 = thumbnail_to_base64_png(thumb)
        z_um, y_um, x_um = z * um_per_voxel, y * um_per_voxel, x * um_per_voxel
        r_um = r * um_per_voxel
        area_um2 = np.pi * (r_um ** 2)  # cross-section through the cell's center
        surface_um2 = 4.0 * np.pi * (r_um ** 2)  # whole outer surface of the sphere
        vol_um3 = (4.0 / 3.0) * np.pi * (r_um ** 3)
        is_edge = (z_um - r_um < 0) or (z_um + r_um > total_depth_um)
        if is_edge:
            edge_row_indices.add(i)
            n_edge_cells += 1
        if min_vol_um3 is None or vol_um3 < min_vol_um3:
            min_vol_um3, min_vol_is_edge = vol_um3, is_edge
        if max_vol_um3 is None or vol_um3 > max_vol_um3:
            max_vol_um3, max_vol_is_edge = vol_um3, is_edge
        all_points[str(cell_id)] = crop_cell_pointcloud(volume, z, y, x, r, um_per_voxel)

        row_class = ' class="edge-row"' if is_edge else ""
        edge_badge = (
            '<span class="badge-edge" title="Touches the top or bottom edge of the imaged '
            'depth range -- part of this cell was never photographed, so its size above is '
            'likely smaller than the true cell.">Edge</span>'
        ) if is_edge else ""
        rows.append(
            f"<tr{row_class}><td>{cell_id}</td>"
            f"<td><img src=\"data:image/png;base64,{b64}\" alt=\"cell {cell_id}\"></td>"
            f"<td>{z_um:.1f}</td><td>{y_um:.1f}</td><td>{x_um:.1f}</td>"
            f"<td>{r_um:.1f}</td><td>{area_um2:.1f}</td><td>{surface_um2:.1f}</td><td>{vol_um3:.0f}</td>"
            f"<td>{edge_badge}</td>"
            f"<td><button onclick=\"show3D({cell_id})\">View in 3D</button></td></tr>"
        )
        # Same rounding as the HTML table, so the spreadsheet matches what's on screen.
        xlsx_rows.append([cell_id, round(float(z_um), 1), round(float(y_um), 1),
                          round(float(x_um), 1), round(float(r_um), 1),
                          round(float(area_um2), 1), round(float(surface_um2), 1),
                          round(float(vol_um3)), "YES" if is_edge else ""])

    xlsx_header = ["Cell ID", "Z (um)", "Y (um)", "X (um)", "Radius (um)",
                   "Est. cross-section area (um^2)", "Est. surface area (um^2)",
                   "Est. volume (um^3)", "Edge cell (size may be underestimated)"]
    xlsx_b64 = base64.b64encode(
        build_xlsx_bytes(xlsx_header, xlsx_rows, highlight_rows=edge_row_indices)
    ).decode("ascii")
    safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in patient_label).strip("_")
    xlsx_filename = f"cells_{safe_label}.xlsx" if safe_label else "cells.xlsx"

    points_json = json.dumps(all_points, separators=(",", ":"))
    zone_html = ""
    if zone_stats:
        brightness_by_zone = {b["zone"]: b for b in brightness_stats} if brightness_stats else {}
        frames_by_zone = {f["zone"]: f for f in frame_composition} if frame_composition else {}
        zone_rows = "".join(
            f"<tr><td>{z['zone']}</td><td>{z['z_range_um'][0]:.0f}-{z['z_range_um'][1]:.0f}</td>"
            f"<td>{z['count']}</td><td>{z['density_per_mm3']:,.0f}</td>"
            + (f"<td>{brightness_by_zone[z['zone']]['mean_brightness']:.0f}</td>"
               if z['zone'] in brightness_by_zone else "")
            + (f"<td>{frames_by_zone[z['zone']]['pct_real']:.0f}% "
               f"({frames_by_zone[z['zone']]['n_real']} real / "
               f"{frames_by_zone[z['zone']]['n_interpolated']} interpolated)</td>"
               if z['zone'] in frames_by_zone else "")
            + "</tr>"
            for z in zone_stats
        )
        brightness_col = "<th>Avg brightness (0-255)</th>" if brightness_by_zone else ""
        frames_col = "<th>Real images</th>" if frames_by_zone else ""
        ant_density = zone_stats[0]["density_per_mm3"]
        post_density = zone_stats[2]["density_per_mm3"]
        if ant_density > post_density:
            zone_verdict = ("Matches the published pattern (denser near the anterior, thinner "
                             "toward the posterior) -- a good sign the detection is behaving sensibly.")
        else:
            zone_verdict = ("Does NOT match the published pattern (anterior is normally expected "
                             "to be denser than posterior). Worth checking whether deeper images "
                             "are dimmer/noisier, which can bias detection by depth.")
        brightness_note = ""
        if brightness_by_zone:
            brights = [brightness_by_zone[z['zone']]['mean_brightness'] for z in zone_stats]
            dimmest_i = int(np.argmin(brights))
            dimmest_zone = zone_stats[dimmest_i]['zone']
            if brights[dimmest_i] < 0.8 * (sum(brights) / len(brights)):
                brightness_note = (f"<p class=\"note\">The {dimmest_zone} zone is noticeably dimmer than the "
                                    f"others (avg brightness {brights[dimmest_i]:.0f} vs. "
                                    f"{sum(brights) / len(brights):.0f} average) -- this can explain a lower "
                                    f"cell count there as a detection issue, not a real biological drop.</p>")
            else:
                brightness_note = ("<p class=\"note\">Brightness is fairly even across depth, so the "
                                    "density differences above are less likely to be a simple lighting "
                                    "artifact.</p>")
        frames_note = ""
        if frames_by_zone:
            pct_reals = [frames_by_zone[z['zone']]['pct_real'] for z in zone_stats]
            lowest_i = int(np.argmin(pct_reals))
            lowest_zone = zone_stats[lowest_i]['zone']
            if pct_reals[lowest_i] < 0.7 * (sum(pct_reals) / len(pct_reals)) and pct_reals[lowest_i] < 50:
                frames_note = (f"<p class=\"note\">The {lowest_zone} zone is built mostly from "
                                f"computer-interpolated images ({pct_reals[lowest_i]:.0f}% real). "
                                f"Interpolated images are smoothed/blended, which can hide real cells "
                                f"from the detector even though brightness looks normal -- a likely "
                                f"explanation for a lower count there.</p>")
            else:
                frames_note = ("<p class=\"note\">All zones have a similar mix of real vs. "
                                "interpolated images, so this isn't a simple case of one zone "
                                "relying on more interpolation than the others.</p>")
        zone_html = f"""
<div class="card">
<h2>Density by depth (anterior &rarr; posterior)</h2>
<p class="note">Published corneal studies report keratocyte density as highest near the anterior
(front) of the stroma and lower toward the posterior (back). Splitting this volume into 3 equal
depth bands checks whether the same pattern shows up here -- an independent sanity check that
doesn't need a manual reference count.</p>
<table>
<thead><tr><th>Zone</th><th>Z range (&micro;m)</th><th>Cells</th><th>Density (cells/mm&sup3;)</th>{brightness_col}{frames_col}</tr></thead>
<tbody>{zone_rows}</tbody>
</table>
<p class="note">{zone_verdict}</p>
{brightness_note}
{frames_note}
</div>
"""

    clustering_html = ""
    if clustering_stats:
        cs = clustering_stats
        clustering_html = f"""
<div class="card">
<h2>Do cells cluster near real (non-interpolated) images?</h2>
<p class="note">Checks a visible pattern directly: cells sitting in a narrow &plusmn;{cs['band_half_width_um']:.0f}&micro;m
band around each REAL captured image, vs. how much of that would be expected purely by chance if
cells were spread evenly through the whole depth.</p>
<table>
<thead><tr><th>Cells actually near a real image</th><th>Expected if spread evenly</th></tr></thead>
<tbody><tr><td>{cs['pct_cells_near_real']:.0f}%</td><td>{cs['pct_expected_if_uniform']:.0f}%</td></tr></tbody>
</table>
<p class="note">{
    f"Cells clearly cluster near real images ({cs['pct_cells_near_real']:.0f}% vs. an expected "
    f"{cs['pct_expected_if_uniform']:.0f}% by chance) -- confirming detection is biased toward real, "
    f"non-interpolated depths rather than reflecting a smooth, continuous 3D structure."
    if cs['pct_cells_near_real'] > cs['pct_expected_if_uniform'] * 1.3
    else
    "Cells are not strongly clustered near real images specifically -- any depth pattern above is "
    "less likely to be a simple real-vs-interpolated artifact."
}</p>
</div>
"""

    confirmed_html = ""
    if confirmed_count is not None:
        confirmed_html = f"""
<div class="card card-good">
<h2>Confirmed cell count (no outside paper needed)</h2>
<p class="note"><b>{confirmed_count} of {len(blobs)}</b> detected cells sit
right next to a real captured image (not just an interpolated one) -- about
<b>{confirmed_density:,.0f} cells/mm&sup3;</b> if scaled to the whole volume. This is the most defensible
number this pipeline can give without a manual expert count, since it only counts cells backed by
real, unfabricated image data.</p>
<p class="note">It's a <b>lower bound</b>, not necessarily the final answer:
real cells sitting in the gaps between real images (never directly photographed there) are excluded,
so the true count is somewhere between this confirmed number and the full {len(blobs)} detected above.</p>
</div>
"""

    title = f"Detected cells{' - ' + patient_label if patient_label else ''}"

    stat_tiles = [("Total cells detected", f"{len(blobs)}")]
    if confirmed_count is not None:
        stat_tiles.append(("Confirmed cells", f"{confirmed_count}"))
    if confirmed_density is not None:
        stat_tiles.append(("Confirmed density", f"{confirmed_density:,.0f} /mm&sup3;"))
    stat_tiles.append(("Edge cells (size underestimated)", f"{n_edge_cells}"))
    if min_vol_um3 is not None:
        min_note = " (edge cell)" if min_vol_is_edge else ""
        max_note = " (edge cell)" if max_vol_is_edge else ""
        stat_tiles.append(("Min cell volume", f"{min_vol_um3:,.0f} &micro;m&sup3;{min_note}"))
        stat_tiles.append(("Max cell volume", f"{max_vol_um3:,.0f} &micro;m&sup3;{max_note}"))
    stats_html = '<div class="stats">' + "".join(
        f'<div class="stat-tile"><div class="stat-value">{v}</div>'
        f'<div class="stat-label">{k}</div></div>'
        for k, v in stat_tiles
    ) + '</div>'

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
  :root {{
    --bg: #14151b;
    --card-bg: #1c1d25;
    --card-border: #2c2d38;
    --text: #e8e8ec;
    --text-dim: #9a9aa5;
    --accent: #2b6cf6;
    --accent-soft: #1f56cc;
    --edge-bg: #3a2f10;
    --edge-border: #6b5416;
    --edge-text: #f4c95d;
    --good-bg: #16241a;
    --good-border: #2f5c3a;
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, "Segoe UI", Arial, sans-serif; background:var(--bg); color:var(--text);
          margin:0; padding:28px 32px 60px; line-height:1.5; }}
  h1 {{ font-size: 22px; font-weight: 600; margin: 0 0 4px; }}
  h2 {{ font-size: 16px; font-weight: 600; margin: 0 0 10px; color: var(--text); }}
  p.note {{ color: var(--text-dim); max-width: 820px; font-size: 13.5px; }}
  .card {{ background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 12px;
           padding: 18px 20px; margin: 16px 0; }}
  .card-good {{ background: var(--good-bg); border-color: var(--good-border); }}
  .stats {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0 20px; }}
  .stat-tile {{ background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 10px;
                padding: 12px 18px; min-width: 150px; }}
  .stat-value {{ font-size: 22px; font-weight: 700; color: var(--accent); }}
  .stat-label {{ font-size: 12px; color: var(--text-dim); margin-top: 2px; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 10px; background: var(--card-bg);
           border-radius: 10px; overflow: hidden; }}
  th, td {{ border: 1px solid var(--card-border); padding: 7px 10px; text-align: center; font-size: 13px; }}
  th {{ background:#22232c; position: sticky; top: 0; font-weight: 600; color: var(--text-dim);
        text-transform: uppercase; letter-spacing: 0.02em; font-size: 11px; }}
  tr:nth-child(even) {{ background:#1a1b23; }}
  tr:hover {{ background:#24252f; }}
  tr.edge-row, tr.edge-row:nth-child(even) {{ background: var(--edge-bg); }}
  tr.edge-row:hover {{ background:#47380f; }}
  .badge-edge {{ display:inline-block; background: var(--edge-border); color: var(--edge-text);
                 font-size:11px; font-weight:600; padding:2px 9px; border-radius:20px; }}
  img {{ image-rendering: pixelated; background:#000; display:block; margin:auto; border-radius:4px; }}
  input {{ padding:7px 10px; font-size:13px; margin-top:4px; width:220px; background: var(--card-bg);
           border: 1px solid var(--card-border); border-radius:8px; color: var(--text); }}
  button {{ padding:6px 14px; font-size:12.5px; cursor:pointer; background: var(--accent); color:#fff;
            border:none; border-radius:7px; font-weight:600; }}
  button:hover {{ background: var(--accent-soft); }}
  #viewer3d {{ position: sticky; top: 0; z-index: 5; background:var(--card-bg); border:1px solid var(--card-border);
               border-radius:12px; padding:14px; margin-top:10px; display:none; }}
  #viewer3d.active {{ display:flex; gap:16px; align-items:flex-start; }}
  #viewer3d canvas {{ background:#000; border:1px solid var(--card-border); border-radius:8px; cursor:grab; touch-action:none; }}
  #viewer3d .info {{ font-size:13px; line-height:1.6; }}
  #viewer3d .hint {{ color:var(--text-dim); font-size:12px; }}
  #closeViewer {{ margin-left:auto; }}
</style></head>
<body>
<h1>{title} -- {len(blobs)} cell(s) total</h1>
<p class="note">Each row is one cell detected by the 3D blob detection step, shown on its own as a
cropped picture of just that cell's own local area (not the whole crowded 3D scene). Position and
radius are in real micrometers (&micro;m), after resampling to an isotropic voxel grid. Estimated area and
volume treat each cell as a sphere using its own detected radius: area is the cross-section through the
cell's center (&pi;r&sup2;, comparable to a 2D cell area), surface area is the whole outer surface of the
cell (4&pi;r&sup2;), volume is (4/3)&pi;r&sup3;. Click "View in 3D" on any row to see
that cell's own real local voxel data as a rotatable 3D point cloud (drag to rotate) instead of a
flat picture. Filter by cell ID below. Rows marked <span class="badge-edge">Edge</span> touch the top
or bottom of the imaged depth range -- part of that cell was never photographed, so its area/surface/
volume above are a real underestimate of its true size (the same rows are highlighted yellow in the
exported .xlsx).</p>
{stats_html}
{zone_html}
{clustering_html}
{confirmed_html}
<input type="text" id="filterBox" placeholder="Filter by cell ID..." onkeyup="filterRows()">
<button onclick="exportXlsx()" style="margin-left:8px;">Export table to Excel (.xlsx)</button>

<div id="viewer3d">
  <canvas id="canvas3d" width="320" height="320"></canvas>
  <div class="info">
    <div id="viewer3dTitle"><b>Cell</b></div>
    <div class="hint">Drag with the mouse to rotate.<br>Brighter points = brighter real tissue signal.<br>Only points inside the detected cell boundary are shown.</div>
    <button id="closeViewer" onclick="hide3D()">Close</button>
  </div>
</div>

<table id="cellTable">
<thead><tr><th>Cell ID</th><th>Image</th><th>Z (&micro;m)</th><th>Y (&micro;m)</th><th>X (&micro;m)</th>
<th>Radius (&micro;m)</th><th>Est. cross-section area (&micro;m&sup2;)</th><th>Est. surface area (&micro;m&sup2;)</th><th>Est. volume (&micro;m&sup3;)</th><th>Edge?</th><th>3D</th></tr></thead>
<tbody>
{''.join(rows)}
</tbody>
</table>

<script>
var CELL_POINTS = {points_json};
var CELLS_XLSX_B64 = "{xlsx_b64}";

// The .xlsx is pre-built in Python and embedded here, so export works
// offline with no library -- this just turns it back into a file download.
function exportXlsx() {{
  var bin = atob(CELLS_XLSX_B64);
  var bytes = new Uint8Array(bin.length);
  for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  var blob = new Blob([bytes], {{type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}});
  var a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "{xlsx_filename}";
  document.body.appendChild(a);
  a.click();
  setTimeout(function() {{ URL.revokeObjectURL(a.href); a.remove(); }}, 0);
}}

function filterRows() {{
  var q = document.getElementById("filterBox").value.trim();
  var rows = document.getElementById("cellTable").getElementsByTagName("tbody")[0].rows;
  for (var i = 0; i < rows.length; i++) {{
    var id = rows[i].cells[0].textContent.trim();
    rows[i].style.display = (q === "" || id === q) ? "" : "none";
  }}
}}

// ---- Minimal, dependency-free 3D point-cloud viewer (plain canvas) ----
// Rotates the current cell's real local voxel points with the mouse and
// draws them with simple painter's-algorithm depth sorting -- far points
// drawn first, near points drawn on top and slightly bigger/brighter, so
// the picture still reads as "3D" without needing WebGL or any library.
var rot = {{x: -0.5, y: 0.6}};
var dragging = false, lastMouse = null;
var currentPoints = null;

function show3D(cellId) {{
  currentPoints = CELL_POINTS[String(cellId)] || [];
  var panel = document.getElementById("viewer3d");
  panel.classList.add("active");
  document.getElementById("viewer3dTitle").innerHTML =
    "<b>Cell " + cellId + "</b> -- " + currentPoints.length + " voxels shown";
  panel.scrollIntoView({{behavior: "smooth", block: "start"}});
  draw3D();
}}

function hide3D() {{
  document.getElementById("viewer3d").classList.remove("active");
  currentPoints = null;
}}

function rotatePoint(p, rx, ry) {{
  var x = p[0], y = p[1], z = p[2];
  // rotate around X axis
  var cosx = Math.cos(rx), sinx = Math.sin(rx);
  var y1 = y * cosx - z * sinx;
  var z1 = y * sinx + z * cosx;
  // rotate around Y axis
  var cosy = Math.cos(ry), siny = Math.sin(ry);
  var x2 = x * cosy + z1 * siny;
  var z2 = -x * siny + z1 * cosy;
  return [x2, y1, z2];
}}

function draw3D() {{
  var canvas = document.getElementById("canvas3d");
  var ctx = canvas.getContext("2d");
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (!currentPoints || currentPoints.length === 0) {{
    ctx.fillStyle = "#666";
    ctx.font = "13px Arial";
    ctx.fillText("(no voxel data for this cell)", 60, 160);
    return;
  }}
  var cx = canvas.width / 2, cy = canvas.height / 2;
  var scale = 9; // pixels per micrometer, tuned for typical 4-15um cell radii
  var rotated = currentPoints.map(function(p) {{
    var r3 = rotatePoint(p, rot.x, rot.y);
    return {{x: r3[0], y: r3[1], z: r3[2], b: p[3]}};
  }});
  rotated.sort(function(a, b) {{ return a.z - b.z; }}); // far (small z) first
  var zs = rotated.map(function(p) {{ return p.z; }});
  var zMin = Math.min.apply(null, zs), zMax = Math.max.apply(null, zs);
  var zRange = (zMax - zMin) || 1;
  for (var i = 0; i < rotated.length; i++) {{
    var p = rotated[i];
    var depth = (p.z - zMin) / zRange; // 0 = far, 1 = near
    var px = cx + p.x * scale;
    var py = cy - p.y * scale;
    var radius = 1.5 + depth * 2.5;
    var shade = Math.round(80 + 175 * p.b * (0.5 + 0.5 * depth));
    ctx.beginPath();
    ctx.arc(px, py, radius, 0, Math.PI * 2);
    ctx.fillStyle = "rgb(" + shade + "," + shade + "," + shade + ")";
    ctx.fill();
  }}
}}

(function setupDragging() {{
  var canvas = document.getElementById("canvas3d");
  function start(x, y) {{ dragging = true; lastMouse = {{x: x, y: y}}; canvas.style.cursor = "grabbing"; }}
  function move(x, y) {{
    if (!dragging || !lastMouse) return;
    var dx = x - lastMouse.x, dy = y - lastMouse.y;
    rot.y += dx * 0.01;
    rot.x += dy * 0.01;
    lastMouse = {{x: x, y: y}};
    draw3D();
  }}
  function end() {{ dragging = false; lastMouse = null; canvas.style.cursor = "grab"; }}
  canvas.addEventListener("mousedown", function(e) {{ start(e.clientX, e.clientY); }});
  window.addEventListener("mousemove", function(e) {{ move(e.clientX, e.clientY); }});
  window.addEventListener("mouseup", end);
  canvas.addEventListener("touchstart", function(e) {{
    var t = e.touches[0]; start(t.clientX, t.clientY); e.preventDefault();
  }}, {{passive: false}});
  canvas.addEventListener("touchmove", function(e) {{
    var t = e.touches[0]; move(t.clientX, t.clientY); e.preventDefault();
  }}, {{passive: false}});
  canvas.addEventListener("touchend", end);
}})();
</script>
</body></html>"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


def view_volume_with_cells(volume: np.ndarray, labels: np.ndarray, blobs: np.ndarray,
                            um_per_voxel: float, n_cells: int, show_tissue: bool = True):
    viewer = napari.Viewer(ndisplay=3, title="Corneal stroma volume - transparent + detected cells")

    # show_tissue=False skips the translucent grayscale tissue layer
    # entirely -- no background image, just plain black, with only the
    # colored detected-cell blobs shown on top. This removes any
    # ambiguity about what the gray streaky texture is (nothing to
    # mistake for nerves/noise), and it's also lighter to render since
    # napari isn't drawing a full translucent volume underneath.
    tissue_layer = None
    if show_tissue:
        # Real confocal images rarely use the full 0-255 range -- most of the
        # tissue signal usually sits in a fairly narrow, dim band. Fixed
        # contrast_limits=(0, 255) treats that dim band as "almost black," so
        # the translucent tissue can end up invisible even though the data is
        # there. Stretching to this volume's own 1st-99th percentile brings
        # the real signal into a visible range, whatever this particular scan's
        # brightness happens to be.
        lo, hi = np.percentile(volume, [1, 99])
        if hi <= lo:
            lo, hi = float(volume.min()), max(float(volume.max()), lo + 1)
        tissue_layer = viewer.add_image(
            volume,
            name="stroma (translucent)",
            scale=(um_per_voxel, um_per_voxel, um_per_voxel),
            colormap="gray",
            contrast_limits=(lo, hi),
            rendering="attenuated_mip",
            opacity=0.45,
            blending="translucent",
        )
        try:
            tissue_layer.attenuation = 0.05
        except Exception:
            pass

    # A napari Labels layer, unlike a plain binary image, gives every
    # distinct whole number in `labels` its OWN automatically-assigned,
    # visually distinct color -- so cell #1 and cell #2 sitting right next
    # to each other are no longer indistinguishable solid white blobs, they
    # are two differently-colored objects. Clicking on one selects just
    # that cell (its ID appears in the layer's status readout), and the
    # eye icon / opacity slider still works the same way as any other
    # layer. This directly replaces the old "one shared white mask" cell
    # layer with per-cell identity.
    cell_layer = viewer.add_labels(
        labels,
        name=f"detected cells ({n_cells})",
        scale=(um_per_voxel, um_per_voxel, um_per_voxel),
        opacity=1.0,
        blending="translucent_no_depth",
    )
    try:
        cell_layer.rendering = "translucent"
    except Exception:
        pass

    # Click-to-isolate, directly in this 3D view -- no HTML page needed.
    # "pick" mode makes a click select whichever cell is under the cursor
    # (napari's own built-in behavior for a Labels layer); the callback
    # below just prints that cell's real position/radius/volume to the
    # terminal the instant it's picked, the same numbers the HTML report
    # shows, without leaving the viewer. Pressing "i" then toggles
    # show_selected_label, which hides every OTHER cell so only the one
    # just clicked remains visible in the 3D scene (still inside the
    # translucent tissue for context) -- press "i" again to bring every
    # cell back.
    try:
        cell_layer.mode = "pick"
    except Exception:
        pass

    def _on_label_selected(event=None):
        label_id = cell_layer.selected_label
        if label_id and 1 <= label_id <= len(blobs):
            z, y, x, r = blobs[label_id - 1]
            z_um, y_um, x_um = z * um_per_voxel, y * um_per_voxel, x * um_per_voxel
            r_um = r * um_per_voxel
            vol_um3 = (4.0 / 3.0) * np.pi * (r_um ** 3)
            print(f"\n[Clicked] Cell {label_id}: Z={z_um:.1f}µm Y={y_um:.1f}µm X={x_um:.1f}µm "
                  f"radius={r_um:.1f}µm  est. volume={vol_um3:.0f}µm³  "
                  f"(press 'i' to isolate/un-isolate this cell in the 3D view)")

    try:
        cell_layer.events.selected_label.connect(_on_label_selected)
    except Exception:
        pass

    def _toggle_isolate(viewer_):
        cell_layer.show_selected_label = not cell_layer.show_selected_label

    try:
        viewer.bind_key("i", _toggle_isolate)
    except Exception:
        pass

    # Clicking a precise cell in a fully rendered, see-through 3D volume is
    # unreliable -- the click has to guess which cell along that line of
    # sight was meant, through a translucent tissue and possibly other
    # cells in front of or behind it, so it often lands on the wrong one
    # (usually whichever is closest to the camera on that line, not
    # whichever looks closest on screen). A small "Jump to cell" panel
    # sidesteps that guesswork entirely: type the exact cell ID you want
    # (from the printed click info, or from the HTML report) and it jumps
    # straight to that cell and isolates it -- no aiming required.
    #
    # Built from individual widgets (not the @magicgui one-line shortcut)
    # specifically so the info readout is a real multi-line, word-wrapped
    # label -- the single-line box the shortcut gives you truncates long
    # text instead of showing it all, which is exactly what made the
    # earlier version look cut off/cramped.
    try:
        from magicgui.widgets import Container, SpinBox, PushButton, Label

        max_id = max(1, len(blobs))
        cell_id_box = SpinBox(value=1, min=1, max=max_id, label="cell id")
        go_button = PushButton(text="Go to cell")
        info_label = Label(value="(pick a cell id above, then click \"Go to cell\")")
        try:
            info_label.native.setWordWrap(True)
        except Exception:
            pass

        def _go_to_cell():
            cell_id = int(cell_id_box.value)
            cell_layer.selected_label = cell_id
            cell_layer.show_selected_label = True
            if 1 <= cell_id <= len(blobs):
                z, y, x, r = blobs[cell_id - 1]
                z_um, y_um, x_um = z * um_per_voxel, y * um_per_voxel, x * um_per_voxel
                r_um = r * um_per_voxel
                vol_um3 = (4.0 / 3.0) * np.pi * (r_um ** 3)
                info_label.value = (
                    f"Cell {cell_id}\n"
                    f"Position (µm): Z={z_um:.1f}, Y={y_um:.1f}, X={x_um:.1f}\n"
                    f"Radius: {r_um:.1f} µm\n"
                    f"Est. volume: {vol_um3:.0f} µm³"
                )
            else:
                info_label.value = f"Cell {cell_id}: out of range (1-{max_id})"

        go_button.clicked.connect(_go_to_cell)
        panel = Container(widgets=[cell_id_box, go_button, info_label], labels=False)
        viewer.window.add_dock_widget(panel, area="right", name="Jump to cell")
    except Exception:
        pass

    # A Points layer, one point per detected cell center, adds a second,
    # complementary way to inspect cells individually: hovering over a
    # point shows a small tooltip with that cell's own ID and its real
    # radius in micrometers (not just its color), and points can be
    # clicked/selected the same way. Not required to see cells separately
    # (the Labels layer above already does that) -- this is for reading
    # off a specific cell's numbers.
    points_layer = None
    if len(blobs):
        centers_um = blobs[:, :3] * um_per_voxel
        radii_um = blobs[:, 3] * um_per_voxel
        cell_ids = np.arange(1, len(blobs) + 1)
        point_properties = {"cell_id": cell_ids, "radius_um": np.round(radii_um, 1)}
        points_layer = viewer.add_points(
            centers_um,
            name="cell centers (hover for id/radius)",
            size=np.clip(radii_um * 0.6, 1.0, None),
            properties=point_properties,
            face_color="transparent",
            border_color="white",
            border_width=0.15,
            opacity=0.9,
        )
        try:
            points_layer.text = {
                "string": "{cell_id}",
                "size": 8,
                "color": "white",
                "visible": False,  # off by default (labels crowd a dense volume); toggle on in the layer controls
            }
        except Exception:
            pass

    # Minimum-volume filter: a slider docked in the viewer. Raising it hides
    # every cell whose estimated volume (the same (4/3)*pi*r^3 shown in the
    # report and the click info) is BELOW the slider value, so the 3D scene
    # only keeps cells with volume >= the value. 0 = show everything.
    # Hiding is done by blanking those cells' IDs in the labels data (and
    # un-showing their center points) -- nothing is deleted, and lowering
    # the slider brings them straight back.
    if len(blobs):
        try:
            from magicgui.widgets import Container, FloatSlider, Label

            cell_volumes = (4.0 / 3.0) * np.pi * ((blobs[:, 3] * um_per_voxel) ** 3)
            min_vol_all, max_vol_all = float(cell_volumes.min()), float(cell_volumes.max())
            n_total = len(blobs)
            all_ids = np.arange(1, n_total + 1)
            state = {"n_visible": n_total}

            vol_slider = FloatSlider(value=0.0, min=0.0, max=max_vol_all,
                                      step=max(max_vol_all / 500.0, 1.0),
                                      label="min volume")
            vol_info = Label(value=(f"Showing all {n_total} cells\n"
                                    f"Volume range: {min_vol_all:,.0f} - {max_vol_all:,.0f} \u00b5m\u00b3"))
            try:
                vol_info.native.setWordWrap(True)
            except Exception:
                pass

            def _apply_volume_filter(value=None):
                threshold = float(vol_slider.value)
                keep = cell_volumes >= threshold
                n_keep = int(keep.sum())
                # keep-set only ever shrinks as the threshold rises, so the
                # same count means the same cells -- skip the redraw.
                if n_keep != state["n_visible"]:
                    lut = np.zeros(n_total + 1, dtype=labels.dtype)
                    lut[all_ids[keep]] = all_ids[keep]
                    cell_layer.data = lut[labels]
                    if points_layer is not None:
                        try:
                            points_layer.shown = keep
                        except Exception:
                            pass
                    cell_layer.name = f"detected cells ({n_keep} of {n_total})"
                    state["n_visible"] = n_keep
                vol_info.value = (f"Showing {n_keep} of {n_total} cells\n"
                                  f"(volume >= {threshold:,.0f} \u00b5m\u00b3)\n"
                                  f"Volume range: {min_vol_all:,.0f} - {max_vol_all:,.0f} \u00b5m\u00b3")

            vol_slider.changed.connect(_apply_volume_filter)
            vol_panel = Container(widgets=[vol_slider, vol_info], labels=True)
            viewer.window.add_dock_widget(vol_panel, area="right", name="Volume filter")
        except Exception as e:
            print(f"Could not add the volume filter slider ({type(e).__name__}: {e}).")

    # Color cells by volume: every cell gets a color from a rainbow scale
    # (dark blue -> cyan -> green -> yellow -> orange -> dark red) according
    # to its volume (4/3)*pi*r^3 -- the same number shown in the report and
    # the click info. The smallest cell of the whole scan is dark blue, the
    # largest is dark red, and the color is strictly proportional to volume
    # in between. The scale always covers the WHOLE scan, so the "min
    # volume" slider never changes any cell's color. The checkbox switches
    # back to the original random per-cell colors. The legend bar shows the
    # volume (in um^3) at 5 evenly spaced positions.
    if len(blobs):
        try:
            from qtpy.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox
            from qtpy.QtCore import Qt

            vol_um3 = (4.0 / 3.0) * np.pi * ((blobs[:, 3] * um_per_voxel) ** 3)
            vmin, vmax = float(vol_um3.min()), float(vol_um3.max())
            n_cells_total = len(blobs)

            # 15 evenly spaced anchor colors of the "turbo" rainbow scale;
            # in-between colors are linearly interpolated.
            _stops_hex = ["#30123b", "#4145ab", "#4675ed", "#39a2fc", "#1bcfd4",
                          "#24eca6", "#61fc6c", "#a4fc3b", "#d1e834", "#f3c63a",
                          "#fe9b2d", "#f36315", "#d93806", "#b11901", "#7a0403"]
            _stops = np.array([[int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
                               for h in _stops_hex])
            _stop_pos = np.linspace(0.0, 1.0, len(_stops))

            def _colors(t):
                t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
                return np.stack([np.interp(t, _stop_pos, _stops[:, c]) for c in range(3)], axis=-1)

            if vmax > vmin:
                t_cells = (vol_um3 - vmin) / (vmax - vmin)
            else:
                t_cells = np.full(n_cells_total, 0.5)
            rgb_cells = _colors(t_cells)

            original_colormap = getattr(cell_layer, "colormap", None)

            def _set_volume_colors():
                try:
                    from napari.utils.colormaps import DirectLabelColormap
                    color_dict = {None: np.array([0.0, 0.0, 0.0, 0.0]),
                                  0: np.array([0.0, 0.0, 0.0, 0.0])}
                    for i in range(n_cells_total):
                        color_dict[i + 1] = np.append(rgb_cells[i], 1.0)
                    cell_layer.colormap = DirectLabelColormap(color_dict=color_dict)
                except ImportError:
                    # older napari: per-label colors set through .color
                    cell_layer.color = {i + 1: np.append(rgb_cells[i], 1.0)
                                        for i in range(n_cells_total)}

            def _set_random_colors():
                if original_colormap is not None:
                    cell_layer.colormap = original_colormap
                else:
                    cell_layer.color = {}

            color_check = QCheckBox("Color cells by volume")
            color_check.setChecked(True)

            # legend: gradient bar built from the same colors + 5 volume labels
            bar = QLabel()
            bar.setFixedHeight(18)
            stops_css = ", ".join(f"stop:{pos:.3f} {h}" for pos, h in zip(_stop_pos, _stops_hex))
            bar.setStyleSheet(f"background: qlineargradient(x1:0, y1:0, x2:1, y2:0, {stops_css});"
                              " border: 1px solid #888;")
            ends = QHBoxLayout()
            n_ticks = 5
            for k in range(n_ticks):
                lab = QLabel(f"{vmin + (vmax - vmin) * k / (n_ticks - 1):,.0f}")
                if k == n_ticks - 1:
                    lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                elif k > 0:
                    lab.setAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
                ends.addWidget(lab)
            note = QLabel("Cell volume in \u00b5m\u00b3. Blue = small cell, red = large cell.")
            try:
                note.setWordWrap(True)
            except Exception:
                pass

            def _on_color_toggled(checked=None):
                try:
                    if color_check.isChecked():
                        _set_volume_colors()
                    else:
                        _set_random_colors()
                except Exception as e:
                    print(f"Could not change the cell colors ({type(e).__name__}: {e}).")

            color_check.toggled.connect(_on_color_toggled)

            color_panel = QWidget()
            col_layout = QVBoxLayout(color_panel)
            col_layout.addWidget(color_check)
            col_layout.addWidget(bar)
            col_layout.addLayout(ends)
            col_layout.addWidget(note)
            col_layout.addStretch(1)

            _on_color_toggled()
            viewer.window.add_dock_widget(color_panel, area="right", name="Color by volume")
        except Exception as e:
            print(f"Could not color cells by volume ({type(e).__name__}: {e}).")

    # Newer napari versions moved the scale bar under viewer.canvas.overlays
    # and read its unit from each layer instead of the scale bar itself;
    # older versions only have the plain viewer.scale_bar. Try the new
    # location first and fall back, so this runs cleanly either way.
    #
    # All three layers (tissue, cell labels, cell-center points) must get
    # the same "um" unit here -- if even one is left out, napari treats it
    # as being in different units from the rest and shows a warning
    # ("Inconsistent units across layers") instead of a working scale bar.
    all_layers = ([tissue_layer] if tissue_layer is not None else []) + [cell_layer] \
        + ([points_layer] if points_layer is not None else [])
    try:
        scale_bar = viewer.canvas.overlays.scale_bar
        scale_bar.visible = True
        for layer in all_layers:
            try:
                layer.units = "um"
            except Exception:
                pass
    except AttributeError:
        viewer.scale_bar.visible = True
        try:
            viewer.scale_bar.unit = "um"
        except Exception:
            pass

    viewer.window.resize(1400, 900)

    # The default 3D camera angle napari opens with looks almost straight
    # along the depth axis -- for a block this thin in depth compared to
    # its width/height, that shows it nearly edge-on: real, continuous
    # tissue can look like separate disconnected slivers/columns purely
    # because of that viewing angle, not because anything is actually
    # missing. Opening at an angled (3/4) view instead avoids that
    # confusing first impression. The view can still be freely rotated
    # with the mouse afterward. Newer napari moved this to
    # viewer.scene.camera; older versions only have viewer.camera.
    try:
        camera = viewer.scene.camera
    except AttributeError:
        camera = viewer.camera
    try:
        camera.angles = (20.0, 50.0, 50.0)
    except Exception:
        pass

    napari.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_folder", help="Folder containing the selected images.")
    parser.add_argument("--L", type=float, default=10.0,
                         help="Target depth spacing in real micrometers, used to build the "
                              "volume (default 10.0). Smaller = denser/more accurate volume, "
                              "but slower and more memory.")
    parser.add_argument("--voxel-size-um", type=float, default=DEFAULT_VOXEL_SIZE_UM,
                         help=f"Real-world size (in micrometers) of one voxel on every axis "
                              f"after resampling (default {DEFAULT_VOXEL_SIZE_UM}). Smaller = "
                              f"finer/more accurate volume, but much slower and more memory "
                              f"-- 2.0 is normally plenty fine for 4-15um-radius cells.")
    parser.add_argument("--min-radius-um", type=float, default=4.0,
                         help="Smallest real cell radius to search for, in micrometers (default 4.0).")
    parser.add_argument("--max-radius-um", type=float, default=15.0,
                         help="Largest real cell radius to search for, in micrometers (default 15.0).")
    parser.add_argument("--threshold-rel", type=float, default=0.15,
                         help="Detection sensitivity, relative to this volume's own strongest "
                              "response (0-1, default 0.15). Lower = more sensitive; raise = stricter. "
                              "Ignored if --auto-threshold is set.")
    parser.add_argument("--auto-threshold", action="store_true",
                         help="Instead of using --threshold-rel (a number you pick by hand), compute "
                              "the detection cutoff automatically from this volume's own data using "
                              "Otsu's method (classical, not AI) -- no manual number, and it adapts "
                              "fresh to every image/patient. Recommended when you don't yet have a "
                              "manual/expert count to validate a fixed --threshold-rel against.")
    parser.add_argument("--threshold-sweep", type=str, default=None,
                         help="Optional: a comma-separated list of threshold_rel values to test "
                              "back-to-back on this same volume, e.g. --threshold-sweep 0.05,0.08,0.10,0.15,0.20 "
                              "-- prints the cell count found at each one, so you can see whether the "
                              "result is stable (counts change gradually) or was sitting right on a "
                              "cliff (counts jump wildly for small changes). This is a sanity check, not "
                              "a replacement for comparing against a manual count. The viewer still opens "
                              "afterward using --threshold-rel as normal; the sweep does not change that.")
    parser.add_argument("--report", action="store_true", default=True,
                         help="Generate a self-contained HTML page listing every detected cell "
                              "individually -- one row per cell with its own cropped picture, "
                              "position, radius and estimated volume (default: on). Use --no-report "
                              "to skip it.")
    parser.add_argument("--no-report", dest="report", action="store_false",
                         help="Skip generating the HTML cell report.")
    parser.add_argument("--report-path", type=str, default=None,
                         help="Where to save the HTML cell report (default: cell_report.html "
                              "inside the data folder given above).")
    parser.add_argument("--no-viewer", action="store_true",
                         help="Skip opening the napari 3D viewer -- useful if you only want the "
                              "HTML report and don't need to look at the 3D scene this run.")
    parser.add_argument("--confirmed-only", action="store_true",
                         help="Show/report only the 'confirmed' cells (those backed by a real, "
                              "non-interpolated image nearby) in the 3D viewer and HTML report, "
                              "instead of every detected cell. The diagnostic stats printed above "
                              "(density by depth, brightness, clustering, etc.) still describe the "
                              "FULL detected set, so you can see both numbers side by side.")
    parser.add_argument("--hide-tissue", action="store_true",
                         help="Don't show the translucent grayscale tissue/background in the 3D "
                              "viewer -- plain black background, only the colored detected-cell "
                              "blobs on top. Removes any ambiguity about the gray streaky texture "
                              "in the background, and renders lighter/faster.")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    entries, unparsed = parse_folder(folder)
    exclude_path = folder / "excluded_frames.txt"
    excluded = load_excluded(exclude_path)
    real_shown = sorted((e for e in entries if e["filename"] not in excluded),
                         key=lambda e: e["depth_um"])
    if not real_shown:
        raise SystemExit("No images to build a volume from (check exclusions / folder path).")

    frames = linear_interpolate_stack(real_shown, args.L)
    print(f"Built {len(frames)} depth positions (real + interpolated) at L={args.L}um.")

    volume = build_volume(frames)
    print(f"Raw volume shape (depth, height, width) = {volume.shape}")

    t0 = time.time()
    iso_volume, um_per_voxel = make_isotropic(volume, z_step_um=args.L,
                                               target_voxel_um=args.voxel_size_um)
    print(f"Isotropic volume shape = {iso_volume.shape} ({iso_volume.size:,} voxels), "
          f"{um_per_voxel:.4f} um per voxel on every axis (X/Y/Z all real micrometers now). "
          f"[{time.time() - t0:.1f}s]")

    if args.threshold_sweep:
        sweep_values = [float(v.strip()) for v in args.threshold_sweep.split(",") if v.strip()]
        print(f"\nSweeping threshold_rel over {sweep_values} "
              f"(same volume, radius range {args.min_radius_um}-{args.max_radius_um}um):")
        for tr in sweep_values:
            t0 = time.time()
            sweep_blobs = detect_cells_3d(iso_volume, um_per_voxel=um_per_voxel,
                                           min_radius_um=args.min_radius_um,
                                           max_radius_um=args.max_radius_um,
                                           threshold_rel=tr)
            print(f"  threshold_rel={tr:.3f} -> {len(sweep_blobs)} cell(s)  [{time.time() - t0:.1f}s]")
        print("If the counts above climb steadily as threshold_rel drops, that's expected -- "
              "lower threshold_rel always finds more, fainter blobs. What matters is whether "
              "there's a wide, stable plateau (several nearby values giving a similar count) "
              "around the value you plan to use -- that suggests the result isn't just an "
              "arbitrary pick. If the count jumps sharply right around --threshold-rel, that's "
              "a sign this setting alone shouldn't be trusted without a manual count to check it.\n")

    t0 = time.time()
    if args.auto_threshold:
        print("Using --auto-threshold: computing the cutoff from this volume's own data "
              "(Otsu's method) instead of --threshold-rel.")
    blobs = detect_cells_3d(iso_volume, um_per_voxel=um_per_voxel,
                             min_radius_um=args.min_radius_um,
                             max_radius_um=args.max_radius_um,
                             threshold_rel=args.threshold_rel,
                             auto_threshold=args.auto_threshold)
    print(f"{len(blobs)} cell(s) detected in 3D "
          f"(real radius range searched: {args.min_radius_um}-{args.max_radius_um}um). "
          f"[{time.time() - t0:.1f}s]")

    t0 = time.time()
    labels = build_cell_labels(iso_volume.shape, blobs)
    print(f"Cell labels built (each of the {len(blobs)} cells has its own ID, 1-{len(blobs)}). "
          f"[{time.time() - t0:.1f}s]")

    n_present, missing_ids = verify_cell_labels(labels, len(blobs))
    if not missing_ids:
        print(f"Verified: all {len(blobs)} detected cells actually have voxels in the 3D volume "
              f"({n_present}/{len(blobs)}) -- every one of them is really there, visible and "
              f"selectable, not just counted.")
    else:
        print(f"WARNING: {len(missing_ids)} of the {len(blobs)} detected cell(s) have ZERO voxels "
              f"in the 3D volume -- they were completely covered by another overlapping cell "
              f"during rendering, so they're counted in the total but not actually visible or "
              f"selectable. Missing cell ID(s): {missing_ids}")

    zone_stats = compute_depth_zone_densities(blobs, iso_volume.shape, um_per_voxel)
    print("\nDensity by depth (anterior -> posterior):")
    for z in zone_stats:
        lo, hi = z["z_range_um"]
        print(f"  {z['zone']:<10} ({lo:.0f}-{hi:.0f}µm): {z['count']:4d} cells, "
              f"{z['density_per_mm3']:,.0f} cells/mm³")
    ant_density = zone_stats[0]["density_per_mm3"]
    post_density = zone_stats[2]["density_per_mm3"]
    if ant_density > post_density:
        print("This matches the published pattern (denser near the anterior, thinner toward "
              "the posterior) -- a good independent sign the detection is behaving sensibly.")
    else:
        print("This does NOT match the published pattern (which expects anterior > posterior). "
              "Worth checking whether deeper images are dimmer/noisier in this dataset, which "
              "could be under- or over-detecting cells at certain depths rather than reflecting "
              "a true biological difference.")

    brightness_stats = compute_depth_zone_brightness(iso_volume)
    print("\nAverage image brightness by depth (0-255, checks for a lighting/detection bias):")
    for b in brightness_stats:
        print(f"  {b['zone']:<10}: avg brightness {b['mean_brightness']:.0f}  (std {b['std_brightness']:.0f})")
    brights = [b["mean_brightness"] for b in brightness_stats]
    dimmest = brightness_stats[int(np.argmin(brights))]
    if dimmest["mean_brightness"] < 0.8 * (sum(brights) / len(brights)):
        print(f"  -> The {dimmest['zone']} zone is noticeably dimmer than the others -- this can "
              f"explain a lower cell count there as a detection issue, not biology.")
    else:
        print("  -> Brightness is fairly even across depth, so the density differences above are "
              "less likely to be a simple lighting artifact.")

    total_depth_um = iso_volume.shape[0] * um_per_voxel
    frame_composition = compute_depth_zone_frame_composition(frames, total_depth_um)
    print("\nReal vs. interpolated images by depth (checks for a smoothing/detection bias):")
    for f in frame_composition:
        print(f"  {f['zone']:<10}: {f['pct_real']:.0f}% real "
              f"({f['n_real']} real / {f['n_interpolated']} interpolated)")
    pct_reals = [f["pct_real"] for f in frame_composition]
    lowest = frame_composition[int(np.argmin(pct_reals))]
    if lowest["pct_real"] < 0.7 * (sum(pct_reals) / len(pct_reals)) and lowest["pct_real"] < 50:
        print(f"  -> The {lowest['zone']} zone relies mostly on interpolated (blended) images "
              f"({lowest['pct_real']:.0f}% real). Interpolated images are smoothed, which can hide "
              f"real cells from the detector even though brightness looks normal -- a likely "
              f"explanation for a lower count there.")
    else:
        print("  -> All zones have a similar mix of real vs. interpolated images, so this isn't a "
              "simple case of one zone relying on more interpolation than the others.")

    clustering_stats = compute_cell_clustering_near_real_frames(blobs, frames, um_per_voxel)
    print(f"\nDo cells cluster near real (non-interpolated) images? "
          f"(band = +/-{clustering_stats['band_half_width_um']:.0f}um around each real image)")
    print(f"  Cells actually near a real image: {clustering_stats['pct_cells_near_real']:.0f}%")
    print(f"  Expected if spread evenly:        {clustering_stats['pct_expected_if_uniform']:.0f}%")
    if clustering_stats["pct_cells_near_real"] > clustering_stats["pct_expected_if_uniform"] * 1.3:
        print("  -> Cells clearly cluster near real images -- confirms detection is biased toward "
              "real, non-interpolated depths rather than reflecting a smooth 3D structure.")
    else:
        print("  -> Cells are not strongly clustered near real images specifically.")

    biggest_gaps = compute_real_frame_gaps(frames)
    print("\nBiggest gaps between one real image and the next (where confirmed-only cells get "
          "removed the most):")
    for g in biggest_gaps:
        print(f"  {g['gap_um']:.0f}um gap, between real images at Z={g['from_z_um']:.0f}um "
              f"and Z={g['to_z_um']:.0f}um")
    print("  A whole gap like this becomes one continuous stretch with zero confirmed cells -- "
          "in a rotated 3D view, that can look like an entire region was 'emptied out' on one "
          "side, when it's really just one depth range with no nearby real photo.")

    confirmed_blobs, confirmed_mask = filter_confirmed_cells(blobs, frames, um_per_voxel)
    total_volume_mm3 = np.prod(iso_volume.shape) * (um_per_voxel / 1000.0) ** 3
    confirmed_density = len(confirmed_blobs) / total_volume_mm3 if total_volume_mm3 > 0 else 0.0
    print(f"\nConfirmed cell count (no literature needed -- only cells backed by a real, "
          f"non-interpolated image nearby):")
    print(f"  {len(confirmed_blobs)} of {len(blobs)} detected cells are confirmed "
          f"({confirmed_density:,.0f} cells/mm³ if scaled to the whole volume).")
    print("  This is the most defensible count this pipeline can give you without a manual "
          "expert count -- but it's a LOWER BOUND, not the final answer: real cells sitting in "
          "gaps between real images (which exist, just weren't directly photographed there) are "
          "excluded here, so the true count is somewhere between this confirmed number and the "
          "full detected number above.")

    # --confirmed-only swaps in the filtered (555-of-1721-style) subset for
    # the REPORT and VIEWER only -- the diagnostic prints above always stay
    # about the full detected set, so nothing about the analysis itself is
    # hidden, only what gets shown/reported afterward.
    if args.confirmed_only:
        print(f"\n--confirmed-only is set: the 3D viewer and HTML report below will show only the "
              f"{len(confirmed_blobs)} confirmed cells (out of {len(blobs)} total detected).")
        view_blobs = confirmed_blobs
        view_labels = build_cell_labels(iso_volume.shape, confirmed_blobs)
    else:
        view_blobs = blobs
        view_labels = labels

    if args.report:
        report_path = args.report_path or (folder / "cell_report.html")
        t0 = time.time()
        saved_path = generate_cell_report(iso_volume, view_blobs, um_per_voxel, report_path,
                                           patient_label=folder.name, zone_stats=zone_stats,
                                           brightness_stats=brightness_stats,
                                           frame_composition=frame_composition,
                                           clustering_stats=clustering_stats,
                                           confirmed_count=len(confirmed_blobs),
                                           confirmed_density=confirmed_density)
        print(f"Cell report saved: {saved_path}  ({len(view_blobs)} cell(s), one row each) "
              f"[{time.time() - t0:.1f}s]")
        print("Open that file in any browser to see every detected cell individually, "
              "with its own picture, position, radius, and estimated volume.")

    if not args.no_viewer:
        print("Opening the 3D viewer now...")
        view_volume_with_cells(iso_volume, view_labels, view_blobs, um_per_voxel, len(view_blobs),
                                show_tissue=not args.hide_tissue)