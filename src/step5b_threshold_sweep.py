"""
Step 5b - Find a threshold_rel setting that isn't picked by guesswork,
and check whether the same value can reasonably be used for every
patient.

The idea (classical, not AI): instead of guessing threshold_rel by eye,
or re-tuning it separately for every image, run the SAME 3D detection on
one image across a whole range of threshold_rel values, and look at how
the cell count responds.

Real cells tend to respond consistently across a moderate range of
settings -- if a detection is a genuine cell, nudging the sensitivity
slightly up or down usually still finds it. Background noise/texture is
more fragile -- it tends to appear or disappear abruptly as the
threshold crosses its own weak, noisy response level. So the
count-vs-threshold curve usually has a "plateau": a stretch where the
count barely changes even though threshold_rel is changing. That
plateau is the trustworthy operating range, and picking a value from
inside it is not the same as hand-fitting a number to one picture --
it's picked because the RESULT is stable there, not because it happens
to look right on this one image.

How to use this across patients: run this sweep once per patient (or on
a handful of representative images). If the stable plateau lands in a
similar threshold_rel range for each of them, that shared range is a
genuine, defensible candidate for a single fixed threshold_rel to use
for everyone in step5_volume_cells_3d.py. If the plateaus land in very
different places for different patients, that itself is useful
information -- it means a single fixed number may not be appropriate,
and is worth discussing with your supervisor.

This does not replace comparing against a real manual count (see the
earlier discussion about validating against an expert's count) -- it's
a principled way to get a defensible starting point even before that
manual reference exists, and a sanity check afterward.

Usage:
    python src/step5b_threshold_sweep.py <folder> --L 10
    python src/step5b_threshold_sweep.py <folder> --min-t 0.05 --max-t 0.35 --steps 13
"""

import argparse
import time
from pathlib import Path

import numpy as np

from step5_volume_cells_3d import (
    parse_folder, linear_interpolate_stack, load_excluded,
    build_volume, make_isotropic, detect_cells_3d,
    DEFAULT_VOXEL_SIZE_UM,
)


def sweep_threshold(iso_volume, um_per_voxel, thresholds, min_radius_um, max_radius_um):
    """Runs 3D blob detection at every threshold_rel in `thresholds` and
    returns the cell count found at each -- the raw data the stability
    search below is based on. Nothing is hidden: every value tested and
    its resulting count is printed as it runs."""
    counts = []
    for t in thresholds:
        t0 = time.time()
        blobs = detect_cells_3d(iso_volume, um_per_voxel=um_per_voxel,
                                 min_radius_um=min_radius_um, max_radius_um=max_radius_um,
                                 threshold_rel=t)
        counts.append(len(blobs))
        print(f"  threshold_rel={t:.3f}  ->  {len(blobs):4d} cells   [{time.time() - t0:.1f}s]")
    return np.array(counts)


def find_stable_window(thresholds, counts, window=3, stability_frac=0.08):
    """Finds the run of `window` consecutive threshold_rel values where
    the cell count varies the LEAST -- the flattest stretch of the
    curve. Real cells keep showing up across a range of settings; noise
    does not, so the flattest stretch is the most trustworthy region to
    pick a single threshold_rel from, instead of guessing by eye.

    Compares the RELATIVE change (as a fraction of the count), not the
    raw difference in cell count. A drop from 6103 to 3883 and a drop
    from 504 to 376 are both about a 25-36% change -- similar in real
    terms -- even though the second looks "smaller" if you only compare
    raw numbers. Using the raw difference would wrongly call the second
    one "more stable" just because the counts happen to be lower there,
    which is not genuine stability.

    `stability_frac`: how small the relative spread across the window
    needs to be (default 8%) to call it a genuine plateau, rather than
    just the least-bad part of a curve that is still clearly moving.
    """
    best_i, best_rel_spread, best_spread = 0, None, 0
    for i in range(len(counts) - window + 1):
        w = counts[i:i + window]
        spread = int(w.max() - w.min())
        mean = w.mean()
        rel_spread = (spread / mean) if mean > 0 else float("inf")
        if best_rel_spread is None or rel_spread < best_rel_spread:
            best_rel_spread = rel_spread
            best_spread = spread
            best_i = i
    mid = best_i + window // 2
    is_genuine_plateau = best_rel_spread <= stability_frac
    return (thresholds[mid], int(counts[mid]), thresholds[best_i:best_i + window],
            best_spread, best_rel_spread, is_genuine_plateau)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_folder", help="Folder containing the selected images.")
    parser.add_argument("--L", type=float, default=10.0,
                         help="Target depth spacing in real micrometers (default 10.0).")
    parser.add_argument("--voxel-size-um", type=float, default=DEFAULT_VOXEL_SIZE_UM,
                         help=f"Real-world size of one voxel after resampling "
                              f"(default {DEFAULT_VOXEL_SIZE_UM}).")
    parser.add_argument("--min-radius-um", type=float, default=4.0,
                         help="Smallest real cell radius to search for, in micrometers (default 4.0).")
    parser.add_argument("--max-radius-um", type=float, default=15.0,
                         help="Largest real cell radius to search for, in micrometers (default 15.0).")
    parser.add_argument("--min-t", type=float, default=0.05,
                         help="Lowest threshold_rel to test (default 0.05).")
    parser.add_argument("--max-t", type=float, default=0.35,
                         help="Highest threshold_rel to test (default 0.35).")
    parser.add_argument("--steps", type=int, default=13,
                         help="How many threshold_rel values to test across that range (default 13).")
    parser.add_argument("--window", type=int, default=3,
                         help="How many consecutive steps count as one 'stability window' (default 3).")
    parser.add_argument("--stability-frac", type=float, default=0.08,
                         help="How small the count's relative change across a window must be "
                              "(as a fraction, default 0.08 = 8%%) to call it a genuine plateau "
                              "rather than just the flattest part of a still-moving curve.")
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
    volume = build_volume(frames)
    iso_volume, um_per_voxel = make_isotropic(volume, z_step_um=args.L,
                                               target_voxel_um=args.voxel_size_um)
    print(f"Volume ready: {iso_volume.shape} ({iso_volume.size:,} voxels), "
          f"{um_per_voxel:.4f} um/voxel.\n")

    thresholds = np.linspace(args.min_t, args.max_t, args.steps)
    print(f"Sweeping threshold_rel from {args.min_t} to {args.max_t} in {args.steps} steps "
          f"(radius range searched: {args.min_radius_um}-{args.max_radius_um}um):\n")
    counts = sweep_threshold(iso_volume, um_per_voxel, thresholds,
                              args.min_radius_um, args.max_radius_um)

    best_t, best_count, window_vals, spread, rel_spread, is_plateau = find_stable_window(
        thresholds, counts, args.window, args.stability_frac)

    if is_plateau:
        print(f"\nGenuine stable stretch found: threshold_rel {window_vals[0]:.3f} - {window_vals[-1]:.3f} "
              f"(count only changed by {rel_spread * 100:.1f}% across {args.window} steps there).")
        print(f"Suggested threshold_rel = {best_t:.3f}  (-> {best_count} cells for this image).")
        print("\nRun this same sweep on a few more patients' images. If their suggested values "
              "land in a similar range, that shared value is a solid, defensible choice to use "
              "for everyone in step5_volume_cells_3d.py -- not something picked to fit one image.")
    else:
        print(f"\nNo genuine plateau found in this range: even the flattest {args.window}-step "
              f"stretch (threshold_rel {window_vals[0]:.3f} - {window_vals[-1]:.3f}) still changed "
              f"by {rel_spread * 100:.1f}%, which isn't small enough to call stable "
              f"(cutoff: {args.stability_frac * 100:.0f}%).")
        print("That's a real, honest result, not a failure of this script: it means this "
              "image's cell-like responses don't separate cleanly from background at any "
              "setting in this range -- the count just keeps sliding the whole way through, "
              "so there's no single 'obviously safe' threshold_rel to read off automatically.")
        print(f"\n(For reference, the least-bad stretch was around threshold_rel = {best_t:.3f}, "
              f"~{best_count} cells -- but treat that as a rough anchor, not a validated answer.)")
        print("\nTwo honest ways forward from here: widen the sweep (try --min-t / --max-t further "
              "out, e.g. up to 0.6-0.9, to see if it flattens further along), or -- more reliably -- "
              "get a manual/expert count on at least one real image and pick the threshold_rel that "
              "matches it, rather than relying on this curve's shape alone.")