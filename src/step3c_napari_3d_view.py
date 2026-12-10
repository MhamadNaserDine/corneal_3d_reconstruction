"""
Step 3c - Professional 3D stack viewer (napari).

Every single image is shown -- including all 3 frames at depths that
have duplicates. Nothing is discarded or averaged here.

Fixes in this version:
  - blending="opaque": one image can no longer "show through" another.
    Before, napari's translucent blending was mixing neighboring images
    together, which is what you saw as the noisy/hazy look.
  - depiction="plane" (when supported by your napari version): draws
    each image as a flat, crisp picture instead of ray-casting it as a
    tiny volume.
  - Solo navigation: press N / P to jump forward/back through every
    image one at a time -- only that one image is shown, fully opaque,
    with nothing else interfering. Press A to go back to seeing all of
    them at once in the 3D layout.
  - Press D while solo-viewing an image to permanently exclude it.
    This is written to outputs/reports/excluded_frames.txt and that
    image will be skipped automatically every time you run this script
    again -- a clear, saved record of what you removed, instead of a
    silent, forgettable click.

Controls:
  - Left-drag  : rotate       Scroll : zoom       Right-drag : pan
  - N          : next image (solo view)
  - P          : previous image (solo view)
  - A          : show all images at once again
  - D          : exclude the currently solo-viewed image (permanent)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
from PIL import Image
import napari


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("L"))  # original 8-bit values, no resizing


def sharpness_score(img: np.ndarray) -> float:
    return float(cv2.Laplacian(img.astype(np.float64), cv2.CV_64F).var())


def load_excluded(exclude_path: Path) -> set:
    if not exclude_path.exists():
        return set()
    with open(exclude_path) as f:
        return {line.strip() for line in f if line.strip()}


def build_all_frames(df: pd.DataFrame, folder: Path, excluded: set):
    """Every single image, sorted by depth, minus anything in `excluded`.
    Duplicates at the same depth are kept (not merged) and given a tiny
    visual offset so they don't sit exactly on top of each other."""
    entries = []
    for depth_um, sub in df.groupby("depth_um"):
        filenames = sub["filename"].tolist()
        imgs = [load_gray(folder / f) for f in filenames]
        scores = [sharpness_score(im) for im in imgs]
        for i, (f, im, s) in enumerate(zip(filenames, imgs, scores)):
            if f in excluded:
                continue
            entries.append({
                "depth_um": float(depth_um),
                "filename": f,
                "image": im,
                "sharpness": s,
                "dup_index": i,  # 0, 1, 2... among files sharing this depth
                "n_dups": len(filenames),
            })

    shapes = {e["image"].shape for e in entries}
    if len(shapes) > 1:
        raise ValueError(f"Cannot display: inconsistent image shapes {shapes}")

    entries.sort(key=lambda e: (e["depth_um"], e["dup_index"]))
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_folder")
    parser.add_argument("step1_csv")
    parser.add_argument("--gap", type=float, default=1.0,
                        help="Multiplies real depth spacing for display (default 1.0).")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    df = pd.read_csv(args.step1_csv)

    reports_dir = Path(__file__).resolve().parent.parent / "outputs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    exclude_path = reports_dir / "excluded_frames.txt"
    excluded = load_excluded(exclude_path)
    if excluded:
        excluded_list = sorted(excluded)
        print(f"\n{len(excluded_list)} previously excluded image(s):")
        for i, fname in enumerate(excluded_list):
            print(f"  {i + 1}. {fname}")
        answer = input("Restore any? Enter numbers separated by commas, "
                       "or press Enter to skip: ").strip()
        if answer:
            to_restore = set()
            for tok in answer.split(","):
                tok = tok.strip()
                if tok.isdigit() and 1 <= int(tok) <= len(excluded_list):
                    to_restore.add(excluded_list[int(tok) - 1])
            if to_restore:
                excluded -= to_restore
                with open(exclude_path, "w") as f:
                    for fname in sorted(excluded):
                        f.write(fname + "\n")
                print(f"Restored: {sorted(to_restore)}")
        if excluded:
            print(f"Still excluded: {sorted(excluded)}\n")

    entries = build_all_frames(df, folder, excluded)
    print(f"Displaying {len(entries)} images.")

    viewer = napari.Viewer(ndisplay=3, title="Corneal stroma stack - full quality")
    layers = []

    for e in entries:
        # tiny offset so duplicate-depth frames don't perfectly overlap
        dup_offset = e["dup_index"] * (args.gap * 0.15) if e["n_dups"] > 1 else 0.0
        z_pos = e["depth_um"] * args.gap + dup_offset

        layer = viewer.add_image(
            e["image"][np.newaxis, :, :],
            name=f"{e['depth_um']}um  ({e['filename']})  sharpness={e['sharpness']:.0f}",
            translate=(z_pos, 0, 0),
            colormap="gray",
            contrast_limits=(0, 255),
            interpolation2d="nearest",
            interpolation3d="nearest",
            rendering="mip",
            blending="opaque",  # <-- stops layers from showing through each other
        )
        try:
            layer.depiction = "plane"  # crisp flat image, no volumetric ray-casting
        except Exception:
            pass
        layers.append(layer)

    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "um"
    viewer.window.resize(1600, 1000)

    state = {"solo_idx": None}


    def show_all():
        for l in layers:
            l.visible = True
        viewer.title = "Corneal stroma stack - full quality (showing all)"


    def show_solo(idx):
        idx = idx % len(layers)
        for i, l in enumerate(layers):
            l.visible = (i == idx)
        state["solo_idx"] = idx
        viewer.title = f"Viewing: {entries[idx]['filename']}  (depth {entries[idx]['depth_um']}um)"
        print(f"Now showing: {entries[idx]['filename']}  depth={entries[idx]['depth_um']}um")


    @viewer.bind_key("n")
    def next_image(v):
        idx = 0 if state["solo_idx"] is None else state["solo_idx"] + 1
        show_solo(idx)


    @viewer.bind_key("p")
    def prev_image(v):
        idx = 0 if state["solo_idx"] is None else state["solo_idx"] - 1
        show_solo(idx)


    @viewer.bind_key("a")
    def all_images(v):
        state["solo_idx"] = None
        show_all()


    @viewer.bind_key("d")
    def exclude_current(v):
        if state["solo_idx"] is None:
            print("Press N first to select an image, then D to exclude it.")
            return
        idx = state["solo_idx"]
        fname = entries[idx]["filename"]
        with open(exclude_path, "a") as f:
            f.write(fname + "\n")
        layers[idx].visible = False
        print(f"Excluded permanently: {fname}  (saved to {exclude_path})")
        show_solo(idx + 1)


    print("\nKeys: N = next image, P = previous image, A = show all images again, "
          "D = permanently exclude current image.\n")

    napari.run()
