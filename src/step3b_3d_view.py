"""
Step 3b - First real 3D view of the stack.

Places each depth's chosen frame (the sharpest one, from Step 3) as a
flat image plane at its real depth (um) in 3D space, so you can rotate
and inspect the stack as a volume.

IMPORTANT / current limitation:
  - X and Y axes are still in PIXELS, not microns -- pixel size in X/Y
    has not been determined yet (that's a later step).
  - Z axis uses the real depth values (um) from your filenames, so the
    uneven spacing between depths is shown as-is, not smoothed out.

This is a preview, not the final calibrated reconstruction.
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib.pyplot as plt


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("L"), dtype=np.float64)


def sharpness_score(img: np.ndarray) -> float:
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def build_depth_index(df: pd.DataFrame, folder: Path):
    depth_index = []
    for depth_um, sub in df.groupby("depth_um"):
        filenames = sub["filename"].tolist()
        imgs = [load_gray(folder / f) for f in filenames]
        scores = [sharpness_score(im) for im in imgs]
        primary = int(np.argmax(scores))
        depth_index.append({"depth_um": depth_um, "image": imgs[primary]})
    depth_index.sort(key=lambda d: d["depth_um"])
    return depth_index


def show_3d_stack(depth_index, downsample: int = 4):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    for entry in depth_index:
        img = entry["image"][::downsample, ::downsample]
        h, w = img.shape
        X, Y = np.meshgrid(np.arange(w), np.arange(h))
        Z = np.full_like(X, entry["depth_um"], dtype=float)
        colors = plt.cm.gray(img / 255.0)
        ax.plot_surface(X, Y, Z, rstride=1, cstride=1,
                         facecolors=colors, shade=False, antialiased=False)

    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    ax.set_zlabel("Depth (um)")
    ax.set_title("Preliminary 3D stack\n(X/Y in pixels, not yet calibrated -- Z is real depth in um)")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_folder")
    parser.add_argument("step1_csv")
    parser.add_argument("--downsample", type=int, default=4,
                         help="Shrink images by this factor for speed (default 4). "
                              "Use 1 for full resolution (slower).")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    df = pd.read_csv(args.step1_csv)
    depth_index = build_depth_index(df, folder)

    print(f"Building 3D view from {len(depth_index)} depth positions "
          f"(downsample={args.downsample})...")
    show_3d_stack(depth_index, downsample=args.downsample)