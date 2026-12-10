"""
Step 2 - Check what the repeated depth values actually are.

In Step 1 we saw groups of files sharing the exact same depth_um
(e.g. three files all labeled 28um). We confirmed visually these are
different images, not copies. Before building the 3D stack, we need a
way to look at them side by side, and an objective (non-guessed) number
to help decide which one to use later.

This script:
  1. Prints how different each pair of same-depth images is (mean abs
     difference — informational only).
  2. Computes a sharpness score for each image (variance of Laplacian,
     a standard classical focus measure — higher = more in-focus).
  3. Saves a side-by-side picture of each duplicate-depth group.
  4. (Optional) Opens an interactive window for ONE chosen depth where
     you press 1 / 2 / 3 ... to flip between the frames.

No pixel values are changed anywhere. Inspection only.
"""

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
    """Variance of Laplacian: a classical, non-ML focus/sharpness measure.
    Higher = sharper / more in-focus. Common in microscopy focus-stacking."""
    lap = cv2.Laplacian(img, cv2.CV_64F)
    return float(lap.var())


def compare_group(folder: Path, filenames: list[str], depth_um: float, out_dir: Path):
    imgs = [load_gray(folder / f) for f in filenames]
    scores = [sharpness_score(im) for im in imgs]

    print(f"\nDepth = {depth_um} um -> {len(filenames)} files")
    for f, s in zip(filenames, scores):
        print(f"  {f}: sharpness = {s:.1f}")
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            mae = np.abs(imgs[i] - imgs[j]).mean()
            print(f"  {filenames[i]} vs {filenames[j]}: mean abs difference = {mae:.3f}")

    fig, axes = plt.subplots(1, len(imgs), figsize=(4 * len(imgs), 4))
    if len(imgs) == 1:
        axes = [axes]
    for ax, f, im, s in zip(axes, filenames, imgs, scores):
        ax.imshow(im, cmap="gray")
        ax.set_title(f"{f}\nsharpness={s:.0f}", fontsize=8)
        ax.axis("off")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"depth_{depth_um}um_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def show_side_by_side(folder: Path, filenames: list[str], depth_um: float):
    """Show all frames at this depth in one window, at once (zoom/pan with
    the matplotlib toolbar). Use this when a conclusion needs all frames
    together, not one at a time."""
    imgs = [load_gray(folder / f) for f in filenames]
    scores = [sharpness_score(im) for im in imgs]

    fig, axes = plt.subplots(1, len(imgs), figsize=(4 * len(imgs), 4))
    if len(imgs) == 1:
        axes = [axes]
    for ax, f, im, s in zip(axes, filenames, imgs, scores):
        ax.imshow(im, cmap="gray")
        ax.set_title(f"{f}\nsharpness={s:.0f}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Depth = {depth_um} um  ({len(imgs)} frames) "
                 f"— use the toolbar to zoom/pan")
    plt.tight_layout()
    plt.show()


def interactive_view(folder: Path, filenames: list[str], depth_um: float):
    """Press 1, 2, 3... to switch between frames at this depth. Press q to quit."""
    imgs = [load_gray(folder / f) for f in filenames]
    scores = [sharpness_score(im) for im in imgs]

    fig, ax = plt.subplots(figsize=(5, 5))
    state = {"idx": 0}

    def draw():
        i = state["idx"]
        ax.clear()
        ax.imshow(imgs[i], cmap="gray")
        ax.set_title(f"{filenames[i]}  (depth {depth_um}um)\n"
                     f"sharpness={scores[i]:.0f}   "
                     f"[press 1-{len(imgs)} to switch, q to quit]")
        ax.axis("off")
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key and event.key.isdigit():
            n = int(event.key) - 1
            if 0 <= n < len(imgs):
                state["idx"] = n
                draw()
        elif event.key == "q":
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    draw()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_folder")
    parser.add_argument("step1_csv")
    parser.add_argument("--view", type=float, default=None,
                         help="Switch between frames one at a time (press 1/2/3), e.g. --view 28")
    parser.add_argument("--side", type=float, default=None,
                         help="Show all frames at once in one zoomable window, e.g. --side 28")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    df = pd.read_csv(args.step1_csv)
    groups = df.groupby("depth_um")["filename"].apply(list)
    dup_groups = {depth: files for depth, files in groups.items() if len(files) > 1}

    out_dir = Path(__file__).resolve().parent.parent / "outputs" / "figures"

    if not dup_groups:
        print("No duplicate depths found.")
    else:
        print(f"Found {len(dup_groups)} depth value(s) shared by more than one file.")
        for depth_um, filenames in dup_groups.items():
            compare_group(folder, filenames, depth_um, out_dir)

    if args.side is not None:
        if args.side not in dup_groups:
            print(f"\nNo group found at depth {args.side}um.")
        else:
            show_side_by_side(folder, dup_groups[args.side], args.side)

    if args.view is not None:
        if args.view not in dup_groups:
            print(f"\nNo group found at depth {args.view}um.")
        else:
            interactive_view(folder, dup_groups[args.view], args.view)