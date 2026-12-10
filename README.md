"""
Step 3 - First 3D stack + browsable viewer.

Each depth has 1 or more frames (Step 2 showed several depths have 3
different frames). A 3D volume needs one image per depth, so this tool:

  - auto-picks a "primary" frame per depth = the sharpest one
    (classical focus measure -- not a guess)
  - still lets you look at the other frames at that same depth

Controls in the viewer window:
  - Slider at the bottom, or Up/Down arrow keys : move through depth (Z)
  - Number keys (1, 2, 3...)                    : switch frame at current depth

This is an exploration tool. It does not yet fix voxel spacing or
anisotropy -- that is a later step.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("L"), dtype=np.float64)


def sharpness_score(img: np.ndarray) -> float:
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def build_depth_index(df: pd.DataFrame, folder: Path):
    """One entry per unique depth, sorted by depth, each holding all
    frames found at that depth plus which one is sharpest ("primary")."""
    depth_index = []
    for depth_um, sub in df.groupby("depth_um"):
        filenames = sub["filename"].tolist()
        imgs = [load_gray(folder / f) for f in filenames]
        scores = [sharpness_score(im) for im in imgs]
        primary = int(np.argmax(scores))
        depth_index.append({
            "depth_um": depth_um,
            "frames": filenames,
            "images": imgs,
            "scores": scores,
            "primary": primary,
        })
    depth_index.sort(key=lambda d: d["depth_um"])
    return depth_index


def run_viewer(depth_index):
    state = {"z": 0, "frame": depth_index[0]["primary"]}

    fig, ax = plt.subplots(figsize=(6, 6))
    plt.subplots_adjust(bottom=0.2)
    ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
    z_slider = Slider(ax_slider, "Z", 0, len(depth_index) - 1, valinit=0, valstep=1)

    def draw():
        entry = depth_index[state["z"]]
        f_idx = state["frame"]
        ax.clear()
        ax.imshow(entry["images"][f_idx], cmap="gray")
        n_frames = len(entry["frames"])
        extra = ""
        if n_frames > 1:
            extra = f"  |  frame {f_idx + 1} of {n_frames} (press 1-{n_frames} to switch)"
            if f_idx == entry["primary"]:
                extra += "  <- primary (sharpest)"
        ax.set_title(f"Depth = {entry['depth_um']} um   ({entry['frames'][f_idx]}){extra}",
                     fontsize=9)
        ax.axis("off")
        fig.canvas.draw_idle()

    def on_slider(val):
        state["z"] = int(z_slider.val)
        state["frame"] = depth_index[state["z"]]["primary"]  # reset to primary on Z change
        draw()

    def on_key(event):
        entry = depth_index[state["z"]]
        if event.key and event.key.isdigit():
            n = int(event.key) - 1
            if 0 <= n < len(entry["frames"]):
                state["frame"] = n
                draw()
        elif event.key == "up":
            z_slider.set_val(min(z_slider.val + 1, len(depth_index) - 1))
        elif event.key == "down":
            z_slider.set_val(max(z_slider.val - 1, 0))

    z_slider.on_changed(on_slider)
    fig.canvas.mpl_connect("key_press_event", on_key)
    draw()
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python step3_volume_viewer.py <data_folder> <step1_report.csv>")
        sys.exit(1)

    folder = Path(sys.argv[1])
    df = pd.read_csv(sys.argv[2])
    depth_index = build_depth_index(df, folder)

    print(f"Loaded {len(depth_index)} depth positions.")
    for entry in depth_index:
        print(f"  depth={entry['depth_um']}um  frames={len(entry['frames'])}")

    run_viewer(depth_index)