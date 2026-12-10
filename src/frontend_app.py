"""
Frontend GUI - select images with one button, then open the full-quality
3D viewer with another.

Wraps the same logic already used elsewhere in this project:
  - filename parsing (<patient>(<section>) <depth>um)
  - opaque, full-resolution 3D layout, one flat image per real image
  - classical LINEAR INTERPOLATION between neighboring real depths, to
    turn the sparse stack into a continuous volume:
        D = depth_2 - depth_1                  (real distance, um)
        N = round(D / L) - 1                   (new images to insert)
        t = k / (N + 1)     for k = 1..N       (blend weight)
        new_image = (1-t)*image_1 + t*image_2  (per-pixel blend)
    L is a single number: how close together (in real um) you want
    images to be. It is live-adjustable in a panel docked inside the 3D
    window itself -- no need to close and reopen the viewer to change it.
  - N / P / A / D / T keys inside the 3D window: next, previous, show all,
    permanently exclude the current REAL image, toggle transparent

Mouse controls in the 3D window:
  - Left-drag               : rotate
  - Scroll, or right-drag   : zoom
  - Shift+Left-drag, or
    middle-click drag       : pan (move the whole view left/right/up/down)

Nothing here changes the original image files on disk. Interpolated
images exist only in memory for display and are regenerated from the
real images every time L changes.
"""

import sys
import re
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QFileDialog, QMessageBox, QDoubleSpinBox, QCheckBox, QGroupBox, QFrame
)
from PyQt5.QtCore import QTimer
import napari


IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
FILENAME_PATTERN = re.compile(
    r"^(?P<patient>[A-Za-z_\-]+)\s*\((?P<section>\d+)\)\s*"
    r"(?P<depth>\d+(?:\.\d+)?)\s*(?:um|µm)$",
    re.IGNORECASE,
)


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("L"))  # original values, no resizing


def sharpness_score(img: np.ndarray) -> float:
    return float(cv2.Laplacian(img.astype(np.float64), cv2.CV_64F).var())


def parse_folder(folder: Path):
    """Returns (entries, unparsed_filenames). Raises ValueError if
    nothing in the folder matches the expected naming pattern."""
    files = [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
    return parse_files(files)


def parse_files(files):
    """Same as parse_folder, but for an explicit list of file paths --
    used when the person picks individual images instead of a folder.

    Returns one entry per depth: {"depth_um", "filename", "image"}.
    The dataset is expected to already have exactly one image per depth.
    If more than one file is ever found at the same depth, nothing is
    silently dropped without saying so: the sharpest one (classical
    variance-of-Laplacian focus measure) is kept and a note is printed
    naming which files were not used.
    """
    by_depth = {}
    unparsed = []
    for f in files:
        m = FILENAME_PATTERN.match(f.stem.strip())
        if not m:
            unparsed.append(f.name)
            continue
        depth = float(m.group("depth"))
        by_depth.setdefault(depth, []).append(f)

    if not by_depth:
        raise ValueError("No filenames matched the expected pattern "
                          "'<patient>(<section>) <depth>um'.")

    entries = []
    dup_notes = []
    for depth_um in sorted(by_depth):
        group = by_depth[depth_um]
        imgs = [load_gray(p) for p in group]
        if len(group) > 1:
            scores = [sharpness_score(im) for im in imgs]
            best = int(np.argmax(scores))
            others = [p.name for i, p in enumerate(group) if i != best]
            dup_notes.append(
                f"depth {depth_um}um: {len(group)} files found, kept "
                f"{group[best].name} (sharpest), did not use {others}."
            )
            chosen_path, chosen_img = group[best], imgs[best]
        else:
            chosen_path, chosen_img = group[0], imgs[0]
        entries.append({"depth_um": depth_um, "filename": chosen_path.name,
                         "image": chosen_img})

    if dup_notes:
        print("Note -- more than one file was found for the same depth:")
        for note in dup_notes:
            print(f"  - {note}")

    return entries, unparsed


def load_excluded(exclude_path: Path) -> set:
    if not exclude_path.exists():
        return set()
    return {l.strip() for l in exclude_path.read_text().splitlines() if l.strip()}


def linear_interpolate_stack(real_entries, L: float):
    """Turns a sorted list of REAL images (one per depth) into a longer
    list that also includes new images interpolated between them, so the
    stack reads as a continuous volume instead of separate slices.

    For every neighboring pair of real images:
        D = depth_2 - depth_1          (real distance between them, um)
        N = round(D / L) - 1           (how many new images to insert)
        t = k / (N + 1)  for k=1..N    (blend weight of the k-th new image)
        new_image = (1-t)*image_1 + t*image_2   (per-pixel blend)

    L is the target spacing you want, in the same real micrometer units
    as depth_um. Smaller L -> more new images. Returns a list of dicts:
    {"z_um", "filename", "image", "is_real"}, real and interpolated
    images mixed together in depth order.
    """
    if not real_entries:
        return []

    frames = [{"z_um": real_entries[0]["depth_um"],
               "filename": real_entries[0]["filename"],
               "image": real_entries[0]["image"], "is_real": True}]

    for a, b in zip(real_entries, real_entries[1:]):
        D = b["depth_um"] - a["depth_um"]
        n_new = max(0, round(D / L) - 1) if L > 0 else 0
        for k in range(1, n_new + 1):
            t = k / (n_new + 1)
            blended = ((1 - t) * a["image"].astype(np.float64)
                       + t * b["image"].astype(np.float64))
            blended = np.clip(blended, 0, 255).astype(np.uint8)
            frames.append({
                "z_um": a["depth_um"] + t * D,
                "filename": f"interpolated t={t:.2f} between "
                            f"{a['filename']} and {b['filename']}",
                "image": blended,
                "is_real": False,
            })
        frames.append({"z_um": b["depth_um"], "filename": b["filename"],
                        "image": b["image"], "is_real": True})

    return frames


# A very small L can ask for hundreds of interpolated images at once --
# every one of them is a full-resolution image, so building them all can
# take a long time and make the window look "frozen" while it works.
# If a chosen L would create more than this many images, the panel shows
# a warning instead of building them, so it never looks stuck -- raise L
# instead. Increase this number if your machine handles it comfortably.
MAX_TOTAL_FRAMES = 120


def count_frames_for_L(real_entries, L):
    """How many images (real + interpolated) a given L would produce --
    computed with plain arithmetic, no images built, so it's instant and
    safe to check before doing the expensive part."""
    if not real_entries:
        return 0
    if L <= 0:
        return len(real_entries)
    total = 1
    for a, b in zip(real_entries, real_entries[1:]):
        D = b["depth_um"] - a["depth_um"]
        n_new = max(0, round(D / L) - 1)
        total += n_new + 1
    return total


def open_3d_viewer(entries, exclude_path: Path):
    excluded = load_excluded(exclude_path)
    real_shown = sorted((e for e in entries if e["filename"] not in excluded),
                         key=lambda e: e["depth_um"])
    n_skipped = len(entries) - len(real_shown)
    if n_skipped:
        print(f"Note: {n_skipped} of {len(entries)} selected image(s) were already "
              f"excluded (see {exclude_path}) and are NOT shown. "
              f"Delete lines from that file to bring them back.")
    if not real_shown:
        QMessageBox.warning(None, "Nothing to show",
                             "Every image you selected is currently excluded.\n"
                             f"Edit {exclude_path} to restore some.")
        return len(entries), n_skipped

    # Default L: the largest real gap in the data. That means N=0
    # everywhere at first (no interpolated images yet) -- the view opens
    # showing exactly the real images, same as before. Lowering L in the
    # panel on the right then starts filling in new images between them.
    real_gaps = [b["depth_um"] - a["depth_um"]
                 for a, b in zip(real_shown, real_shown[1:])]
    initial_L = max(real_gaps) if real_gaps else 1.0

    viewer = napari.Viewer(ndisplay=3, title="Corneal stroma stack")
    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "um"
    viewer.window.resize(1600, 1000)
    viewer.text_overlay.visible = True
    viewer.text_overlay.color = "yellow"
    viewer.text_overlay.font_size = 16

    # z positions use the real depth in micrometers, unscaled -- honest
    # to the actual data. X/Y are still in pixels (real um-per-pixel
    # hasn't been calibrated yet), so the stack may look visually flat;
    # zoom in with the mouse. Nothing here changes with L -- L only
    # changes how many images fill each real gap.
    state = {"solo_idx": None, "transparent": False, "real": real_shown,
              "frames": [], "layers": []}

    def show_all():
        for l in state["layers"]:
            l.visible = True
        viewer.text_overlay.text = f"Showing all {len(state['layers'])} images  (press N to step through one at a time)"
        viewer.title = "Corneal stroma stack - showing all"

    def show_solo(idx):
        layers = state["layers"]
        idx = idx % len(layers)
        for i, l in enumerate(layers):
            l.visible = (i == idx)
        state["solo_idx"] = idx
        f = state["frames"][idx]
        tag = "real" if f["is_real"] else "interpolated"
        status = (f"Image {idx + 1} of {len(layers)}   |   {f['filename']}   |   "
                  f"depth = {f['z_um']:.2f}um   |   {tag}")
        viewer.text_overlay.text = status
        viewer.title = f"Viewing: {f['filename']}"
        print(status)

    def rebuild(L):
        predicted = count_frames_for_L(state["real"], L)
        if predicted > MAX_TOTAL_FRAMES:
            msg = (f"L={L:.2f} would create {predicted} images -- that's over the "
                   f"safety limit ({MAX_TOTAL_FRAMES}) and would freeze the window "
                   f"while building them. Raise L. Still showing the previous view.")
            l_info.setText(msg)
            viewer.text_overlay.text = msg
            print(msg)
            return
        for l in state["layers"]:
            viewer.layers.remove(l)
        frames = linear_interpolate_stack(state["real"], L)
        layers = []
        # Building each image layer takes a fraction of a second (napari
        # has to set up the display for it). For a lot of images that adds
        # up to several real seconds -- long enough that Windows shows a
        # "not responding" dialog, even though the program is still
        # working normally underneath, just busy. Disabling the L box and
        # calling processEvents() every few images keeps the window
        # actually responsive (so it never gets flagged as frozen) and
        # shows live progress instead of going silent while it works.
        l_spin.setEnabled(False)
        try:
            for i, f in enumerate(frames):
                tag = "real" if f["is_real"] else "interpolated"
                layer = viewer.add_image(
                    f["image"][np.newaxis, :, :],
                    name=f"{f['z_um']:.1f}um  [{tag}]  {f['filename']}",
                    translate=(f["z_um"], 0, 0),
                    colormap="gray",
                    contrast_limits=(0, 255),
                    interpolation2d="nearest",
                    interpolation3d="nearest",
                    rendering="mip",
                    blending="opaque",
                )
                try:
                    layer.depiction = "plane"
                except Exception:
                    pass
                layers.append(layer)
                if i % 5 == 0 or i == len(frames) - 1:
                    l_info.setText(f"Building image {i + 1} of {len(frames)} ...")
                    QApplication.processEvents()
        finally:
            l_spin.setEnabled(True)
        state["frames"] = frames
        state["layers"] = layers
        state["solo_idx"] = None
        n_real = sum(f["is_real"] for f in frames)
        n_interp = len(frames) - n_real
        l_info.setText(f"{len(frames)} images shown\n"
                        f"({n_real} real + {n_interp} interpolated)")
        show_all()

    @viewer.bind_key("n")
    def _next(v):
        show_solo(0 if state["solo_idx"] is None else state["solo_idx"] + 1)

    @viewer.bind_key("p")
    def _prev(v):
        show_solo(0 if state["solo_idx"] is None else state["solo_idx"] - 1)

    @viewer.bind_key("a")
    def _all(v):
        state["solo_idx"] = None
        show_all()

    @viewer.bind_key("d")
    def _exclude(v):
        if state["solo_idx"] is None:
            msg = "D does nothing here -- press N first to view one image alone, then D to exclude it."
            viewer.text_overlay.text = msg
            print(msg)
            return
        f = state["frames"][state["solo_idx"]]
        if not f["is_real"]:
            msg = "Can't exclude an interpolated image -- it's generated automatically from L, not a real file. Press N to move on."
            viewer.text_overlay.text = msg
            print(msg)
            return
        with open(exclude_path, "a") as fh:
            fh.write(f["filename"] + "\n")
        state["real"] = [e for e in state["real"] if e["filename"] != f["filename"]]
        print(f"Excluded permanently: {f['filename']}  (saved to {exclude_path})")
        rebuild(l_spin.value())

    def _on_scroll(viewer, event):
        # Only cycle images with the scroll wheel once you're already
        # solo-viewing one (after pressing N). While in "A" / show-all
        # mode, scrolling just zooms normally -- so you can look around
        # the whole 3D stack without being bumped into solo view.
        if state["solo_idx"] is None:
            return
        dy = event.delta[1] if hasattr(event, "delta") and len(event.delta) > 1 else 0
        if dy > 0:
            show_solo(state["solo_idx"] + 1)
        elif dy < 0:
            show_solo(state["solo_idx"] - 1)

    try:
        viewer.mouse_wheel_callbacks.append(_on_scroll)
        print("Once you press N, scrolling will also step through images.")
    except Exception as e:
        print(f"Could not bind scroll-to-navigate on this napari version ({e}). "
              f"Use N / P instead.")

    @viewer.bind_key("t")
    def _toggle_transparent(v):
        state["transparent"] = not state["transparent"]
        for l in state["layers"]:
            if state["transparent"]:
                l.blending = "translucent"
                l.opacity = 0.4
            else:
                l.blending = "opaque"
                l.opacity = 1.0
        print(f"Transparent mode: {'ON' if state['transparent'] else 'OFF'}")

    # --- Live "L" control, docked inside the 3D window itself ---
    l_widget = QWidget()
    l_layout = QVBoxLayout(l_widget)
    l_layout.addWidget(QLabel("L - target spacing between images (real um):"))
    l_spin = QDoubleSpinBox()
    l_spin.setRange(0.1, 1000.0)
    l_spin.setSingleStep(0.5)
    l_spin.setDecimals(2)
    l_spin.setValue(initial_L)
    l_layout.addWidget(l_spin)
    l_info = QLabel("")
    l_info.setWordWrap(True)
    l_layout.addWidget(l_info)
    l_layout.addStretch()
    viewer.window.add_dock_widget(l_widget, area="right", name="Interpolation (L)")

    # Rebuilding on every tiny change (every keystroke, every click of the
    # up/down arrows) was what made the window look stuck: each change
    # tore down and rebuilt every image layer immediately, so several
    # quick changes queued up and froze the UI for a while. Instead, wait
    # until the value has been still for a moment before rebuilding once.
    rebuild_timer = QTimer()
    rebuild_timer.setSingleShot(True)
    rebuild_timer.setInterval(300)  # ms of no further change before rebuilding
    pending = {"L": initial_L}

    def _on_L_changed(value):
        pending["L"] = value
        l_info.setText("Adjusting...")
        rebuild_timer.start()

    rebuild_timer.timeout.connect(lambda: rebuild(pending["L"]))
    l_spin.valueChanged.connect(_on_L_changed)

    rebuild(initial_L)

    print("\nKeys: N = next image, P = previous image, A = show all, "
          "D = permanently exclude current REAL image, T = toggle transparent.")
    print("Use the 'Interpolation (L)' panel on the right of the 3D window to change L live.\n")

    return len(entries), n_skipped


STYLE_SHEET = """
QWidget {
    background-color: #1e1f26;
    color: #e8e8ec;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 14px;
}
QLabel#title { font-size: 22px; font-weight: 600; color: #f2f2f5; }
QLabel#subtitle { color: #9a9aa5; font-size: 13px; }
QLabel#status { color: #b8b8c2; padding: 6px 0px; }
QPushButton {
    background-color: #2b6cf6;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 12px 22px;
    font-size: 14px;
    font-weight: 600;
}
QPushButton:hover { background-color: #4d82f8; }
QPushButton:pressed { background-color: #1f56cc; }
QPushButton:disabled { background-color: #3a3b45; color: #7d7d87; }
QDoubleSpinBox {
    background-color: #2a2b33;
    border: 1px solid #3d3e48;
    border-radius: 6px;
    padding: 4px 8px;
    color: #e8e8ec;
}
QFrame#card { background-color: #26272f; border-radius: 14px; }
QGroupBox {
    background-color: #26272f;
    border: 1px solid #34353f;
    border-radius: 12px;
    margin-top: 14px;
    padding-top: 16px;
    font-weight: 600;
    font-size: 14px;
    color: #f2f2f5;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    padding: 0px 6px;
    color: #9fb7ff;
}
QCheckBox { padding: 2px 0px; }
"""


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Corneal Stroma 3D Reconstruction")
        self.resize(620, 640)
        self.entries = None
        self.folder = None
        self.exclude_path = None
        self.selected_paths = []   # accumulates across multiple "Select Images" clicks

        outer = QVBoxLayout(self)
        outer.setContentsMargins(30, 30, 30, 30)
        outer.setSpacing(16)

        title = QLabel("Corneal Stroma 3D Reconstruction")
        title.setObjectName("title")
        subtitle = QLabel("Group 1 - host stromal keratocyte stack viewer")
        subtitle.setObjectName("subtitle")
        outer.addWidget(title)
        outer.addWidget(subtitle)

        # --- Section 1: pick which images to work with ---
        select_group = QGroupBox("1.  Select Images")
        select_layout = QVBoxLayout(select_group)
        select_layout.setContentsMargins(16, 22, 16, 16)
        select_layout.setSpacing(10)

        self.select_files_btn = QPushButton("Select Images")
        self.select_files_btn.clicked.connect(self.on_select_files)
        select_layout.addWidget(self.select_files_btn)

        self.clear_btn = QPushButton("Clear Selection")
        self.clear_btn.clicked.connect(self.on_clear_selection)
        select_layout.addWidget(self.clear_btn)

        self.status_label = QLabel("No images selected yet.")
        self.status_label.setObjectName("status")
        self.status_label.setWordWrap(True)
        select_layout.addWidget(self.status_label)

        outer.addWidget(select_group)

        # --- Section 2: how the 3D volume and cell detection are built ---
        settings_group = QGroupBox("2.  Detection Settings")
        settings_layout = QVBoxLayout(settings_group)
        settings_layout.setContentsMargins(16, 22, 16, 16)
        settings_layout.setSpacing(10)

        l_row = QHBoxLayout()
        l_row.addWidget(QLabel("L (target real depth spacing, um):"))
        self.l_spin = QDoubleSpinBox()
        self.l_spin.setRange(0.1, 1000.0)
        self.l_spin.setSingleStep(0.5)
        self.l_spin.setDecimals(2)
        self.l_spin.setValue(10.0)
        l_row.addWidget(self.l_spin)
        settings_layout.addLayout(l_row)

        self.auto_threshold_check = QCheckBox("Auto-threshold (Otsu's method, recommended)")
        self.auto_threshold_check.setChecked(True)
        settings_layout.addWidget(self.auto_threshold_check)

        manual_row = QHBoxLayout()
        manual_row.addWidget(QLabel("Manual threshold (0-1, used only if unchecked above):"))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.01, 1.0)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setValue(0.15)
        self.threshold_spin.setEnabled(False)
        manual_row.addWidget(self.threshold_spin)
        settings_layout.addLayout(manual_row)

        self.auto_threshold_check.toggled.connect(
            lambda checked: self.threshold_spin.setEnabled(not checked)
        )

        outer.addWidget(settings_group)

        # --- Section 3: run the pipeline and open the 3D viewer ---
        view_group = QGroupBox("3.  View")
        view_layout = QVBoxLayout(view_group)
        view_layout.setContentsMargins(16, 22, 16, 16)
        view_layout.setSpacing(10)

        note = QLabel("View 3D runs the full cell-detection pipeline (same as running "
                       "step5_volume_cells_3d.py): builds the volume at the L above, detects "
                       "cells, prints the density/brightness/clustering diagnostics to the "
                       "console, saves cell_report.html next to your images, then opens the "
                       "3D viewer with detected cells shown.")
        note.setObjectName("subtitle")
        note.setWordWrap(True)
        view_layout.addWidget(note)

        self.view_btn = QPushButton("View 3D")
        self.view_btn.setEnabled(False)
        self.view_btn.clicked.connect(self.on_view_3d)
        view_layout.addWidget(self.view_btn)

        outer.addWidget(view_group)
        outer.addStretch()
        outer.addStretch()

    def on_select_files(self):
        # Normal file picker: click one image, or Ctrl+Click / Shift+Click
        # to pick several. Each click ADDS to what you already picked --
        # it does not replace it. Use "Clear Selection" to start over.
        image_filter = "Images (*.tif *.tiff *.png *.jpg *.jpeg *.bmp)"
        filenames, _ = QFileDialog.getOpenFileNames(
            self, "Select images", "", image_filter
        )
        if not filenames:
            return

        existing = {str(p.resolve()) for p in self.selected_paths}
        for f in filenames:
            p = Path(f)
            if str(p.resolve()) not in existing:
                self.selected_paths.append(p)
                existing.add(str(p.resolve()))

        try:
            entries, unparsed = parse_files(self.selected_paths)
        except ValueError as e:
            QMessageBox.critical(self, "No images found", str(e))
            return
        except Exception as e:
            QMessageBox.critical(self, "Error reading files", f"{type(e).__name__}: {e}")
            return

        self.entries = entries
        self.folder = self.selected_paths[0].parent
        self.exclude_path = self.folder / "excluded_frames.txt"

        n_depths = len({e["depth_um"] for e in entries})
        msg = f"{len(entries)} selected image(s) total, {n_depths} depth position(s)."
        if unparsed:
            msg += f"\n{len(unparsed)} file(s) skipped (didn't match the naming pattern)."
        self.status_label.setText(msg)
        self.view_btn.setEnabled(True)

    def on_clear_selection(self):
        self.selected_paths = []
        self.entries = None
        self.folder = None
        self.exclude_path = None
        self.status_label.setText("No images selected yet.")
        self.view_btn.setEnabled(False)

    def on_view_3d(self):
        # Runs the same pipeline as:
        #   python src/step5_volume_cells_3d.py <folder> --L <L> [--auto-threshold]
        # using the images already selected in this window, instead of the
        # older, simpler raw-stack viewer. step5_volume_cells_3d imports from
        # this module at its own top (frontend_app -> parse_folder etc.), so
        # importing it back here has to happen inside this method (lazily),
        # not at the top of this file, or the two modules would import each
        # other before either finished loading.
        try:
            import step5_volume_cells_3d as s5

            excluded = load_excluded(self.exclude_path)
            real_shown = sorted((e for e in self.entries if e["filename"] not in excluded),
                                 key=lambda e: e["depth_um"])
            n_skipped = len(self.entries) - len(real_shown)
            if n_skipped:
                print(f"Note: {n_skipped} of {len(self.entries)} selected image(s) were "
                      f"already excluded (see {self.exclude_path}) and are NOT used.")
            if not real_shown:
                QMessageBox.warning(self, "Nothing to show",
                                     "Every image you selected is currently excluded.\n"
                                     f"Edit {self.exclude_path} to restore some.")
                return

            L = self.l_spin.value()
            auto_threshold = self.auto_threshold_check.isChecked()

            self.status_label.setText(f"Building volume at L={L:.2f}um ...")
            QApplication.processEvents()
            frames = linear_interpolate_stack(real_shown, L)
            print(f"Built {len(frames)} depth positions (real + interpolated) at L={L}um.")
            volume = s5.build_volume(frames)
            iso_volume, um_per_voxel = s5.make_isotropic(
                volume, z_step_um=L, target_voxel_um=s5.DEFAULT_VOXEL_SIZE_UM)
            print(f"Isotropic volume shape = {iso_volume.shape} ({iso_volume.size:,} voxels), "
                  f"{um_per_voxel:.4f} um per voxel.")

            manual_threshold = self.threshold_spin.value()
            self.status_label.setText(
                "Detecting cells" + (
                    " (auto-threshold / Otsu)..." if auto_threshold
                    else f" (manual threshold_rel={manual_threshold:.2f})..."
                )
            )
            QApplication.processEvents()
            print("Using " + ("auto-threshold (Otsu)" if auto_threshold
                               else f"manual threshold_rel={manual_threshold:.2f}") + " for detection.")
            blobs = s5.detect_cells_3d(iso_volume, um_per_voxel=um_per_voxel,
                                        min_radius_um=4.0, max_radius_um=15.0,
                                        threshold_rel=manual_threshold, auto_threshold=auto_threshold)
            print(f"{len(blobs)} cell(s) detected in 3D (real radius range searched: 4-15um).")

            labels = s5.build_cell_labels(iso_volume.shape, blobs)
            n_present, missing_ids = s5.verify_cell_labels(labels, len(blobs))
            if missing_ids:
                print(f"WARNING: {len(missing_ids)} of {len(blobs)} detected cell(s) have ZERO "
                      f"voxels in the 3D volume (fully covered by another cell). "
                      f"Missing cell ID(s): {missing_ids}")
            else:
                print(f"Verified: all {len(blobs)} detected cells have voxels in the volume.")

            zone_stats = s5.compute_depth_zone_densities(blobs, iso_volume.shape, um_per_voxel)
            print("\nDensity by depth (anterior -> posterior):")
            for z in zone_stats:
                lo, hi = z["z_range_um"]
                print(f"  {z['zone']:<10} ({lo:.0f}-{hi:.0f}um): {z['count']:4d} cells, "
                      f"{z['density_per_mm3']:,.0f} cells/mm3")

            brightness_stats = s5.compute_depth_zone_brightness(iso_volume)
            print("\nAverage image brightness by depth (0-255):")
            for b in brightness_stats:
                print(f"  {b['zone']:<10}: avg brightness {b['mean_brightness']:.0f}  "
                      f"(std {b['std_brightness']:.0f})")

            total_depth_um = iso_volume.shape[0] * um_per_voxel
            frame_composition = s5.compute_depth_zone_frame_composition(frames, total_depth_um)
            print("\nReal vs. interpolated images by depth:")
            for fc in frame_composition:
                print(f"  {fc['zone']:<10}: {fc['pct_real']:.0f}% real "
                      f"({fc['n_real']} real / {fc['n_interpolated']} interpolated)")

            clustering_stats = s5.compute_cell_clustering_near_real_frames(
                blobs, frames, um_per_voxel)
            print(f"\nCells near a real (non-interpolated) image: "
                  f"{clustering_stats['pct_cells_near_real']:.0f}% "
                  f"(expected if uniform: {clustering_stats['pct_expected_if_uniform']:.0f}%)")

            biggest_gaps = s5.compute_real_frame_gaps(frames)
            print("\nBiggest gaps between one real image and the next:")
            for g in biggest_gaps:
                print(f"  {g['gap_um']:.0f}um gap, between Z={g['from_z_um']:.0f}um "
                      f"and Z={g['to_z_um']:.0f}um")

            confirmed_blobs, confirmed_mask = s5.filter_confirmed_cells(
                blobs, frames, um_per_voxel)
            total_volume_mm3 = np.prod(iso_volume.shape) * (um_per_voxel / 1000.0) ** 3
            confirmed_density = (len(confirmed_blobs) / total_volume_mm3
                                  if total_volume_mm3 > 0 else 0.0)
            print(f"\nConfirmed cell count: {len(confirmed_blobs)} of {len(blobs)} detected "
                  f"({confirmed_density:,.0f} cells/mm3 if scaled to the whole volume).")

            self.status_label.setText(
                f"{len(blobs)} cell(s) detected, {len(confirmed_blobs)} confirmed. "
                f"Saving report..."
            )
            QApplication.processEvents()
            report_path = self.folder / "cell_report.html"
            saved_path = s5.generate_cell_report(
                iso_volume, blobs, um_per_voxel, report_path,
                patient_label=self.folder.name, zone_stats=zone_stats,
                brightness_stats=brightness_stats, frame_composition=frame_composition,
                clustering_stats=clustering_stats, confirmed_count=len(confirmed_blobs),
                confirmed_density=confirmed_density)
            print(f"Cell report saved: {saved_path}")

            status_msg = (
                f"{len(blobs)} cell(s) detected ({len(confirmed_blobs)} confirmed). "
                f"Report saved to {report_path.name}. Opening 3D viewer..."
            )
            if n_skipped:
                status_msg += (f"\n({n_skipped} selected image(s) already excluded -- see "
                                f"{self.exclude_path.name} to restore).")
            self.status_label.setText(status_msg)
            QApplication.processEvents()

            print("Opening the 3D viewer now...")
            s5.view_volume_with_cells(iso_volume, labels, blobs, um_per_voxel, len(blobs))
        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "Error opening 3D view", f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE_SHEET)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())