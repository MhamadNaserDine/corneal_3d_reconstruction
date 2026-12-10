"""
Step 1 - Parse filenames, extract depth, and establish a verified slice order.

Dataset filename convention (confirmed with the user):
    <patient>(<section>) <depth>um[.ext]
    e.g. "banjakh(10) 28um.tif"

This script performs NO pixel modification and NO enhancement. It only:
  - parses each filename into patient / section index / depth in microns
  - checks that image dimensions/mode are consistent across the stack
  - sorts slices by the embedded depth value (treated as ground-truth Z order)
  - cross-checks that section-index order agrees with depth order
  - flags duplicate depths, irregular spacing, and unparsable filenames

Run against ONE patient/visit folder at a time:
    python step1_inspect_slices.py ../data/raw/banjakh/visit_01
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

# Matches: banjakh(10) 28um  /  banjakh(10) 28.5um  /  banjakh(10) 28µm
# Adjust this pattern if a different section of your dataset uses a
# different convention -- do not silently force-fit filenames that don't
# match; unmatched files are reported, not guessed at.
FILENAME_PATTERN = re.compile(
    r"^(?P<patient>[A-Za-z_\-]+)\s*\((?P<section>\d+)\)\s*"
    r"(?P<depth>\d+(?:\.\d+)?)\s*(?:um|µm)$",
    re.IGNORECASE,
)


def parse_filename(stem: str) -> dict:
    match = FILENAME_PATTERN.match(stem.strip())
    if not match:
        return {"patient": None, "section": None, "depth_um": None, "parse_ok": False}
    return {
        "patient": match.group("patient"),
        "section": int(match.group("section")),
        "depth_um": float(match.group("depth")),
        "parse_ok": True,
    }


def list_image_files(folder: str):
    folder = Path(folder)
    files = [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
    if not files:
        raise FileNotFoundError(f"No image files found in {folder}")
    return files


def inspect_stack(folder: str) -> pd.DataFrame:
    records = []
    for f in list_image_files(folder):
        parsed = parse_filename(f.stem)
        rec = {"filename": f.name, **parsed}
        try:
            with Image.open(f) as img:
                rec["width_px"] = img.width
                rec["height_px"] = img.height
                rec["mode"] = img.mode
        except Exception as e:
            rec["read_error"] = str(e)
        records.append(rec)
    return pd.DataFrame(records)


def validate_stack(df: pd.DataFrame) -> pd.DataFrame:
    n_total = len(df)
    n_failed = int((~df["parse_ok"]).sum())
    if n_failed:
        print(f"WARNING: {n_failed} of {n_total} filenames did not match "
              f"the expected pattern:")
        print(df.loc[~df["parse_ok"], "filename"].to_string(index=False))

    df_ok = df[df["parse_ok"]].copy()
    if df_ok.empty:
        raise ValueError("No filenames matched the expected pattern. "
                          "Check FILENAME_PATTERN against your actual filenames.")

    patients = df_ok["patient"].unique()
    if len(patients) > 1:
        print(f"WARNING: multiple patient names found in one folder: {patients}. "
              f"Each stack folder should contain exactly one patient/visit.")

    df_sorted = df_ok.sort_values("depth_um").reset_index(drop=True)

    dup_depths = df_sorted["depth_um"][df_sorted["depth_um"].duplicated(keep=False)]
    if not dup_depths.empty:
        print(f"WARNING: duplicate depth values found: {sorted(dup_depths.unique())}")

    by_section = df_ok.sort_values("section").reset_index(drop=True)
    section_matches_depth = (by_section["filename"].values == df_sorted["filename"].values).all()
    print(f"Section-index order matches depth order: {section_matches_depth}")

    depths = df_sorted["depth_um"].to_numpy()
    spacings = np.diff(depths)
    print(f"\nDepth range: {depths.min()} um to {depths.max()} um "
          f"({len(depths)} slices)")
    print(f"Inter-slice spacing (um): min={spacings.min():.3f}, "
          f"max={spacings.max():.3f}, mean={spacings.mean():.3f}, "
          f"std={spacings.std():.3f}")
    if spacings.std() > 0.05 * spacings.mean():
        print("NOTE: spacing is not uniform -- this must be handled explicitly "
              "when building the Z axis later (do not assume equal spacing).")

    dims = df_ok[["width_px", "height_px", "mode"]].drop_duplicates()
    print("\nDistinct (width, height, mode) combinations:")
    print(dims.to_string(index=False))
    if len(dims) > 1:
        print("WARNING: inconsistent image dimensions/mode across the stack.")

    return df_sorted


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python step1_inspect_slices.py /path/to/one/patient/visit/folder")
        sys.exit(1)

    folder = sys.argv[1]
    df = inspect_stack(folder)
    df_sorted = validate_stack(df)

    print("\nFinal depth-sorted slice order:")
    print(df_sorted[["filename", "patient", "section", "depth_um",
                      "width_px", "height_px"]].to_string(index=False))

    out_dir = Path(__file__).resolve().parent.parent / "outputs" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"step1_inspection_{Path(folder).name}.csv"
    df_sorted.to_csv(out_csv, index=False)
    print(f"\nReport written to: {out_csv}")
