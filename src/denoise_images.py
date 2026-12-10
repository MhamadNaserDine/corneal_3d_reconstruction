"""Self-supervised AI denoising of the real microscope images (Noise2Void idea).

Run:   python src/denoise_images.py "data\\raw\\banjakh\\visit_01"

What it does
  * Trains a small neural network on the images in the folder themselves --
    no clean images and no other dataset are needed.
  * The network learns to predict every pixel from its 48 neighbors, with
    the pixel itself HIDDEN (a "blind spot"). Random noise cannot be
    predicted from neighbors, real structure can, so the prediction is the
    image without its noise. (Noise2Void, Krull et al. 2019, in a small
    patch-based form.)
  * Writes the denoised images with the SAME file names into a new folder
    next to the original ("<folder>_denoised"). The original images are
    never touched. Use the new folder in the GUI / step 5 like any other.
  * Writes denoise_preview.png: raw | denoised | difference (x10).

Needs:  pip install scikit-learn
Assumption: the noise is independent from pixel to pixel (checked on your
images: the correlation of neighboring noise is close to zero beyond 1 pixel).
"""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from numpy.lib.stride_tricks import sliding_window_view
    from sklearn.neural_network import MLPRegressor
except ImportError as e:  # pragma: no cover
    raise SystemExit("This script needs scikit-learn:  pip install scikit-learn\n"
                     f"({e})")

R = 3          # neighborhood radius -> 7x7 patch, centre hidden -> 48 inputs
SCALE = 0.1    # grey-level scale used to normalise inputs / targets
EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


def patches(img):
    p = np.pad(img, R, mode="reflect")
    w = sliding_window_view(p, (2 * R + 1, 2 * R + 1))
    h, wd = img.shape
    w = w.reshape(h, wd, -1)
    c = (2 * R + 1) ** 2 // 2
    return np.delete(w, c, axis=2)          # centre pixel removed = blind spot


def _feat(p):
    mu = p.mean(axis=-1, keepdims=True)
    return (p - mu) / SCALE, mu


def train(imgs, n_samples=400000, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    per = n_samples // len(imgs)
    for im in imgs:
        p = patches(im)
        h, w = im.shape
        idx = rng.integers(0, h * w, per)
        f, mu = _feat(p.reshape(-1, p.shape[2])[idx])
        xs.append(f)
        ys.append((im.reshape(-1)[idx] - mu[:, 0]) / SCALE)
    model = MLPRegressor(hidden_layer_sizes=(128, 128), activation="relu", solver="adam",
                         batch_size=512, learning_rate_init=1e-3, max_iter=60,
                         early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=5, random_state=seed)
    model.fit(np.concatenate(xs), np.concatenate(ys))
    return model


def denoise(model, img):
    p = patches(img)
    f, mu = _feat(p.reshape(-1, p.shape[2]))
    return (mu[:, 0] + SCALE * model.predict(f)).reshape(img.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_folder")
    ap.add_argument("--out", default=None, help="output folder (default: <folder>_denoised)")
    args = ap.parse_args()

    src = Path(args.data_folder)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No images found in {src}")
    out = Path(args.out) if args.out else src.with_name(src.name + "_denoised")
    out.mkdir(parents=True, exist_ok=True)

    imgs = []
    for f in files:
        im = Image.open(f)
        if im.mode != "L":
            print(f"  note: {f.name} is {im.mode}, converted to 8-bit grey")
            im = im.convert("L")
        imgs.append(np.asarray(im, dtype=np.float64) / 255.0)
    print(f"Training the denoiser on {len(imgs)} image(s) ...")
    t0 = time.time()
    model = train(imgs)
    print(f"  trained in {time.time() - t0:.0f}s ({model.n_iter_} passes)")

    changes = []
    for f, im in zip(files, imgs):
        den = np.clip(denoise(model, im), 0, 1)
        Image.fromarray(np.rint(den * 255).astype(np.uint8)).save(out / f.name)
        changes.append(np.std(den - im) * 255)
    for extra in src.iterdir():             # keep excluded_frames.txt etc.
        if extra.is_file() and extra.suffix.lower() not in EXTS and not (out / extra.name).exists():
            shutil.copy2(extra, out / extra.name)
    print(f"Typical amount removed per image (std of raw - denoised): "
          f"{np.mean(changes):.1f} grey levels (of 255).")

    k = len(files) // 2
    im = imgs[k]
    den = np.clip(denoise(model, im), 0, 1)
    diff = np.clip(0.5 + 10 * (im - den), 0, 1)
    strip = np.concatenate([im, den, diff], axis=1)
    strip = np.clip(strip / max(np.percentile(strip[:, :2 * im.shape[1]], 99.5), 1e-6), 0, 1)
    Image.fromarray((strip * 255).astype(np.uint8)).save(out / "denoise_preview.png")
    print(f"Saved denoised images to: {out}")
    print("Preview (raw | denoised | difference x10): " + str(out / "denoise_preview.png"))


if __name__ == "__main__":
    main()
