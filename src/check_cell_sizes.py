"""Visual check of the cell sizes the program measures.

Run:   python src/check_cell_sizes.py data/raw/banjakh/visit_01

It runs the same pipeline as step 5 (same volume, same detector, same size
fit), picks about 30 cells that sit right next to a REAL captured image
(not an interpolated one) -- spread from the smallest to the largest cell --
and writes `size_check.html` in the data folder. For each cell the page
shows the image slice through the cell's center twice: plain, and with a red
circle of the measured radius drawn on it. If the circle sits on the visible
edge of the cell, the size is right. Click "too small / ok / too big" under
each cell; the page tallies your answers, so you get a measured error
direction (bias) instead of an impression.
"""
import argparse
import base64
import io
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import step5_volume_cells_3d as s5
from frontend_app import parse_folder, linear_interpolate_stack, load_excluded


def _png_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def pick_cells(blobs, volume_shape, confirmed_mask, n_pick=30):
    """Cells fully inside the volume and next to a real image, spread evenly
    from the smallest to the largest radius."""
    D, H, W = volume_shape
    inside = np.zeros(len(blobs), dtype=bool)
    for i, (z, y, x, r) in enumerate(blobs):
        inside[i] = (z - r >= 0 and z + r <= D and y - r >= 0 and y + r <= H
                     and x - r >= 0 and x + r <= W)
    candidates = np.where(confirmed_mask & inside)[0]
    if len(candidates) == 0:
        return []
    order = candidates[np.argsort(blobs[candidates, 3])]
    if len(order) <= n_pick:
        return list(order)
    idx = np.linspace(0, len(order) - 1, n_pick).round().astype(int)
    return list(order[idx])


def render_cell(volume, z, y, x, r, scale=6):
    """Returns (plain_png_b64, circle_png_b64) of the XY slice through the
    cell center, enlarged with nearest-neighbor (no invented detail)."""
    D, H, W = volume.shape
    pad = int(np.ceil(r * 2.2)) + 4
    zc = int(np.clip(round(z), 0, D - 1))
    y0, y1 = max(0, int(round(y)) - pad), min(H, int(round(y)) + pad + 1)
    x0, x1 = max(0, int(round(x)) - pad), min(W, int(round(x)) + pad + 1)
    crop = volume[zc, y0:y1, x0:x1].astype(np.float32)
    lo, hi = np.percentile(crop, 1), np.percentile(crop, 99.5)
    crop = np.clip((crop - lo) / max(hi - lo, 1e-6), 0, 1)
    img = Image.fromarray((crop * 255).astype(np.uint8), mode="L")
    img = img.resize((img.width * scale, img.height * scale), Image.NEAREST).convert("RGB")
    plain = img.copy()
    # radius of the cell's sphere in this slice (slice may be a hair off-center)
    dz = zc - z
    r_slice = float(np.sqrt(max(r * r - dz * dz, 0.0)))
    cx = (x - x0 + 0.5) * scale
    cy = (y - y0 + 0.5) * scale
    d = ImageDraw.Draw(img)
    rr = r_slice * scale
    d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(255, 50, 50), width=2)
    return _png_b64(plain), _png_b64(img)


def build_check_html(volume, blobs, um_per_voxel, confirmed_mask, folder_name, n_pick=30):
    picks = pick_cells(blobs, volume.shape, confirmed_mask, n_pick)
    cards = []
    for k, i in enumerate(picks):
        z, y, x, r = blobs[i]
        plain, circ = render_cell(volume, z, y, x, r)
        r_um = r * um_per_voxel
        vol_um3 = 4.0 / 3.0 * np.pi * r_um ** 3
        cards.append(f"""
<div class="card" data-k="{k}">
  <div class="imgs"><div><img src="data:image/png;base64,{plain}"><span>image</span></div>
  <div><img src="data:image/png;base64,{circ}"><span>with measured circle</span></div></div>
  <div class="meta">Cell #{i + 1} &middot; radius {r_um:.1f} &micro;m &middot; volume {vol_um3:,.0f} &micro;m&sup3; &middot; depth {z * um_per_voxel:.0f} &micro;m</div>
  <div class="vote">
    <label><input type="radio" name="c{k}" value="small"> circle too small</label>
    <label><input type="radio" name="c{k}" value="ok"> fits</label>
    <label><input type="radio" name="c{k}" value="big"> circle too big</label>
    <label><input type="radio" name="c{k}" value="skip"> can't tell</label>
  </div>
</div>""")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Cell size check - {folder_name}</title>
<style>
body{{background:#14151b;color:#e8e8ee;font-family:Segoe UI,Arial,sans-serif;margin:0;padding:24px 32px 80px}}
h1{{font-size:22px;margin:0 0 6px}} p.lead{{color:#a9abb8;max-width:900px;line-height:1.5}}
#tally{{position:sticky;top:0;background:#1d1e27;border:1px solid #33344a;border-radius:10px;padding:12px 16px;margin:16px 0;z-index:5}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:16px}}
.card{{background:#1d1e27;border:1px solid #33344a;border-radius:12px;padding:12px}}
.imgs{{display:flex;gap:8px}} .imgs div{{flex:1;text-align:center}}
.imgs img{{width:100%;image-rendering:pixelated;border-radius:6px;background:#000}}
.imgs span{{font-size:12px;color:#a9abb8}} .meta{{font-size:13px;margin:8px 0}}
.vote label{{font-size:13px;margin-right:12px;cursor:pointer}}
</style></head><body>
<h1>Cell size check &mdash; {folder_name}</h1>
<p class="lead">Each cell is shown as the real image slice through its center, plain (left) and with a red circle of the
size the program measured (right). Judge the circle against the middle of the cell's soft edge (where the bright cell fades into the dark background), not against the faint outer glow, because the blur always adds a little glow outside the real edge. These {len(picks)} cells sit
right next to a real captured image and are spread from the smallest to the largest. Click one answer per cell; the
box below keeps the count.</p>
<div id="tally">Answered: 0 / {len(picks)}</div>
<div class="grid">{''.join(cards)}</div>
<script>
var N={len(picks)};
function upd(){{
  var c={{small:0,ok:0,big:0,skip:0}};
  for(var k=0;k<N;k++){{var s=document.querySelector('input[name=c'+k+']:checked'); if(s) c[s.value]++;}}
  var judged=c.small+c.ok+c.big, tot=judged+c.skip, msg='Answered: '+tot+' / '+N;
  if(judged>0){{
    msg+=' &nbsp;|&nbsp; fits: '+c.ok+' ('+Math.round(100*c.ok/judged)+'%) &nbsp; too small: '+c.small+' &nbsp; too big: '+c.big;
    if(judged>=10){{
      if(c.big-c.small>=0.25*judged) msg+=' &nbsp;&rarr; the program tends to OVERestimate size';
      else if(c.small-c.big>=0.25*judged) msg+=' &nbsp;&rarr; the program tends to UNDERestimate size';
      else msg+=' &nbsp;&rarr; no clear bias in one direction';
    }}
  }}
  document.getElementById('tally').innerHTML=msg;
}}
document.addEventListener('change',upd);
</script></body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_folder")
    ap.add_argument("--L", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=30, help="how many cells to show (default 30)")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    folder = Path(args.data_folder)
    entries, _ = parse_folder(folder)
    excluded = load_excluded(folder / "excluded_frames.txt")
    real_shown = sorted((e for e in entries if e["filename"] not in excluded),
                        key=lambda e: e["depth_um"])
    if not real_shown:
        raise SystemExit("No images to build a volume from (check exclusions / folder path).")
    frames = linear_interpolate_stack(real_shown, args.L)
    volume = s5.build_volume(frames)
    iso, um = s5.make_isotropic(volume, z_step_um=args.L)
    t0 = time.time()
    blobs = s5.detect_cells_3d(iso, um_per_voxel=um, auto_threshold=True)
    print(f"{len(blobs)} cells detected and sized [{time.time() - t0:.0f}s]")
    _, confirmed = s5.filter_confirmed_cells(blobs, frames, um)
    html = build_check_html(iso, blobs, um, confirmed, folder.name, args.n)
    out = Path(args.out) if args.out else folder / "size_check.html"
    out.write_text(html, encoding="utf-8")
    print(f"Saved {out} -- open it in your browser and judge each cell.")
