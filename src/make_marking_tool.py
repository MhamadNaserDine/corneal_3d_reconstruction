"""Builds a self-contained web page for marking cells by hand in the REAL
(2D) images of one patient visit -- the ground truth the program is then
checked against.

Run:   python src/make_marking_tool.py data/raw/banjakh/visit_01
Output: validation/mark_cells_<patient>_<visit>.html  (open it in a browser)

In the page: pick an image, press the mouse on a cell's CENTER and drag to
its EDGE, release -> a circle is stored (center + radius). Tick "finished"
only when you marked EVERY cell of that image. Download the marks as JSON
and save the file in the `validation` folder.
"""
import argparse
import base64
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

NATIVE_UM_PER_PIXEL = 400.0 / 384.0     # Heidelberg HRT3 / Rostock Cornea Module field of view
DEPTH_RE = re.compile(r"(\d+(?:\.\d+)?)\s*um", re.IGNORECASE)

PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Mark cells - __TITLE__</title>
<style>
:root{--bg:#14151b;--card:#1d1e27;--line:#33344a;--text:#e8e8ee;--dim:#a9abb8;--acc:#6ea8ff}
body{background:var(--bg);color:var(--text);font-family:Segoe UI,Arial,sans-serif;margin:0;padding:18px 24px 60px}
h1{font-size:20px;margin:0 0 4px} p{color:var(--dim);line-height:1.5;margin:4px 0;max-width:980px}
#bar{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}
.tab{background:var(--card);border:1px solid var(--line);color:var(--text);padding:6px 10px;border-radius:8px;cursor:pointer;font-size:13px}
.tab.on{border-color:var(--acc);background:#262a3d}.tab.done::after{content:" \2713";color:#6fd58a}
#tools{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:8px 0}
button{background:#2a2c3b;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 12px;cursor:pointer;font-size:13px}
button:hover{border-color:var(--acc)} label{font-size:13px;color:var(--text)}
#wrap{background:#000;display:inline-block;border:1px solid var(--line);border-radius:6px;line-height:0;cursor:crosshair}
#info{font-size:13px;color:var(--dim);margin:6px 0}
#txt{width:100%;height:160px;background:#0e0f14;color:#cfd2e6;border:1px solid var(--line);border-radius:6px;display:none;font-family:Consolas,monospace;font-size:12px}
.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;margin:10px 0;max-width:980px}
</style></head><body>
<h1>Mark cells by hand &mdash; __TITLE__</h1>
<div class="box"><p><b>How:</b> press the mouse on a cell's <b>center</b>, drag to its <b>edge</b>, release. A green circle is stored.
Aim the edge at the middle of the soft edge (where bright fades to dark). Click a circle to select it, then press <b>Delete</b> (or Undo).</p>
<p><b>What counts:</b> only what <i>you</i> judge to be a real cell. Skip noise and long bright bands.
<b>Tick &ldquo;finished&rdquo; only if you marked EVERY cell in that image</b> &mdash; an image with no ticks is not used to count missed cells.
Suggested: finish at least 3 images (about 20&ndash;30 minutes). Your work is saved in this browser as you go; download the file when done.</p></div>
<div id="bar"></div>
<div id="tools">
 <button id="undo">Undo (Z)</button><button id="del">Delete selected</button>
 <label>Zoom <input type="range" id="zoom" min="2" max="4" step="0.5" value="3"></label>
 <label><input type="checkbox" id="stretch" checked> brighten (contrast stretch)</label>
 <label><input type="checkbox" id="fin"> finished: I marked EVERY cell in this image</label>
 <button id="dl">Download marks (JSON)</button><button id="showtxt">Show as text</button>
</div>
<div id="info"></div>
<div id="wrap"><canvas id="cv"></canvas></div>
<textarea id="txt" readonly></textarea>
<script>
var DATA=__DATA__;           // {patient, visit, um_per_px, images:[{name,depth_um,png}]}
var KEY="markcells_"+DATA.patient+"_"+DATA.visit;
var cur=0, scale=3, marks=DATA.images.map(function(){return []}), finished=DATA.images.map(function(){return false}), sel=-1;
var imgEls=[], stretched=[], cv=document.getElementById('cv'), ctx=cv.getContext('2d');
try{var s=JSON.parse(localStorage.getItem(KEY)||"null"); if(s&&s.marks&&s.marks.length==marks.length){marks=s.marks;finished=s.finished;}}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify({marks:marks,finished:finished}));}catch(e){}}
function stretchImg(img){ // percentile contrast stretch into an offscreen canvas
  var c=document.createElement('canvas');c.width=img.width;c.height=img.height;var x=c.getContext('2d');x.drawImage(img,0,0);
  var d=x.getImageData(0,0,c.width,c.height),v=[],i;for(i=0;i<d.data.length;i+=4)v.push(d.data[i]);
  var sorted=v.slice().sort(function(a,b){return a-b}),lo=sorted[Math.floor(v.length*0.01)],hi=sorted[Math.floor(v.length*0.995)];
  if(hi<=lo)hi=lo+1;for(i=0;i<d.data.length;i+=4){var t=Math.max(0,Math.min(255,(d.data[i]-lo)/(hi-lo)*255));d.data[i]=d.data[i+1]=d.data[i+2]=t;}
  x.putImageData(d,0,0);return c;}
var loaded=0;DATA.images.forEach(function(im,k){var e=new Image();e.onload=function(){imgEls[k]=e;stretched[k]=stretchImg(e);loaded++;if(loaded==DATA.images.length){build();draw();}};e.src="data:image/png;base64,"+im.png;});
function build(){var bar=document.getElementById('bar');bar.innerHTML="";
  DATA.images.forEach(function(im,k){var b=document.createElement('div');b.className="tab"+(k==cur?" on":"")+(finished[k]?" done":"");
    b.textContent=Math.round(im.depth_um)+" µm ("+marks[k].length+")";b.onclick=function(){cur=k;sel=-1;build();draw();};bar.appendChild(b);});
  document.getElementById('fin').checked=finished[cur];
  var tot=0;marks.forEach(function(m){tot+=m.length});
  document.getElementById('info').textContent="Image "+(cur+1)+" of "+DATA.images.length+" — "+DATA.images[cur].name+" — "+marks[cur].length+" cells marked here, "+tot+" in total, "+finished.filter(Boolean).length+" image(s) finished.";}
function draw(){var im=imgEls[cur];if(!im)return;cv.width=im.width*scale;cv.height=im.height*scale;
  ctx.imageSmoothingEnabled=false;ctx.drawImage(document.getElementById('stretch').checked?stretched[cur]:im,0,0,cv.width,cv.height);
  marks[cur].forEach(function(m,i){ctx.beginPath();ctx.arc(m.x*scale,m.y*scale,Math.max(m.r*scale,1.5),0,6.2832);
    ctx.lineWidth=(i==sel)?3:1.5;ctx.strokeStyle=(i==sel)?"#ffd54a":"#46e07a";ctx.stroke();});
  if(drag){ctx.beginPath();ctx.arc(drag.x0,drag.y0,Math.hypot(drag.x1-drag.x0,drag.y1-drag.y0),0,6.2832);ctx.lineWidth=1.5;ctx.strokeStyle="#ff9f43";ctx.stroke();}}
var drag=null;
function pos(e){var r=cv.getBoundingClientRect();return {x:(e.clientX-r.left)*cv.width/r.width,y:(e.clientY-r.top)*cv.height/r.height};}
cv.addEventListener('mousedown',function(e){var p=pos(e);drag={x0:p.x,y0:p.y,x1:p.x,y1:p.y};});
window.addEventListener('mousemove',function(e){if(!drag)return;var p=pos(e);drag.x1=p.x;drag.y1=p.y;draw();});
window.addEventListener('mouseup',function(e){if(!drag)return;var p=pos(e);drag.x1=p.x;drag.y1=p.y;var r=Math.hypot(drag.x1-drag.x0,drag.y1-drag.y0);
  if(r>=3){marks[cur].push({x:+(drag.x0/scale).toFixed(2),y:+(drag.y0/scale).toFixed(2),r:+(r/scale).toFixed(2)});sel=marks[cur].length-1;finished[cur]=finished[cur];}
  else{sel=-1;var best=1e9;marks[cur].forEach(function(m,i){var d=Math.hypot(m.x*scale-drag.x0,m.y*scale-drag.y0);if(d<=Math.max(m.r*scale,8)&&d<best){best=d;sel=i;}});}
  drag=null;save();build();draw();});
function del(){if(sel>=0){marks[cur].splice(sel,1);sel=-1;save();build();draw();}}
function undo(){if(marks[cur].length){marks[cur].pop();sel=-1;save();build();draw();}}
document.getElementById('del').onclick=del;document.getElementById('undo').onclick=undo;
document.addEventListener('keydown',function(e){if(e.key==="Delete"||e.key==="Backspace"){del();}if(e.key==="z"||e.key==="Z"){undo();}});
document.getElementById('zoom').oninput=function(){scale=parseFloat(this.value);draw();};
document.getElementById('stretch').onchange=draw;
document.getElementById('fin').onchange=function(){finished[cur]=this.checked;save();build();};
function payload(){var out={patient:DATA.patient,visit:DATA.visit,um_per_px:DATA.um_per_px,created:new Date().toISOString(),images:[]};
  DATA.images.forEach(function(im,k){out.images.push({name:im.name,depth_um:im.depth_um,finished:finished[k],cells:marks[k].map(function(m){return {x_px:m.x,y_px:m.y,r_px:m.r,r_um:+(m.r*DATA.um_per_px).toFixed(2)};})});});
  return JSON.stringify(out,null,1);}
document.getElementById('dl').onclick=function(){var b=new Blob([payload()],{type:"application/json"});var a=document.createElement('a');a.href=URL.createObjectURL(b);a.download="marks_"+DATA.patient+"_"+DATA.visit+".json";document.body.appendChild(a);a.click();a.remove();};
document.getElementById('showtxt').onclick=function(){var t=document.getElementById('txt');t.value=payload();t.style.display=t.style.display=="block"?"none":"block";};
window._payload=payload;
</script></body></html>"""


def to_png_b64(path):
    im = Image.open(path)
    arr = np.asarray(im, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if arr.max() > 255:                       # 16-bit -> 8-bit, keeps relative brightness
        arr = arr / arr.max() * 255.0
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), out.size


def build_page(folder: Path):
    folder = Path(folder)
    excluded = set()
    ex = folder / "excluded_frames.txt"
    if ex.exists():
        excluded = {ln.strip() for ln in ex.read_text(encoding="utf-8").splitlines() if ln.strip()}
    items = []
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp") or f.name in excluded:
            continue
        m = DEPTH_RE.search(f.stem)
        if not m:
            continue
        items.append((float(m.group(1)), f))
    items.sort(key=lambda t: t[0])
    if not items:
        raise SystemExit(f"No depth-labelled images found in {folder}")
    images = []
    for depth, f in items:
        b64, size = to_png_b64(f)
        images.append({"name": f.name, "depth_um": depth, "png": b64})
    patient = folder.parent.name
    visit = folder.name
    data = {"patient": patient, "visit": visit, "um_per_px": NATIVE_UM_PER_PIXEL, "images": images}
    html = PAGE.replace("__TITLE__", f"{patient} / {visit}").replace("__DATA__", json.dumps(data))
    return html, patient, visit


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_folder")
    ap.add_argument("--out-dir", default="validation")
    args = ap.parse_args()
    html, patient, visit = build_page(Path(args.data_folder))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"mark_cells_{patient}_{visit}.html"
    out.write_text(html, encoding="utf-8")
    print(f"Saved {out}  ({out.stat().st_size // 1024} KB) -- open it in your browser and mark the cells.")
