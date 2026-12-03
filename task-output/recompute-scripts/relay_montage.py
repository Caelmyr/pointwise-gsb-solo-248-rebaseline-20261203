"""Hash-compare relay frames across returns and render inspection montages."""
import sys, hashlib
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from PIL import Image, ImageDraw
from lbtask import load, ZIP_STEMS, MARKS_XY, ASSESS_XYXY, OUT

D = OUT / "relay_png"; D.mkdir(exist_ok=True)

hashes = {}
for stem in ZIP_STEMS[1:]:
    info, sci, sup = load(stem)
    for idx, name in [(2, "pupil"), (3, "stop")]:
        h = hashlib.sha256(sci[idx].tobytes()).hexdigest()[:12]
        hm = hashlib.sha256(sup[idx].tobytes()).hexdigest()[:12]
        hashes[(stem, name)] = (h, hm)
        print(f"{stem} {name:6s} frameHash={h} maskHash={hm} "
              f"maskZero={int(np.sum(sup[idx]==0))}")

# group identical
from collections import defaultdict
g = defaultdict(list)
for (stem, name), (h, hm) in hashes.items():
    g[(name, h, hm)].append(stem)
print("\nidentical relay content groups:")
for k, v in g.items():
    if len(v) > 1:
        print(" ", k, "->", v)


def norm_img(a, lo=None, hi=None):
    a = a.astype(float)
    if lo is None: lo = np.percentile(a, 1)
    if hi is None: hi = np.percentile(a, 99.5)
    x = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    return (x * 255).astype(np.uint8)


for stem in ZIP_STEMS[1:]:
    info, sci, sup = load(stem)
    panels = []
    for idx, title in [(2, f"{stem} pupil f{info['science_rows'][2]['frame_id']}"),
                       (3, f"{stem} stop f{info['science_rows'][3]['frame_id']}")]:
        f = sci[idx]; m = sup[idx]
        base = norm_img(f, lo=80, hi=4200)
        rgb = Image.fromarray(base).convert("RGB").resize((512, 512), Image.NEAREST)
        dr = ImageDraw.Draw(rgb)
        sx = 512 / 128
        # assessment rectangle
        x0, y0, x1, y1 = ASSESS_XYXY
        dr.rectangle([x0*sx, y0*sx, (x1-1)*sx, (y1-1)*sx], outline=(0, 255, 0), width=2)
        # marks
        for mx, my in MARKS_XY:
            dr.ellipse([(mx-2)*sx, (my-2)*sx, (mx+2)*sx, (my+2)*sx], outline=(255, 0, 0), width=2)
            dr.text((mx+3, my-6), f"{mx},{my}", fill=(255, 80, 80))
        # masked pixels in blue overlay
        mm = (m == 0)
        if mm.any():
            arr = np.array(rgb)
            ys, xs = np.where(mm)
            for y, x in zip(ys, xs):
                dr.rectangle([x*sx, y*sx, (x+1)*sx-1, (y+1)*sx-1], fill=(0, 60, 255))
        dr.text((4, 4), title, fill=(255, 255, 0))
        panels.append(rgb)
    mont = Image.new("RGB", (1024, 512), (20, 20, 20))
    mont.paste(panels[0], (0, 0)); mont.paste(panels[1], (512, 0))
    p = D / f"{stem}_relay.png"
    mont.save(p)
    print("saved", p)
