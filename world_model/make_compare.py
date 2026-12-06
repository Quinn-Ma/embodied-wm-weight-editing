"""Side-by-side comparison video: ground truth | theta1 | edited models, with labels and a frame counter.
Usage: python make_compare.py <out.mp4> <bridge_root> <episode_id> <gen_dir>:<label> [<gen_dir>:<label> ...]"""
import json, os, sys
import numpy as np
import mediapy
from PIL import Image, ImageDraw, ImageFont

out, root, ep = sys.argv[1], sys.argv[2], sys.argv[3]
cols = [a.rsplit(":", 1) for a in sys.argv[4:]]
ann = json.load(open(os.path.join(root, "annotation", "test", f"{ep}.json")))
v = ann["videos"][0]
gt = np.asarray(mediapy.read_video(os.path.join(root, v["video_path"] if isinstance(v, dict) else v)))
gt = np.stack([np.asarray(mediapy.resize_image(f, (256, 320))) for f in gt])
vids = [("ground truth", gt)] + [(lab, np.asarray(mediapy.read_video(os.path.join(d, f"{ep}_chunk.mp4")))) for d, lab in cols]
n = min(len(x) for _, x in vids)
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
except Exception:
    font = ImageFont.load_default()
frames = []
for t in range(n):
    tiles = []
    for lab, x in vids:
        im = Image.fromarray(x[t]).convert("RGB")
        canvas = Image.new("RGB", (320, 256 + 24), "white")
        canvas.paste(im, (0, 24))
        d = ImageDraw.Draw(canvas)
        d.text((6, 4), lab, fill=(20, 20, 20), font=font)
        if lab == "ground truth":
            d.text((250, 4), f"t={t:02d}", fill=(120, 120, 120), font=font)
        tiles.append(np.asarray(canvas))
    sep = np.full((256 + 24, 6, 3), 255, np.uint8)
    row = tiles[0]
    for tl in tiles[1:]:
        row = np.concatenate([row, sep, tl], 1)
    frames.append(row)
mediapy.write_video(out, np.stack(frames), fps=4, codec="h264")
print("wrote", out, len(frames), "frames")
