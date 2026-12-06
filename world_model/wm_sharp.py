"""Blur check: mean gradient energy of predicted frames (frames 1..n), per episode, for several rollout dirs and
the recorded video. PSNR rewards blur, so an edit that gains PSNR by smoothing shows lower sharpness than theta1.
Usage: python wm_sharp.py <bridge_root> <out.json> <name>=<gen_dir> [<name>=<gen_dir> ...]"""
import glob, json, os, sys
import numpy as np
import mediapy


def sharp(frames):
    g = frames.astype(np.float32).mean(-1)  # grayscale
    dx = np.abs(np.diff(g, axis=2)).mean(axis=(1, 2))
    dy = np.abs(np.diff(g, axis=1)).mean(axis=(1, 2))
    return (dx + dy)  # per frame


root, outp = sys.argv[1], sys.argv[2]
dirs = dict(x.split("=", 1) for x in sys.argv[3:])
res = {k: {} for k in dirs}
res["gt"] = {}
common = None
for k, d in dirs.items():
    vids = {os.path.basename(p).replace("_chunk.mp4", "") for p in glob.glob(os.path.join(d, "*_chunk.mp4"))}
    common = vids if common is None else common & vids
for vid in sorted(common):
    n = None
    gens = {}
    for k, d in dirs.items():
        gens[k] = np.asarray(mediapy.read_video(os.path.join(d, f"{vid}_chunk.mp4")))
        n = len(gens[k]) if n is None else min(n, len(gens[k]))
    ann = json.load(open(os.path.join(root, "annotation", "test", f"{vid}.json")))
    v = ann["videos"][0]
    gt = np.asarray(mediapy.read_video(os.path.join(root, v["video_path"] if isinstance(v, dict) else v)))
    h, w = gens[next(iter(gens))].shape[1:3]
    gt = np.stack([np.asarray(mediapy.resize_image(f, (h, w))) for f in gt])
    n = min(n, len(gt))
    for k, g in gens.items():
        res[k][vid] = sharp(g[1:n]).tolist()
    res["gt"][vid] = sharp(gt[1:n]).tolist()
json.dump(res, open(outp, "w"))
for k in res:
    m = np.mean([np.mean(v) for v in res[k].values()])
    print(f"{k:12s} episodes={len(res[k])} mean grad energy={m:.3f}")
