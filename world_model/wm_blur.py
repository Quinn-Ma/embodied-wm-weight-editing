"""Blur control: Gaussian-blur theta1's predicted frames by sigma pixels and re-score against the recorded video.
If a weight edit's PSNR gain matches what plain blurring of theta1's output gives at the same loss of sharpness, the
edit did not make a better world model, only a smoother one.
Usage: python wm_blur.py <bridge_root> <gen_dir> <out.json> [sigmas, default 0,0.3,0.5,0.7,1.0]"""
import glob, json, os, sys
import numpy as np
import mediapy
import torch
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity as ssim_fn

root, gd, outp = sys.argv[1:4]
sig = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0,0.3,0.5,0.7,1.0").split(",")]
import lpips
dev = "cuda" if torch.cuda.is_available() else "cpu"
lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0 ** 2 / mse)


def sharp(f):
    g = f.astype(np.float32).mean(-1)
    return float(np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean())


res = {str(s): {} for s in sig}
for gp in sorted(glob.glob(os.path.join(gd, "*_chunk.mp4"))):
    vid = os.path.basename(gp).replace("_chunk.mp4", "")
    ann = json.load(open(os.path.join(root, "annotation", "test", f"{vid}.json")))
    v = ann["videos"][0]
    gt = np.asarray(mediapy.read_video(os.path.join(root, v["video_path"] if isinstance(v, dict) else v)))
    gen = np.asarray(mediapy.read_video(gp))
    h, w = gen.shape[1:3]
    gt = np.stack([np.asarray(mediapy.resize_image(f, (h, w))) for f in gt])
    n = min(len(gt), len(gen))
    for s in sig:
        g = gen[1:n].astype(np.float32)
        if s > 0:
            g = gaussian_filter(g, sigma=(0, s, s, 0))
        g = np.clip(np.round(g), 0, 255).astype(np.uint8)
        P = [psnr(g[t], gt[t + 1]) for t in range(n - 1)]
        S = [float(ssim_fn(g[t], gt[t + 1], channel_axis=2, data_range=255)) for t in range(n - 1)]
        with torch.no_grad():
            a = torch.from_numpy(g).permute(0, 3, 1, 2).float().to(dev) / 127.5 - 1
            b = torch.from_numpy(gt[1:n]).permute(0, 3, 1, 2).float().to(dev) / 127.5 - 1
            L = lp(a, b).flatten().cpu().numpy().tolist()
        res[str(s)][vid] = {"psnr": P, "ssim": S, "lpips": L, "sharp": [sharp(f) for f in g]}
json.dump(res, open(outp, "w"))
base = res[str(sig[0])]
for s in sig:
    r = res[str(s)]
    d = {m: np.mean([np.mean(r[k][m]) - np.mean(base[k][m]) for k in r]) for m in ("psnr", "ssim", "lpips", "sharp")}
    print(f"sigma={s:.2f}  dPSNR={d['psnr']:+.3f}  dSSIM={d['ssim']:+.4f}  dLPIPS={d['lpips']:+.4f}  "
          f"sharp={np.mean([np.mean(r[k]['sharp']) for k in r]):.3f} ({d['sharp']:+.3f})")
