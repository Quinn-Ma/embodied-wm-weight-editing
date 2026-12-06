"""Score action-conditioned rollouts against ground-truth Bridge videos.
Per episode: PSNR / SSIM / LPIPS on every predicted frame (frame 0 is the given frame and is skipped),
also split by horizon (frames 1-12, 13-24, 25+). Writes <gen_dir>/wm_scores.json with per-episode values.
Usage: python wm_eval.py <gen_dir> <bridge_root> [--res 256,320]"""
import argparse, glob, json, os
import numpy as np
import mediapy
import torch
from skimage.metrics import structural_similarity as ssim_fn


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen_dir")
    ap.add_argument("bridge_root")
    ap.add_argument("--split", default="test")
    ap.add_argument("--res", default="256,320")
    a = ap.parse_args()
    h, w = map(int, a.res.split(","))
    import lpips
    lp = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    out = {}
    for gp in sorted(glob.glob(os.path.join(a.gen_dir, "*_chunk.mp4"))):
        vid = os.path.basename(gp).replace("_chunk.mp4", "")
        ann = json.load(open(os.path.join(a.bridge_root, "annotation", a.split, f"{vid}.json")))
        v = ann["videos"][0]
        vpath = os.path.join(a.bridge_root, v["video_path"] if isinstance(v, dict) else v)
        gt = np.asarray(mediapy.read_video(vpath))
        gt = np.stack([np.asarray(mediapy.resize_image(f, (h, w))) for f in gt])
        gen = np.asarray(mediapy.read_video(gp))
        if gen.shape[1:3] != (h, w):
            print("warn: gen shape", vid, gen.shape, flush=True)
        n = min(len(gt), len(gen))
        P, S, L = [], [], []
        for t in range(1, n):
            P.append(float(psnr(gen[t], gt[t])))
            S.append(float(ssim_fn(gen[t], gt[t], channel_axis=2, data_range=255)))
        with torch.no_grad():
            g = torch.from_numpy(gen[1:n]).permute(0, 3, 1, 2).float().cuda() / 127.5 - 1
            r = torch.from_numpy(gt[1:n]).permute(0, 3, 1, 2).float().cuda() / 127.5 - 1
            L = lp(g, r).flatten().cpu().numpy().tolist()
        out[vid] = {"n": int(n - 1), "n_gen": int(len(gen)), "n_gt": int(len(gt)), "psnr": P, "ssim": S, "lpips": L}
    def agg(key, lo=0, hi=10 ** 9):
        vals = [np.mean(e[key][lo:hi]) for e in out.values() if len(e[key][lo:hi])]
        return float(np.mean(vals)) if vals else None
    summ = {"episodes": len(out)}
    for k in ["psnr", "ssim", "lpips"]:
        summ[k] = agg(k)
        summ[f"{k}_h1_12"] = agg(k, 0, 12)
        summ[f"{k}_h13_24"] = agg(k, 12, 24)
        summ[f"{k}_h25p"] = agg(k, 24)
    json.dump({"summary": summ, "episodes": out}, open(os.path.join(a.gen_dir, "wm_scores.json"), "w"))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
