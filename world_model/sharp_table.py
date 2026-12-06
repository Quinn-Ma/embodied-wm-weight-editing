"""Sharpness / blur-control table for the held-out test episodes.
Rows: weight edits (dPSNR, dLPIPS from the paired report; sharpness change from wm_sharp.py output) and Gaussian blur
of theta1's own output (wm_blur.py output). Usage:
python sharp_table.py <results/wm/wm_test> <sharp/test70.json> <sharp/blur_eval100.json> <out.tex> name=tag ..."""
import json, os, sys
import numpy as np

d, sf, bf, out = sys.argv[1:5]
names = dict(x.split("=", 1) for x in sys.argv[5:])  # sharp-json key -> report tag
P = json.load(open(os.path.join(d, "paired.json"), encoding="utf-8"))
rows = {json.loads(l)["tag"]: json.loads(l) for l in open(os.path.join(d, "summary.jsonl"), encoding="utf-8")}
S = json.load(open(sf)); B = json.load(open(bf))
ids = sorted(S["ac"])
rng = np.random.default_rng(0)


def boot(x):
    x = np.asarray(x, float); bs = x[rng.integers(0, len(x), (4000, len(x)))].mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(m, lo, hi, f, scale=1.0):
    sig = lo > 0 or hi < 0
    s = f.format(m * scale)
    return s + ("$^*$" if sig else "")


MOD = {"adaln_modulation": "adaLN", ".mlp.layer": "MLP", ".cross_attn.": "cross-attn", ".self_attn.": "self-attn"}


def label(t):
    r = rows[t]
    if r.get("alpha_map"):
        parts = [x.rsplit(":", 1) for x in r["alpha_map"].split(",")]
        return "per-module (" + ", ".join("%s $%+g$" % (MOD.get(k, k), float(v)) for k, v in parts) + ")"
    where = MOD.get(r.get("only", ""), "")
    return ("WiSE-FT" if r["alpha"] < 0 else "ExPO") + f" $\\alpha{{=}}{r['alpha']:+g}$" + (f" [{where}]" if where else "")


ac = np.array([np.mean(S["ac"][k]) for k in ids])
L = [r"\begin{tabular}{lrrr}", r"\toprule",
     r"Change to $\theta_1$'s rollouts & $\Delta$PSNR (dB) & $\Delta$LPIPS & $\Delta$sharpness \\", r"\midrule"]
for key, tag in names.items():
    if key not in S or tag not in P:
        continue
    v = np.array([np.mean(S[key][k]) for k in ids])
    sh = boot((v - ac) / ac)
    p, l = P[tag]["psnr_all"], P[tag]["lpips_all"]
    L.append(f"{label(tag)} & {fmt(p['d'], p['lo'], p['hi'], '{:+.3f}')} & {fmt(l['d'], l['lo'], l['hi'], '{:+.4f}')} "
             f"& {fmt(*sh, '{:+.1f}', 100)}\\% \\\\")
L.append(r"\midrule")
base = B["0.0"]
for s in [x for x in ["0.35", "0.37", "0.4", "0.5"] if x in B]:
    r = B[s]
    dp = boot([np.mean(r[k]["psnr"]) - np.mean(base[k]["psnr"]) for k in ids])
    dl = boot([np.mean(r[k]["lpips"]) - np.mean(base[k]["lpips"]) for k in ids])
    sh = boot([(np.mean(r[k]["sharp"]) - np.mean(base[k]["sharp"])) / np.mean(base[k]["sharp"]) for k in ids])
    L.append(f"Gaussian blur of $\\theta_1$'s output, $\\sigma={s}$\\,px & {fmt(*dp, '{:+.3f}')} & {fmt(*dl, '{:+.4f}')} "
             f"& {fmt(*sh, '{:+.1f}', 100)}\\% \\\\")
gt = boot([(np.mean(S['gt'][k]) - a) / a for k, a in zip(ids, ac)])
L.append(r"\midrule")
L.append(f"recorded video (reference) & & & {fmt(*gt, '{:+.1f}', 100)}\\% \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
