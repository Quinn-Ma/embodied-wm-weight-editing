"""Seed check: theta1 and one edit rolled out with several diffusion seed sets on the same episodes.
Upstream seeds chunk i of every episode with seed i, so a seed set is shared by all episodes and a bootstrap over
episodes is conditional on it; here each seed set is reported separately, and pooled (per-episode mean over seeds).
Usage: python seed_check.py <results_wm> <edit tag> <out.tex> <out.json> <set>=<seed>:<grid>[+<grid>...] ...
e.g. test70=1:wm_test test70=2:wm_seed2 test200=1:wm_test2 test200=2:wm_seed2_t2a+wm_seed2_t2b+...
95% paired bootstrap over episodes, 4000 resamples."""
import json, os, sys
from collections import OrderedDict
import numpy as np

R, tag, out_tex, out_json = sys.argv[1:5]
rng = np.random.default_rng(0)
BINS = {"all": (0, 10 ** 9), "h25p": (24, 10 ** 9)}
COLS = [("psnr", "all", 3), ("ssim", "all", 4), ("lpips", "all", 4), ("psnr", "h25p", 3)]

sets = OrderedDict()
for spec in sys.argv[5:]:
    name, rest = spec.split("=", 1)
    seed, grids = rest.split(":", 1)
    E = {"ac": {}, tag: {}}
    for g in grids.split("+"):
        for t in E:
            E[t].update(json.load(open(os.path.join(R, g, f"{t}.wm_scores.json")))["episodes"])
    sets.setdefault(name, OrderedDict())[int(seed)] = E


def ep(E, m, b):
    lo, hi = BINS[b]
    return {k: float(np.mean(e[m][lo:hi])) for k, e in E.items() if len(e[m][lo:hi])}


def boot(dl, B=4000):
    dl = np.asarray(dl)
    bs = dl[rng.integers(0, len(dl), (B, len(dl)))].mean(1)
    return dict(d=float(dl.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(dl))


res = OrderedDict()
for name, seeds in sets.items():
    r = OrderedDict()
    for m, b, _ in COLS:
        V = {s: {t: ep(E[t], m, b) for t in E} for s, E in seeds.items()}
        ks = sorted(set.intersection(*[set(V[s][t]) for s in V for t in V[s]]))
        c = OrderedDict()
        for s in V:
            c[f"seed{s}"] = boot([V[s][tag][k] - V[s]["ac"][k] for k in ks])
            c[f"seed{s}"]["theta1"] = float(np.mean([V[s]["ac"][k] for k in ks]))
        if len(V) > 1:
            c["pooled"] = boot([np.mean([V[s][tag][k] - V[s]["ac"][k] for s in V]) for k in ks])
            s0 = min(V)
            for s in V:
                if s != s0:
                    c[f"theta1 seed{s}-seed{s0}"] = boot([V[s]["ac"][k] - V[s0]["ac"][k] for k in ks])
        r[f"{m}_{b}"] = c
    res[name] = r
json.dump(res, open(out_json, "w"), indent=1)


def cell(x, dig):
    star = "^*" if (x["lo"] > 0 or x["hi"] < 0) else ""
    return f"${x['d']:+.{dig}f}{star}$ {{\\tiny[{x['lo']:+.{dig}f}, {x['hi']:+.{dig}f}]}}"


SETLAB = {"test70": "70 test episodes", "test200": "200 second-test episodes"}
L = ["\\begin{tabular}{llcccc}", "\\toprule",
     "Episodes & Seed set & $\\Delta$PSNR (dB) & $\\Delta$SSIM & $\\Delta$LPIPS & $\\Delta$PSNR frames 25+ \\\\"]
for name, r in res.items():
    L.append("\\midrule")
    keys = [k for k in r["psnr_all"] if k.startswith("seed") or k == "pooled"]
    for i, k in enumerate(keys):
        lab = (SETLAB.get(name, name) if i == 0 else "") + " & " + ("mean over seed sets" if k == "pooled" else
                                                                     f"{k[4:]} ($\\theta_1$: {r['psnr_all'][k]['theta1']:.2f}\\,dB)")
        L.append(lab + " & " + " & ".join(cell(r[f"{m}_{b}"][k], dg) for m, b, dg in COLS) + " \\\\")
    for k in [k for k in r["psnr_all"] if k.startswith("theta1 ")]:
        a, b_ = k[7:].split("-")
        L.append(f" & $\\theta_1$ alone, seed set {a[4:]} vs {b_[4:]} & " +
                 " & ".join(cell(r[f"{m}_{b}"][k], dg) for m, b, dg in COLS) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(out_tex, "w", encoding="utf-8").write("\n".join(L) + "\n")
for name, r in res.items():
    for c in r:
        print(name, c, {k: (round(v["d"], 4), round(v["lo"], 4), round(v["hi"], 4)) for k, v in r[c].items()})
