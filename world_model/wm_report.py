"""Summarize a world-model grid: per-config metrics with paired-bootstrap 95% CIs of the difference vs theta1
(episode-level pairing), a LaTeX table, alpha curves and per-horizon curves.
Usage: python wm_report.py <results/wm/GRIDNAME> [--base ac]"""
import json, os, sys, glob
import numpy as np


def amap_label(s):
    short = {"adaln_modulation": "adaLN", ".cross_attn.": "cross-attn", ".self_attn.": "self-attn", ".mlp.layer": "MLP"}
    parts = [x.rsplit(":", 1) for x in s.split(",") if x]
    return ", ".join("%s %+g" % (short.get(k, k), float(v)) for k, v in parts)

d = sys.argv[1]
BASE = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "ac"
rng = np.random.default_rng(0)
rows = {}
for l in open(os.path.join(d, "summary.jsonl")):
    r = json.loads(l)
    rows[r["tag"]] = r
eps = {}
for t in rows:
    f = os.path.join(d, f"{t}.wm_scores.json")
    if os.path.exists(f):
        eps[t] = json.load(open(f))["episodes"]

BINS = {"all": (0, 10 ** 9), "h1_12": (0, 12), "h13_24": (12, 24), "h25p": (24, 10 ** 9)}
METRICS = ["psnr", "ssim", "lpips"]


def ep_vals(t, m, b):
    lo, hi = BINS[b]
    out = {}
    for k, e in eps[t].items():
        v = e[m][lo:hi]
        if len(v):
            out[k] = float(np.mean(v))
    return out


def paired(t, m, b, B=4000):
    a, c = ep_vals(t, m, b), ep_vals(BASE, m, b)
    ks = sorted(set(a) & set(c))
    dl = np.array([a[k] - c[k] for k in ks])
    if len(dl) == 0:
        return None
    bs = dl[rng.integers(0, len(dl), (B, len(dl)))].mean(1)
    return dict(mean=float(np.mean([a[k] for k in ks])), d=float(dl.mean()), lo=float(np.percentile(bs, 2.5)),
                hi=float(np.percentile(bs, 97.5)), n=len(ks), win=float((dl > 0).mean()))


ORDER = sorted(eps, key=lambda t: (0 if t == BASE else 1, {"none": 0, "expo": 1, "head": 2, "tail": 3, "proj": 4, "rand": 5}[rows[t]["mode"]],
                                   rows[t].get("only", ""), str(rows[t].get("rank", "")), rows[t].get("alpha", 0) or 0))
res = {t: {f"{m}_{b}": paired(t, m, b) for m in METRICS for b in BINS} for t in ORDER if BASE in eps}
json.dump(res, open(os.path.join(d, "paired.json"), "w"), indent=1)


def label(t):
    r = rows[t]
    m = r["mode"]
    if m == "none":
        return ("θ1 (action-cond)" if t == BASE else "θ1, true actions" if t == "ac_true" else "θ1 re-run (noise floor)")
    if r.get("alpha_map"):
        return "per-module (" + amap_label(r["alpha_map"]) + ")"
    if m == "expo":
        mod = {"adaln_modulation": " [adaLN]", ".cross_attn.": " [cross-attn]", ".self_attn.": " [self-attn]", ".mlp.layer": " [MLP]",
               ".cross_attn.,.self_attn.,.mlp.layer": " [all but adaLN]"}.get(r.get("only", ""), "")
        return ("WiSE-FT" if r["alpha"] < 0 else "ExPO") + f" α={r['alpha']}" + mod
    if m == "proj":
        return f"proj r={r['rank']}"
    if m == "rand":
        return f"random direction α={r['alpha']}"
    return f"{m} r={r['rank']} α={r['alpha']}"


def cell(p, m):
    if p is None:
        return "–"
    sig = (p["lo"] > 0 or p["hi"] < 0)
    fmt = "{:.3f}" if m != "psnr" else "{:.2f}"
    dfmt = "{:+.4f}" if m != "psnr" else "{:+.3f}"
    return fmt.format(p["mean"]) + " (" + dfmt.format(p["d"]) + ("*" if sig else "") + ")"


lines = ["| config | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR h1–12 | PSNR h13–24 | PSNR h25+ | LPIPS h25+ |", "|---|---|---|---|---|---|---|---|"]
for t in ORDER:
    rr = res.get(t, {})
    if t == BASE:
        vals = [f"{np.mean(list(ep_vals(t, m, b).values())):.3f}" for m, b in
                [("psnr", "all"), ("ssim", "all"), ("lpips", "all"), ("psnr", "h1_12"), ("psnr", "h13_24"), ("psnr", "h25p"), ("lpips", "h25p")]]
    else:
        vals = [cell(rr.get(f"{m}_{b}"), m) for m, b in
                [("psnr", "all"), ("ssim", "all"), ("lpips", "all"), ("psnr", "h1_12"), ("psnr", "h13_24"), ("psnr", "h25p"), ("lpips", "h25p")]]
    lines.append(f"| {label(t)} | " + " | ".join(vals) + " |")
n_ep = len(eps.get(BASE, {}))
txt = "\n".join(lines) + f"\n\n{n_ep} Bridge test episodes. Parentheses: difference vs θ1, * = paired bootstrap 95% CI excludes 0.\n"
open(os.path.join(d, "table.md"), "w", encoding="utf-8").write(txt)
print(txt)

# LaTeX table
tex = ["\\begin{tabular}{lcccccc}", "\\toprule",
       "Config & PSNR$\\uparrow$ & SSIM$\\uparrow$ & LPIPS$\\downarrow$ & PSNR h1--12 & PSNR h13--24 & PSNR h25+ \\\\", "\\midrule"]


def tcell(p, m, t):
    if t == BASE:
        b = "all" if "_" not in m else m.split("_", 1)[1]
        mm = m.split("_")[0]
        return f"{np.mean(list(ep_vals(t, mm, b).values())):.{2 if mm == 'psnr' else 3}f}"
    if p is None:
        return "--"
    mm = m.split("_")[0]
    sig = (p["lo"] > 0 or p["hi"] < 0)
    good = (p["d"] > 0) if mm != "lpips" else (p["d"] < 0)
    s = f"{p['d']:+.2f}" if mm == "psnr" else f"{p['d']:+.3f}"
    if sig:
        s = ("\\textbf{" + s + "}") if good else ("\\textit{" + s + "}")
    return s


def tlabel(t):
    r = rows[t]
    m = r["mode"]
    if m == "none":
        return ("$\\theta_1$ (action-cond)" if t == BASE else "$\\theta_1$, true actions" if t == "ac_true" else "$\\theta_1$ re-run (noise floor)")
    if r.get("alpha_map"):
        return "per-module (" + amap_label(r["alpha_map"]) + ")"
    if m == "expo":
        mod = {"adaln_modulation": " [adaLN]", ".cross_attn.": " [cross-attn]", ".self_attn.": " [self-attn]",
               ".mlp.layer": " [MLP]",
               ".cross_attn.,.self_attn.,.mlp.layer": " [all but adaLN]"}.get(r.get("only", ""), "")
        return ("WiSE-FT" if r["alpha"] < 0 else "ExPO") + f" $\\alpha{{=}}{r['alpha']}$" + mod
    if m == "proj":
        return f"\\textsc{{proj}} $r{{=}}{r['rank']}$"
    if m == "rand":
        return f"random dir.\\ $\\alpha{{=}}{r['alpha']}$"
    rk = r["rank"] if r["rank"] != "gd" else "\\textsc{gd}"
    return f"\\textsc{{{m}}} $r{{=}}${rk} $\\alpha{{=}}{r['alpha']}$"


def write_tex(tags, fname):
    out = list(tex)
    for t in tags:
        rr = res.get(t, {})
        cols = [("psnr_all", "psnr"), ("ssim_all", "ssim"), ("lpips_all", "lpips"), ("psnr_h1_12", "psnr_h1_12"),
                ("psnr_h13_24", "psnr_h13_24"), ("psnr_h25p", "psnr_h25p")]
        out.append(tlabel(t) + " & " + " & ".join(tcell(rr.get(k), m, t) for k, m in cols) + " \\\\")
        if t == BASE:
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(d, fname), "w", encoding="utf-8").write("\n".join(out) + "\n")


# main table: everything except module-restricted rows; module table: theta1, full +-0.1, module rows by module
mod_tags = [] if "--single" in sys.argv else [t for t in ORDER if rows[t].get("only") or rows[t].get("alpha_map")]
write_tex([t for t in ORDER if t not in mod_tags], "table.tex")
if mod_tags:
    MO = ["adaln_modulation", ".self_attn.", ".cross_attn.", ".mlp.layer", ".cross_attn.,.self_attn.,.mlp.layer"]
    full = [t for t in ORDER if rows[t]["mode"] == "expo" and not rows[t].get("only") and abs(rows[t]["alpha"]) == 0.1]
    mod_tags.sort(key=lambda t: (MO.index(rows[t].get("only", "")) if rows[t].get("only", "") in MO else 9, -rows[t]["alpha"]))
    write_tex([BASE] + sorted(full, key=lambda t: -rows[t]["alpha"]) + mod_tags, "table_modules.tex")

# figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fams = {}
for t in eps:
    r = rows[t]
    if r["mode"] == "expo" and not r.get("only"):
        fams.setdefault("ExPO / WiSE-FT (full Δ)", []).append(t)
    elif r["mode"] == "rand":
        fams.setdefault("random direction, same norm", []).append(t)
    elif r["mode"] in ("head", "tail") and str(r["rank"]) == "64":
        fams.setdefault(f"{r['mode']} r=64", []).append(t)
COL = {"ExPO / WiSE-FT (full Δ)": "#444444", "head r=64": "#2a6fdb", "tail r=64": "#d9480f", "random direction, same norm": "#999999"}
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4))
for ax, (m, b, title) in zip(axes, [("psnr", "all", "PSNR (all frames) ↑"), ("psnr", "h25p", "PSNR, frames 25+ ↑"),
                                     ("lpips", "all", "LPIPS (all frames) ↓")]):
    base = np.mean(list(ep_vals(BASE, m, b).values())) if BASE in eps else None
    for f, ts in fams.items():
        pts = sorted([(rows[t]["alpha"], res[t][f"{m}_{b}"]) for t in ts if res.get(t, {}).get(f"{m}_{b}")])
        xs = [0.0] + [p[0] for p in pts]
        ys = [0.0] + [p[1]["d"] for p in pts]
        lo = [0.0] + [p[1]["lo"] for p in pts]
        hi = [0.0] + [p[1]["hi"] for p in pts]
        o = np.argsort(xs)
        xs, ys, lo, hi = (np.array(v)[o] for v in (xs, ys, lo, hi))
        ax.plot(xs, ys, "o-", color=COL.get(f, "#2b8a3e"), label=f, lw=1.6, ms=4, ls="--" if f.startswith("tail") else "-")
        ax.fill_between(xs, lo, hi, color=COL.get(f, "#2b8a3e"), alpha=.12, lw=0)
    for t in eps:
        r = rows[t]
        if r["mode"] == "proj" and res.get(t, {}).get(f"{m}_{b}"):
            ax.scatter([0], [res[t][f"{m}_{b}"]["d"]], marker="s", color="#2b8a3e", zorder=5, label=f"proj r={r['rank']}")
    ax.axhline(0, color="#999", lw=.8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("α  (0 = θ1; <0 toward θ0)")
    ax.grid(alpha=.3)
axes[0].set_ylabel("difference vs θ1")
axes[-1].legend(fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(d, "wm_alpha_curves.png"), dpi=160)
fig.savefig(os.path.join(d, "wm_alpha_curves.pdf"))

# per-frame PSNR curves for a few configs
fig, ax = plt.subplots(figsize=(5.6, 3.4))
pick = [t for t in ORDER if rows[t]["mode"] == "none"] + [t for t in ORDER if rows[t]["mode"] != "none"][:0]
best = sorted([t for t in res if t != BASE and res[t].get("psnr_all")], key=lambda t: -res[t]["psnr_all"]["d"])[:2]
worst = sorted([t for t in res if t != BASE and res[t].get("psnr_all")], key=lambda t: res[t]["psnr_all"]["d"])[:1]
for t in pick + best + worst:
    L = max(len(e["psnr"]) for e in eps[t].values())
    curve = [np.mean([e["psnr"][i] for e in eps[t].values() if len(e["psnr"]) > i]) for i in range(L)]
    cnt = [sum(len(e["psnr"]) > i for e in eps[t].values()) for i in range(L)]
    L2 = max(i for i in range(L) if cnt[i] >= 20) + 1
    ax.plot(range(1, L2 + 1), curve[:L2], label=label(t), lw=1.4)
for x in (12.5, 24.5):
    ax.axvline(x, color="#bbb", lw=.7, ls=":")
ax.set_xlabel("predicted frame (12 actions per chunk)")
ax.set_ylabel("PSNR (dB)")
ax.grid(alpha=.3)
ax.legend(fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(d, "wm_psnr_by_frame.png"), dpi=160)
fig.savefig(os.path.join(d, "wm_psnr_by_frame.pdf"))
print("figures written")
