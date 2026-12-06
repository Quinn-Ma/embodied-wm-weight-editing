"""Dose-response figure: change in rollout PSNR vs the size of the edit, ||theta_edit - theta1|| / ||theta1||.
Usage: python fig_dose.py <results/wm/GRID> <edit_norms.json> <out_prefix>"""
import json, os, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d, nf, outp = sys.argv[1:4]
N = json.load(open(nf))
rows = {json.loads(l)["tag"]: json.loads(l) for l in open(os.path.join(d, "summary.jsonl"))}
P = json.load(open(os.path.join(d, "paired.json")))
G = {"adaln_modulation": "adaln", ".cross_attn.": "xattn", ".self_attn.": "sattn", ".mlp.layer": "mlp"}
T1 = math.sqrt(N["all"]["theta1"])


def size(r):
    if r.get("alpha_map"):
        tot = sum(float(x.rsplit(":", 1)[1]) ** 2 * N[G[x.rsplit(":", 1)[0]]]["delta"] for x in r["alpha_map"].split(","))
        return math.sqrt(tot) / T1
    m, a = r["mode"], abs(r.get("alpha", 0) or 0)
    gs = [G[o] for o in r.get("only", "").split(",") if o] or ["all"]
    n = {k: sum(N[g].get(k, 0) for g in gs) for k in N["all"]}
    if m in ("expo", "rand"):
        return a * math.sqrt(n["delta"]) / T1
    rk = str(r.get("rank", "64"))
    if m == "head":
        return a * math.sqrt(n[f"head_{rk}"] + n.get("delta_1d", 0)) / T1
    if m == "tail":
        return a * math.sqrt(n[f"tail_{rk}"] + n.get("delta_1d", 0)) / T1
    if m == "proj":
        return math.sqrt(n[f"tail_{rk}"]) / T1
    return 0.0


def fam(r):
    m = r["mode"]
    if r.get("only") or r.get("alpha_map"):
        return "one module (ExPO/WiSE-FT)"
    if m == "expo":
        return "ExPO / WiSE-FT"
    if m in ("head", "tail", "proj"):
        return "SpEx " + m
    if m == "rand":
        return "random direction"
    return None


STY = {"ExPO / WiSE-FT": ("#333333", "o"), "SpEx head": ("#2a6fdb", "^"), "SpEx tail": ("#d9480f", "v"),
       "SpEx proj": ("#2b8a3e", "s"), "random direction": ("#999999", "x"), "one module (ExPO/WiSE-FT)": ("#ae3ec9", "D")}
pts = []
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, key, title in [(axes[0], "psnr_all", "PSNR, all predicted frames"), (axes[1], "psnr_h25p", "PSNR, frames 25+")]:
    seen = set()
    for t, r in rows.items():
        f = fam(r)
        if f is None or t not in P or not P[t].get(key):
            continue
        x = size(r); p = P[t][key]
        c, mk = STY[f]
        neg = (r.get("alpha", 1) or 1) < 0 or r["mode"] == "proj"
        ax.errorbar(x, p["d"], yerr=[[p["d"] - p["lo"]], [p["hi"] - p["d"]]], fmt=mk, color=c, ms=5.5,
                    mfc="white" if neg else c, elinewidth=.8, capsize=2, label=f if f not in seen else None)
        seen.add(f)
        if key == "psnr_all":
            pts.append(dict(tag=t, family=f, rel_edit=x, d=p["d"], lo=p["lo"], hi=p["hi"]))
    ax.axhline(0, color="#aaa", lw=.8)
    ax.set_xscale("log")
    ax.set_xlabel("relative edit size  ‖θ − θ1‖ / ‖θ1‖")
    ax.set_title(title, fontsize=10); ax.grid(alpha=.3)
axes[0].set_ylabel("ΔPSNR vs θ1 (dB), 95% CI")
axes[1].legend(fontsize=7, frameon=False, loc="lower left")
fig.text(0.5, -0.02, "open markers: toward θ0 (α<0, proj); filled: away from θ0", ha="center", fontsize=7.5)
fig.tight_layout()
fig.savefig(outp + ".png", dpi=170, bbox_inches="tight"); fig.savefig(outp + ".pdf", bbox_inches="tight")
json.dump(pts, open(outp + ".json", "w"), indent=1)
for p in sorted(pts, key=lambda p: p["rel_edit"]):
    print(f"{p['tag']:28s} {p['family']:28s} size={p['rel_edit']:.4f} dPSNR={p['d']:+.3f} [{p['lo']:+.3f},{p['hi']:+.3f}]")
