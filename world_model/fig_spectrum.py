"""Figure: cumulative spectral energy of the update Delta per weight matrix.
World model (Cosmos-Predict2.5-2B parent -> robot/action-cond) vs LLM probe (OLMo-2-1B SFT->DPO, DPO->RLVR).
Also writes a LaTeX table of update statistics.
Usage: python fig_spectrum.py <wm_spectrum.json> <llm_sft2dpo.json> <llm_dpo2rl.json> <outdir>"""
import json, os, sys, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

wm_p, l1_p, l2_p, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
wm = json.load(open(wm_p))
sp = wm["spectra"]


def kind(k):
    if "action_embedder" in k:
        return "action embedder"
    if re.search(r"adaln|adaLN|modulation", k):
        return "adaLN modulation"
    if "cross_attn" in k:
        return "cross-attention"
    if "self_attn" in k:
        return "self-attention"
    if re.search(r"mlp|ffn", k):
        return "MLP"
    return "other"


K = 512
curves, kinds, drel = [], [], []
for k, v in sp.items():
    s = np.array(v["sv"], dtype=float)
    e = np.cumsum(s ** 2) / v["fro2"]
    if len(e) < K:
        e = np.concatenate([e, np.ones(K - len(e)) * e[-1]])
    curves.append(e[:K]); kinds.append(kind(k)); drel.append(v["drel"])
curves = np.array(curves)
ks = np.arange(1, K + 1)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), gridspec_kw={"width_ratios": [1.3, 1]})
ax = axes[0]
med = np.median(curves, 0); q1, q3 = np.percentile(curves, [25, 75], 0)
ax.plot(ks, med, color="#2a6fdb", lw=2, label=f"world model, all {len(curves)} matrices (median, IQR)")
ax.fill_between(ks, q1, q3, color="#2a6fdb", alpha=.18, lw=0)
for kd, c in [("self-attention", "#7fb2f0"), ("cross-attention", "#15aabf"), ("MLP", "#1b4f9c"), ("adaLN modulation", "#ae3ec9")]:
    m = [i for i, x in enumerate(kinds) if x == kd]
    if m:
        ax.plot(ks, np.median(curves[m], 0), color=c, lw=1.1, ls="--", label=f"  {kd} ({len(m)})")
for p, lab, c in [(l1_p, "LLM SFT→DPO (median)", "#d9480f"), (l2_p, "LLM DPO→RLVR (median)", "#f59f00")]:
    L = json.load(open(p))
    pts = [(kk, np.median([r[f"e{kk}"] for r in L if f"e{kk}" in r])) for kk in (1, 4, 16, 64, 256)]
    ax.plot([a for a, b in pts], [b for a, b in pts], "o-", color=c, lw=1.4, ms=4, label=lab)
ax.set_xscale("log"); ax.set_xlabel("rank k"); ax.set_ylabel("energy in top-k directions of Δ")
ax.set_ylim(0, 1.0); ax.grid(alpha=.3)
handles, labels = ax.get_legend_handles_labels()
ax.set_title("Spectral concentration of the update", fontsize=10)

ax = axes[1]
L1 = json.load(open(l1_p)); L2 = json.load(open(l2_p))
KD = ["self-attention", "cross-attention", "MLP", "adaLN modulation"]
data = [np.array([x for x, kd in zip(drel, kinds) if kd == k]) for k in KD] + [np.array([r["delta_rel"] for r in L1]), np.array([r["delta_rel"] for r in L2])]
ax.boxplot(data, vert=True, showfliers=False, widths=.5)
ax.set_xticks(range(1, 7), ["WM\nself-attn", "WM\ncross-attn", "WM\nMLP", "WM\nadaLN", "LLM\nSFT→DPO", "LLM\nDPO→RLVR"], fontsize=7.5)
ax.set_yscale("log"); ax.set_ylabel("‖Δ‖ / ‖θ1‖ per matrix"); ax.grid(alpha=.3, axis="y")
ax.set_title("Size of the update", fontsize=10)
fig.tight_layout(rect=(0, 0.17, 1, 1))
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.2, frameon=False)
fig.savefig(f"{out}/spectrum.png", dpi=170); fig.savefig(f"{out}/spectrum.pdf")


def med(L, key):
    return float(np.median([r[key] for r in L if key in r]))


bykind = {k: dict(n=int(sum(kd == k for kd in kinds)), e1=float(np.median(curves[[i for i, kd in enumerate(kinds) if kd == k], 0])),
                  e16=float(np.median(curves[[i for i, kd in enumerate(kinds) if kd == k], 15])),
                  e64=float(np.median(curves[[i for i, kd in enumerate(kinds) if kd == k], 63])),
                  drel=float(np.median([x for x, kd in zip(drel, kinds) if kd == k]))) for k in KD}
stats = {"wm_by_kind": bykind, "wm": dict(global_drel=wm["global_drel"], zero=wm["zero_frac"], e1=float(np.median(curves[:, 0])),
                    e16=float(np.median(curves[:, 15])), e64=float(np.median(curves[:, 63])),
                    e256=float(np.median(curves[:, 255])), n=len(curves), drel_med=float(np.median(drel))),
         "sft2dpo": dict(drel_med=med(L1, "delta_rel"), e1=med(L1, "e1"), e16=med(L1, "e16"), e64=med(L1, "e64"), e256=med(L1, "e256"), n=len(L1)),
         "dpo2rl": dict(drel_med=med(L2, "delta_rel"), e1=med(L2, "e1"), e16=med(L2, "e16"), e64=med(L2, "e64"), e256=med(L2, "e256"), n=len(L2))}
json.dump(stats, open(f"{out}/spectrum_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
