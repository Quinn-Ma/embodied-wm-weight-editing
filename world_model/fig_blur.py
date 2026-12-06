"""PSNR gain vs loss of sharpness: weight edits against Gaussian blur of theta1's own output.
Usage: python fig_blur.py <results_wm> <out_prefix>"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, outp = sys.argv[1], sys.argv[2]


def sharp_rel(S, key, ids):
    return np.mean([(np.mean(S[key][k]) - np.mean(S["ac"][k])) / np.mean(S["ac"][k]) for k in ids]) * 100


fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, metric, ylab in [(axes[0], "psnr", "ΔPSNR vs θ1 (dB)"), (axes[1], "lpips", "ΔLPIPS vs θ1 (lower is better)")]:
    for test, S_f, B_f, P_d, edits, mk in [
        ("200 episodes", "sharp/test2.json", "sharp/blur_test2.json", "wm_test2",
         {"pm": ("pm_adaln-0.05_mlp0.05", "per-module (adaLN −0.05, MLP +0.05)"),
          "ada005": ("expo_adaln_a-0.05", "adaLN −0.05"), "mlp005": ("expo_mlp_a0.05", "MLP +0.05")}, "o"),
        ("70 episodes", "sharp/test70.json", "sharp/blur_eval100.json", "wm_test",
         {"pm": ("pm_adaln-0.05_mlp0.05", None), "ada005": ("expo_adaln_a-0.05", None), "mlp005": ("expo_mlp_a0.05", None),
          "expo002": ("expo_a0.02", "ExPO +0.02"), "wise002": ("expo_a-0.02", "WiSE-FT −0.02"),
          "mlp01": ("expo_mlp_a0.1", "MLP +0.1"), "xattn01": ("expo_xattn_a-0.1", "cross-attn −0.1")}, "s")]:
        S = json.load(open(os.path.join(R, S_f))); B = json.load(open(os.path.join(R, B_f)))
        P = json.load(open(os.path.join(R, P_d, "paired.json"), encoding="utf-8"))
        ids = sorted(S["ac"])
        base = B["0.0"]
        sig = sorted([s for s in B if float(s) <= 0.5], key=float)
        xs = [np.mean([(np.mean(B[s][k]["sharp"]) - np.mean(base[k]["sharp"])) / np.mean(base[k]["sharp"]) for k in ids]) * 100 for s in sig]
        ys = [np.mean([np.mean(B[s][k][metric]) - np.mean(base[k][metric]) for k in ids]) for s in sig]
        ax.plot(xs, ys, "-" if mk == "o" else ":", color="#888", lw=1.4, zorder=1,
                label=f"blur θ1's output ({test})")
        for key, (tag, lab) in edits.items():
            if key not in S or tag not in P:
                continue
            p = P[tag][f"{metric}_all"]
            x = sharp_rel(S, key, ids)
            c = {"pm": "#c2255c", "ada005": "#2a6fdb", "mlp005": "#2b8a3e", "expo002": "#222222", "wise002": "#e8590c",
                 "mlp01": "#82c91e", "xattn01": "#9c36b5"}.get(key, "#555")
            ax.errorbar(x, p["d"], yerr=[[p["d"] - p["lo"]], [p["hi"] - p["d"]]], fmt=mk, color=c, ms=6,
                        mfc=c if mk == "o" else "white", capsize=2, elinewidth=.8, zorder=3,
                        label=(lab + f" ({test})") if lab else None)
    ax.axhline(0, color="#bbb", lw=.8); ax.axvline(0, color="#bbb", lw=.8)
    ax.set_xlabel("Δ sharpness of predicted frames vs θ1 (%)"); ax.set_ylabel(ylab); ax.grid(alpha=.3)
    ax.set_xlim(1.5, -7.0)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7.5, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.16))
fig.tight_layout()
fig.savefig(outp + ".png", dpi=170, bbox_inches="tight"); fig.savefig(outp + ".pdf", bbox_inches="tight")
print("written", outp)
