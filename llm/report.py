"""Summarize a grid: table with paired-bootstrap 95% CI of the difference vs theta1, plus alpha curves.
Usage: python report.py <results/GRIDNAME>"""
import json, os, sys
import numpy as np

d = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(d, "summary.jsonl"))]
items = {r["tag"]: json.load(open(os.path.join(d, f"{r['tag']}.scores.json")))["items"] for r in rows
         if os.path.exists(os.path.join(d, f"{r['tag']}.scores.json"))}
M = [("gsm8k", "gsm8k"), ("math500", "math500"), ("ifeval_ps", "ifeval_prompt_strict"), ("ifeval_il", "ifeval_inst_loose")]
rng = np.random.default_rng(0)


def diff_ci(a, b, B=2000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    dlt = a - b
    idx = rng.integers(0, len(dlt), (B, len(dlt)))
    bs = dlt[idx].mean(1)
    return dlt.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100


base = items.get("theta1")
lines = ["| config | mode | α | r | GSM8K | MATH500 | IFEval p-strict | IFEval i-loose | mean Δ vs θ₁ |",
         "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    t = r["tag"]
    cells = []
    deltas = []
    for ik, mk in M:
        v = r.get(mk)
        if v is None:
            cells.append("–"); continue
        s = f"{v*100:.1f}"
        if base is not None and t != "theta1" and ik in items.get(t, {}):
            m, lo, hi = diff_ci(items[t][ik], base[ik])
            deltas.append(m)
            star = "*" if (lo > 0 or hi < 0) else ""
            s += f" ({m:+.1f}{star})"
        cells.append(s)
    md = f"{np.mean(deltas):+.2f}" if deltas else ""
    lines.append(f"| {t} | {r['mode']} | {r.get('alpha','')} | {r.get('rank','') if r['mode'] in ('head','tail','proj') else ''} | "
                 + " | ".join(cells) + f" | {md} |")
txt = "\n".join(lines)
txt += "\n\n括号内为相对 θ₁ 的差（百分点），* 表示配对 bootstrap 95% CI 不含 0。"
open(os.path.join(d, "table.md"), "w", encoding="utf-8").write(txt)
print(txt)

# alpha curves
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    b0 = next((r for r in rows if r["tag"] == "theta1"), None)
    fams = {}
    for r in rows:
        if r["mode"] == "expo":
            fams.setdefault("ExPO (full Δ)", []).append(r)
        elif r["mode"] in ("head", "tail"):
            fams.setdefault(f"{r['mode']} r={r['rank']}", []).append(r)
    colors = {"ExPO (full Δ)": "#444444"}
    palette = ["#2a6fdb", "#7fb2f0", "#d9480f", "#f59f00", "#2b8a3e", "#ae3ec9"]
    for i, k in enumerate(sorted(f for f in fams if f not in colors)):
        colors[k] = palette[i % len(palette)]
    for ax, (ik, mk), title in zip(axes, M[:3], ["GSM8K", "MATH500", "IFEval prompt-strict"]):
        for f, rs in fams.items():
            pts = sorted([(0.0, b0[mk])] + [(r["alpha"], r[mk]) for r in rs]) if b0 else sorted((r["alpha"], r[mk]) for r in rs)
            ax.plot([p[0] for p in pts], [p[1] * 100 for p in pts], "o-", label=f, color=colors[f],
                    ls="--" if f.startswith("tail") else "-", lw=1.6, ms=4)
        ax.set_title(title); ax.set_xlabel("α"); ax.grid(alpha=.3)
    axes[0].set_ylabel("accuracy (%)")
    axes[-1].legend(fontsize=8, frameon=False)
    fig.suptitle(os.path.basename(d.rstrip("/")))
    fig.tight_layout()
    fig.savefig(os.path.join(d, "alpha_curves.png"), dpi=150)
except Exception as e:
    print("plot failed:", e)
