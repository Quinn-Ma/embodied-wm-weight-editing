"""LaTeX table for an LLM grid: accuracy (%) and paired-bootstrap difference vs theta1 (bold/italic = 95% CI excludes 0).
Usage: python llm_tex.py <results/GRID> <out.tex>"""
import json, os, sys
import numpy as np

d, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(os.path.join(d, "summary.jsonl"))]
items = {r["tag"]: json.load(open(os.path.join(d, f"{r['tag']}.scores.json")))["items"] for r in rows
         if os.path.exists(os.path.join(d, f"{r['tag']}.scores.json"))}
M = [("gsm8k", "gsm8k"), ("math500", "math500"), ("ifeval_ps", "ifeval_prompt_strict"), ("ifeval_il", "ifeval_inst_loose")]
rng = np.random.default_rng(0)
base = items.get("theta1")


def ci(a, b, B=4000):
    dl = np.asarray(a, float) - np.asarray(b, float)
    bs = dl[rng.integers(0, len(dl), (B, len(dl)))].mean(1)
    return dl.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100


def lab(r):
    m, t = r["mode"], r["tag"]
    if t == "theta1":
        return "$\\theta_1$"
    if m == "none":
        return "$\\theta_0$ (parent)"
    if m == "expo":
        return f"ExPO $\\alpha{{=}}{r['alpha']}$"
    rk = {"gd": "\\textsc{gd}", "mp": "\\textsc{mp}"}.get(str(r["rank"]), str(r["rank"]))
    return f"\\textsc{{{m}}} $r{{=}}${rk} $\\alpha{{=}}{r['alpha']}$"


def key(r):
    o = {"none": 0, "expo": 1, "head": 2, "tail": 3, "proj": 4}[r["mode"]]
    return (0 if r["tag"] == "theta1" else 1, o, str(r.get("rank")), r.get("alpha", 0))


L = ["\\begin{tabular}{lccccc}", "\\toprule", "Config & GSM8K & MATH500 & IFEval p-strict & IFEval i-loose & mean $\\Delta$ \\\\", "\\midrule"]
for r in sorted(rows, key=key):
    t = r["tag"]
    cells, ds = [], []
    for ik, mk in M:
        v = r.get(mk)
        if v is None:
            cells.append("--"); continue
        s = f"{v*100:.1f}"
        if base is not None and t != "theta1" and ik in items.get(t, {}):
            m, lo, hi = ci(items[t][ik], base[ik]); ds.append(m)
            dd = f"{m:+.1f}"
            if lo > 0:
                dd = "\\textbf{" + dd + "}"
            elif hi < 0:
                dd = "\\textit{" + dd + "}"
            s += f" ({dd})"
        cells.append(s)
    L.append(lab(r) + " & " + " & ".join(cells) + (f" & {np.mean(ds):+.1f}" if ds else " & ") + " \\\\")
    if t == "theta1":
        L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
