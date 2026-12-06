"""Effective curvature of rollout PSNR along each edit: kappa = -dPSNR / s^2, s = ||theta - theta1|| / ||theta1||.
Near a local optimum the loss is quadratic in the step, so kappa compares directions of different size.
Usage: python curv_table.py <results/wm/wm_screen> <dose.json> <out.tex> [max_size]"""
import json, os, sys


def amap_label(s):
    short = {"adaln_modulation": "adaLN", ".cross_attn.": "cross-attn", ".self_attn.": "self-attn", ".mlp.layer": "MLP"}
    parts = [x.rsplit(":", 1) for x in s.split(",") if x]
    return ", ".join("%s %+g" % (short.get(k, k), float(v)) for k, v in parts)

d, dose, out = sys.argv[1:4]
SMAX = float(sys.argv[4]) if len(sys.argv) > 4 else 0.045
rows = {json.loads(l)["tag"]: json.loads(l) for l in open(os.path.join(d, "summary.jsonl"), encoding="utf-8")}
MOD = {"adaln_modulation": "adaLN", ".cross_attn.": "cross-attn", ".self_attn.": "self-attn", ".mlp.layer": "MLP",
       ".cross_attn.,.self_attn.,.mlp.layer": "all but adaLN"}


def label(t):
    r = rows[t]
    m, a = r["mode"], r.get("alpha")
    if r.get("alpha_map"):
        return "per-module", amap_label(r["alpha_map"]), None
    if m == "expo":
        where = MOD.get(r.get("only", ""), "all matrices")
        return ("WiSE-FT" if a < 0 else "ExPO"), where, a
    if m == "rand":
        return "random dir.", "all matrices", a
    if m == "proj":
        return "proj", f"$r{{=}}{r['rank']}$", None
    return f"SpEx {m}", f"$r{{=}}{r['rank']}$", a


pts = [p for p in json.load(open(dose)) if p["rel_edit"] <= SMAX and p["rel_edit"] > 0]
for p in pts:
    s2 = p["rel_edit"] ** 2
    p["k"], p["klo"], p["khi"] = -p["d"] / s2, -p["hi"] / s2, -p["lo"] / s2
pts.sort(key=lambda p: -p["k"])
L = [r"\begin{tabular}{llrrrr}", r"\toprule",
     r"Edit & Where & $\alpha$ & $s\ (\times10^{-2})$ & $\Delta$PSNR (dB) & $\kappa=-\Delta/s^2\ (\times10^{3})$ \\", r"\midrule"]
for p in pts:
    e, w, a = label(p["tag"])
    sig = p["lo"] > 0 or p["hi"] < 0
    dd = f"{p['d']:+.2f}"
    dd = (r"\textit{" + dd + "}") if sig else dd
    L.append(f"{e} & {w} & {'' if a is None else f'{a:+g}'} & {100 * p['rel_edit']:.2f} & {dd} "
             f"& {p['k'] / 1e3:.2f} [{p['klo'] / 1e3:.2f}, {p['khi'] / 1e3:.2f}] \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
for p in pts:
    print(f"{p['tag']:28s} s={p['rel_edit']:.4f} d={p['d']:+.3f} kappa={p['k']:8.0f} [{p['klo']:.0f},{p['khi']:.0f}]")
