"""Compose site/content.json (page text + result tables built from results/wm/*/paired.json)."""
import json, os


def amap_label(s):
    short = {"adaln_modulation": "adaLN", ".cross_attn.": "cross-attn", ".self_attn.": "self-attn", ".mlp.layer": "MLP"}
    parts = [x.rsplit(":", 1) for x in s.split(",") if x]
    return ", ".join("%s %+g" % (short.get(k, k), float(v)) for k, v in parts)

S = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(S)
TXT = json.load(open(os.path.join(S, "text.json"), encoding="utf-8"))
MOD = {"adaln_modulation": " [adaLN only]", ".cross_attn.": " [cross-attn only]", ".self_attn.": " [self-attn only]",
       ".mlp.layer": " [MLP only]", ".cross_attn.,.self_attn.,.mlp.layer": " [all but adaLN]"}


def label(r, base):
    m, a = r["mode"], r.get("alpha")
    if r.get("alpha_map"):
        return "per-module step (" + amap_label(r["alpha_map"]) + ")"
    if m == "none":
        if r["tag"] == "ac_true":
            return "θ<sub>1</sub>, true actions"
        return "θ<sub>1</sub> (released action-cond)" if r["tag"] == base else "θ<sub>1</sub> re-run (noise floor)"
    if m == "expo":
        return ("WiSE-FT" if a < 0 else "ExPO") + f" α = {a:+g}" + MOD.get(r.get("only", ""), "")
    if m == "rand":
        return f"random direction, size of α = {a:g}"
    if m == "proj":
        return f"SpEx proj r = {r['rank']} (θ<sub>0</sub> + rank-r part of Δ)"
    return f"SpEx {m} r = {r['rank']}, α = {a:+g}"


def rows_html(grid, tags, base="ac", base_label=None):
    G = os.path.join(R, "results", "wm", grid)
    P = json.load(open(os.path.join(G, "paired.json"), encoding="utf-8"))
    rows = {json.loads(l)["tag"]: json.loads(l) for l in open(os.path.join(G, "summary.jsonl"), encoding="utf-8")}
    sc = json.load(open(os.path.join(G, f"{base}.wm_scores.json"), encoding="utf-8"))["summary"]
    out = ['<div class="tablewrap"><table class="res"><thead><tr><th>Model</th><th>PSNR ↑</th><th>SSIM ↑</th>'
           '<th>LPIPS ↓</th><th>PSNR, frames 1–12</th><th>PSNR, frames 25+</th></tr></thead><tbody>',
           f'<tr class="base"><td>{base_label or label(rows[base], base)}</td><td>{sc["psnr"]:.2f}</td><td>{sc["ssim"]:.3f}</td>'
           f'<td>{sc["lpips"]:.3f}</td><td>{sc["psnr_h1_12"]:.2f}</td><td>{sc["psnr_h25p"]:.2f}</td></tr>']
    for t in tags:
        if t not in P or t not in rows:
            continue
        cells = []
        for k, fmt, better in [("psnr_all", "{:+.2f}", 1), ("ssim_all", "{:+.3f}", 1), ("lpips_all", "{:+.3f}", -1),
                               ("psnr_h1_12", "{:+.2f}", 1), ("psnr_h25p", "{:+.2f}", 1)]:
            p = P[t].get(k)
            if not p:
                cells.append("–"); continue
            sig = p["lo"] > 0 or p["hi"] < 0
            cls = ("pos" if p["d"] * better > 0 else "neg") if sig else ""
            cells.append(f'<span class="{cls}">{fmt.format(p["d"])}</span>')
        out.append(f"<tr><td>{label(rows[t], base)}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


body = open(os.path.join(S, "body.html"), encoding="utf-8").read()
for key, val in TXT.get("text", {}).items():
    body = body.replace(key, val)
for key, spec in TXT.get("tables", {}).items():
    body = body.replace("{{" + key + "}}", rows_html(spec["grid"], spec["tags"], spec.get("base", "ac"), spec.get("base_label")))
content = dict(TXT["meta"], body=body, copy=TXT.get("copy", []))
json.dump(content, open(os.path.join(S, "content.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
left = [k for k in ("__NCONF__", "__MODTEXT__", "__CONTROLS__", "__MEANING__", "{{") if k in body]
print("content.json written", "| unfilled:", left)
