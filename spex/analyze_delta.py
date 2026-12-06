"""Spectrum of delta = theta1 - theta0 per weight matrix: energy captured by top-k singular values."""
import sys, json, torch, re
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from edit_weights import load_sd

t0, t1, out = sys.argv[1], sys.argv[2], sys.argv[3]
_, a = load_sd(t0)
_, b = load_sd(t1)
KS = [1, 4, 16, 64, 256]
rows = []
for k in b:
    if b[k].ndim != 2 or min(b[k].shape) < 2:
        continue
    D = (b[k].float() - a[k].float()).cuda()
    S = torch.linalg.svdvals(D).cpu()
    e = torch.cumsum(S.double() ** 2, 0) / (S.double() ** 2).sum()
    m = re.search(r"layers\.(\d+)\.(.+)\.weight", k)
    rows.append({"name": k, "layer": int(m.group(1)) if m else -1,
                 "kind": m.group(2) if m else k,
                 "delta_rel": float(D.norm() / b[k].float().norm()),
                 "stable_rank": float((S ** 2).sum() / S[0] ** 2),
                 **{f"e{kk}": float(e[min(kk, len(e)) - 1]) for kk in KS},
                 "r50": int(torch.searchsorted(e, torch.tensor(0.5, dtype=e.dtype)).item()) + 1,
                 "r90": int(torch.searchsorted(e, torch.tensor(0.9, dtype=e.dtype)).item()) + 1,
                 "full_rank": int(len(S))})
json.dump(rows, open(out, "w"), indent=0)
import statistics as st
print(f"{t0} -> {t1}: {len(rows)} matrices")
for key in ["delta_rel", "stable_rank", "e1", "e4", "e16", "e64", "e256", "r50", "r90"]:
    v = [r[key] for r in rows]
    print(f"  {key:12s} median={st.median(v):.4f} min={min(v):.4f} max={max(v):.4f}")
kinds = sorted(set(r["kind"] for r in rows))
for kd in kinds:
    v = [r for r in rows if r["kind"] == kd]
    print(f"  {kd:28s} n={len(v):3d} e1={st.median([r['e1'] for r in v]):.3f} e16={st.median([r['e16'] for r in v]):.3f} r50={st.median([r['r50'] for r in v]):.0f} r90={st.median([r['r90'] for r in v]):.0f} drel={st.median([r['delta_rel'] for r in v]):.4f}")
