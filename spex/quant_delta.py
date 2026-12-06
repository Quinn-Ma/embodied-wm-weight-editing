"""How quantized is delta = theta1 - theta0 when both checkpoints are stored in bf16?
Counts |delta| in units of the bf16 ulp of theta0 (per element), CPU only."""
import sys, torch, json
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from edit_weights import load_sd

t0, t1 = sys.argv[1], sys.argv[2]
_, a = load_sd(t0)
_, b = load_sd(t1)
dts = {str(v.dtype) for v in b.values()}
tot = 0
cnt = {"0": 0, "1": 0, "2": 0, "3-4": 0, ">=5": 0}
e_by = {k: 0.0 for k in cnt}
for k in b:
    if b[k].ndim != 2 or "embed" in k:
        continue
    w0 = a[k].float(); d = b[k].float() - w0
    ex = torch.floor(torch.log2(w0.abs().clamp_min(1e-30)))
    ulp = torch.pow(2.0, ex - 7)
    u = (d.abs() / ulp).round()
    masks = {"0": u == 0, "1": u == 1, "2": u == 2, "3-4": (u >= 3) & (u <= 4), ">=5": u >= 5}
    tot += d.numel()
    for kk, m in masks.items():
        cnt[kk] += int(m.sum())
        e_by[kk] += float((d[m] ** 2).sum())
E = sum(e_by.values())
print(f"{t0} -> {t1}  dtypes={dts}  elements={tot}")
for kk in cnt:
    print(f"  |delta|={kk:>4s} ulp : {cnt[kk]/tot*100:6.2f}% of elements, {e_by[kk]/E*100:6.2f}% of delta energy")
