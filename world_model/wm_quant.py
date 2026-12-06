"""bf16 quantization of the world-model update: |delta| in units of the bf16 ulp of theta0 (matrices only)."""
import sys, json, torch
t0, t1, out = sys.argv[1:4]
a = torch.load(t0, map_location="cpu", weights_only=True); b = torch.load(t1, map_location="cpu", weights_only=True)
cnt = {"0": 0, "1": 0, "2": 0, "3-4": 0, ">=5": 0}; e_by = {k: 0.0 for k in cnt}; tot = 0
for k in b:
    if k not in a or a[k].shape != b[k].shape or b[k].ndim < 2 or not b[k].is_floating_point():
        continue
    w0 = a[k].float(); d = b[k].float() - w0
    ulp = torch.pow(2.0, torch.floor(torch.log2(w0.abs().clamp_min(1e-30))) - 7)
    u = (d.abs() / ulp).round()
    masks = {"0": u == 0, "1": u == 1, "2": u == 2, "3-4": (u >= 3) & (u <= 4), ">=5": u >= 5}
    tot += d.numel()
    for kk, m in masks.items():
        cnt[kk] += int(m.sum()); e_by[kk] += float((d[m].double() ** 2).sum())
E = sum(e_by.values())
res = {kk: {"elem_frac": cnt[kk] / tot, "energy_frac": e_by[kk] / E} for kk in cnt}
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res))
