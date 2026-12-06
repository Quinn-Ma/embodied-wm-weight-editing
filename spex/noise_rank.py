"""Data-free rank selection for delta: how many singular values of delta stand above the noise floor?
  r_gd : Gavish-Donoho optimal hard threshold with unknown noise (omega(beta) * median singular value)
  r_mp : count of singular values above the analytic bf16 rounding-noise edge sigma*(sqrt(m)+sqrt(n)),
         sigma^2 = mean(ulp^2)/6 (difference of two independent roundings).
Also reports the fraction of delta energy above each threshold. CPU only."""
import sys, json, re, math, torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from edit_weights import load_sd

t0, t1, out = sys.argv[1], sys.argv[2], sys.argv[3]
_, a = load_sd(t0)
_, b = load_sd(t1)


def omega(beta):
    return 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43


rows = []
for k in b:
    if b[k].ndim != 2 or min(b[k].shape) < 2:
        continue
    w0 = a[k].float(); D = b[k].float() - w0
    m, n = D.shape
    S = torch.linalg.svdvals(D.double())
    beta = min(m, n) / max(m, n)
    tau_gd = omega(beta) * float(S.median())
    ulp = torch.pow(2.0, torch.floor(torch.log2(w0.abs().clamp_min(1e-30))) - 7)
    sigma = math.sqrt(float((ulp.double() ** 2).mean()) / 6)
    tau_mp = sigma * (math.sqrt(m) + math.sqrt(n))
    E = float((S ** 2).sum())
    r_gd = int((S > tau_gd).sum()); r_mp = int((S > tau_mp).sum())
    rows.append({"name": k, "shape": [m, n], "r_gd": r_gd, "r_mp": r_mp,
                 "e_gd": float((S[:r_gd] ** 2).sum()) / E, "e_mp": float((S[:r_mp] ** 2).sum()) / E,
                 "s1_over_mp": float(S[0]) / tau_mp, "noise_energy_est": (sigma ** 2) * m * n / E})
    print(f"{k:50s} r_gd={r_gd:4d} e_gd={rows[-1]['e_gd']:.3f} r_mp={r_mp:4d} e_mp={rows[-1]['e_mp']:.3f} "
          f"s1/edge={rows[-1]['s1_over_mp']:.2f} noiseE~{rows[-1]['noise_energy_est']:.2f}", flush=True)
json.dump(rows, open(out, "w"), indent=0)
import statistics as st
for key in ["r_gd", "e_gd", "r_mp", "e_mp", "noise_energy_est"]:
    v = [r[key] for r in rows]
    print(f"SUMMARY {key:18s} median={st.median(v):.3f} min={min(v):.3f} max={max(v):.3f}")
