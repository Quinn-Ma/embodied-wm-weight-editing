"""Training-free weight editing: ExPO and Spectral Extrapolation (SpEx).

theta0 = earlier checkpoint (e.g. SFT), theta1 = later checkpoint (e.g. DPO).
delta  = theta1 - theta0

  expo        : theta1 + alpha * delta                       (Zheng et al., ExPO)
  head        : theta1 + alpha * P_r(delta)                  (extrapolate only the top-r singular directions)
  tail        : theta1 + alpha * (delta - P_r(delta))        (control: extrapolate only the residual)
  proj        : theta0 + P_r(delta)                          (no extrapolation, keep only the head; alpha ignored)

P_r is applied per 2-D weight matrix. 1-D params (norms, biases) get the plain ExPO update
(alpha * delta) in every mode except 'proj' (where they are set to theta1), so the only
difference between modes is the spectral filter on matrices.

rank spec: an int r (fixed rank per matrix) or 'e0.5' (smallest r whose singular values hold
50% of the squared Frobenius energy of delta, per matrix).
"""
import argparse, json, os, shutil, time, glob
import torch
from safetensors.torch import load_file, save_file
from huggingface_hub import snapshot_download


def load_sd(repo):
    if os.path.isdir(repo):
        path = repo
    else:
        path = glob.glob(os.path.expanduser(f"~/hf/hub/models--{repo.replace('/', '--')}/snapshots/*"))[0]
    sd = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        sd.update(load_file(f))
    if not sd:
        for f in sorted(glob.glob(os.path.join(path, "pytorch_model*.bin"))):
            sd.update(torch.load(f, map_location="cpu", weights_only=True))
    return path, sd


def pick_rank(S, spec):
    if spec.startswith("e"):
        frac = float(spec[1:])
        S = S.cpu()
        e = torch.cumsum(S.double() ** 2, 0) / (S.double() ** 2).sum()
        return int(torch.searchsorted(e, torch.tensor(frac, dtype=e.dtype)).item()) + 1
    return min(int(spec), S.numel())


def omega(beta):
    # Gavish & Donoho (2014) optimal hard threshold coefficient, unknown noise level
    return 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43


def head_part(D, spec, dev, w0=None):
    Df = D.to(dev, torch.float32)
    U, S, Vh = torch.linalg.svd(Df, full_matrices=False)
    m, n = Df.shape
    if spec == "gd":
        tau = omega(min(m, n) / max(m, n)) * float(S.median())
        r = max(1, int((S > tau).sum()))
    elif spec.startswith("mp"):
        # analytic bf16 rounding-noise edge, optional multiplier e.g. mp2 = 2x the edge
        mult = float(spec[2:]) if len(spec) > 2 else 1.0
        w = w0.float()
        ulp = torch.pow(2.0, torch.floor(torch.log2(w.abs().clamp_min(1e-30))) - 7)
        sigma = float((ulp.double() ** 2).mean().sqrt()) / (6 ** 0.5)
        tau = mult * sigma * (m ** 0.5 + n ** 0.5)
        r = max(1, int((S > tau).sum()))
    else:
        r = pick_rank(S, spec)
    H = (U[:, :r] * S[:r]) @ Vh[:r]
    energy = float((S[:r] ** 2).sum() / (S ** 2).sum())
    return H, r, energy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta0", required=True)
    ap.add_argument("--theta1", required=True)
    ap.add_argument("--mode", choices=["expo", "head", "tail", "proj", "none"], required=True)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--rank", default="1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", default=None, help="write per-matrix rank/energy json here")
    ap.add_argument("--save_dtype", default="orig", choices=["orig", "float32"],
                    help="float32 keeps sub-ulp edits that bf16 re-rounding would erase")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = time.time()
    p1, sd1 = load_sd(a.theta1)
    out = {}
    stats = {}
    if a.mode == "none":
        out = sd1
    else:
        _, sd0 = load_sd(a.theta0)
        assert sd0.keys() == sd1.keys(), "checkpoints differ in keys"
        for k in sd1:
            w1 = sd1[k]
            dt = w1.dtype
            D = sd1[k].float() - sd0[k].float()
            if w1.ndim == 2 and min(w1.shape) > 1:
                if a.mode == "expo":
                    new = w1.float() + a.alpha * D
                else:
                    H, r, en = head_part(D, a.rank, dev, w0=sd0[k])
                    H = H.cpu()
                    stats[k] = {"r": r, "energy": en, "shape": list(w1.shape),
                                "delta_rel": float(D.norm() / (w1.float().norm() + 1e-12))}
                    if a.mode == "head":
                        new = w1.float() + a.alpha * H
                    elif a.mode == "tail":
                        new = w1.float() + a.alpha * (D - H)
                    elif a.mode == "proj":
                        new = sd0[k].float() + H
            else:
                new = w1.float() if a.mode == "proj" else w1.float() + a.alpha * D
            out[k] = new.to(torch.float32 if a.save_dtype == "float32" else dt).contiguous()
    os.makedirs(a.out, exist_ok=True)
    save_file(out, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    for f in os.listdir(p1):
        if f.endswith(".safetensors") or f.endswith(".index.json") or f.endswith(".bin"):
            continue
        src = os.path.join(p1, f)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(a.out, f))
    if a.stats and stats:
        with open(a.stats, "w") as fh:
            json.dump(stats, fh)
    print(f"edited {a.mode} alpha={a.alpha} rank={a.rank} -> {a.out} in {time.time()-t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
