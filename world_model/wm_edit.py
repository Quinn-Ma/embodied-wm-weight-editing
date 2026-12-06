"""Training-free edits of a Cosmos-Predict2.5 checkpoint (.pt state dict).

theta0 = parent checkpoint (e.g. base/pre-trained), theta1 = embodied fine-tune (e.g. robot/action-cond).
Only keys present in both with the same shape are edited; keys new in theta1 (action embedder) are kept.

modes (per weight matrix; >2-D tensors are reshaped to (out, -1)):
  expo : theta1 + alpha * delta
  head : theta1 + alpha * P_r(delta)
  tail : theta1 + alpha * (delta - P_r(delta))
  proj : theta0 + P_r(delta)                 (denoised fine-tune, no extrapolation)
  interp: theta1 + alpha * delta with alpha<0 (WiSE-FT style, back toward theta0) -- same as expo
1-D tensors get alpha * delta in every mode except proj (theta1).
Also: --report prints delta statistics (relative norm, quantization, spectrum) and exits.
"""
import argparse, json, os, sys, time, math
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "spex"))
from edit_weights import head_part  # noqa: E402


def load_pt(p):
    try:
        sd = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as e:  # official NVIDIA checkpoint; fall back only if needed
        print("weights_only load failed:", repr(e)[:200], "-> retry full load", flush=True)
        sd = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    return sd


def is_edit_key(k, t):
    return torch.is_floating_point(t) and t.numel() > 1


def report(sd0, sd1, js=None):
    shared = [k for k in sd1 if k in sd0 and sd0[k].shape == sd1[k].shape and is_edit_key(k, sd1[k])]
    only1 = [k for k in sd1 if k not in sd0 or sd0[k].shape != sd1[k].shape]
    print(f"shared editable tensors: {len(shared)}; theta1-only/reshaped: {len(only1)}")
    for k in only1[:20]:
        print("   new:", k, tuple(sd1[k].shape))
    num = den = 0.0
    z = tot = 0
    rows = []
    for k in shared:
        d = sd1[k].float() - sd0[k].float()
        num += float(d.norm() ** 2); den += float(sd1[k].float().norm() ** 2)
        z += int((d == 0).sum()); tot += d.numel()
        if sd1[k].ndim >= 2 and min(sd1[k].shape[0], sd1[k][0].numel()) > 8 and len(rows) < 400:
            D = d.reshape(d.shape[0], -1).cuda()
            S = torch.linalg.svdvals(D).cpu().double()
            e = torch.cumsum(S ** 2, 0) / (S ** 2).sum()
            rows.append((k, float(d.norm() / sd1[k].float().norm()), float(e[0]), float(e[min(15, len(e) - 1)]),
                         float(e[min(63, len(e) - 1)])))
            if js is not None:
                js.setdefault("spectra", {})[k] = {"shape": list(D.shape), "drel": rows[-1][1],
                                                   "sv": [round(float(x), 6) for x in S[:512]],
                                                   "fro2": float((S ** 2).sum())}
    print(f"global ||delta||/||theta1|| = {math.sqrt(num/den):.5f};  exact-zero delta elements: {z/tot*100:.1f}%; dtype={sd1[shared[0]].dtype}")
    if js is not None:
        js.update(global_drel=math.sqrt(num / den), zero_frac=z / tot, n_shared=len(shared), n_only1=len(only1))
    import statistics as st
    if rows:
        print(f"matrices analysed: {len(rows)}; median e1={st.median(r[2] for r in rows):.3f} e16={st.median(r[3] for r in rows):.3f} e64={st.median(r[4] for r in rows):.3f} drel={st.median(r[1] for r in rows):.4f}")
    return shared


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta0", required=True)
    ap.add_argument("--theta1", required=True)
    ap.add_argument("--mode", choices=["expo", "head", "tail", "proj", "rand"], default="expo",
                    help="rand: control, theta1 + alpha * ||delta|| * R/||R|| per tensor, R Gaussian (fixed seed per key)")
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--rank", default="64")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save_dtype", default="orig", choices=["orig", "float32"])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--report_json", default=None)
    ap.add_argument("--only", default="", help="comma list of substrings; edit only matching keys (others = theta1)")
    ap.add_argument("--alpha_map", default="", help="per-module step for expo, e.g. 'adaln_modulation:-0.05,.mlp.layer:0.05'; "
                    "keys matching none of the substrings stay at theta1 (overrides --alpha and --only)")
    ap.add_argument("--cache", default=None, help="file with the per-matrix head P_r(delta) for this rank rule; "
                    "read if it exists, otherwise computed and written (so alpha sweeps reuse one SVD pass)")
    a = ap.parse_args()
    t = time.time()
    sd0, sd1 = load_pt(a.theta0), load_pt(a.theta1)
    if a.report:
        js = {} if a.report_json else None
        report(sd0, sd1, js)
        if js is not None:
            json.dump(js, open(a.report_json, "w"))
        return
    only = [s for s in a.only.split(",") if s]
    amap = [(x.rsplit(":", 1)[0], float(x.rsplit(":", 1)[1])) for x in a.alpha_map.split(",") if x]
    if amap:
        assert a.mode == "expo", "--alpha_map is only defined for expo"
        only = [m for m, _ in amap]
    out, stats = {}, {}
    Hc, Hnew = None, None
    if a.cache and os.path.exists(a.cache):
        Hc = torch.load(a.cache, map_location="cpu", weights_only=True, mmap=True)
        print("head cache:", a.cache, flush=True)
    elif a.cache and a.mode != "expo":
        Hnew = {}
    for k, w1 in sd1.items():
        if not (k in sd0 and sd0[k].shape == w1.shape and is_edit_key(k, w1)) or (only and not any(s in k for s in only)):
            out[k] = w1; continue
        D = w1.float() - sd0[k].float()
        if amap:
            al = next(v for m, v in amap if m in k)
            out[k] = (w1.float() + al * D).to(torch.float32 if a.save_dtype == "float32" else w1.dtype)
            continue
        if a.mode == "rand":
            import zlib
            g = torch.Generator().manual_seed(zlib.crc32(k.encode()))
            R = torch.randn(D.shape, generator=g)
            new = w1.float() + a.alpha * D.norm() * R / R.norm()
            out[k] = new.to(torch.float32 if a.save_dtype == "float32" else w1.dtype)
            continue
        if w1.ndim >= 2 and a.mode != "expo":
            D2 = D.reshape(D.shape[0], -1)
            if Hc is not None and k in Hc:
                H = Hc[k].float()
                r, en = int(Hc["__meta__." + k][0]), float(Hc["__meta__." + k][1])
            else:
                H, r, en = head_part(D2, a.rank, "cuda", w0=sd0[k].reshape(D.shape[0], -1))
                H = H.cpu().reshape(D.shape)
                if Hnew is not None:
                    Hnew[k] = H.clone()
                    Hnew["__meta__." + k] = torch.tensor([float(r), float(en)], dtype=torch.float64)
            stats[k] = {"r": r, "energy": en}
            new = {"head": w1.float() + a.alpha * H, "tail": w1.float() + a.alpha * (D - H),
                   "proj": sd0[k].float() + H}[a.mode]
        elif w1.ndim >= 2:
            new = w1.float() + a.alpha * D
        else:
            new = w1.float() if a.mode == "proj" else w1.float() + a.alpha * D
        out[k] = new.to(torch.float32 if a.save_dtype == "float32" else w1.dtype)
    if Hnew:
        tmp = a.cache + f".tmp{os.getpid()}"
        torch.save(Hnew, tmp); os.replace(tmp, a.cache)
        print("wrote head cache", a.cache, flush=True)
    if a.out is None:
        return
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(out, a.out)
    if stats:
        json.dump(stats, open(a.out + ".stats.json", "w"))
    print(f"saved {a.mode} alpha={a.alpha} rank={a.rank} -> {a.out} ({time.time()-t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
