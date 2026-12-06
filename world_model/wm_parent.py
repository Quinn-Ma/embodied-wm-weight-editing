"""Extract net / net_ema from the released 308eb96c training checkpoint as bf16 net.* state dicts and
compare each with robot/action-cond (relative Frobenius norm of the update over shared keys)."""
import torch, glob, os, sys
snap = os.path.join(os.environ["HF_HOME"], "hub/models--nvidia--Cosmos-Predict2.5-2B/snapshots")
p = glob.glob(f"{snap}/*/base/pre-trained/308eb96c-c4c0-4a06-9cc1-103a43beff28/model.pt")[0]
ac = torch.load(glob.glob(f"{snap}/*/robot/action-cond/38c6c645-7d41-4560-8eeb-6f4ddc0e6574_ema_bf16.pt")[0], map_location="cpu", weights_only=False)
sd = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
out = os.path.join(os.environ["WM_WORK"], "wexp/parents"); os.makedirs(out, exist_ok=True)
for src in ["net_ema", "net"]:
    th0 = {}
    for k, v in sd.items():
        if k.startswith(src + ".") and torch.is_tensor(v) and v.is_floating_point():
            th0["net." + k[len(src) + 1:]] = v.to(torch.bfloat16)
    num = den = 0.0; nsh = 0; dts = set()
    for k, v1 in ac.items():
        if k in th0 and th0[k].shape == v1.shape and v1.is_floating_point():
            d = v1.double() - th0[k].double(); num += float((d * d).sum()); den += float((v1.double() ** 2).sum()); nsh += 1
    srcdt = {str(v.dtype) for k, v in sd.items() if k.startswith(src + ".") and torch.is_tensor(v) and v.is_floating_point()}
    print(src, "dtypes", srcdt, "shared", nsh, "rel", (num / den) ** 0.5, flush=True)
    torch.save(th0, f"{out}/308eb96c_{src}_bf16.pt")
print("PARENT_DONE")
