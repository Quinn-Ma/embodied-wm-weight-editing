"""Write held-out test grids (bridge_test70) for the configurations chosen on the selection set.
Usage: python make_test_grids.py <gpu list e.g. 4,5,6,7> <tag> [<tag> ...]
Tags are looked up in grids/wm_screen_*.json and grids/wm_mod_*.json; theta1 ('ac') is always included first."""
import glob, json, sys

gpus = [int(g) for g in sys.argv[1].split(",")]
want = sys.argv[2:]
cfg = {"ac": {"tag": "ac", "mode": "none"}}
for f in glob.glob("grids/wm_screen_*.json") + glob.glob("grids/wm_mod_*.json"):
    for c in json.load(open(f))["configs"]:
        cfg[c["tag"]] = c
tags = ["ac"] + [t for t in want if t != "ac"]
missing = [t for t in tags if t not in cfg]
assert not missing, missing
P = "$WM_WORK/wexp/parents/308eb96c_net_ema_bf16.pt"
per = {g: [] for g in gpus}
for i, t in enumerate(tags):
    per[gpus[i % len(gpus)]].append(cfg[t])
for g, cs in per.items():
    if cs:
        json.dump({"name": "wm_test", "theta0": P, "theta1": "ac", "n_eps": 70, "subset_tag": "bridge_test70",
                   "cache_dir": "$WM_WORK/wexp/cache", "configs": cs}, open(f"grids/wm_test_gpu{g}.json", "w"), indent=1)
        print(g, [c["tag"] for c in cs])
