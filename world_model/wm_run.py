"""Grid runner for the embodied world model (Cosmos-Predict2.5-2B robot/action-cond on Bridge).
edit checkpoint -> official action_conditioned.py rollout on a fixed Bridge test subset -> wm_eval.py.
Usage: python wm_run.py <grid.json>
grid: {"name", "n_eps", "configs": [{"tag", "mode": "none|expo|head|tail|proj", "alpha", "rank", "only"}]}"""
import json, os, random, shutil, subprocess, sys, time, glob

# all locations overridable by env so the same script runs on a workstation (WSL) and on a shared GPU cluster
HOME = os.environ.get("WM_WORK", os.path.expanduser("~"))          # scratch: envs, weights, data, generations
REPO = os.environ.get("WM_REPO", f"{HOME}/cosmos-predict2.5")
PY = f"{REPO}/.venv/bin/python"
CODE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("WM_RES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "wm"))
BRIDGE = os.environ.get("WM_BRIDGE", f"{HOME}/data/opensource_robotdata/bridge")
HFH = os.environ.get("HF_HOME", f"{HOME}/hf")
SNAP = glob.glob(f"{HFH}/hub/models--nvidia--Cosmos-Predict2.5-2B/snapshots/*")
ENV = dict(os.environ, HF_HOME=HFH, OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
CKPT = {"pre": "base/pre-trained/d20b7120-df3e-4911-919d-db6e08bad31c_ema_bf16.pt",
        "post": "base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt",
        "ac": "robot/action-cond/38c6c645-7d41-4560-8eeb-6f4ddc0e6574_ema_bf16.pt"}


def ck(name):
    name = os.path.expandvars(name)
    if os.path.isabs(name):  # explicit file, e.g. the parent extracted from the 308eb96c training checkpoint
        return name
    hits = [os.path.join(s, CKPT[name]) for s in SNAP if os.path.exists(os.path.join(s, CKPT[name]))]
    return hits[0]


def make_subset(n, seed=0, tag=None, exclude=None):
    """fixed random subset of the Bridge test split; `exclude` = ids.json of another subset (disjoint confirmation set)"""
    root = f"{HOME}/data/{tag or f'bridge_eval{n}'}"
    if os.path.isdir(root):
        return root
    ex = set(json.load(open(os.path.expandvars(exclude)))) if exclude else set()
    ids = sorted(int(os.path.basename(p)[:-5]) for p in glob.glob(f"{BRIDGE}/annotation/test/*.json"))
    random.Random(seed).shuffle(ids)
    ids = [i for i in ids if i not in ex and os.path.exists(f"{BRIDGE}/videos/test/{i}/rgb.mp4")][:n]
    os.makedirs(f"{root}/annotation/test")
    for i in ids:
        shutil.copy(f"{BRIDGE}/annotation/test/{i}.json", f"{root}/annotation/test/{i}.json")
    os.symlink(f"{BRIDGE}/videos", f"{root}/videos")
    json.dump(sorted(ids), open(f"{root}/ids.json", "w"))
    return root


def sh(cmd, log, cwd=None):
    with open(log, "a") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n"); fh.flush()
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=ENV, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError(f"rc={r.returncode} {cmd[1] if len(cmd) > 1 else cmd[0]} (see {log})")


def main():
    g = json.load(open(sys.argv[1]))
    ENV.update({k: str(v) for k, v in g.get("env", {}).items()})  # e.g. {"WM_SEED_OFFSET": 1000}
    n = g.get("n_eps", 50)
    root = make_subset(n, g.get("subset_seed", 0), g.get("subset_tag"), g.get("subset_exclude"))
    if len(sys.argv) > 2 and sys.argv[2] == "--subset_only":
        print("subset", root, flush=True); return
    name = g["name"]
    os.makedirs(f"{RES}/{name}", exist_ok=True)
    os.makedirs(f"{HOME}/wexp/wm_logs", exist_ok=True)
    theta0 = ck(g.get("theta0", "pre")); theta1 = ck(g.get("theta1", "ac"))
    for c in g["configs"]:
        tag = c["tag"]
        gd = f"{HOME}/wexp/wm_gens/{name}/{tag}"
        if os.path.exists(f"{gd}/wm_scores.json"):
            print("skip", tag, flush=True); continue
        log = f"{HOME}/wexp/wm_logs/{name}__{tag}.log"
        t = time.time()
        try:
            if c["mode"] == "none":
                ckpt = theta1
            else:
                ckpt = f"{HOME}/wexp/tmp_wm/{name}__{tag}.pt"
                cmd = [PY, f"{CODE}/wm_edit.py", "--theta0", theta0, "--theta1", theta1, "--mode", c["mode"],
                       "--alpha", str(c.get("alpha", 0)), "--rank", str(c.get("rank", "64")), "--out", ckpt]
                if c.get("only"):
                    cmd += ["--only", c["only"]]
                if c.get("alpha_map"):
                    cmd += ["--alpha_map", c["alpha_map"]]
                if g.get("save_dtype"):
                    cmd += ["--save_dtype", g["save_dtype"]]
                if c["mode"] not in ("expo", "rand") and g.get("cache_dir"):
                    cmd += ["--cache", os.path.expandvars(f"{g['cache_dir']}/head_{c.get('rank', '64')}.pt")]
                sh(cmd, log)
            params = dict(json.load(open(f"{CODE}/bridge_params.json")), input_root=root, save_root=gd,
                          start=g.get("ep_start", 0), end=g.get("ep_end", n))
            pj = f"{HOME}/wexp/tmp_wm/{name}__{tag}_params.json"
            os.makedirs(os.path.dirname(pj), exist_ok=True)
            json.dump(params, open(pj, "w"))
            sh([PY, "examples/action_conditioned.py", "-i", pj, "-o", gd, "--checkpoint-path", ckpt,
                "--disable-guardrails"] + g.get("extra_args", []), log, cwd=REPO)
            sh([PY, f"{CODE}/wm_eval.py", gd, BRIDGE], log)
            s = json.load(open(f"{gd}/wm_scores.json"))
            shutil.copy(f"{gd}/wm_scores.json", f"{RES}/{name}/{tag}.wm_scores.json")
            row = dict(c, **s["summary"], secs=round(time.time() - t))
            open(f"{RES}/{name}/summary.jsonl", "a").write(json.dumps(row) + "\n")
            print("DONE", tag, json.dumps(s["summary"]), f"({time.time()-t:.0f}s)", flush=True)
        except Exception as e:
            print("FAIL", tag, e, flush=True)
        finally:
            if c["mode"] != "none":
                st = f"{HOME}/wexp/tmp_wm/{name}__{tag}.pt.stats.json"
                if os.path.exists(st):
                    shutil.copy(st, f"{RES}/{name}/{tag}.edit_stats.json")
                for f in glob.glob(f"{HOME}/wexp/tmp_wm/{name}__{tag}.pt*"):
                    os.remove(f)
    print("GRID_DONE", flush=True)


if __name__ == "__main__":
    main()
