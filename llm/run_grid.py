"""Resumable grid runner: edit -> generate (vLLM venv) -> score (wscore venv) -> summary.jsonl.
Usage: python run_grid.py <grid.json> [--limit N]
grid.json: {"name": "...", "configs": [{"tag","theta0","theta1","mode","alpha","rank"}, ...]}"""
import json, os, subprocess, sys, time, shutil, argparse

HOME = os.path.expanduser("~")
CODE = os.path.dirname(os.path.abspath(__file__))
VPY = f"{HOME}/lcfm_mlsys/.venv/bin/python"
SPY = f"{HOME}/venvs/wscore/bin/python"
RES = os.environ.get("SPEX_RES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "llm"))
ENV = dict(os.environ, HF_HOME=f"{HOME}/hf", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2",
           VLLM_USE_FLASHINFER_SAMPLER="0", TOKENIZERS_PARALLELISM="false")


def snap(repo):
    from glob import glob
    p = glob(f"{HOME}/hf/hub/models--{repo.replace('/', '--')}/snapshots/*")
    return p[0]


def sh(cmd, log):
    with open(log, "a") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n"); fh.flush()
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=ENV)
    if r.returncode != 0:
        raise RuntimeError(f"failed rc={r.returncode}: {' '.join(cmd[:3])}... see {log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--benches", default="gsm8k,math500,ifeval")
    a = ap.parse_args()
    g = json.load(open(a.grid))
    name = g["name"] + (f"_lim{a.limit}" if a.limit else "")
    gens_root = f"{HOME}/wexp/gens/{name}"
    os.makedirs(gens_root, exist_ok=True)
    os.makedirs(f"{HOME}/wexp/logs", exist_ok=True)
    os.makedirs(f"{RES}/{name}", exist_ok=True)
    summ = f"{RES}/{name}/summary.jsonl"
    for c in g["configs"]:
        tag = c["tag"]
        gd = f"{gens_root}/{tag}"
        if os.path.exists(f"{gd}/scores.json"):
            print(f"skip {tag}", flush=True); continue
        log = f"{HOME}/wexp/logs/{name}__{tag}.log"
        t = time.time()
        try:
            if c["mode"] == "none":
                mpath = snap(c["theta1"]); tmp = None
                if not any(f.endswith(".safetensors") for f in os.listdir(mpath)):
                    tmp = f"{HOME}/wexp/tmp/{tag}"
                    sh([VPY, f"{CODE}/edit_weights.py", "--theta0", c["theta1"], "--theta1", c["theta1"],
                        "--mode", "none", "--out", tmp], log)
                    mpath = tmp
            else:
                tmp = f"{HOME}/wexp/tmp/{tag}"
                os.makedirs(f"{RES}/{name}/stats", exist_ok=True)
                sh([VPY, f"{CODE}/edit_weights.py", "--theta0", c["theta0"], "--theta1", c["theta1"],
                    "--mode", c["mode"], "--alpha", str(c.get("alpha", 0)), "--rank", str(c.get("rank", "1")),
                    "--out", tmp, "--stats", f"{RES}/{name}/stats/{tag}.json"]
                   + (["--save_dtype", "float32"] if g.get("dtype") == "float32" else []), log)
                mpath = tmp
            gen_cmd = [VPY, f"{CODE}/gen.py", "--model", mpath, "--out", gd, "--benches", a.benches,
                       "--dtype", g.get("dtype", "bfloat16")]
            if a.limit:
                gen_cmd += ["--limit", str(a.limit)]
            sh(gen_cmd, log)
            sh([SPY, f"{CODE}/score.py", gd], log)
            s = json.load(open(f"{gd}/scores.json"))
            row = dict(c, **s["metrics"], secs=round(time.time() - t, 1))
            with open(summ, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            shutil.copy(f"{gd}/scores.json", f"{RES}/{name}/{tag}.scores.json")
            print(f"DONE {tag} {json.dumps(s['metrics'])} ({time.time()-t:.0f}s)", flush=True)
        except Exception as e:
            print(f"FAIL {tag}: {e}", flush=True)
        finally:
            if c["mode"] != "none" or (tmp is not None):
                shutil.rmtree(f"{HOME}/wexp/tmp/{tag}", ignore_errors=True)
    print("GRID_DONE", flush=True)


if __name__ == "__main__":
    main()
