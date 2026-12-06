"""Greedy generation on GSM8K / MATH500 / IFEval with vLLM. Writes one jsonl per benchmark."""
import argparse, json, os, time

BOX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def load(path, n=None):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return rows[:n] if n else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=os.path.expanduser("~/wexp/data"))
    ap.add_argument("--benches", default="gsm8k,math500,ifeval")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_util", type=float, default=0.80)
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    llm = LLM(model=a.model, dtype=a.dtype, gpu_memory_utilization=a.gpu_util,
              max_model_len=a.max_model_len, seed=0, trust_remote_code=False)
    print(f"load {time.time()-t0:.1f}s", flush=True)
    specs = {
        "gsm8k": ("gsm8k_test.jsonl", lambda r: r["question"] + BOX, 1024),
        "math500": ("math500_test.jsonl", lambda r: r["problem"] + BOX, 2048),
        "ifeval": ("ifeval_input.jsonl", lambda r: r["prompt"], 1280),
    }
    for b in a.benches.split(","):
        fn, mk, mx = specs[b]
        rows = load(os.path.join(a.data, fn), a.limit)
        convs = [[{"role": "user", "content": mk(r)}] for r in rows]
        sp = SamplingParams(temperature=0.0, max_tokens=mx, seed=0)
        t = time.time()
        outs = llm.chat(convs, sp, use_tqdm=False)
        with open(os.path.join(a.out, f"{b}.jsonl"), "w") as fh:
            for i, (r, o) in enumerate(zip(rows, outs)):
                c = o.outputs[0]
                fh.write(json.dumps({"i": i, "response": c.text, "finish": c.finish_reason,
                                     "ntok": len(c.token_ids)}) + "\n")
        print(f"{b}: {len(rows)} in {time.time()-t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
