"""Score generations: GSM8K (numeric), MATH500 (math-verify), IFEval (strict/loose).
Run with the scoring venv (~/venvs/wscore). Writes <gen_dir>/scores.json with per-item 0/1 vectors."""
import argparse, json, os, re, shutil, sys

DATA = os.path.expanduser("~/wexp/data")
IFLIB = os.path.expanduser("~/wexp/ifeval_lib")


def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    d = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            d += 1
        elif s[k] == "}":
            d -= 1
            if d == 0:
                return s[j + 1:k]
    return None


def to_num(x):
    if x is None:
        return None
    x = x.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    x = re.sub(r"\\text\{[^}]*\}", "", x)
    m = re.findall(r"-?\d+(?:\.\d+)?", x)
    return float(m[-1]) if m else None


def score_gsm8k(rows, gens):
    out = []
    for r, g in zip(rows, gens):
        gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        resp = g["response"]
        b = last_boxed(resp)
        pred = to_num(b) if b is not None else to_num(resp)
        out.append(int(pred is not None and abs(pred - gold) < 1e-4))
    return out


def score_math(rows, gens):
    from math_verify import parse, verify
    out = []
    for r, g in zip(rows, gens):
        try:
            gold = parse("\\boxed{" + r["answer"] + "}")
            pred = parse(g["response"])
            out.append(int(bool(verify(gold, pred))))
        except Exception:
            out.append(0)
    return out


def ifeval_setup():
    pkg = os.path.join(IFLIB, "instruction_following_eval")
    if not os.path.isdir(pkg):
        os.makedirs(pkg)
        open(os.path.join(pkg, "__init__.py"), "w").close()
        for f in ["instructions.py", "instructions_registry.py", "instructions_util.py"]:
            shutil.copy(os.path.join(IFLIB, f), os.path.join(pkg, f))
    sys.path.insert(0, IFLIB)
    import nltk
    for res in ["punkt", "punkt_tab"]:
        try:
            nltk.data.find(f"tokenizers/{res}")
        except LookupError:
            nltk.download(res, quiet=True)
    from instruction_following_eval import instructions_registry
    return instructions_registry


def _follow(reg, r, response):
    res = []
    for idx, iid in enumerate(r["instruction_id_list"]):
        inst = reg.INSTRUCTION_DICT[iid](iid)
        kw = {k: v for k, v in (r["kwargs"][idx] or {}).items() if v is not None}
        inst.build_description(**kw)
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=r["prompt"])
        try:
            ok = bool(response.strip()) and inst.check_following(response)
        except Exception:
            ok = False
        res.append(bool(ok))
    return res


def _loose_variants(response):
    lines = response.split("\n")
    rem_first = "\n".join(lines[1:]).strip()
    rem_last = "\n".join(lines[:-1]).strip()
    rem_both = "\n".join(lines[1:-1]).strip()
    base = [response, response.replace("*", ""), rem_first, rem_last, rem_both]
    return base + [v.replace("*", "") for v in [rem_first, rem_last, rem_both]]


def score_ifeval(rows, gens):
    reg = ifeval_setup()
    p_strict, i_strict, p_loose, i_loose = [], [], [], []
    for r, g in zip(rows, gens):
        s = _follow(reg, r, g["response"])
        p_strict.append(int(all(s)))
        i_strict.extend(int(x) for x in s)
        variants = _loose_variants(g["response"])
        loose = []
        for idx in range(len(r["instruction_id_list"])):
            sub = dict(r)
            sub["instruction_id_list"] = [r["instruction_id_list"][idx]]
            sub["kwargs"] = [r["kwargs"][idx]]
            loose.append(any(v.strip() and _follow(reg, sub, v)[0] for v in variants))
        p_loose.append(int(all(loose)))
        i_loose.extend(int(x) for x in loose)
    return p_strict, i_strict, p_loose, i_loose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen_dir")
    a = ap.parse_args()
    res = {"items": {}, "metrics": {}}
    files = {"gsm8k": "gsm8k_test.jsonl", "math500": "math500_test.jsonl", "ifeval": "ifeval_input.jsonl"}
    for b, fn in files.items():
        gp = os.path.join(a.gen_dir, f"{b}.jsonl")
        if not os.path.exists(gp):
            continue
        gens = [json.loads(l) for l in open(gp)]
        rows = [json.loads(l) for l in open(os.path.join(DATA, fn)) if l.strip()][:len(gens)]
        trunc = sum(g["finish"] == "length" for g in gens) / len(gens)
        mean_tok = sum(g["ntok"] for g in gens) / len(gens)
        res["metrics"][f"{b}_trunc"] = trunc
        res["metrics"][f"{b}_ntok"] = mean_tok
        if b == "gsm8k":
            v = score_gsm8k(rows, gens)
            res["items"]["gsm8k"] = v
            res["metrics"]["gsm8k"] = sum(v) / len(v)
        elif b == "math500":
            v = score_math(rows, gens)
            res["items"]["math500"] = v
            res["metrics"]["math500"] = sum(v) / len(v)
        else:
            ps, is_, pl, il = score_ifeval(rows, gens)
            res["items"]["ifeval_ps"] = ps
            res["items"]["ifeval_il"] = il
            res["metrics"]["ifeval_prompt_strict"] = sum(ps) / len(ps)
            res["metrics"]["ifeval_inst_strict"] = sum(is_) / len(is_)
            res["metrics"]["ifeval_prompt_loose"] = sum(pl) / len(pl)
            res["metrics"]["ifeval_inst_loose"] = sum(il) / len(il)
    json.dump(res, open(os.path.join(a.gen_dir, "scores.json"), "w"))
    print(json.dumps(res["metrics"]))


if __name__ == "__main__":
    main()
