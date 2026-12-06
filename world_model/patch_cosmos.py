"""Minimal patch to cosmos-predict2.5 for running robot/action-cond on a GPU shared with other jobs:
skip loading the 7B Cosmos-Reason1 text encoder and use the official precomputed empty-prompt embedding
(robot/action-cond/cr1_empty_string_text_embeddings.pt) for the empty prompt and the empty negative prompt.
Prompts are empty for Bridge action-conditioned rollouts (and guidance is 0), so outputs are unchanged.
Also adds WM_SEED_OFFSET, which shifts the per-chunk diffusion seed (upstream: seed = chunk index) for a
second-seed check. Controlled by env WM_EXP_OPTS / WM_EMPTY_EMB / WM_SEED_OFFSET; without them the code behaves
as upstream."""
import sys

repo = sys.argv[1]

p1 = f"{repo}/cosmos_predict2/action_conditioned.py"
s = open(p1).read()
if "WM_EXP_OPTS" not in s:
    s = s.replace("        config_file=setup_args.config_file,\n    )",
                  "        config_file=setup_args.config_file,\n"
                  "        experiment_opts=(os.environ.get(\"WM_EXP_OPTS\", \"\").split() or None),\n    )", 1)
    assert "WM_EXP_OPTS" in s
    open(p1, "w").write(s)
# second-seed check: upstream seeds chunk i with seed=i; WM_SEED_OFFSET (default 0 = upstream) shifts it
s = open(p1).read()
if "WM_SEED_OFFSET" not in s:
    assert s.count("                seed=i,\n") == 1
    s = s.replace("                seed=i,\n", "                seed=i + int(os.environ.get(\"WM_SEED_OFFSET\", \"0\")),\n")
    open(p1, "w").write(s)

p2 = f"{repo}/cosmos_predict2/_src/predict2/inference/video2world.py"
s = open(p2).read()
old = "        else:\n            data_batch[\"t5_text_embeddings\"] = get_text_embedding(prompt)\n"
new = ("        else:\n            import os as _os\n            _emb = _os.environ.get(\"WM_EMPTY_EMB\")\n"
       "            if _emb and prompt == \"\":\n"
       "                data_batch[\"t5_text_embeddings\"] = torch.load(_emb, map_location=\"cpu\")\n"
       "            else:\n                data_batch[\"t5_text_embeddings\"] = get_text_embedding(prompt)\n")
if "WM_EMPTY_EMB" not in s:
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old, new)

old_n = ("            if use_neg_prompt:\n"
         "                data_batch[\"neg_t5_text_embeddings\"] = get_text_embedding(negative_prompt)")
new_n = ("            if use_neg_prompt:\n"
         "                if _emb and (negative_prompt or \"\") == \"\":\n"
         "                    data_batch[\"neg_t5_text_embeddings\"] = torch.load(_emb, map_location=\"cpu\")\n"
         "                else:\n"
         "                    data_batch[\"neg_t5_text_embeddings\"] = get_text_embedding(negative_prompt)")
if s.count(old_n) == 1:
    s = s.replace(old_n, new_n)
open(p2, "w").write(s)
print("patched")
