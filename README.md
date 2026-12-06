# Training-free weight edits of an embodied world model

*Weight Extrapolation Does Not Improve an Embodied World Model* — draft, December 2026.
Project page: https://embodied-wm-weight-editing.pages.dev · Paper: [`paper/main.pdf`](paper/main.pdf)

**Question.** Given a video foundation model θ₀ and its embodied, action-conditioned fine-tune θ₁, can we get a
better world model by editing weights along the update Δ = θ₁ − θ₀, with no training and no data?

**Setting.** Cosmos-Predict2.5-2B: θ₀ = `base/pre-trained/308eb96c` (the checkpoint the released training config
initializes from, EMA weights), θ₁ = `robot/action-cond` (Bridge, 256×320, 12-action chunks). Rollouts follow the
official action-conditioned script on IRASim Bridge test episodes; PSNR / SSIM / LPIPS per predicted frame, by horizon.

## Findings

| | |
|---|---|
| **Weight extrapolation does not help** | Every step along the whole update (ExPO, WiSE-FT, SpEx head / tail / proj at fixed and data-free ranks; 38 screened edits in total) is worse than or indistinguishable from the released θ₁ on 30 selection episodes. On 70 held-out episodes, ExPO α = +0.02 is significantly worse (−0.09 dB PSNR, 95% CI [−0.13, −0.06]); WiSE-FT α = −0.02 is indistinguishable. |
| **The embodied update is huge** | ‖Δ‖/‖θ₁‖ = 37% (OLMo-2-1B alignment steps: 0.3–0.4%). Self-attention and MLPs changed by 65–71% in high-rank directions; the adaLN timestep modulation by 29% in nearly one direction (rank 1 holds 64% of its energy). |
| **θ₁ is a local optimum along its update** | Moving either way costs ≈0.3 dB at \|α\| = 0.05 and ≈1 dB at \|α\| = 0.1, almost symmetrically. |
| **Sharpness follows rank** | Per unit squared edit size, the adaLN direction is ≈14× sharper than the full update, the rank-64 head of Δ 2–4× sharper, attention and the spectral tail flatter, the MLP direction flat, random directions of the same size flatter still. ExPO and SpEx-head amplify the sharpest directions. |
| **Per module, the curves are one-sided** | adaLN prefers a step toward the parent, self-attention and MLPs a step away from it. A two-number step fitted on the selection episodes (adaLN α = −0.05, MLP α = +0.05, rest unchanged) gains +0.075 dB [+0.045, +0.106] on the 70 test episodes and +0.091 dB [+0.055, +0.132] on 200 further episodes under the official seeds. |
| **…about the size of the seed noise and of blur** | The official script seeds chunk *i* of every episode with *i*, so both test sets share one seed set. With two more seed sets the step gains +0.031 (n.s.) and +0.076 dB on the 70 episodes and +0.078 dB on the 200; averaged over seed sets +0.061 dB [+0.028, +0.093] and +0.085 dB [+0.057, +0.114], with slightly worse LPIPS. Changing only the seeds moves θ₁'s own PSNR by up to 0.16 dB. The edited rollouts are 3.1–3.2% less sharp under every seed set, and Gaussian-blurring θ₁'s output to the same sharpness gains +0.048 dB (seed set 1, 200 episodes) or +0.043 dB (seed set 2, 70 episodes; the edit: +0.031). We do not count it as a better world model. |
| **Controls** | Shuffling the actions between episodes costs θ₁ 6.2 dB, so the metric measures action following. Random directions of the size of ExPO α = 0.05 / 0.1 cost 0.004 / 0.05 dB (ExPO: 0.31 / 0.99 dB). |

Rollouts are paired (same inputs and diffusion noise), so differences of a few hundredths of a dB are measurable: re-running θ₁ changes PSNR by 0.000 dB. Not done: FVD, downstream policy evaluation, more than one seed set for edits other than the per-module step, other model pairs.

## Edits

```
Δ = θ₁ − θ₀                      per weight matrix (>2-D tensors reshaped to (out, ·))
expo:  θ₁ + α·Δ                  ExPO (α > 0) / WiSE-FT interpolation (α < 0)
head:  θ₁ + α·P_r(Δ)             move only along the top-r singular directions of Δ
tail:  θ₁ + α·(Δ − P_r(Δ))       move only along the rest (α < 0 shrinks the residual toward θ₀)
proj:  θ₀ + P_r(Δ)               keep only the rank-r part of the fine-tune
--only adaln_modulation | .cross_attn. | .self_attn. | .mlp.layer   restrict any edit to one kind of matrix
--alpha_map 'adaln_modulation:-0.05,.mlp.layer:0.05'               per-module step (other matrices stay at θ₁)
rand:  θ₁ + α·‖Δ‖·R/‖R‖         random-direction control of the same size
```

`r` is fixed (64, 256) or chosen per matrix without data (`gd`: Gavish–Donoho hard threshold; `mp`: analytic bf16
rounding-noise edge, used for the LLM probe).

## Layout

| path | what |
|---|---|
| `spex/edit_weights.py` | SpEx / ExPO edits for Hugging Face checkpoints (LLM probe); rank rules `head_part`, `gd`, `mp` |
| `spex/analyze_delta.py`, `spex/quant_delta.py`, `spex/noise_rank.py` | update spectrum, bf16 quantization, data-free ranks (LLM) |
| `world_model/wm_edit.py` | edits for Cosmos-Predict2.5 `.pt` checkpoints, `--report` (spectrum), `--cache` (one SVD pass per rank rule) |
| `world_model/wm_run.py`, `wm_eval.py`, `wm_report.py` | grid runner (edit → official rollout → scoring), metrics by horizon, paired-bootstrap tables and figures |
| `world_model/fig_dose.py`, `curv_table.py` | ΔPSNR vs edit size (dose–response figure) and effective-curvature table |
| `world_model/wm_sharp.py`, `wm_blur.py`, `sharp_table.py`, `fig_blur.py` | sharpness of rollouts, Gaussian-blur control, sharpness table and figure |
| `world_model/seed_check.py` | per-module step vs θ₁ under several diffusion seed sets (`WM_SEED_OFFSET`, set per grid via `"env"`) |
| `world_model/make_test_grids.py` | writes held-out test grids (70 test / 200 second-test episodes) for edits chosen on the 30 selection episodes |
| `world_model/wm_parent.py`, `wm_quant.py`, `fig_spectrum.py`, `make_compare.py` | parent extraction, quantization stats, spectrum figure, side-by-side videos |
| `world_model/patch_cosmos.py` | lets `robot/action-cond` run without loading the 7B text encoder (uses the official empty-prompt embedding); adds `WM_SEED_OFFSET` for other seed sets (default 0 = upstream) |
| `world_model/*.sh`, `world_model/grids/` | environment, setup, data and the exact grids we ran |
| `llm/` | OLMo-2-1B probe: vLLM generation, GSM8K / MATH500 / IFEval scoring, grid runner, tables |
| `results/` | summaries, per-episode / per-item scores, tables and figures used in the paper |
| `paper/` | LaTeX source of the draft (`bash paper/build.sh`) |
| `site/` | static project page (Cloudflare Pages) |

## Reproduce

World model (one GPU with ≥ 10 GB free per worker; an HF token with the NVIDIA Open Model License accepted):

```bash
export WM_WORK=/path/to/scratch HF_TOKEN_FILE=/path/to/token
bash world_model/setup.sh        # cosmos-predict2.5 + uv env, patch, checkpoints, parent extraction
bash world_model/bridge.sh       # IRASim Bridge test/val split (~3.2 GB kept)
bash world_model/report.sh       # update spectrum (Table 1, Figure 1)
bash world_model/grid.sh world_model/grids/wm_screen_gpu4.json 4      # one worker per grid file
python world_model/wm_report.py results/wm/wm_screen
```

LLM probe (vLLM ≥ 0.11, one GPU):

```bash
python llm/run_grid.py llm/grids/grid_A32_sft2dpo.json
python llm/report.py results/llm/A32_sft2dpo
```

## License

Code: Apache-2.0. No model weights or videos are redistributed. Cosmos-Predict2.5 is under the NVIDIA Open Model
License, OLMo 2 under Apache-2.0, and the Bridge / IRASim data under their own terms. The side-by-side rollout videos
on the project page are not in the repository (`make_compare.py` regenerates them).
