# Training-free weight edits of an embodied world model

*Training-Free Weight Edits Do Not Improve an Embodied World Model* — draft, December 2026.
Project page: https://embodied-wm-weight-editing.pages.dev · Paper: [`paper/main.pdf`](paper/main.pdf)

**Question.** Given a video foundation model θ₀ and its embodied, action-conditioned fine-tune θ₁, can we get a
better world model by editing weights along the update Δ = θ₁ − θ₀, with no training and no data?

**Setting.** Cosmos-Predict2.5-2B: θ₀ = `base/pre-trained/308eb96c` (the checkpoint the released training config
initializes from, EMA weights), θ₁ = `robot/action-cond` (Bridge, 256×320, 12-action chunks). Rollouts follow the
official action-conditioned script on IRASim Bridge test episodes; PSNR / SSIM / LPIPS per predicted frame, by horizon.

## Findings (negative result)

| | |
|---|---|
| **No edit improves the world model** | Every edit (ExPO, WiSE-FT, SpEx head / tail / proj at fixed and data-free ranks, per-module steps) is worse than or indistinguishable from the released θ₁ on 30 selection episodes. On 70 held-out episodes, ExPO α = +0.02 is significantly worse (−0.09 dB PSNR, 95% CI [−0.13, −0.06]); WiSE-FT α = −0.02 is indistinguishable (−0.02 dB, [−0.07, +0.04]). |
| **The embodied update is huge** | ‖Δ‖/‖θ₁‖ = 37% (OLMo-2-1B alignment steps: 0.3–0.4%). Self-attention and MLPs changed by 65–71% in high-rank directions; the adaLN timestep modulation by 29% in nearly one direction (rank 1 holds 64% of its energy). |
| **θ₁ is a local optimum along its update** | Moving either way costs ≈0.3 dB at \|α\| = 0.05 and ≈1 dB at \|α\| = 0.1, almost symmetrically. |
| **Sharpness follows rank** | Per unit squared edit size, the adaLN direction is ≈14× sharper than the full update, the rank-64 head of Δ 2–4× sharper, attention and the spectral tail flatter, the MLP direction flat. ExPO and SpEx-head amplify the sharpest directions. |

Rollouts are paired (same inputs and diffusion noise), so differences of a few hundredths of a dB are measurable: re-running θ₁ changes PSNR by 0.000 dB. The random-direction and action-shuffle controls and a few larger module-restricted steps are still being added.

## Edits

```
Δ = θ₁ − θ₀                      per weight matrix (>2-D tensors reshaped to (out, ·))
expo:  θ₁ + α·Δ                  ExPO (α > 0) / WiSE-FT interpolation (α < 0)
head:  θ₁ + α·P_r(Δ)             move only along the top-r singular directions of Δ
tail:  θ₁ + α·(Δ − P_r(Δ))       move only along the rest (α < 0 shrinks the residual toward θ₀)
proj:  θ₀ + P_r(Δ)               keep only the rank-r part of the fine-tune
--only adaln_modulation | .cross_attn. | .self_attn. | .mlp.layer   restrict any edit to one kind of matrix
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
| `world_model/wm_parent.py`, `wm_quant.py`, `fig_spectrum.py`, `make_compare.py` | parent extraction, quantization stats, spectrum figure, side-by-side videos |
| `world_model/patch_cosmos.py` | lets `robot/action-cond` run without loading the 7B text encoder (uses the official empty-prompt embedding) |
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
