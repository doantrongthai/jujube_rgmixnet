# JuFormer — Jujube Defect Classification Benchmark

Lightweight model benchmark for jujube surface defect classification, featuring the proposed **JuFormer** architecture alongside 33 standard `torchvision` and `timm` baselines.  
Designed for reproducible A\*/Q1 evaluation: fixed 70/15/15 stratified split (`seed=42`, with file-list SHA-256 provenance), 5-seed protocol (`--seed 1 2 3 4 5`), seed-0 ablation screening (`--seed 0`), unified deployment re-parameterization for all re-param models, matched FP32/FP16 latency benchmarking, and paired statistical significance testing.

## Datasets

| Dataset | Classes | Split seed |
|---------|---------|------------|
| `jujube` | niaozhuo, meibian, liekou, haozao, gantiao, bianxing (6) | 42 |
| `jujube_ours` | cracked, dry, insect_damaged, invalid, mold (5) | 42 |
| `fruitvision` | 5 fruits × {Fresh, Rotten, Formalin-mixed} (15) | 42 |
| `sapota` | Large, Medium, Small, Spoiled (4) | 42 |
| `jujube_healthy` | bruised, healthy (2) | 42 |
| `mango_dhds` | Anthracnose, Bacterial Canker, Healthy, Scab, Stem End Rot (5) | 42 |

Datasets auto-download on first run via `download_data.py`:
```bash
python download_data.py --dataset jujube_ours
python download_data.py --dataset jujube
```

## Models

### Proposed Model (`models/juformer.py`, trained from scratch)
- **Core & Scaling**: `juformer` (0.277M deploy), `juformer_xs` (0.50×), `juformer_s` (0.75×), `juformer_l` (1.25×), `juformer_d_s2`, `juformer_d_s3`
- **Component Ablations**: `juformer_a1` (-RepDW), `juformer_a2` (-TTM), `juformer_a3` (-SE), `juformer_a4` (-TTM -SE), `juformer_a5` (plain IR), `juformer_a6` (-TTM Gate)
- **Stage Placement Ablations**: `juformer_p_s2`, `juformer_p_s3b`, `juformer_p_s23`, `juformer_p_all`
- **Architectural Proposals (for Seed-0 iterative screening)**: `juformer_x_res_ttm`, `juformer_x_k7`, `juformer_x_ms_ttm`, `juformer_x_rep_ttm`, `juformer_x_sp_gate`, `juformer_x_star_ttm`, `juformer_x_ca`, `juformer_x_cbam`, `juformer_x_silu`, `juformer_x_avgmax`, `juformer_x_gem`, `juformer_x_mshead`, `juformer_x_drop`, `juformer_x_stem_ms`

### Standard Library Baselines (`torchvision` / `timm`, ImageNet pretrained by default; pass `--no-pretrained` for from-scratch)

| Source | Models |
|--------|--------|
| `torchvision` (9) | `efficientnet_b0`, `mnasnet0_5`, `mobilenet_v2`, `mobilenet_v3_small`, `regnet_y_400mf`, `resnet18`, `shufflenet_v2_x0_5`, `squeezenet1_0`, `squeezenet1_1` |
| `timm` (24) | `convnext_atto`, `convnext_femto`, `deit_tiny_patch16_224`, `edgenext_xx_small`, `efficientformer_l1`, `efficientnet_lite0`, `efficientvit_m0`, `fastvit_t8`, `fbnetc_100`, `ghostnetv2_100`, `levit_128s`, `mixnet_s`, `mobilenetv4_conv_small`, `mobileone_s0`, `mobilevit_xxs`, `mobilevitv2_050`, `poolformer_s12`, `regnetx_002`, `repghostnet_050`, `repvgg_a0`, `spnasnet_100`, `starnet_s1`, `tinynet_e`, `vanillanet_5` |

## Setup

```bash
pip install -r requirements.txt
```

## Training

```bash
# Official 5-seed benchmark run
python train.py --dataset jujube_ours --model juformer --seed 1 2 3 4 5
python train.py --dataset jujube_ours --model edgenext_xx_small --seed 1 2 3 4 5

# Fast seed-0 ablation / proposal screening (isolated from evaluation seeds 1..5)
python train.py --dataset jujube_ours --model juformer_x_gem --seed 0

# Optional: train a library baseline from scratch
python train.py --dataset jujube_ours --model shufflenet_v2_x0_5 --no-pretrained --seed 1 2 3 4 5
```

All re-parameterizable models (`juformer`, `mobileone_s0`, `repvgg_a0`, `fastvit_t8`, `repghostnet_050`, etc.) are automatically fused into a deployment copy (`utils/deploy.py`) with numerical equivalence verification before measuring deploy Params, GMACs, and FP32/FP16 latency. Saved `best.pth` checkpoints remain in canonical unfused training format for strict `load_state_dict()`.

## Unified Evaluation & Statistical Testing (`eval.py`)

Re-evaluate all existing checkpoints (`runs/` or `.zip` weight archives) on the exact same hardware without retraining, generating CSV, Markdown, LaTeX (`booktabs`), and paired statistical tests (paired t-test, Wilcoxon signed-rank, McNemar):

```bash
# From existing .zip weight archives
python eval.py --dataset jujube_ours --zips-dir "path/to/Weight zip" --zip JuMixNet_5seeds_weights.zip --reference juformer --min-seeds 5

# From runs/ directory (seed-0 ablation leaderboard)
python eval.py --dataset jujube_ours --runs-dir runs/jujube_ours --only-prefix juformer --min-seeds 1 --reference juformer
```

## Colab Notebooks (`notebooks/`)

- `notebooks/train_model.ipynb`: Universal single-model notebook — edit only `MODEL` on line 1 of Cell 1; all downstream cells (clone, train, summary, zip & download) adapt automatically.
- `notebooks/ablation_seed0.ipynb`: Seed-0 comprehensive ablation & proposal sweep with automated `ΔF1` leaderboard.
- `notebooks/eval_benchmark.ipynb`: Unified A\*/Q1 evaluation on existing `.zip` weights without retraining.
- `notebooks/models/*.ipynb`: Pre-filled single-line-config notebooks for all 34 architectures.

## GradCAM Visualization

```bash
python visualize.py --dataset jujube_ours --model juformer --seed 1 --n-samples 3
```
