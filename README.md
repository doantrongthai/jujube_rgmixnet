<div align="center">

<h1>RG-MixNet</h1>

<h3>RG-MixNet: An ultra-lightweight re-parameterised gated mixer network for real-time postharvest jujube defect classification on embedded edge hardware</h3>

<p>
  <strong>Trong Thai Doan</strong>, <strong>Tien Duy Nguyen</strong>, and <strong>Manh Cuong Hoang*</strong><br/>
  <em>School of Electrical and Electronic Engineering, Hanoi University of Science and Technology, Hanoi, Vietnam</em>
</p>

<p>
  <a href="#installation"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/></a>
  <a href="#installation"><img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python"/></a>
  <a href="https://huggingface.co/datasets/doantrongthai/juformer"><img src="https://img.shields.io/badge/Hugging%20Face-Weights%20%26%20Logs-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face"/></a>
  <a href="#license"><img src="https://img.shields.io/badge/License-MIT-green" alt="License"/></a>
</p>

</div>

---

## Table of Contents

- [Overview](#overview)
- [Key Contributions](#key-contributions)
- [Architecture](#architecture)
- [Datasets](#datasets)
- [Experimental Results](#experimental-results)
  - [Quantitative Classification Comparison](#quantitative-classification-comparison)
  - [Edge Deployment (NVIDIA Jetson Orin Nano Super)](#edge-deployment-nvidia-jetson-orin-nano-super)
  - [Ablation Study](#ablation-study)
  - [Visual Interpretability, Mechanism &amp; Failure Cases](#visual-interpretability-mechanism--failure-cases)
- [Pretrained Weights &amp; Logs](#pretrained-weights--logs)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Citation](#citation)
- [License](#license)

---

## Overview

<div align="justify">
Automated surface defect grading of jujube is essential for curbing postharvest spoilage and maintaining commercial pack quality, yet deep classifiers often exceed the latency, memory, and power constraints of compact packhouse edge hardware. This repository provides the official PyTorch implementation of <strong>RG-MixNet</strong>, an ultra-lightweight convolutional mixer network combining a <strong>Multi-Branch Re-parameterised Depthwise (MRDW)</strong> module, whose stride-1 training branches collapse analytically into a single 3 &times; 3 depthwise kernel at deployment, with a linear-complexity <strong>Gated Convolutional Mixer (GCM)</strong> operating at deep 14 &times; 14 semantic resolution. With only <strong>83.9 K deployed parameters</strong> and <strong>60.5 M FLOPs</strong> at 224 &times; 224 resolution, RG-MixNet achieves unweighted macro-averaged <em>F</em><sub>1</sub>-scores of <strong>0.8336 &plusmn; 0.0234</strong> on our curated five-class jujube dataset (statistically comparable to much larger ImageNet-pretrained backbones across two-sided paired Student's <em>t</em>-tests) and <strong>0.9288</strong> on the public Jujube12000 benchmark. Compiled into a <strong>0.87 MB</strong> TensorRT FP16 engine on an NVIDIA Jetson Orin Nano Super in locked 15 W mode, RG-MixNet executes in <strong>0.585 ms</strong> median GPU latency (<strong>0.588 ms</strong> P99), consumes <strong>4.39 mJ</strong> per image at <strong>7.51 W</strong> board power, and sustains steady throughput over a 120 s open-bench thermal soak without throttling.
</div>

---

## Key Contributions

1. **Ultra-Lightweight Mixer Architecture (`RG-MixNet`)**: Decouples early local lesion filtering from deep semantic mixing across a compact three-stage width-scaled backbone (`8 -> 16 -> 24 -> 32 -> 48` channels) requiring **83,869** deployed parameters (`0.084 M`, `60.5 M` FLOPs).
2. **Core Building Blocks (`MRDW` & `GCM`)**: Retains parallel `3 x 3`, `1 x 1`, and identity depthwise branches strictly at stride 1 before separate downsampling and folds them analytically into one kernel for zero-overhead inference, paired with a `5 x 5` depthwise + bottleneck MLP + embedded sigmoid channel-gate mixer at `14 x 14`.
3. **Curated Five-Class Jujube Dataset**: Provides 3,805 background-removed images reflecting operational dried-fruit sorting classes (`cracked`, `dry`, `insect-damaged`, `invalid`, `mould`) under a fixed 70:15:15 raw-image split alongside the public six-class Jujube12000 benchmark.
4. **Clock-Locked Embedded Edge Profiling**: Evaluates all 17 compiled architectures on an **NVIDIA Jetson Orin Nano Super** (TensorRT 10.16, CUDA Graphs, 60-sample FP16 parity verification, 3-rail INA3221 power telemetry, and 120 s thermal soak), demonstrating statistically significant GPU latency reductions (`p < 0.001`) over heavier backbones.

---

## Architecture

<p align="center">
  <img src="images/architecture.png" width="90%" alt="RG-MixNet Architecture"/>
</p>

> **Figure 1.** Overall architecture of **RG-MixNet** (top), detailing the **MRDW** training/deployment structural re-parameterisation path (bottom left) and the **GCM** spatial--channel mixing module with embedded sigmoid channel gate (bottom right).

<p align="center">
  <img src="images/sorting_system.png" width="88%" alt="Automated Postharvest Jujube Sorting System Overview"/>
</p>

> **Figure 2.** Overview of an automated single-lane postharvest jujube sorting system integrating camera acquisition, edge inference, and pneumatic air-jet actuation.

---

## Datasets

Experiments are conducted independently on two jujube defect datasets at `224 x 224` input resolution (`Resize(256)` bilinear + `CenterCrop(224)` for evaluation; fixed 70:15:15 raw-image stratified split with `SPLIT_SEED = 42`):

| Dataset | CLI Key | Total Images | Classes | Train / Val / Test Split | Imaging &amp; Notes | Source |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Our Dataset** | `jujube_ours` | 3,805 | 5 (`cracked`, `dry`, `insect_damaged`, `invalid`, `mold`) | 2,663 / 571 / 571 | Indoor smartphone capture, `rembg` black background, `224 x 224` | Curated (available upon publication) |
| **Jujube12000** | `jujube12000` (`jujube`) | 11,595 | 6 (`bianxing`, `gantiao`, `haozao`, `liekou`, `meibian`, `niaozhuo`) | 8,115 / 1,740 / 1,740 | Unmasked conveyor imagery (5 unreadable files excluded) | [Mendeley Data](https://data.mendeley.com/datasets/5hgxvtfvn5/1) |

<p align="center">
  <img src="images/dataset_samples.png" width="88%" alt="Representative Samples from Our Dataset"/>
</p>

> **Figure 3.** Representative background-removed samples across the five classes of our curated jujube dataset.

Expected `ImageFolder` directory layout under `data/<dataset>/`:

```text
data/
├── jujube_ours/
│   ├── cracked/
│   ├── dry/
│   ├── insect_damaged/
│   ├── invalid/
│   └── mold/
└── jujube12000/
    ├── bianxing/
    ├── gantiao/
    ├── haozao/
    ├── liekou/
    ├── meibian/
    └── niaozhuo/
```

---

## Experimental Results

### Quantitative Classification Comparison

All 17 models are trained for 100 epochs (batch size 32, AdamW, `lr = 1e-3`, 5-epoch linear warm-up, cosine annealing to `1e-6`, inverse-frequency class-weighted cross-entropy). Our dataset is evaluated across five random seeds (`1, 2, 3, 4, 5`) reported as `Mean ± SD` on the `[0, 1]` scale, with two-sided paired Student's *t*-test `p`-values on `F1` relative to RG-MixNet; Jujube12000 uses a single fixed seed.

| Group | Model | Pretrain | Our Dataset *P* &uarr; | Our Dataset *R* &uarr; | Our Dataset *F*<sub>1</sub> &uarr; | *p*-value | J12k *P* &uarr; | J12k *R* &uarr; | J12k *F*<sub>1</sub> &uarr; |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Convolutional | EfficientNet-B0 | Yes | 0.8520 &plusmn; 0.0093 | **0.8553 &plusmn; 0.0076** | **0.8499 &plusmn; 0.0089** | 0.205 | 0.9395 | 0.9394 | 0.9392 |
| | MobileNetV2 | Yes | **0.8564 &plusmn; 0.0119** | 0.8496 &plusmn; 0.0124 | 0.8492 &plusmn; 0.0100 | 0.265 | 0.9323 | 0.9322 | 0.9320 |
| | RepVGG-A0 | Yes | 0.8440 &plusmn; 0.0092 | 0.8473 &plusmn; 0.0077 | 0.8431 &plusmn; 0.0076 | 0.454 | **0.9432** | **0.9435** | **0.9432** |
| | SqueezeNet-1.1 | Yes | 0.8420 &plusmn; 0.0169 | 0.8378 &plusmn; 0.0121 | 0.8373 &plusmn; 0.0161 | 0.793 | 0.9313 | 0.9307 | 0.9302 |
| | ShuffleNetV2-0.5&times; | Yes | 0.8338 &plusmn; 0.0153 | 0.8402 &plusmn; 0.0138 | 0.8311 &plusmn; 0.0172 | 0.887 | 0.9341 | 0.9354 | 0.9346 |
| | ConvNeXt-Atto | Yes | 0.8293 &plusmn; 0.0092 | 0.8386 &plusmn; 0.0116 | 0.8282 &plusmn; 0.0078 | 0.590 | 0.9393 | 0.9406 | 0.9395 |
| | MobileNetV3-Small | Yes | 0.8228 &plusmn; 0.0123 | 0.8293 &plusmn; 0.0086 | 0.8214 &plusmn; 0.0115 | 0.240 | 0.9335 | 0.9342 | 0.9330 |
| | MobileNetV4-Conv-S | Yes | 0.8290 &plusmn; 0.0144 | 0.8269 &plusmn; 0.0130 | 0.8203 &plusmn; 0.0142 | 0.352 | 0.9258 | 0.9275 | 0.9263 |
| | ResNet-18 | Yes | 0.8190 &plusmn; 0.0052 | 0.8282 &plusmn; 0.0066 | 0.8165 &plusmn; 0.0084 | 0.143 | 0.9410 | 0.9411 | 0.9409 |
| Transformer | DeiT-Tiny | Yes | 0.8267 &plusmn; 0.0194 | 0.8251 &plusmn; 0.0080 | 0.8202 &plusmn; 0.0150 | 0.428 | 0.9322 | 0.9338 | 0.9326 |
| Compact | MobileNetV1-0.25&times; | No | 0.8164 &plusmn; 0.0192 | 0.8162 &plusmn; 0.0204 | 0.8126 &plusmn; 0.0213 | 0.199 | 0.9143 | 0.9154 | 0.9145 |
| | PP-LCNet-0.35&times; | No | 0.8110 &plusmn; 0.0121 | 0.8099 &plusmn; 0.0176 | 0.8091 &plusmn; 0.0145 | 0.211 | 0.9023 | 0.9051 | 0.9029 |
| | MicroNet-M0 | No | 0.8104 &plusmn; 0.0254 | 0.8101 &plusmn; 0.0233 | 0.8062 &plusmn; 0.0282 | 0.077 | 0.8637 | 0.8628 | 0.8618 |
| Jujube | Ju-LiteMobileAtt | No | 0.8381 &plusmn; 0.0133 | 0.8350 &plusmn; 0.0149 | 0.8346 &plusmn; 0.0143 | 0.908 | 0.9316 | 0.9326 | 0.9320 |
| | MvANet-1-Tiny | No | 0.8267 &plusmn; 0.0131 | 0.8301 &plusmn; 0.0056 | 0.8264 &plusmn; 0.0090 | 0.536 | 0.9175 | 0.9192 | 0.9181 |
| | JujubeNet | No | 0.8260 &plusmn; 0.0167 | 0.8229 &plusmn; 0.0166 | 0.8218 &plusmn; 0.0156 | 0.323 | 0.9230 | 0.9242 | 0.9233 |
| **Proposed** | **RG-MixNet (Ours)** | **No** | **0.8367 &plusmn; 0.0223** | **0.8361 &plusmn; 0.0227** | **0.8336 &plusmn; 0.0234** | **—** | **0.9283** | **0.9301** | **0.9288** |

---

### Edge Deployment (NVIDIA Jetson Orin Nano Super)

Compiled TensorRT 10.16 FP16 execution at `224 x 224`, batch size 1 with CUDA Graphs enabled (`500` GPU runs, `100` E2E runs, `20 Hz` INA3221 power logging). Every model passed the 60-sample FP16 parity guard against ONNX Runtime FP32 without fallback or throttling.

#### Panel A: Locked 15 W Mode (Larger Baselines)

| Model | Params (M) &darr; | FLOPs (M) &darr; | GPU P50 (ms) &darr; | GPU P99 (ms) &darr; | E2E (ms) &darr; | Pipe (ms) &darr; | Eng. (MB) &darr; | Power (W) &darr; | Energy (mJ) &darr; |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | 11.179 | 3,627.1 | 1.079 | 1.083 | 1.199 | 5.38 | 21.54 | 11.23 | 12.12 |
| JujubeNet | 8.545 | 2,706.7 | 5.431 | 5.438 | 5.552 | 9.56 | 18.75 | 8.90 | 48.34 |
| RepVGG-A0<sup>a</sup> | 7.035 | 2,720.4 | 0.977 | 0.980 | 1.099 | 5.28 | 13.61 | 10.04 | 9.81 |
| DeiT-Tiny | 5.525 | 2,149.3 | 1.802 | 1.809 | 1.927 | 6.07 | 12.63 | 8.63 | 15.55 |
| EfficientNet-B0 | 4.014 | 769.1 | 2.439 | 2.446 | 2.559 | 6.81 | 9.43 | 8.73 | 21.29 |
| ConvNeXt-Atto | 3.376 | 1,094.0 | 2.262 | 2.265 | 2.386 | 6.62 | 7.49 | 8.69 | 19.66 |
| Ju-LiteMobileAtt | 2.160 | 592.2 | 1.561 | 1.566 | 1.687 | 5.70 | 5.41 | 8.62 | 13.46 |
| RG-MixNet (FP32)<sup>a</sup> | 0.084 | 60.5 | 0.742 | 0.746 | 0.867 | 5.10 | 0.89 | 8.35 | 6.19 |
| **RG-MixNet (Ours)<sup>a</sup>** | **0.084** | **60.5** | **0.585** | **0.588** | **0.709** | **4.71** | **0.87** | **7.51** | **4.39** |

#### Panel B: Maximum-Performance Mode (Mobile and Compact Baselines)

| Model | Params (M) &darr; | FLOPs (M) &darr; | GPU P50 (ms) &darr; | GPU P99 (ms) &darr; | E2E (ms) &darr; | Pipe (ms) &darr; | Eng. (MB) &darr; | Power (W) &darr; | Energy (mJ) &darr; |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV4-Conv-S | 2.499 | 369.5 | 0.415 | 0.416 | 0.507 | 4.02 | 5.19 | 12.63 | 5.24 |
| MobileNetV2 | 2.230 | 599.0 | 0.652 | 0.654 | 0.742 | 4.28 | 4.60 | 14.81 | 9.65 |
| MobileNetV3-Small | 1.523 | 111.0 | 0.570 | 0.572 | 0.672 | 4.17 | 4.13 | 11.00 | 6.27 |
| SqueezeNet-1.1 | 0.725 | 526.1 | 0.332 | 0.334 | 0.422 | 3.85 | 1.66 | 13.39 | 4.44 |
| MicroNet-M0 | 0.380 | **5.6** | 0.944 | 0.946 | 1.041 | 4.47 | 1.49 | **9.21** | 8.70 |
| PP-LCNet-0.35&times; | 0.370 | 52.2 | 0.336 | 0.338 | 0.433 | 3.90 | 1.71 | 10.71 | 3.60 |
| ShuffleNetV2-0.5&times; | 0.347 | 78.9 | 0.622 | 0.624 | 0.720 | 4.16 | 1.36 | 10.53 | 6.55 |
| MobileNetV1-0.25&times; | 0.214 | 81.6 | **0.198** | **0.199** | **0.290** | **3.74** | **0.61** | 11.49 | **2.28** |
| MvANet-1-Tiny | 0.156 | 4,334.3 | 4.672 | 4.686 | 4.761 | 8.17 | 0.71 | 19.74 | 92.24 |
| **RG-MixNet (Ours)<sup>a</sup>** | **0.084** | 60.5 | 0.364 | 0.366 | 0.463 | 3.89 | 0.87 | 11.23 | 4.09 |

<sub><sup>a</sup> Analytically fused prior to ONNX export. Comparisons are restricted within each clock-locked power mode, with RG-MixNet profiled in both panels as the matched reference. In Panel A (15 W), RG-MixNet achieves statistically significantly lower GPU latency (`p < 0.001`, two-sided Welch's *t*-test over 500 runs) than all 7 baselines; in Panel B (MAXN), it is significantly faster (`p < 0.001`) than 6 of 9 baselines.</sub>

<p align="center">
  <img src="images/jetson_profile.png" width="90%" alt="RG-MixNet Pipeline Breakdown and 120s Thermal Soak"/>
</p>

> **Figure 4.** End-to-end pipeline latency breakdown (a) and 120 s open-bench thermal soak at 15 W (b) of **RG-MixNet** on Jetson Orin Nano Super (steady ~1,706 FPS GPU throughput, zero thermal throttling).

---

### Ablation Study

Controlled single-seed component, stage-placement, and channel-width ablations relative to the full RG-MixNet architecture (`Params` denote five-class post-fusion complexity):

| Group | Variant | CLI Name | MRDW | GCM | Gate | Params (K) &darr; | FLOPs (M) &darr; | Our Dataset *F*<sub>1</sub> &uarr; | Jujube12000 *F*<sub>1</sub> &uarr; | Mean *F*<sub>1</sub> &uarr; |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Component | Plain inverted residual | `rg_mixnet_plain` | &times; | &times; | &times; | 25.5 | **48.2** | 0.8372 | 0.9131 | 0.8751 |
| | Without GCM (CNN backbone only) | `rg_mixnet_no_gcm` | &check; | &times; | &times; | **25.2** | **48.2** | 0.8538 | 0.9140 | 0.8839 |
| | Without GCM channel gate | `rg_mixnet_no_gate` | &check; | &check; | &times; | 57.9 | 60.4 | 0.8420 | 0.9219 | 0.8819 |
| | Static 3 &times; 3 depthwise (no MRDW) | `rg_mixnet_no_mrdw` | &times; | &check; | &check; | 84.2 | 60.5 | 0.8434 | 0.9307 | 0.8871 |
| | With additional external SE at Stage 3 | `rg_mixnet_plus_se` | &check; | &check; | &check; | 85.0 | 60.5 | 0.8594 | 0.9282 | 0.8938 |
| Placement | Move GCM to Stage 2 (28&sup2;) | `rg_mixnet_gcm_s2` | &check; | &check; | &check; | 35.5 | 57.1 | 0.8493 | 0.9294 | 0.8894 |
| | GCM in refinement block only (14&sup2;) | `rg_mixnet_gcm_refiner` | &check; | &check; | &check; | 62.2 | 55.9 | 0.8398 | 0.9220 | 0.8809 |
| | GCM in Stages 2 and 3 (28&sup2;, 14&sup2;) | `rg_mixnet_gcm_s23` | &check; | &check; | &check; | 94.2 | 69.4 | 0.8369 | **0.9309** | 0.8839 |
| | GCM in all stages (Stages 1--3) | `rg_mixnet_gcm_all` | &check; | &check; | &check; | 97.3 | 80.9 | 0.8475 | 0.9225 | 0.8850 |
| Scaling | Expanded channel width (0.75&times;) | `rg_mixnet_w075` | &check; | &check; | &check; | 167.5 | 134.7 | 0.8429 | 0.9305 | 0.8867 |
| | Expanded channel width (1.00&times;) | `rg_mixnet_w100` | &check; | &check; | &check; | 272.4 | 164.5 | 0.8301 | 0.9284 | 0.8793 |
| **Full** | **RG-MixNet (full)** | `rg_mixnet` | **&check;** | **&check;** | **&check;** | 83.9 | 60.5 | **0.8686** | 0.9288 | **0.8987** |

---

### Visual Interpretability, Mechanism & Failure Cases

<p align="center">
  <img src="images/gradcam_ours.png" width="92%" alt="Grad-CAM Comparison on Our Dataset"/>
</p>

> **Figure 5.** Grad-CAM comparison of the top five baselines and **RG-MixNet** (rightmost column) on our curated jujube dataset.

<p align="center">
  <img src="images/gradcam_jujube12000.png" width="92%" alt="Grad-CAM Comparison on Jujube12000"/>
</p>

> **Figure 6.** Grad-CAM comparison of the top five baselines and **RG-MixNet** (rightmost column) on unmasked conveyor imagery from Jujube12000.

<p align="center">
  <img src="images/mechanism.png" width="92%" alt="Stage-Wise Activations and GCM Channel Gates"/>
</p>

> **Figure 7.** Stage-wise activation progression from local MRDW edge filtering to deep GCM localisation (a), alongside learned class-conditioned GCM sigmoid channel-gate profiles on our dataset (b) and Jujube12000 (c).

<p align="center">
  <img src="images/confusion_matrices.png" width="92%" alt="Confusion Matrices on Both Datasets"/>
</p>

> **Figure 8.** Normalised confusion matrices of **RG-MixNet** on our dataset (a) and Jujube12000 (b).

<p align="center">
  <img src="images/failure_cases.png" width="90%" alt="Representative Misclassified Specimens"/>
</p>

> **Figure 9.** Representative misclassified specimens of **RG-MixNet** highlighting visible-spectrum chromatic overlap between early surface mould and darkened cavities or wrinkles.

---

## Pretrained Weights & Logs

Multi-seed model checkpoints (`.pth`), ablation checkpoints, training histories, and benchmark logs are archived on Hugging Face:

- **Hugging Face Hub**: [https://huggingface.co/datasets/doantrongthai/juformer](https://huggingface.co/datasets/doantrongthai/juformer)

---

## Installation

```bash
git clone https://github.com/doantrongthai/jujube_rgmixnet.git
cd jujube_rgmixnet
pip install -r requirements.txt
```

For NVIDIA Jetson Orin Nano Super deployment (requires NVIDIA JetPack with TensorRT and CUDA runtime pre-installed):

```bash
pip install -r jetson_deploy/requirements-jetson.txt
```

---

## Usage

### 1. Train & Evaluate RG-MixNet (5-Seed Benchmark)

```bash
# Our curated 5-class dataset (5-seed protocol)
python train.py --dataset jujube_ours --model rg_mixnet --seed 1 2 3 4 5

# Public Jujube12000 6-class benchmark
python train.py --dataset jujube12000 --model rg_mixnet --seed 1
```

Any of the 16 benchmark baselines (`efficientnet_b0`, `mobilenet_v2`, `repvgg_a0`, `squeezenet1_1`, `shufflenet_v2_x0_5`, `convnext_atto`, `mobilenet_v3_small`, `mobilenetv4_conv_small`, `resnet18`, `deit_tiny_patch16_224`, `mobilenetv1_025`, `lcnet_035`, `micronet_m0`, `ju_lite_mobile_att`, `mvanet_1_tiny`, `jujubenet`) can be passed to `--model`. Pass `--no-pretrained` to disable ImageNet-1K initialisation.

### 2. Architectural Ablation Variants

```bash
python train.py --dataset jujube_ours --model rg_mixnet_no_gcm --seed 1
python train.py --dataset jujube_ours --model rg_mixnet_no_mrdw --seed 1
python train.py --dataset jujube_ours --model rg_mixnet_gcm_s2 --seed 1
```

### 3. Unified Evaluation & Paired Statistical Significance Tests

```bash
python eval.py --dataset jujube_ours --runs-dir runs/jujube_ours --reference rg_mixnet --min-seeds 5
```

### 4. Profile Post-Fusion Complexity & Export to ONNX

```bash
# Count post-fusion parameters and FLOPs across all 17 paper models
python count_flops.py --num-classes 5 --include-ablations

# Fuse MRDW analytically and export self-contained ONNX (opset 13) with ORT parity check
python export.py \
  --model rg_mixnet \
  --weights runs/jujube_ours/rg_mixnet/cross_entropy/seed_1/best.pth \
  --size 224 \
  --opset 13
```

### 5. Grad-CAM & Mechanism Visualisation

```bash
python visualize.py --dataset jujube_ours --model rg_mixnet --seed 1 --n-samples 3
```

### 6. NVIDIA Jetson Orin Nano TensorRT Profiling

```bash
cd jetson_deploy
sudo bash setup_jetson_clocks.sh 15W
python3 benchmark_jetson.py \
  --onnx ../outputs/onnx/rg_mixnet_224x224.onnx \
  --test-dir ../data/jujube_ours_test \
  --precision fp16 \
  --soak-seconds 120
```

---

## Project Structure

```text
jujube_rgmixnet/
├── README.md                           # Project documentation, benchmarks, figures, and usage guide
├── LICENSE                             # MIT License
├── requirements.txt                    # Python training, evaluation, and ONNX export dependencies
├── train.py                            # Single-seed and 5-seed deterministic training/evaluation entry point
├── eval.py                             # Unified checkpoint evaluator and paired statistical test generator
├── export.py                           # Analytical MRDW/RepVGG fusion and self-contained ONNX opset-13 exporter
├── visualize.py                        # Grad-CAM, stage feature maps, attention weights, and confusion matrices
├── count_flops.py                      # Post-fusion parameter and FLOPs profiler
├── download_data.py                    # Automatic dataset downloader (jujube_ours and jujube12000)
├── configs/
│   ├── jujube_ours.yaml                # Curated 5-class jujube dataset hyperparameters
│   └── jujube12000.yaml                # Public 6-class Jujube12000 hyperparameters
├── images/                             # High-resolution paper figures embedded in README.md
├── models/
│   ├── __init__.py                     # Unified model registry (build_model / get_model)
│   ├── rg_mixnet.py                    # Proposed RG-MixNet (MRDW + GCM) and 11 paper ablation variants
│   ├── efficientnet_b0.py ... resnet18.py  # 9 ImageNet-1K pretrained convolutional backbones
│   ├── deit_tiny_patch16_224.py        # ImageNet-1K pretrained vision transformer baseline
│   ├── mobilenetv1_025.py, lcnet_035.py, micronet_m0.py  # 3 compact baselines
│   └── ju_lite_mobile_att.py, mvanet.py, jujubenet.py    # 3 jujube-specific baselines
├── data/
│   ├── __init__.py
│   └── dataset.py                      # Fixed 70:15:15 raw-image stratified split with SHA-256 provenance
├── loss/
│   ├── __init__.py
│   └── cross_entropy.py                # Inverse-frequency class-weighted cross-entropy loss
├── utils/
│   ├── __init__.py
│   ├── deploy.py                       # Structural re-parameterisation and FLOPs/MACs measurement
│   ├── logger.py                       # Per-epoch and multi-seed logging
│   ├── metrics.py                      # Macro P, R, F1, AUC-ROC, MCC, Cohen's kappa, confusion matrix
│   └── reproducibility.py              # Strict deterministic seeding and environment metadata
└── jetson_deploy/
    ├── requirements-jetson.txt         # Minimal Jetson Orin Nano runtime dependencies
    ├── setup_jetson_clocks.sh          # Clock-locking script for MAXN_SUPER and 15W power modes
    ├── jetson_core.py                  # Zero-PyCUDA TensorRT 10.x runner, CUDA Graphs, INA3221 power & soak
    └── benchmark_jetson.py             # Standalone Jetson TensorRT FP16/FP32 benchmarking CLI
```

---

## Citation

If you find this repository or our pretrained weights helpful for your research, please consider citing:

```bibtex
@article{doan2026rgmixnet,
  title   = {RG-MixNet: An ultra-lightweight re-parameterised gated mixer network for real-time postharvest jujube defect classification on embedded edge hardware},
  author  = {Doan, Trong Thai and Nguyen, Tien Duy and Hoang, Manh Cuong},
  journal = {Postharvest Biology and Technology},
  year    = {2026}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
