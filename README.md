# GateVLA

**Action-Guided Attention Gating for Efficient Multi-View Visual Token Selection**

GateVLA is a lightweight, action-guided visual token selection framework for vision-language-action (VLA) policies. A small **Action-Guided Token Prioritizer (AGTP)** ranks visual tokens across camera views, while differentiable attention gating connects token prioritization to downstream action supervision. At inference, **global Hard Top-K** retains a fixed number of tokens and adaptively distributes that budget between views.

**Highlights:** 0.725M trainable AGTP parameters · frozen pretrained VLA backbone · fixed global budget with adaptive multi-view allocation · checkpoint budgets **K64 / K96 / K128** for OpenVLA-OFT.

<p align="center">
  <img src="assets/gatevla_overview.png" alt="GateVLA framework: inference with multi-view global token selection and AGTP training with attention gating" width="100%" />
</p>
<p align="center"><em>Fig. 1 (manuscript). GateVLA inference and action-guided AGTP training.</em></p>

> **Status.** This repository provides the OpenVLA-OFT integration and 12 selected final AGTP checkpoints. Tables below reproduce the results reported in the current GateVLA manuscript draft. The StarVLA-α and π0.5 results describe cross-architecture experiments in that manuscript; their implementation and weights are **not included** in this repository. Manuscript values are distinct from the integration smoke test described below.

## What GateVLA does

The OpenVLA-OFT configuration used here starts with **512 visual tokens** from two cameras (256 front + 256 wrist). AGTP predicts token importance jointly, and the highest-scoring **K** tokens are selected across both views, rather than allocating K/2 tokens to each camera.

| Global budget | Tokens retained | Tokens pruned | Pruning ratio |
|:---:|---:|---:|---:|
| **K128** | 128 / 512 | 384 | **75.00%** |
| **K96** | 96 / 512 | 416 | **81.25%** |
| **K64** | 64 / 512 | 448 | **87.50%** |

The **total budget remains fixed** for each inference setting. Only the distribution between front-view and wrist-view tokens changes with the observation; GateVLA does **not** vary the total number of tokens across control steps.

## Method

### Action-Guided Token Prioritizer (AGTP)

AGTP combines spatial information and global context to predict action relevance. Its spatial branch uses a **3×3 depthwise convolution**; its global branch uses pooling and an MLP. The resulting scores determine the globally selected tokens.

<p align="center">
  <img src="assets/agtp_architecture.png" alt="AGTP spatial branch, global context branch and token importance scoring" width="74%" />
</p>
<p align="center"><em>Fig. 2 (manuscript). Spatial-global architecture of AGTP.</em></p>

### Differentiable attention gating

During training, a SoftTopK relaxation produces continuous selection weights. GateVLA converts these weights into an **additive attention-logit bias** for visual keys, allowing action-level gradients to reach AGTP. At inference, the learned scores drive **physical Hard Top-K selection**. The method is designed to reduce the discrepancy between the soft training path and the hard inference path.

<p align="center">
  <img src="assets/attention_gating.png" alt="Differentiable attention gating from SoftTopK weights to additive attention biases in the frozen VLA" width="74%" />
</p>
<p align="center"><em>Fig. 3 (manuscript). Differentiable attention gating and action-gradient propagation.</em></p>

The training objective combines ground-truth action fidelity with dense-teacher consistency. **GT-Priority** projects away conflicting teacher-gradient components and caps the auxiliary contribution relative to the ground-truth gradient. The pretrained VLA backbone remains frozen while AGTP is optimized.

## Main results: OpenVLA-OFT on LIBERO

Results below are transcribed from **Table I of the current manuscript draft**. Success rates (SR) are percentages; the average is across LIBERO-Spatial, Object, Goal, and Long10. The manuscript specifies **three random seeds, each with 500 episodes per suite**. Latency is end-to-end policy inference time, including token selection overhead, and speedup is relative to dense OpenVLA-OFT on the same RTX 5090 setup.

| Method | Visual tokens | Spatial SR ↑ | Object SR ↑ | Goal SR ↑ | Long10 SR ↑ | Avg. SR ↑ | LLM TFLOPs ↓ | E2E latency ↓ | Speedup ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenVLA-OFT (dense) | 512 | 97.6 | 97.5 | 97.6 | 94.4 | 96.8 | 3.998 | 86.96 ms | 1.00× |
| **GateVLA (K128; 75% pruning)** | **128** | **98.9** | **97.9** | **97.6** | **93.7** | **97.0** | **1.402** | **48.73 ms** | **1.78×** |
| **GateVLA (K96; 81.25% pruning)** | **96** | **98.8** | **97.4** | **97.4** | **92.8** | **96.6** | **1.215** | **47.36 ms** | **1.84×** |
| **GateVLA (K64; 87.5% pruning)** | **64** | **98.3** | **98.1** | **96.6** | **90.4** | **95.9** | **1.001** | **46.03 ms** | **1.89×** |

At **K128**, GateVLA achieves **97.0%** average SR with a **1.78×** E2E speedup. At the more aggressive **K64**, it retains **95.9%** average SR and reaches **1.89×** speedup. These values are manuscript results, **not** measurements from the short smoke test.

### Qualitative multi-view token selection

<p align="center">
  <img src="assets/multiview_selection.png" alt="Qualitative GateVLA multi-view token selection compared with FastVLA and VLA-Pruner for bowl-to-plate placement" width="100%" />
</p>
<p align="center"><em>Fig. 4 (manuscript). LIBERO-Spatial bowl-to-plate task. Black regions are pruned visual tokens; the two examples illustrate wrist-dominant and front-dominant allocations.</em></p>

In the left example, the wrist camera is more informative and receives more retained tokens. In the right example, the front camera provides clearer placement information and receives more tokens. The global budget stays unchanged in both cases.

## Cross-architecture generalization (manuscript only)

The following results come from **Tables II–III** of the manuscript draft. The released repository does **not** contain StarVLA-α or π0.5 training/evaluation integrations or their corresponding AGTP checkpoints.

| Backbone / hardware | Method | Retained visual tokens | Avg. LIBERO SR ↑ | LLM TFLOPs ↓ | E2E latency ↓ | Speedup ↑ |
|---|---|---:|---:|---:|---:|---:|
| StarVLA-α / RTX 5090 | Dense | 128 | 98.0 | 1.513 | 36.9 ms | 1.00× |
| StarVLA-α / RTX 5090 | **GateVLA** | **32** | **97.4** | **0.857** | **31.4 ms** | **1.18×** |
| π0.5 / RTX 5080 | Dense | 512 | 96.2 | 3.339 | 46.4 ms | 1.00× |
| π0.5 / RTX 5080 | **GateVLA** | **128** | **95.1** | **1.820** | **28.7 ms** | **1.62×** |

For StarVLA-α, the initial 128-token representation is already spatially compressed; GateVLA retains 32 tokens. For π0.5, the manuscript describes a **single shared AGTP** trained across all four LIBERO suites.

## Ablation highlights

**Spatial and global context.** Table IV of the manuscript evaluates the AGTP branches and adaptive camera allocation. At **87.5% pruning**, the average SR drops from **95.9%** (full GateVLA) to **94.3%** without the spatial branch, **94.1%** without global context, and **94.7%** without adaptive allocation.

**Attention-logit gating.** Table V evaluates soft-to-hard action discrepancy (SHAD) on LIBERO-Long10. At **87.5% pruning**, attention-logit gating yields **SHAD = 0.038** and **SR = 90.4%**, compared with **SHAD = 0.047** and **SR = 86.8%** for black-embedding gating. Smaller SHAD indicates closer action predictions between soft gating and physical hard pruning.

**GT-Priority optimization.** The gradient-level design is compared with teacher-only, ground-truth-only, and teacher-priority alternatives:

<p align="center">
  <img src="assets/gt_priority_ablation.png" alt="GT-Priority optimization ablation comparing Only-T, Only-GT, T-priority and GT-Priority at 75 and 87.5 percent pruning" width="90%" />
</p>
<p align="center"><em>Fig. 5 (manuscript). GT-Priority reaches 97.0% and 95.9% average SR at 75% and 87.5% pruning, respectively.</em></p>

## Repository contents

```text
GateVLA/
├── README.md
├── assets/                       # Figures extracted from the manuscript
│   ├── gatevla_overview.png
│   ├── agtp_architecture.png
│   ├── attention_gating.png
│   ├── multiview_selection.png
│   └── gt_priority_ablation.png
├── train_gatevla.py             # AGTP training entry point
├── eval_gatevla.py              # Global Hard Top-K LIBERO evaluator
├── attention_gate.py            # Differentiable attention-logit gating
├── scorer_runtime.py            # Scorer construction / checkpoint loading
├── gt_priority_grad.py          # GT-Priority gradient utilities
├── gatevla_modules/
│   ├── __init__.py
│   ├── scorer.py
│   └── scorer_train_utils.py
└── checkpoints/
    ├── k64/                      # spatial, object, goal, long10
    ├── k96/                      # spatial, object, goal, long10
    └── k128/                     # spatial, object, goal, long10
```

Twelve selected final OpenVLA-OFT AGTP checkpoints are supplied. The repository intentionally excludes full VLA backbone weights, LIBERO datasets, historical experiments, intermediate checkpoints, and ablation implementations.

## Environment and evaluation

This code targets a **modified OpenVLA-OFT / Prismatic research environment** with PyTorch, CUDA, the LIBERO benchmark, and the corresponding suite-finetuned OpenVLA-OFT base models. It is **not a standalone VLA implementation** and has not been validated against an unmodified upstream OpenVLA-OFT installation.

Example evaluation of **K128** on LIBERO-Spatial:

```bash
python3 eval_gatevla.py \
  --suite spatial \
  --global-k 128 \
  --checkpoint checkpoints/k128/spatial.pt \
  --model-root /path/to/openvla-oft-models \
  --episodes-per-task 50 \
  --seed 1 \
  --output results/spatial_k128
```

The `--model-root` directory must contain suite-specific checkpoints named `openvla-7b-oft-finetuned-libero-<suite>`. For LIBERO-Long10, pass `--suite 10`. The original OpenVLA-OFT initialization may **rewrite `config.json` and model-source files**; evaluate using a writable working copy of the base model, rather than altering the source weights directory.

### Training entry point

```bash
python3 train_gatevla.py --help
```

For example, the CLI accepts `--suite spatial --global-k 128 --steps 2000 --output /path/to/run`, alongside model/data root settings. Specific training schedules vary between supplied checkpoints. **The migrated training entry point has passed syntax and CLI checks but has not been revalidated through a complete training run after packaging.**

### Integration smoke test (separate from manuscript results)

The packaged **K128 / LIBERO-Spatial** evaluator completed **10/10 successful episodes**, one episode per task, with **130 policy queries** at seed 42. All 12 scorer checkpoints passed strict state-dictionary loading and forward tests; K64, K96, and K128 also passed isolated global Hard Top-K checks. The 10-episode smoke test is only an integration check and **should not be interpreted as a statistically meaningful benchmark SR**.

## Manuscript and acknowledgments

Figures 1–5 and the numerical tables above are reproduced from the provided **GateVLA manuscript draft**, *“GateVLA: Action-Guided Attention Gating for Efficient Multi-View Visual Token Selection.”* They should be updated if the manuscript changes. The implementation builds on OpenVLA-OFT and LIBERO; please consult those projects for their own dependencies, licenses, and citation requirements.
