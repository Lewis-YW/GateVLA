# GateVLA

**Action-Guided Attention Gating for Efficient Multi-View Visual Token Selection**

GateVLA is a lightweight visual token selection approach for Vision-Language-Action (VLA) models.

It selects action-relevant visual tokens using a trainable scorer and attention gating, enabling efficient policy inference while preserving task performance.

## Overview

GateVLA operates on two visual observations:

- Front camera: 256 visual tokens
- Wrist camera: 256 visual tokens

The method selects the globally highest-scoring K tokens across both views.

Supported checkpoint budgets:

| Budget | Retained tokens | Pruning ratio |
|---|---:|---:|
| K64 | 64 / 512 | 87.50% |
| K96 | 96 / 512 | 81.25% |
| K128 | 128 / 512 | 75.00% |

The **total token budget is fixed** for a given inference configuration. The allocation between front and wrist observations can vary according to the predicted token scores.

GateVLA does not use a dynamically changing total token budget across control steps.

## Repository Structure

```text
GateVLA/
├── train_gatevla.py
├── eval_gatevla.py
├── attention_gate.py
├── scorer_runtime.py
├── gt_priority_grad.py
├── gatevla_modules/
│   ├── __init__.py
│   ├── scorer.py
│   └── scorer_train_utils.py
└── checkpoints/
    ├── k64/
    ├── k96/
    └── k128/
```

## Method

GateVLA uses an action-guided scorer to identify task-relevant visual tokens.

The scorer combines spatial information and global context to estimate token importance.

During training, differentiable attention gating enables gradient-based optimization of token selection under action-based supervision.

The training objective incorporates ground-truth action supervision and teacher-action preservation.

During inference, global Hard Top-K selection physically retains exactly K visual tokens.

The total token budget remains fixed, while the allocation between front and wrist views is adaptive.

## Requirements

GateVLA is implemented within a modified OpenVLA-OFT research environment.

Required components include:

- Python 3.10
- PyTorch with CUDA support
- Compatible OpenVLA-OFT implementation
- LIBERO benchmark and assets
- OpenVLA-OFT LIBERO-finetuned base checkpoints

The complete VLA backbone weights and LIBERO datasets are not included in this repository.

The current implementation depends on the corresponding OpenVLA-OFT inference interfaces.

## Evaluation

The unified evaluation script supports K64, K96, and K128.

Example: LIBERO-Spatial evaluation using K128.

    python3 eval_gatevla.py \
      --suite spatial \
      --global-k 128 \
      --checkpoint checkpoints/k128/spatial.pt \
      --model-root /path/to/base-models \
      --episodes-per-task 50 \
      --seed 1 \
      --output results/spatial_k128

The model root must contain the corresponding suite-specific OpenVLA-OFT base checkpoint.

For LIBERO-Long10, use `--suite 10`.

Note that the OpenVLA-OFT model initialization procedure may modify configuration files. A writable copy of the base checkpoint is recommended.

## Training

The main training entry point is:

    python3 train_gatevla.py --help

The training script supports configurable LIBERO suites, global token budgets, optimization steps, learning rates, and checkpoint intervals.

Training requires the corresponding OpenVLA-OFT environment and LIBERO training datasets.

Different released checkpoints may use different training schedules.

## Verification

All 12 final GateVLA scorer checkpoints passed strict state-dictionary loading and forward-pass verification.

Global Hard Top-K selection was verified for K64, K96, and K128.

An end-to-end LIBERO-Spatial smoke test using GateVLA K128 completed successfully:

- Tasks: 10
- Episodes per task: 1
- Successful episodes: 10/10
- Total policy queries: 130
- Global visual token budget: 128/512
- Pruning ratio: 75%

This smoke test verifies integration and does not replace full benchmark evaluation.

## Repository Scope

This repository contains:

- Main GateVLA training implementation
- Unified LIBERO evaluation implementation
- Attention gating and scorer modules
- Twelve selected final scorer checkpoints

Historical experiments, ablation implementations, intermediate checkpoints, and baseline implementations are intentionally excluded.
