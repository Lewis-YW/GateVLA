# InfoGainVLA

**Action-Guided Attention Gating for Efficient Multi-View Visual Token Selection**

InfoGainVLA is a lightweight, action-guided approach to visual token selection in vision-language-action (VLA) models. It trains an **Action-Guided Token Prioritizer (AGTP)** while keeping the pretrained VLA backbone frozen, and uses attention-logit gating to connect token selection with downstream action supervision.

At inference, InfoGainVLA performs **global Hard Top-K selection** over front and wrist observations: the total visual-token budget remains **fixed**, while the allocation between camera views adapts to their action relevance.

<p align="center">
  <img src="assets/infogainvla_overview.png" alt="InfoGainVLA framework: inference and action-guided AGTP training" width="100%" />
</p>
<p align="center"><em>Fig. 1. Overview of InfoGainVLA: multi-view inference and AGTP training.</em></p>

## Method

### Action-Guided Token Prioritizer (AGTP)

AGTP combines **local spatial cues** from a 3×3 depthwise convolution with **global context** from pooled visual features and an MLP to estimate per-token action relevance. The scorer operates jointly over the multi-view visual sequence.

<p align="center">
  <img src="assets/agtp_architecture.png" alt="AGTP spatial-global token scoring architecture" width="85%" />
</p>
<p align="center"><em>Fig. 2. Architecture of the Action-Guided Token Prioritizer.</em></p>

### Differentiable attention gating

During training, SoftTopK produces continuous selection weights. These weights are converted to additive **attention-logit biases on visual keys**, permitting gradients from action-level objectives to reach the scorer. **Ground-truth action fidelity** and **dense-teacher consistency** provide the optimization signals. At inference, the model uses physical Hard Top-K selection rather than soft gating.

<p align="center">
  <img src="assets/attention_gating.png" alt="SoftTopK-to-attention-logit gating and gradient propagation" width="85%" />
</p>
<p align="center"><em>Fig. 3. Differentiable attention gating for action-guided token selection.</em></p>

### Adaptive multi-view token allocation

For the OpenVLA-OFT setting, the two cameras provide **512 initial visual tokens** (256 front + 256 wrist). The experiments evaluate **K = 64, 96, and 128** retained tokens, corresponding to **87.5%, 81.25%, and 75% pruning**. The global budget stays constant at each setting; InfoGainVLA does **not** adjust the total budget from one control step to the next.

<p align="center">
  <img src="assets/multiview_selection.png" alt="Front/wrist multi-view token selection: original, InfoGainVLA, FastVLA and VLA-Pruner in wrist-dominant and front-dominant examples" width="100%" />
</p>
<p align="center"><em>Fig. 4. Multi-view token selection on the LIBERO-Spatial bowl-to-plate task. The left example is wrist-dominant (Front &lt; Wrist); the right is front-dominant (Front &gt; Wrist). Black regions denote pruned visual tokens. Figure cropped directly from the manuscript.</em></p>

<!-- INFOGAINVLA_VIDEO_DEMOS_START -->
## Video Demonstrations

### LIBERO Simulation

The two simulation demos are shown side by side. Each preview is animated; click it to open the full MP4.

<table>
  <tr>
    <th align="center" width="50%">Simulation — K64</th>
    <th align="center" width="50%">Simulation — K128</th>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="videos/libero_k64_task01_demo.mp4">
        <img src="assets/demos/libero_k64_task01_preview.gif" alt="LIBERO simulation K64: front and wrist views with token pruning" width="100%" />
      </a>
    </td>
    <td align="center" width="50%">
      <a href="videos/libero_k128_task01_demo.mp4">
        <img src="assets/demos/libero_k128_task01_preview.gif" alt="LIBERO simulation K128: front and wrist views with token pruning" width="100%" />
      </a>
    </td>
  </tr>
  <tr>
    <td align="center"><a href="videos/libero_k64_task01_demo.mp4">View original MP4 (K64)</a></td>
    <td align="center"><a href="videos/libero_k128_task01_demo.mp4">View original MP4 (K128)</a></td>
  </tr>
</table>

### Real-Robot Experiments

Four-task manipulation demonstration on the Franka FR3 robot.

<p align="center">
  <a href="videos/franka_four_task_demo.mp4">
    <img src="assets/demos/franka_four_task_preview.gif" alt="Real-robot four-task demonstration" width="100%" />
  </a>
</p>
<p align="center"><a href="videos/franka_four_task_demo.mp4">Watch Real-Robot Demo</a></p>

<!-- INFOGAINVLA_VIDEO_DEMOS_END -->

## Experimental Results

The following are **complete tables cropped directly from the provided InfoGainVLA manuscript materials**—including all comparison methods, task-suite success rates, token counts, LLM FLOPs, end-to-end latency, and speedup. Numerical results have **not** been manually retyped or recomputed for the README.

### OpenVLA-OFT · LIBERO benchmark

<p align="center">
  <img src="assets/table1_openvla_oft.png" alt="Paper Table I: complete OpenVLA-OFT LIBERO results comparing dense baseline, all pruning methods, and InfoGainVLA K128, K96, K64" width="100%" />
</p>
<p align="center"><em>Table I (manuscript, p. 4). Comparison of visual-token pruning methods on LIBERO using OpenVLA-OFT; evaluated on RTX 5090.</em></p>

### Cross-architecture generalization

**StarVLA-α (RTX 5090).** The base model uses a spatially merged 128-token visual representation in the manuscript configuration; results below include pruning to 32 tokens.

<p align="center">
  <img src="assets/table2_starvla_alpha.png" alt="Paper Table II: complete StarVLA-alpha results including all compared methods and four LIBERO suites" width="100%" />
</p>
<p align="center"><em>Table II (manuscript, p. 5). Generalization results using StarVLA-α.</em></p>

**π0.5 (RTX 5080).** The manuscript evaluates a shared AGTP trained across the four LIBERO suites.

<p align="center">
  <img src="assets/table3_pi05.png" alt="Paper Table III: complete pi0.5 results including all compared methods and four LIBERO suites" width="100%" />
</p>
<p align="center"><em>Table III (manuscript, p. 5). Generalization results using π0.5.</em></p>

### Real-world manipulation · Franka FR3

Real-world evaluation uses fine-tuned OpenVLA-OFT on NVIDIA Jetson Thor, with 40 trials per task for each method across four manipulation tasks.

<p align="center">
  <img src="assets/table_real_robot.webp" alt="Real-world results on Franka FR3 comparing dense OpenVLA-OFT and InfoGainVLA at 75% pruning, including per-task success rates, average success rate, LLM TFLOPs, end-to-end latency and speedup" width="100%" />
</p>
<p align="center"><em>Real-world experimental results from the supplied manuscript table.</em></p>

> **Manuscript vs. released code.** These screenshots reproduce the experimental results in the uploaded manuscript draft. This repository provides the **OpenVLA-OFT** integration, but the 12 trained AGTP scorer checkpoints have been **temporarily withdrawn** and are not included in the current branch. The **StarVLA-α** and **π0.5** implementations and weights are not included. The reported benchmark tables are separate from the integration smoke test below.

## Code and checkpoint availability

```text
InfoGainVLA/
├── README.md
├── assets/
│   ├── infogainvla_overview.png
│   ├── agtp_architecture.png
│   ├── attention_gating.png
│   ├── multiview_selection.png
│   ├── table1_openvla_oft.png
│   ├── table2_starvla_alpha.png
│   ├── table3_pi05.png
│   └── table_real_robot.webp
├── train_infogainvla.py
├── eval_infogainvla.py
├── attention_gate.py
├── scorer_runtime.py
├── gt_priority_grad.py
├── infogainvla_modules/
│   ├── __init__.py
│   ├── scorer.py
│   └── scorer_train_utils.py
```

**Checkpoint availability:** The 12 final AGTP scorer weights (K64/K96/K128 × Spatial/Object/Goal/Long10) are **temporarily unavailable** in this repository. Model architecture, training/evaluation code, paper figures, videos, and reported benchmark results remain available. Full VLA backbone weights and LIBERO datasets are also not distributed here.

## Evaluation

InfoGainVLA is integrated with a **modified OpenVLA-OFT / Prismatic research environment**, including the LIBERO benchmark and suite-finetuned OpenVLA-OFT checkpoints. The repository is **not a standalone VLA policy**, and the packaged code has not been validated against an unmodified upstream OpenVLA-OFT installation.

For example, evaluate a K128 Spatial scorer **after obtaining a compatible checkpoint separately** (the checkpoint is not included in this repository):

```bash
python3 eval_infogainvla.py \
  --suite spatial \
  --global-k 128 \
  --checkpoint /path/to/agtp_k128_spatial.pt \
  --model-root /path/to/openvla-oft-models \
  --episodes-per-task 50 \
  --seed 1 \
  --output results/spatial_k128
```

The model root should contain the suite-specific model `openvla-7b-oft-finetuned-libero-<suite>`. Use `--suite 10` for LIBERO-Long10. The underlying OpenVLA-OFT initialization may rewrite base model configuration and Python source files, so use a **writable working copy** of the base model.

### Training

```bash
python3 train_infogainvla.py --help
```

The training entry point accepts suite, global budget, optimization steps, and model/data paths. Different released checkpoints may follow different training schedules. **The packaged training entry point passed syntax and CLI checks but has not undergone a complete post-packaging training reproduction.**

### Integration verification

All **12** final scorer checkpoints passed strict loading and scorer-forward checks before being temporarily withdrawn; global Hard Top-K selection was unit-tested for **K64/K96/K128**. The packaged K128 Spatial evaluator additionally completed a **10-episode LIBERO smoke test (10/10 successes, 130 policy queries, seed 42)**. This short test checks integration only and is **not** a substitute for the full LIBERO benchmark results shown above.

## Manuscript

*InfoGainVLA: Action-Guided Attention Gating for Efficient Multi-View Visual Token Selection.* The displayed figures and experimental tables are extracted from the supplied manuscript materials and should be refreshed if the manuscript changes. The implementation builds on OpenVLA-OFT and LIBERO; see those projects for their dependencies, licenses and citation information.
