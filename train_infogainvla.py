#!/usr/bin/env python3
"""
M3 Global Dynamic Token Budget Training.

Front Camera: 256 tokens
Wrist Camera: 256 tokens

Total: 512 tokens
Global budget: K=64

Architecture:
    Original SpatialGlobalMLPScorer

Training:
    STRICT F3: 100% LapSum Soft Top-K + attention logit key gate (no Hard/STE)
    F1 GT-first gradient conflict surgery (no Reference):
      separate GL and Teacher L1 gradients, project Teacher if conflicting,
      cap auxiliary contribution, combine once after all microbatches.

No Gaussian.
No Fourier.
No Semantic Supervision.
No Interaction Head.

Only the M3 scorer is trained.
The OpenVLA-OFT policy is frozen.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForVision2Seq,
    AutoProcessor,
)

from experiments.robot.openvla_utils import (
    update_auto_map,
    check_model_logic_mismatch,
    find_checkpoint_file,
    load_component_state_dict,
)

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction

from prismatic.extern.hf.processing_prismatic import (
    PrismaticImageProcessor,
    PrismaticProcessor,
)

from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.backbones.llm.prompting import PurePromptBuilder

from scorer_runtime import SpatialGlobalMLPScorer
from gt_priority_grad import gt_first_gradient, accumulate_loss_gradients
from attention_gate import attention_logit_gate
from prismatic.models.projectors import ProprioProjector

from infogainvla_modules.scorer_train_utils import (
    get_vision_patch_embeddings,
    project_vision_patch_embeddings,
    predict_actions,
    soft_top_k,
)

from prismatic.util.data_utils import (
    PaddedCollatorForActionPrediction,
)

from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.constants import ACTION_DIM, PROPRIO_DIM

from prismatic.vla.datasets import (
    RLDSBatchTransform,
    RLDSDataset,
)


DEVICE = "cuda:0"

SUITES = {
    'spatial': ('libero_spatial', 'libero_spatial_no_noops'),
    'object': ('libero_object', 'libero_object_no_noops'),
    'goal': ('libero_goal', 'libero_goal_no_noops'),
    '10': ('libero_10', 'libero_10_no_noops'),
}
DATASET_NAME = "libero_spatial_no_noops" # overwritten per suite in main()

NUM_VIEWS = 2
TOKENS_PER_VIEW = 256
TOTAL_TOKENS = 512


# ============================================================
# 1. Arguments
# ============================================================

def parse_args():

    home = Path("/data")

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-root",
        type=Path,
        default=home / "models/openvla-oft",
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=home / "datasets",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument("--suite", choices=tuple(SUITES), required=True)
    parser.add_argument("--dataset-name", default="", help="Override suite RLDS dataset identifier")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--global-k", type=int, default=64)

    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--teacher-beta", type=float, default=0.3)
    parser.add_argument("--teacher-grad-cap", type=float, default=0.5)
    parser.add_argument("--attention-gate-eps", type=float, default=1e-6)

    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument("--alpha-start", type=float, default=2.0)
    parser.add_argument("--alpha-mid", type=float, default=0.5)
    parser.add_argument("--alpha-end", type=float, default=0.1)

    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=10)

    parser.add_argument("--seed", type=int, default=7)

    parser.add_argument(
        "--init-scorer",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    if args.steps <= 0:
        parser.error("steps must be positive")

    if args.grad_accum <= 0:
        parser.error("grad-accum must be positive")

    if args.save_every <= 0 or args.log_every <= 0:
        parser.error("save-every/log-every must be positive")

    if not 1 <= args.global_k < TOTAL_TOKENS:
        parser.error("Invalid global K")

    if not 0 < args.alpha_end <= args.alpha_mid <= args.alpha_start:
        parser.error("Require 0 < alpha-end <= alpha-mid <= alpha-start")

    if args.lr <= 0:
        parser.error("LR must be positive")
    if not (0 <= args.teacher_beta <= 1 and 0 <= args.teacher_grad_cap <= 1):
        parser.error("teacher-beta and teacher-grad-cap must be in [0,1]")
    if not 0 < args.attention_gate_eps < 1e-2:
        parser.error("attention-gate-eps must be in (0,1e-2)")

    if args.resume and args.init_scorer:
        parser.error("Cannot combine resume and init-scorer")

    args.model_root = args.model_root.expanduser().resolve()
    args.data_root = args.data_root.expanduser().resolve()
    args.output = args.output.expanduser().resolve()

    if args.init_scorer:
        args.init_scorer = args.init_scorer.expanduser().resolve()

    return args


# ============================================================
# 2. Register OpenVLA
# ============================================================

def register_hf():

    AutoConfig.register(
        "openvla",
        OpenVLAConfig,
    )

    AutoImageProcessor.register(
        OpenVLAConfig,
        PrismaticImageProcessor,
    )

    AutoProcessor.register(
        OpenVLAConfig,
        PrismaticProcessor,
    )

    AutoModelForVision2Seq.register(
        OpenVLAConfig,
        OpenVLAForActionPrediction,
    )


# ============================================================
# 3. Frozen Components
# ============================================================

def load_frozen_component(model_dir, name, module):

    path = find_checkpoint_file(
        str(model_dir),
        name,
    )

    state = load_component_state_dict(path)

    module.load_state_dict(
        state,
        strict=True,
    )

    module = module.to(
        device=DEVICE,
        dtype=torch.bfloat16,
    )

    module.eval()
    module.requires_grad_(False)

    return module


# ============================================================
# 4. Temperature Schedule
# ============================================================

def get_alpha(step, total, alpha_start, alpha_end):

    progress = (step - 1) / max(1, total - 1)

    alpha = (
        alpha_end
        + (alpha_start - alpha_end)
        * 0.5
        * (1.0 + math.cos(math.pi * progress))
    )

    return float(alpha)


# ============================================================
# 5. Global Token Selection
# ============================================================

def global_soft_selection(scores, k, alpha):

    if scores.ndim != 2:
        raise RuntimeError(
            f"Expected [B,512], got {scores.shape}"
        )

    if scores.shape[1] != TOTAL_TOKENS:
        raise RuntimeError(
            f"Expected 512 scores, got {scores.shape}"
        )

    # KEY DIFFERENCE:
    # One global Soft Top-K across BOTH cameras.
    #
    # NOT:
    # soft_top_k(front_scores,32)
    # soft_top_k(wrist_scores,32)

    selection = soft_top_k(
        scores,
        k,
        alpha,
    )

    if selection.shape != scores.shape:
        raise RuntimeError("Soft Top-K shape mismatch")

    budget = selection.detach().sum(dim=-1)

    if not torch.allclose(
        budget,
        torch.full_like(budget, float(k)),
        atol=0.05,
        rtol=0,
    ):
        raise RuntimeError(
            f"Global soft budget mismatch: {budget}"
        )

    return selection



def f3_strict_schedule(step, alpha_start=2.0, alpha_mid=0.5,
                       alpha_end=0.1, lr_start=1e-4):
    """Historical F1/F3 2-stage temperature/LR schedule, without Hard/STE.

    Defaults preserve the original numeric curves exactly; CLI alpha/LR work.
    No Hard/Soft mixture or artificial backward ever participates in training.
    """
    def mix(a, b, start, end):
        t = max(0.0, min(1.0, (step - start) / float(end - start)))
        return a + (b - a) * t

    if step <= 1000:
        return mix(alpha_start, alpha_mid, 1, 1000), mix(lr_start, .5*lr_start, 1, 1000), 1
    if step <= 2000:
        return mix(alpha_mid, alpha_end, 1001, 2000), mix(.5*lr_start, .3*lr_start, 1001, 2000), 2
    if step <= 3000:
        return alpha_end, mix(.3*lr_start, .2*lr_start, 2001, 3000), 3
    return alpha_end, mix(.2*lr_start, .1*lr_start, 3001, 4000), 4


# STRICT F3 intentionally has NO hard-pruning training forward or STE.

# ============================================================
# 6. Global Hard Top-K Statistics
# ============================================================

@torch.no_grad()
def get_token_allocation(scores, k):

    indices = scores.detach().float().topk(
        k,
        dim=-1,
    ).indices

    front = (indices < TOKENS_PER_VIEW).sum(dim=-1)

    wrist = k - front

    if not torch.all(front + wrist == k):
        raise RuntimeError("Global token budget violated")

    return {
        "front_hard": float(front.float().mean().item()),
        "wrist_hard": float(wrist.float().mean().item()),
        "front_min": int(front.min().item()),
        "front_max": int(front.max().item()),
    }


# ============================================================
# 7. Checkpoint
# ============================================================

def save_checkpoint(
    output,
    step,
    scorer,
    optimizer,
    scheduler,
    args,
):

    scorer_path = output / (
        f"patch_scorer_head--{step}_checkpoint.pt"
    )

    state_path = output / (
        f"training_state--{step}.pt"
    )

    temp_scorer = scorer_path.with_suffix(".tmp")

    torch.save(
        scorer.state_dict(),
        temp_scorer,
    )

    temp_scorer.replace(scorer_path)

    state = {
        "step": step,
        "model": scorer.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),

        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },

        "config": {
            "steps": args.steps,
            "global_k": args.global_k,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "alpha_start": args.alpha_start,
            "alpha_mid": args.alpha_mid,
            "alpha_end": args.alpha_end,
            "seed": args.seed,
            "training_method": "InfoGainVLA_FP32_SDPA_BIAS_GT_v1",
            "teacher_beta": args.teacher_beta,
            "teacher_grad_cap": args.teacher_grad_cap,
            "attention_gate_eps": args.attention_gate_eps,
            "suite": args.suite,
            "dataset": DATASET_NAME,
        },
    }

    temp_state = state_path.with_suffix(".tmp")

    torch.save(state, temp_state)

    temp_state.replace(state_path)

    print(
        f"[CHECKPOINT] Step {step}: {scorer_path}",
        flush=True,
    )


# ============================================================
# 8. Main Training
# ============================================================

def main():

    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    torch.cuda.set_device(0)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support BF16")
    print("[PRECISION] OpenVLA-OFT full non-quantized BF16; scorer FP32; policy frozen", flush=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    global DATASET_NAME
    suite_key, default_dataset = SUITES[args.suite]
    DATASET_NAME = args.dataset_name or default_dataset
    model_dir = args.model_root / f"openvla-7b-oft-finetuned-libero-{args.suite}"
    dataset_dir = args.data_root / DATASET_NAME / "1.0.0"
    print(f"[SUITE] {suite_key} dataset={DATASET_NAME}", flush=True)
    print(f"[PATH] model={model_dir} dataset={dataset_dir} output={args.output}", flush=True)

    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(model_dir)

    if not (model_dir / "dataset_statistics.json").is_file():
        raise FileNotFoundError("Missing dataset statistics")

    if not dataset_dir.is_dir():
        raise FileNotFoundError(dataset_dir)

    if args.preflight_only:
        from scorer_runtime import scorer_origin
        print(f"[PREFLIGHT OK] suite={suite_key} model={model_dir} data={dataset_dir} scorer={scorer_origin()}", flush=True)
        return

    if args.output.exists() and not args.resume:
        if any(args.output.iterdir()):
            raise RuntimeError(
                f"Output directory not empty: {args.output}"
            )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    register_hf()

    update_auto_map(str(model_dir))

    check_model_logic_mismatch(str(model_dir))

    processor = AutoProcessor.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
    )

    print("[MODEL] Loading frozen OpenVLA-OFT BF16, no quantization", flush=True)

    vla = AutoModelForVision2Seq.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        attn_implementation="sdpa",  # Required: direct differentiable attention-logit gate
    )

    vla.eval()
    vla.requires_grad_(False)
    if getattr(vla, "is_loaded_in_4bit", False) or getattr(vla, "is_loaded_in_8bit", False):
        raise RuntimeError("Refusing quantized OpenVLA-OFT policy")
    print(f"[MODEL OK] dtype={next(vla.parameters()).dtype}, 4bit=False, 8bit=False", flush=True)
    llm_layers = len(vla.language_model.model.layers)
    if llm_layers != int(vla.language_model.config.num_hidden_layers):
        raise RuntimeError("InfoGainVLA LLM layer count mismatch")
    llm_backend = vla.language_model.config._attn_implementation
    if llm_backend != "sdpa":
        raise RuntimeError(f"InfoGainVLA requires SDPA; got attention backend {llm_backend}")
    print(f"[F3 BACKEND] SDPA; decoder layers={llm_layers}; visual key positions [1:513]",flush=True)

    vla.vision_backbone.set_num_images_in_input(2)

    vision_dim = int(vla.vision_backbone.embed_dim)

    if vision_dim != 2176:
        raise RuntimeError(
            f"Unexpected vision dimension: {vision_dim}"
        )

    # --------------------------------------------------------
    # Frozen Action Head
    # --------------------------------------------------------

    action_head = load_frozen_component(
        model_dir,
        "action_head",
        L1RegressionActionHead(
            input_dim=vla.llm_dim,
            hidden_dim=vla.llm_dim,
            action_dim=ACTION_DIM,
        ),
    )

    # --------------------------------------------------------
    # Frozen Proprio Projector
    # --------------------------------------------------------

    proprio_projector = load_frozen_component(
        model_dir,
        "proprio_projector",
        ProprioProjector(
            llm_dim=vla.llm_dim,
            proprio_dim=PROPRIO_DIM,
        ),
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    stats = json.loads(
        (model_dir / "dataset_statistics.json").read_text()
    )

    if DATASET_NAME not in stats:
        raise KeyError(DATASET_NAME)

    transform = RLDSBatchTransform(
        ActionTokenizer(processor.tokenizer),
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder,
        use_wrist_image=True,
        use_proprio=True,
    )

    dataset = RLDSDataset(
        args.data_root,
        DATASET_NAME,
        transform,
        resize_resolution=tuple(vla.config.image_sizes),
        shuffle_buffer_size=1000,
        image_aug=True,
        precomputed_dataset_statistics={
            DATASET_NAME: stats[DATASET_NAME]
        },
    )

    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length,
        processor.tokenizer.pad_token_id,
        padding_side="right",
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        collate_fn=collator,
        num_workers=0,
    )

    # --------------------------------------------------------
    # F3: No Black Embeddings. All 512 frozen visual features remain intact.
    # During the soft branch the LLM reads visual keys with log(SoftTopK + eps).
    # --------------------------------------------------------

    # --------------------------------------------------------
    # Original M3 Scorer
    # --------------------------------------------------------

    scorer = SpatialGlobalMLPScorer(
        vision_dim=vision_dim,
        hidden_dim=256,
        num_views=2,
        grid_size=(16, 16),
    ).to(
        device=DEVICE,
        dtype=torch.float32,
    )

    optimizer = AdamW(
        scorer.parameters(),
        lr=args.lr,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.steps,
        eta_min=0,
    )

    # --------------------------------------------------------
    # Initialization / Resume
    # --------------------------------------------------------

    start_step = 0

    if args.resume:

        states = sorted(
            args.output.glob("training_state--*.pt"),
            key=lambda p: int(p.stem.split("--")[-1]),
        )

        if not states:
            raise FileNotFoundError("No training state")

        state = torch.load(
            states[-1],
            map_location="cpu",
            weights_only=False,
        )

        expected = {
            "steps": args.steps,
            "global_k": args.global_k,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "alpha_start": args.alpha_start,
            "alpha_mid": args.alpha_mid,
            "alpha_end": args.alpha_end,
            "seed": args.seed,
            "training_method": "InfoGainVLA_FP32_SDPA_BIAS_GT_v1",
            "teacher_beta": args.teacher_beta,
            "teacher_grad_cap": args.teacher_grad_cap,
            "attention_gate_eps": args.attention_gate_eps,
            "suite": args.suite,
            "dataset": DATASET_NAME,
        }

        # Accept training states saved before the project rename.
        resume_config = state.get("config")
        if isinstance(resume_config, dict) and resume_config.get("training_method") == "GateVLA_FP32_SDPA_BIAS_GT_v1":
            resume_config = dict(resume_config, training_method=expected["training_method"])
        if resume_config != expected:
            raise RuntimeError("Resume config mismatch")

        scorer.load_state_dict(
            state["model"],
            strict=True,
        )

        optimizer.load_state_dict(
            state["optimizer"]
        )

        scheduler.load_state_dict(
            state["scheduler"]
        )

        start_step = int(state["step"])

        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"])
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])

        print(f"[RESUME] Step {start_step}")

    elif args.init_scorer:

        weights = torch.load(
            args.init_scorer,
            map_location="cpu",
            weights_only=True,
        )

        scorer.load_state_dict(weights, strict=True)

        print("[INIT] Loaded M3 checkpoint")

    else:

        print("[INIT] Random M3 scorer")

    # --------------------------------------------------------
    # Experiment Metadata
    # --------------------------------------------------------

    if not args.resume:

        manifest = {
            "model": "InfoGainVLA SpatialGlobalMLPScorer",
            "method": "InfoGainVLA_FP32_SDPA_BIAS_GT_v1",
            "precision_fixes": {"sdpa_additive_mask": "FP32", "gt_actions": "FP32"},
            "training_branch": "soft_logit_gate_only",
            "training_uses_ste": False,
            "suite": suite_key,
            "global_k": args.global_k,
            "dataset_name": DATASET_NAME,
            "pretrained_model": str(model_dir),
            "precision": "BF16 full-parameter nonquantized frozen policy",
            "scorer_origin": __import__("scorer_runtime").scorer_origin(),
            "original_tokens": TOTAL_TOKENS,
            "num_views": NUM_VIEWS,
            "dynamic_camera_allocation": True,
            "gaussian": False,
            "semantic": False,
            "fourier": False,
            "objective": "F1 GL-priority Teacher gradient surgery; 100% genuine soft SDPA key-logit gate (no STE, no Black Embedding)",
            "losses": ["GL_L1", "DenseTeacher_L1"],
            "reference_used": False,
            "dual_constraint_used": False,
            "teacher_beta": args.teacher_beta,
            "teacher_grad_cap": args.teacher_grad_cap,
            "projection_frequency": "once_per_optimizer_step_after_grad_accum",
            "seed": args.seed,
            "steps": args.steps,
            "evaluation_checkpoints": [1000, 1500, 2000],
            "soft_gate": "attention_logits_plus_log_softtopk_all_llm_layers",
            "sdpa_additive_mask_dtype": "torch.float32",
            "gt_action_loss_dtype": "torch.float32",
            "attention_gate_eps": args.attention_gate_eps,
        }

        (args.output / "manifest.json").write_text(
            json.dumps(manifest, indent=2)
        )

    print("=" * 60)
    print("InfoGainVLA FP32 PRECISION: PURE DIFFERENTIABLE SOFT KEY-ATTENTION GATE")
    print("Original tokens:", TOTAL_TOKENS)
    print("Global K:", args.global_k)
    print("Dynamic Front + Wrist:", args.global_k)
    print("Steps:", args.steps)
    print("Gradient accumulation:", args.grad_accum)
    print("Gaussian: DISABLED")
    print("InfoGainVLA Soft gate: +log(m+eps) on visual KEYS in EVERY LLM layer")
    print("F3 strict: NO Hard/STE training branch; Hard K64 is evaluation-only")
    print("=" * 60)

    # --------------------------------------------------------
    # TensorBoard
    # --------------------------------------------------------

    writer = SummaryWriter(
        log_dir=str(args.output / "tensorboard"),
        purge_step=start_step + 1 if start_step else None,
        flush_secs=15,
    )

    scorer.train()
    params = [p for p in scorer.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("F1 scorer has no trainable parameters")

    iterator = iter(loader)

    try:

        for step in range(
            start_step + 1,
            args.steps + 1,
        ):

            optimizer.zero_grad(set_to_none=True)
            # Accumulate GL and Teacher gradients independently across microbatches.
            # Perform projection ONCE per optimizer step, not per microbatch.
            gl_buffer = [torch.zeros_like(p, dtype=torch.float32) for p in params]
            teacher_buffer = [torch.zeros_like(p, dtype=torch.float32) for p in params]
            gl_grad_count = teacher_grad_count = 0

            # Strict F3: same historical alpha/LR as F1, 100% soft gate gradients.
            alpha, actual_lr, stage = f3_strict_schedule(
                step, args.alpha_start, args.alpha_mid, args.alpha_end, args.lr
            )
            hard_ratio = 0.0
            for group in optimizer.param_groups:
                group["lr"]=actual_lr

            metrics_sum = {}

            # =================================================
            # Gradient Accumulation
            # =================================================

            for micro in range(args.grad_accum):

                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)

                pixels = batch["pixel_values"].to(
                    device=DEVICE,
                    dtype=torch.bfloat16,
                )

                # InfoGainVLA precision fix #2: keep expert GT FP32 end-to-end.
                # Going FP32 -> BF16 -> FP32 irreversibly rounds action labels.
                gt_actions = batch["actions"].to(
                    device=DEVICE,
                    dtype=torch.float32,
                )
                if gt_actions.dtype != torch.float32:
                    raise RuntimeError("InfoGainVLA GT actions must remain FP32")

                if pixels.ndim != 4 or pixels.shape[1] != 12:
                    raise RuntimeError(
                        f"Expected paired camera input [B,12,H,W], got {pixels.shape}"
                    )

                if gt_actions.shape[1:] != (8, 7):
                    raise RuntimeError(
                        f"Unexpected action shape: {gt_actions.shape}"
                    )

                # =============================================
                # Frozen Teacher
                # =============================================

                with torch.no_grad():

                    vision = get_vision_patch_embeddings(
                        vla,
                        pixels,
                    )

                    full_projected = project_vision_patch_embeddings(
                        vla,
                        vision,
                        batch,
                        0,
                        True,
                        proprio_projector,
                    )

                    teacher_actions = predict_actions(
                        vla,
                        action_head,
                        batch,
                        0,
                        full_projected,
                    )

                if vision.shape[1] != TOTAL_TOKENS:
                    raise RuntimeError(
                        f"Expected 512 tokens, got {vision.shape}"
                    )

                # =============================================
                # M3 Scorer
                # =============================================

                scores = scorer(vision.float())

                if scores.shape != (
                    vision.shape[0],
                    TOTAL_TOKENS,
                ):
                    raise RuntimeError(
                        f"Unexpected scores shape: {scores.shape}"
                    )

                # =============================================
                # GLOBAL SOFT TOP-K
                # =============================================

                soft_sel = global_soft_selection(
                    scores,
                    args.global_k,
                    alpha,
                )

                # =============================================
                # Original ACL Black Patch Gating
                # =============================================


                # STRICT F3: NEVER invoke hard Top-K or STE during training.
                # The entire frozen LLM sees the original 512 visual embeddings.
                # Every decoder layer gates only VISUAL KEYS by log(m + eps).
                selection = soft_sel
                gated_vision = vision
                student_projected = project_vision_patch_embeddings(
                    vla, gated_vision, batch, 0, True, proprio_projector
                )
                if student_projected.shape[1] != 513:
                    raise RuntimeError(
                        f"Strict F3 expects 512 vision + 1 proprio, got {student_projected.shape}"
                    )
                with attention_logit_gate(
                    soft_sel,
                    expected_layers=llm_layers,
                    eps=args.attention_gate_eps,
                    visual_start=1,
                ) as gate_audit:
                    student_actions = predict_actions(
                        vla, action_head, batch, 0, student_projected
                    )
                if gate_audit.calls != llm_layers:
                    raise RuntimeError("InfoGainVLA missing gated LLM attention layer")
                if len(gate_audit.final_mask_dtypes) != llm_layers or any(
                    dt != torch.float32 for dt in gate_audit.final_mask_dtypes
                ):
                    raise RuntimeError(
                        "InfoGainVLA FP32 gate contract violated: final SDPA additive bias was downcast"
                    )

                # =============================================
                # F1: independent GL and Teacher losses
                # =============================================

                student_f = student_actions.float()
                gt_f = gt_actions.detach().float()
                teacher_f = teacher_actions.detach().float()
                if student_f.shape != gt_f.shape or student_f.shape != teacher_f.shape:
                    raise RuntimeError("F1 action shape mismatch")
                gl_loss = (student_f - gt_f).abs().mean()
                teacher_loss = (student_f - teacher_f).abs().mean()
                if not torch.isfinite(gl_loss) or not torch.isfinite(teacher_loss):
                    raise RuntimeError(f"Nonfinite F1 action loss at step {step}")

                n_gl, n_teacher = accumulate_loss_gradients(
                    gl_loss, teacher_loss, params, args.grad_accum,
                    gl_buffer, teacher_buffer
                )
                gl_grad_count += n_gl
                teacher_grad_count += n_teacher
                metrics = {
                    "action_loss_gl": float(gl_loss.detach()),
                    "action_loss_teacher": float(teacher_loss.detach()),
                }

                # =============================================
                # Dynamic Camera Allocation
                # =============================================

                allocation = get_token_allocation(
                    scores,
                    args.global_k,
                )

                with torch.no_grad():

                    allocation["front_soft"] = float(
                        soft_sel[:, :256]
                        .sum(dim=-1)
                        .mean()
                        .item()
                    )

                    allocation["wrist_soft"] = float(
                        soft_sel[:, 256:]
                        .sum(dim=-1)
                        .mean()
                        .item()
                    )

                    allocation["total_soft"] = float(
                        soft_sel.sum(dim=-1)
                        .mean()
                        .item()
                    )

                metrics.update(allocation)
                with torch.no_grad():
                    hard_idx = scores.detach().float().topk(
                        args.global_k, dim=1
                    ).indices
                    inside = soft_sel.detach().gather(1, hard_idx).sum(dim=-1)
                    outside = soft_sel.detach().sum(dim=-1) - inside
                    metrics["soft_mass_outside_hard"] = float(outside.mean().item())
                    metrics["soft_mass_outside_fraction"] = float(
                        (outside / args.global_k).mean().item()
                    )
                metrics["hard_sample"] = 0.0  # hard used only in external evaluation
                metrics["f3_gate_layers"] = float(gate_audit.calls)
                metrics["f3_soft_logit_gate_active"] = 1.0
                metrics["f4_sdpa_mask_fp32"] = 1.0
                metrics["f4_gt_fp32"] = 1.0
                metrics["student_vision_tokens"] = 512.0

                for key, value in metrics.items():

                    if isinstance(value, (int, float)):
                        metrics_sum[key] = (
                            metrics_sum.get(key, 0.0)
                            + float(value) / args.grad_accum
                        )

                del (
                    batch,
                    pixels,
                    gt_actions,
                    vision,
                    full_projected,
                    teacher_actions,
                    scores,
                    selection,
                    gated_vision,
                    student_projected,
                    student_actions,
                    gl_loss,
                    teacher_loss,
                    student_f,
                )

            # =================================================
            # Optimizer Step
            # =================================================

            # Project ONLY Teacher's conflicting gradient component.
            combined, surgery = gt_first_gradient(
                gl_buffer, teacher_buffer,
                beta=args.teacher_beta, cap_ratio=args.teacher_grad_cap
            )
            if gl_grad_count < 1 or teacher_grad_count < 1:
                raise RuntimeError("GL/Teacher gradient did not reach scorer")
            if surgery["GT_grad_norm"] <= 0:
                raise RuntimeError("GL gradient vanished: refusing Teacher-only update")
            for p, g in zip(params, combined):
                p.grad = g.to(device=p.device, dtype=p.dtype)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                scorer.parameters(),
                1.0,
            )

            if not torch.isfinite(grad_norm):
                raise RuntimeError("Nonfinite gradients")

            if step == 1 and float(grad_norm) == 0:
                raise RuntimeError(
                    "No gradients reached M3 scorer"
                )

            optimizer.step()
            scheduler.step()

            metrics_sum.update({f"gradient/{k}": v for k,v in surgery.items()})
            metrics_sum["step"] = step
            metrics_sum["alpha"] = alpha
            metrics_sum["hard_ratio_target"]=hard_ratio
            metrics_sum["stage"]=stage
            metrics_sum["grad_norm"] = float(grad_norm)
            metrics_sum["lr"] = actual_lr

            metrics_sum["gpu_peak_gib"] = (
                torch.cuda.max_memory_allocated()
                / (1024 ** 3)
            )

            # =================================================
            # Logging
            # =================================================

            with (
                args.output / "training_metrics.jsonl"
            ).open("a") as f:

                f.write(
                    json.dumps(metrics_sum)
                    + "\n"
                )

            for key, value in metrics_sum.items():

                if key != "step":
                    writer.add_scalar(
                        key,
                        value,
                        step,
                    )

            if step == 1 or step % args.log_every == 0:

                print(
                    f"[STEP {step}/{args.steps}] "
                    f"GL={metrics_sum.get('action_loss_gl', float('nan')):.5f} "
                    f"Teacher={metrics_sum.get('action_loss_teacher', float('nan')):.5f} "
                    f"conflict={surgery['conflict']:.0f} "
                    f"alpha={alpha:.4f} hard={metrics_sum.get('hard_sample',0):.2f}/{hard_ratio:.2f} "
                    f"stage={stage} lr={actual_lr:.2e} "
                    f"front={metrics_sum['front_hard']:.2f} "
                    f"wrist={metrics_sum['wrist_hard']:.2f} "
                    f"grad={float(grad_norm):.4f}",
                    flush=True,
                )

            # =================================================
            # Save
            # =================================================

            if (step in (1000, 1500) or step == args.steps):

                save_checkpoint(
                    args.output,
                    step,
                    scorer,
                    optimizer,
                    scheduler,
                    args,
                )

                writer.flush()

    finally:
        writer.close()

    print("[DONE] F3 F1-GL-priority Attention Logit Gate completed")


if __name__ == "__main__":
    main()
