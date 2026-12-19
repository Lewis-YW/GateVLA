"""InfoGainVLA soft visual KEY logit gate for OpenVLA-OFT.

Only active inside the *student soft* policy forward. All weights and tokens
remain unchanged. Calls already routed to torch.nn.functional SDPA receive an
additional differentiable additive key bias log(soft_topk_mask + eps).

The original attention_mask, is_causal, dropout, scaling, and GQA settings
are preserved. Causal+additive (when necessary) is represented explicitly.

Fail closed for any un-intercepted attention backend, e.g. FlashAttention2.
No gradients are replaced by STE. The gradients here are exact derivatives
of the implemented *soft key-gated* SDPA operation, NOT hard-pruning gradients.
"""
from __future__ import annotations

from contextlib import contextmanager
import torch
import torch.nn.functional as F


class GateAudit:
    def __init__(self):
        self.calls = 0
        self.sequence_lengths = []
        self.soft_grad_live = False
        self.final_mask_dtypes = []
        self.qkv_dtypes = []


def _combine_native_mask(native_mask, q, k, gate):
    """Return floating additive mask. True boolean positions mean allowed."""
    if native_mask is None:
        return gate
    if not isinstance(native_mask, torch.Tensor):
        raise RuntimeError(f"Unsupported native attn_mask type: {type(native_mask)}")
    if native_mask.dtype == torch.bool:
        penalty = torch.where(
            native_mask,
            torch.zeros((), device=q.device, dtype=torch.float32),
            torch.full((), torch.finfo(torch.float32).min, device=q.device, dtype=torch.float32),
        )
        return penalty + gate
    if not native_mask.dtype.is_floating_point:
        raise RuntimeError(f"Unsupported attention mask dtype: {native_mask.dtype}")
    return native_mask.to(torch.float32) + gate


def _explicit_causal_bias(q):
    length = q.shape[-2]
    # InfoGainVLA requires prefill with Q == K (no cache).
    lower = torch.ones(length, length, dtype=torch.bool, device=q.device).tril()
    return torch.where(
        lower,
        torch.zeros((), device=q.device, dtype=torch.float32),
        torch.full((), torch.finfo(torch.float32).min, device=q.device, dtype=torch.float32),
    ).view(1, 1, length, length)


@contextmanager
def attention_logit_gate(mask, *, expected_layers, eps=1e-6, visual_start=1):
    """Apply `+log(mask_j+eps)` to visual KEY logits at every SDPA call.

    Args:
       mask: [B,512] differentiable LapSum SoftTopK weights, expected sum K.
       expected_layers: number of LLM decoder attention layers, strictly checked.
       visual_start: OpenVLA-OFT inserts vision after the single BOS token.
    """
    if F.scaled_dot_product_attention is None:
        raise RuntimeError("PyTorch SDPA is unavailable")
    if mask.ndim != 2 or mask.shape[1] != 512:
        raise RuntimeError(f"Expected InfoGainVLA mask [B,512], got {tuple(mask.shape)}")
    if not mask.requires_grad:
        raise RuntimeError("InfoGainVLA mask has no autograd connection to scorer")
    if not torch.isfinite(mask).all() or torch.any(mask < -1e-6) or torch.any(mask > 1.000001):
        raise RuntimeError("LapSum mask must be finite and within [0,1]")
    if not (0 < eps < 1e-2):
        raise ValueError("eps must be in (0,1e-2)")
    if expected_layers < 1:
        raise ValueError("Expected at least one decoder layer")

    audit = GateAudit()
    # FP32 differentiable log (no detach, no no_grad).
    log_g = torch.log(mask.float().clamp(0.0, 1.0) + float(eps))
    original = F.scaled_dot_product_attention
    if getattr(original, "_f4_wrapped", False):
        raise RuntimeError("Nested InfoGainVLA attention gates are forbidden")

    def wrapped(query, key, value, *args, **kwargs):
        if len(args) > 4:
            raise RuntimeError("Unexpected SDPA positional-argument signature")
        if "attn_mask" in kwargs and len(args) > 0:
            raise RuntimeError("SDPA attn_mask passed twice")
        if "is_causal" in kwargs and len(args) > 2:
            raise RuntimeError("SDPA is_causal passed twice")

        native = args[0] if len(args) >= 1 else kwargs.get("attn_mask", None)
        causal = args[2] if len(args) >= 3 else kwargs.get("is_causal", False)

        if not isinstance(query, torch.Tensor) or not isinstance(key, torch.Tensor):
            raise RuntimeError("Unexpected SDPA query/key tensors")
        if query.ndim != 4 or key.ndim != 4:
            raise RuntimeError(f"InfoGainVLA expects 4D Q/K, got {tuple(query.shape)}, {tuple(key.shape)}")
        b, qn, kn = query.shape[0], query.shape[-2], key.shape[-2]
        if b != log_g.shape[0] or qn != kn:
            raise RuntimeError(f"InfoGainVLA needs non-cached full-sequence prefill: Q={qn}, K={kn}, B={b}")
        if visual_start + 512 > kn:
            raise RuntimeError(f"Sequence {kn} too short for visual keys [{visual_start}:{visual_start+512})")
        if audit.sequence_lengths and kn != audit.sequence_lengths[0]:
            raise RuntimeError("LLM SDPA sequence length changed during a single F3 forward")

        # Construct 0 for non-vision keys; no in-place writes to preserve mask autograd.
        visual_bias = torch.cat((
            torch.zeros((b, visual_start), device=key.device, dtype=log_g.dtype),
            log_g,
            torch.zeros((b, kn-visual_start-512), device=key.device, dtype=log_g.dtype),
        ), dim=-1)  # InfoGainVLA FIX: DO NOT downcast log-gate to BF16
        visual_bias = visual_bias[:, None, None, :]  # [B,1,1,K] broadcast across Q/H
        combined = _combine_native_mask(native, query, key, visual_bias)
        if causal:
            combined = combined + _explicit_causal_bias(query)
        # Fail closed on any accidental low-precision cast on the actual
        # attention mask passed to the SDPA math backend.
        if combined.dtype != torch.float32:
            raise RuntimeError(f"InfoGainVLA SDPA additive mask must be FP32, got {combined.dtype}")
        audit.final_mask_dtypes.append(combined.dtype)
        audit.qkv_dtypes.append((query.dtype, key.dtype, value.dtype))

        new_args = list(args)
        new_kwargs = dict(kwargs)
        if len(new_args) >= 1:
            new_args[0] = combined
        else:
            new_kwargs["attn_mask"] = combined
        if len(new_args) >= 3:
            new_args[2] = False
        else:
            new_kwargs["is_causal"] = False

        audit.calls += 1
        audit.sequence_lengths.append(kn)
        # Force the differentiable math kernel for InfoGainVLA student soft branch.
        # Fused CUDA SDPA backward can fail on LSE strideH alignment.
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            return original(query, key, value, *new_args, **new_kwargs)

    wrapped._f4_wrapped = True
    F.scaled_dot_product_attention = wrapped
    try:
        yield audit
        if audit.calls != expected_layers:
            raise RuntimeError(
                f"InfoGainVLA gate intercepted {audit.calls}/{expected_layers} decoder attentions. "
                "Attention backend might be eager/FlashAttention2, or an attention layer was skipped. "
                "Refusing an ungated student forward."
            )
    finally:
        F.scaled_dot_product_attention = original
