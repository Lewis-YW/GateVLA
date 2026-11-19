"""GT-first projected Teacher gradient: exact optimizer-step operation.

Let G be the *microbatch-averaged* scorer gradient of GT L1 and T the
microbatch-averaged gradient of dense-Teacher L1.
If dot(G,T)<0, replace T by T-dot(G,T)/dot(G,G)*G.
The auxiliary update is beta*T_projected, capped so its NORM is <=
cap_ratio*norm(G). No reference scorer/dual loss. No changes to soft_top_k.

Critical: call ONCE PER OPTIMIZER STEP, after accumulating both raw gradient
vectors over all microbatches. Doing surgery on individual microbatches is
not the same algorithm.
"""
from __future__ import annotations
import math
import torch


@torch.no_grad()
def gt_first_gradient(gt_grads, teacher_grads, beta=0.3, cap_ratio=0.5, eps=1e-12):
    if not (0 <= beta and math.isfinite(beta) and 0 <= cap_ratio and math.isfinite(cap_ratio)):
        raise ValueError('beta and cap_ratio must be finite and nonnegative')
    if len(gt_grads) != len(teacher_grads) or not gt_grads:
        raise ValueError('GT and Teacher gradient lists must be nonempty and equal length')
    for g,t in zip(gt_grads,teacher_grads):
        if g.shape != t.shape or g.device != t.device:
            raise ValueError('Mismatched gradient shape or device')
        if g.dtype != torch.float32 or t.dtype != torch.float32:
            raise ValueError('Expected FP32 scorer gradients')
        if not torch.isfinite(g).all() or not torch.isfinite(t).all():
            raise RuntimeError('Nonfinite scorer GT/Teacher gradients')

    dot=sum((g*t).sum() for g,t in zip(gt_grads,teacher_grads))
    g2=sum(g.square().sum() for g in gt_grads)
    t2=sum(t.square().sum() for t in teacher_grads)
    conflict=bool((dot < 0).item())
    # A zero GT gradient provides no protected direction. The auxiliary
    # contribution is explicitly capped by norm(GT), hence zero as well.
    if conflict and float(g2.item()) > eps:
        factor=dot/g2
        corrected=[t-factor*g for g,t in zip(gt_grads,teacher_grads)]
    else:
        corrected=[t.clone() for t in teacher_grads]
    corrected2=sum(x.square().sum() for x in corrected)
    g_norm=torch.sqrt(g2)
    t_norm=torch.sqrt(t2)
    corrected_norm=torch.sqrt(corrected2)
    # Cap the SCALED Teacher contribution (beta * T'), not T' itself.
    # Use 0 when GT is zero, otherwise exact norm based scaling.
    aux_uncapped=beta*corrected_norm
    if float(g2.item()) <= eps or float(aux_uncapped.item()) <= eps:
        scale=0.0
    else:
        scale=min(1.0,float((cap_ratio*g_norm/aux_uncapped).item()))
    aux=[(beta*scale)*t for t in corrected]
    result=[g+t for g,t in zip(gt_grads,aux)]
    aux_norm=math.sqrt(sum(float((t*t).sum().item()) for t in aux))
    dot_corrected=sum((g*t).sum() for g,t in zip(gt_grads,corrected))
    dot_final=sum((g*t).sum() for g,t in zip(gt_grads,result))
    stats={
        'GT_grad_norm': float(g_norm),
        'T_grad_norm': float(t_norm),
        'T_projected_norm':float(corrected_norm),
        'T_aux_norm':aux_norm,
        'T_aux_vs_GT':aux_norm/max(float(g_norm),eps),
        'GT_T_dot':float(dot),
        'GT_T_projected_dot':float(dot_corrected),
        'GT_final_dot':float(dot_final),
        'GT_grad_norm_squared':float(g2),
        'conflict':float(conflict),
        'beta':float(beta),
        'teacher_cap_ratio':float(cap_ratio),
        'effective_beta':float(beta*scale),
    }
    if any(not math.isfinite(v) for v in stats.values()):
        raise RuntimeError('Nonfinite gradient-surgery statistic')
    tol=max(1e-6,1e-5*max(float(g2),1.0))
    if aux_norm>cap_ratio*float(g_norm)+tol:
        raise RuntimeError('Teacher auxiliary gradient exceeded cap')
    if float(dot_final)+tol<float(g2):
        raise RuntimeError('Final update direction opposes GT gradient')
    return result,stats


def accumulate_loss_gradients(gt_loss,teacher_loss,params,grad_accum,gt_buf,teacher_buf):
    """Accumulate two DISTINCT scorer gradients, divided by grad_accum.

    Never project here: projection must occur ONCE after ALL microbatches.
    Frozen policy parameters are not included in `params`.
    """
    if grad_accum<=0 or len(params)!=len(gt_buf) or len(params)!=len(teacher_buf):
        raise ValueError('Invalid gradient accumulation buffers')
    grads_gt=torch.autograd.grad(gt_loss/grad_accum,params,retain_graph=True,allow_unused=True)
    grads_t=torch.autograd.grad(teacher_loss/grad_accum,params,allow_unused=True)
    with torch.no_grad():
        for i,(p,gg,tt) in enumerate(zip(params,grads_gt,grads_t)):
            if not p.requires_grad:
                raise RuntimeError('Scorer parameter unexpectedly frozen')
            if gg is not None:
                gt_buf[i].add_(gg.detach().to(dtype=torch.float32))
            if tt is not None:
                teacher_buf[i].add_(tt.detach().to(dtype=torch.float32))
    return sum(x is not None for x in grads_gt),sum(x is not None for x in grads_t)
