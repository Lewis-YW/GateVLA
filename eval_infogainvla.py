#!/usr/bin/env python3
"""True global two-camera Hard TopK M3 scorer evaluation in LIBERO.

Uses official VLA-ACL OpenVLA-OFT action loop, but replaces *only* its
per-view top-k scorer loader and selection with globally-ranked K/512 tokens.
Every task evaluates 100 episodes and aborts on any Episode error.
"""
import argparse
import csv
import importlib
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault('WANDB_MODE','disabled')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')

import numpy as np
import torch
from scorer_runtime import new_scorer, scorer_origin

SUITES = {'spatial':'libero_spatial', 'object':'libero_object','goal':'libero_goal','10':'libero_10'}


def global_topk_indices(scores, k, num_views):
    """Evaluator uses this function instead of ACL's select_top_k_per_view."""
    if num_views != 2 or scores.ndim != 2 or scores.shape[1] != 512:
        raise RuntimeError(f'Expected 2x256 image patches, got views={num_views}, scores={tuple(scores.shape)}')
    if k not in (64, 96, 128):
        raise RuntimeError(f'Global budget must be 128, got {k}')
    idx = scores.float().topk(k=k, dim=1).indices.sort(dim=1).values
    if idx.shape != (scores.shape[0],k) or not torch.all(idx[:,1:] > idx[:,:-1]):
        raise RuntimeError('Bad global top-k selection')
    return idx


class StrictLog:
    """The official evaluator catches exceptions and logs them; never count these as failures."""
    def __init__(self, fh): self.fh = fh
    def write(self, s):
        if 'Episode error:' in s:
            self.fh.write(s); self.fh.flush()
            raise RuntimeError('Official LIBERO episode failed: '+s.strip())
        self.fh.write(s)
    def flush(self): self.fh.flush()


def parse_args():
    pa = argparse.ArgumentParser()
    pa.add_argument('--suite',choices=tuple(SUITES),required=True)
    pa.add_argument('--checkpoint',type=Path,required=True)
    pa.add_argument('--model-root',type=Path,default=Path('/data/models/openvla-oft'))
    pa.add_argument('--output',type=Path,required=True)
    pa.add_argument('--seed',type=int,default=7)
    pa.add_argument('--episodes-per-task',type=int,default=100)
    pa.add_argument('--global-k',type=int,default=128,choices=[64,96,128])
    return pa.parse_args()


def read_episode_records(path):
    data = {}
    if not path.exists(): return data
    for lineno,line in enumerate(path.read_text().splitlines(),1):
        if not line.strip():continue
        v=json.loads(line)
        j=v['episode']
        if j in data: raise RuntimeError(f'Duplicate episode in {path}:{lineno}, id={j}')
        data[j]=v
    return data


def save_summary(root,suite,ckpt,eps,seed,scorer_name, global_k):
    tasks=[]
    for task_id in range(10):
        rows=read_episode_records(root/f'task_{task_id:02}.jsonl')
        if len(rows)!=eps or set(rows)!=set(range(eps)):
            raise RuntimeError(f'Incomplete task {task_id}: got {len(rows)}, expected {eps}')
        tasks.append(dict(task_id=task_id,episodes=eps,successes=sum(int(x['success']) for x in rows.values()),
                          policy_queries=sum(int(x['policy_queries']) for x in rows.values()),
                          front_kept_mean=round(float(np.mean([y for x in rows.values() for y in x['front_kept']])),4),
                          wrist_kept_mean=round(float(np.mean([y for x in rows.values() for y in x['wrist_kept']])),4)))
    obj={'method':f'InfoGainVLA Global K{global_k} (BF16, full policy)', 'suite':suite,'checkpoint':str(ckpt),
         'seed':seed,'episodes_per_task':eps,'episodes':sum(t['episodes'] for t in tasks),
         'successes':sum(t['successes'] for t in tasks),
         'success_rate':sum(t['successes'] for t in tasks)/sum(t['episodes'] for t in tasks),
         'total_policy_queries':sum(t['policy_queries'] for t in tasks),
         'global_k':global_k,'front_tokens':256,'wrist_tokens':256,'quantized':False,
         'scorer_origin':scorer_name,'tasks':tasks,'complete':True}
    (root/'summary.json').write_text(json.dumps(obj,indent=2))
    with (root/'per_task.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(tasks[0]));w.writeheader();w.writerows(tasks)
    return obj


def main():
    cfg_args=parse_args()
    k=cfg_args.global_k
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    torch.cuda.set_device(0)
    ckpt=cfg_args.checkpoint.resolve()
    if not ckpt.is_file(): raise FileNotFoundError(ckpt)
    root=cfg_args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    summary_file=root/'summary.json'
    if summary_file.exists():
        prior=json.loads(summary_file.read_text())
        if (
            prior.get('complete')
            and prior.get('episodes_per_task') == cfg_args.episodes_per_task
            and prior.get('seed') == cfg_args.seed
            and prior.get('global_k') == cfg_args.global_k
            and Path(prior.get('checkpoint', '')).resolve() == ckpt
            and prior.get('suite') == cfg_args.suite
        ):
            print('[SKIP COMPLETE]',summary_file,flush=True);return
    ev=importlib.import_module('experiments.robot.libero.run_libero_eval')
    pm=importlib.import_module('prismatic.extern.hf.modeling_prismatic')
    for label,module in [('libero',ev),('prismatic',pm)]:
        print(f'[IMPORT] {label}: {module.__file__}',flush=True)
    if 'patch_scorer' not in ev.GenerateConfig.__dataclass_fields__:
        raise RuntimeError('Wrong evaluator! Require VLA-ACL patch_scorer version')
    if not hasattr(pm,'select_top_k_per_view'):
        raise RuntimeError('Wrong modeling_prismatic: does not support ACL token selection')

    allocation=[]
    def selection(logits,k,nviews):
        inds=global_topk_indices(logits,k,nviews)
        if inds.shape[0]!=1:raise RuntimeError('LIBERO eval expected batch size 1')
        front=int((inds[0]<256).sum().item())
        allocation.append((front,k-front))
        return inds
    pm.select_top_k_per_view=selection

    def load_scorer(conf,policy):
        model=new_scorer(int(policy.vision_backbone.embed_dim))
        state=torch.load(ckpt,map_location='cpu',weights_only=True)
        if not isinstance(state,dict):raise RuntimeError('Invalid scorer checkpoint state')
        model.load_state_dict(state,strict=True)
        # Cast scorer input to FP32 to match FP32 scorer weights used during training.
        class CastScorer(torch.nn.Module):
            def __init__(self,net):super().__init__();self.net=net
            def forward(self,vision):return self.net(vision.float())
        wrap=CastScorer(model).cuda().eval().requires_grad_(False)
        return wrap
    ev.get_patch_scorer=load_scorer
    cfg=ev.GenerateConfig()
    cfg.model_family='openvla'
    cfg.pretrained_checkpoint=str(cfg_args.model_root.resolve()/f'openvla-7b-oft-finetuned-libero-{cfg_args.suite}')
    cfg.task_suite_name=SUITES[cfg_args.suite]
    cfg.seed=cfg_args.seed
    cfg.num_trials_per_task=cfg_args.episodes_per_task
    cfg.load_in_8bit=False
    cfg.load_in_4bit=False
    cfg.use_wandb=False
    cfg.use_l1_regression=True
    cfg.use_diffusion=False
    cfg.use_proprio=True
    cfg.num_images_in_input=2
    cfg.center_crop=True
    cfg.num_open_loop_steps=8
    cfg.save_rollout_video=False
    cfg.patch_scorer.enabled=True
    cfg.patch_scorer.prune_topk=cfg_args.global_k
    cfg.patch_scorer.checkpoint=str(ckpt)
    ev.validate_config(cfg)
    ev.set_seed_everywhere(cfg.seed)
    print(f'[LOAD] BF16 OpenVLA-OFT / {cfg.task_suite_name} / Global K{cfg_args.global_k} / step={ckpt.name}',flush=True)
    policy,head,proprio,noise,scorer,processor=ev.initialize_model(cfg)
    # HuggingFace `trust_remote_code` may load a copy of modeling_prismatic.py
    # from the *checkpoint* (transformers_modules), not the imported package.
    # Patch the GLOBALS OF THE ACTUAL BOUND predict_action METHOD, and validate.
    method=getattr(policy,'predict_action',None)
    if method is None:raise RuntimeError('Policy has no predict_action')
    action_globals=method.__func__.__globals__ if hasattr(method,'__func__') else method.__globals__
    if 'select_top_k_per_view' not in action_globals:
        raise RuntimeError('Loaded policy does not expose ACL select_top_k_per_view; wrong model implementation')
    action_globals['select_top_k_per_view']=selection
    assert action_globals['select_top_k_per_view'] is selection
    print(f'[PATCH OK] Patched actual policy predict_action globals from {method.__module__} -> global topK{cfg_args.global_k}',flush=True)
    if getattr(policy,'is_loaded_in_4bit',False) or getattr(policy,'is_loaded_in_8bit',False):
        raise RuntimeError('Quantized model forbidden in BF16 evaluation')
    if str(next(policy.parameters()).dtype)!='torch.bfloat16':
        raise RuntimeError('Expected full BF16 policy')
    if policy.vision_backbone.get_num_images_in_input()!=2:
        raise RuntimeError('Expected exactly 2 cameras')
    print(f'[MODEL OK] nonquant BF16, original action head, global hard K{cfg_args.global_k}',flush=True)
    suite=ev.benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    if suite.n_tasks!=10:raise RuntimeError(f'Expected 10 tasks, found {suite.n_tasks}')
    resize_size=ev.get_image_resize_size(cfg)
    for tid in range(suite.n_tasks):
        results_file=root/f'task_{tid:02}.jsonl'
        previous=read_episode_records(results_file)
        if any((i<0 or i>=cfg_args.episodes_per_task) for i in previous):
            raise RuntimeError('Old result file has incompatible episode IDs')
        if len(previous)==cfg_args.episodes_per_task:
            print(f'[SKIP TASK] {tid} complete',flush=True);continue
        task=suite.get_task(tid)
        starts=suite.get_task_init_states(tid)
        if len(starts)==0:raise RuntimeError(f'Task {tid} has no initial states')
        env,description=ev.get_libero_env(task,cfg.model_family,resolution=cfg.env_img_res)
        print(f'[TASK START] {cfg_args.suite} id={tid} initial_states={len(starts)}; modulo repeat for {cfg_args.episodes_per_task} episodes',flush=True)
        try:
            with (root/'episode_errors.log').open('a',buffering=1) as err, results_file.open('a',buffering=1) as records:
                strict_log=StrictLog(err)
                for epi in range(cfg_args.episodes_per_task):
                    if epi in previous:continue
                    # Fixed per-episode seed => deterministic crash recovery.
                    seed=cfg_args.seed+tid*1_000_003+epi
                    random.seed(seed);np.random.seed(seed % (2**32));torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                    del allocation[:]
                    before=len(getattr(policy,'_llm_times',[]))
                    with torch.inference_mode():
                        success,_frames,_wrists,query_times=ev.run_episode(
                            cfg,env,description,policy,resize_size,processor,head,proprio,noise,
                            scorer,starts[epi%len(starts)],strict_log)
                    del _frames,_wrists
                    if not allocation or len(query_times)!=len(allocation):
                        raise RuntimeError(f'Global pruning missing on task={tid},episode={epi}: allocation={len(allocation)},queries={len(query_times)}')
                    seq=getattr(policy,'_last_vision_keep_indices',None)
                    if seq is None or seq.numel()!=cfg_args.global_k:raise RuntimeError('LLM did not receive the configured global K visual tokens')
                    obj={'suite':cfg_args.suite,'task_id':tid,'episode':epi,'seed':seed,'success':bool(success),
                         'policy_queries':len(query_times),'front_kept':[a for a,b in allocation],
                         'wrist_kept':[b for a,b in allocation]}
                    records.write(json.dumps(obj)+'\n');records.flush()
                    for k in ('_llm_times','_llm_flops','_llm_seq_lens'):
                        val=getattr(policy,k,None)
                        if isinstance(val,list):val.clear()
                    if (epi+1)%50==0 or epi==0:
                        print(f'[EVAL] {cfg_args.suite} step={ckpt.name} task={tid:02} episode={epi+1:04}/{cfg_args.episodes_per_task} success={int(success)} K{cfg_args.global_k} dynamic_front={np.mean(obj["front_kept"]):.1f}',flush=True)
        finally:
            env.close()
    summary=save_summary(root,cfg_args.suite,ckpt,cfg_args.episodes_per_task,cfg_args.seed,scorer_origin(),cfg_args.global_k)
    print(f'[EVAL COMPLETE] suite={cfg_args.suite} episodes={summary["episodes"]} wins={summary["successes"]} SR={summary["success_rate"]:.4f}',flush=True)

if __name__=='__main__':main()
