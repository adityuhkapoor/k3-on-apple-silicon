#!/usr/bin/env python3
"""Exact real-route gate for unique-expert sparse position-major execution."""
from __future__ import annotations

import argparse, json, statistics, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import mlx.core as mx
import numpy as np
from benchmark_mmap_scalar_cases import DEFAULT_CASES
from benchmark_mmap_scalar_layer import DEFAULT_CHECKPOINT, _pread_experts, _summary
from benchmark_moe_packed import routed_experts, routed_experts_sparse_position_major
from experiments.capture import load_routed_expert_case
from safetensor_reader import SafeTensorShard

def main() -> int:
    p=argparse.ArgumentParser(); p.add_argument('--cases',type=Path,default=DEFAULT_CASES); p.add_argument('--checkpoint-root',type=Path,default=DEFAULT_CHECKPOINT); p.add_argument('--warmups',type=int,default=3); p.add_argument('--pairs',type=int,default=10); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    cases=[load_routed_expert_case(x,checkpoint_root=a.checkpoint_root) for x in sorted(a.cases.glob('*.json'))]
    by={}
    for c in cases: by.setdefault(c.layer,[]).append(c)
    rows=[]; shards={}
    with ThreadPoolExecutor(max_workers=16) as pool:
      for layer,group in sorted(by.items()):
        group.sort(key=lambda c:c.sequence_index)
        if len(group)!=3: raise RuntimeError('expected three positions per layer')
        shard=shards.setdefault(group[0].expert_records[0].shard_path,SafeTensorShard(group[0].expert_records[0].shard_path))
        by_id={}
        for c in group:
          unique=[]
          for r in c.expert_records:
            if r.expert_id not in by_id: unique.append(r)
          if unique:
            loaded=_pread_experts(pool,shard,unique)
            by_id.update({r.expert_id:e for r,e in zip(unique,loaded,strict=True)})
        experts_by_position=[[by_id[r.expert_id] for r in c.expert_records] for c in group]
        latents=mx.stack([mx.array(c.hidden_state) for c in group]); ids=np.stack([[r.expert_id for r in c.expert_records] for c in group]); scores=np.stack([c.routing_scores for c in group]); expected=np.stack([c.reference_output for c in group]); mx.eval(latents)
        base=[]; cand=[]
        for i in range(a.warmups+a.pairs):
          order=('base','cand') if i%2==0 else ('cand','base')
          for m in order:
            t=time.perf_counter_ns()
            if m=='base': out=mx.stack([routed_experts(latents[j],experts_by_position[j],scores[j]) for j in range(3)])
            else: out=routed_experts_sparse_position_major(latents,by_id,ids,scores)
            mx.eval(out); value=np.asarray(out)
            if not np.array_equal(value,expected): raise RuntimeError(f'layer={layer} {m} mismatch max={float(np.max(np.abs(value-expected)))} shape={value.shape}/{expected.shape}')
            if i>=a.warmups: (base if m=='base' else cand).append((time.perf_counter_ns()-t)/1e6)
        b,c=_summary(base),_summary(cand); row={'layer':layer,'exact':True,'baseline':b,'candidate':c,'speedup':b['median_ms']/c['median_ms'],'unique_experts':len(by_id)}; rows.append(row); print(f"layer={layer} exact speedup={row['speedup']:.3f}x unique={len(by_id)}/48")
    for s in shards.values(): s.close()
    speeds=[r['speedup'] for r in rows]; result={'schema':'k3.sparse_position_major_real.v1','rows':rows,'aggregate':{'all_exact':True,'median_speedup':statistics.median(speeds),'minimum_speedup':min(speeds)},'decision':'advance' if min(speeds)>=1.10 else 'reject'}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result['aggregate'],indent=2)); print('decision='+result['decision']); return 0
if __name__=='__main__': raise SystemExit(main())
