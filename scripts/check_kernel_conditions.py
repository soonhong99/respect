#!/usr/bin/env python3
"""Bitwise checks of the batched-verification condition (Condition 2, Sec. IV-D; Sec. V-A).

Finite-domain checks on Jetson AGX Thor, not a proof and not a latency benchmark:

  A1_linear        matrix multiply: the same row at row counts 1-129, first and last row position
  A1_rmsnorm       RMSNorm: the same row at the same row counts and positions
  A2_attention     trie attention: visible path spacing, row count and position, prompt-tile
                   boundaries, and masked-slot contents (finite random, large signed values, signed zero)
  A3_commit        Commit: contiguous, overlapping and scattered paths over 36 layers, raw copy of all bits
  model_path_*     one frame of Alpamayo 1.5: 40 trie layouts (committed prefix 0 or 4, 8-129 nodes,
                   matching path before or after its siblings); path logits and the KV entries of all
                   36 layers against reference Decode (K), with the logical positions
                   and the attention mask checked before every call

Every case compares raw bits.  The paper run (results/paper/kernel_conditions) used the same checks;
this copy differs from the run script only in this docstring, in --source defaulting to the repository,
and in not requiring a pre-written contract file.

Usage:  python scripts/check_kernel_conditions.py --inputs INPUTS --out runs/kernel_conditions
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1], help='repository root')
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    assert not (a.out/'records.jsonl').exists(), 'Do not append a new run to old records'
    sys.path.insert(0, str(a.source))
    import torch
    from respect.kernels.gemm import linear
    from respect.kernels.rmsnorm import rmsnorm
    from respect.kernels.attention import fused_attn_hyb
    from respect.kernels import dispatch
    from respect.kernels.patch import GEMM_CFG, dedicated_kernels
    from respect.decoding.kv_buffer import compact, FixedKVBuffer
    from respect.candidates.trie import build_trie, trie_ancestry
    from respect.decoding.verify import verify_trie
    from respect.decoding.sequential import clone_cache, forward_tokens
    from respect.decoding.acceptance import greedy_token
    from respect.alpamayo.model import load_target, make_inputs, prefill, first_token, prompt_length

    def save(name, value):
        (a.out/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    counts = {}
    def event(phase, **kw):
        row = dict(phase=phase, **kw)
        with (a.out/'records.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        counts[phase] = counts.get(phase, 0)+1
    def raw_equal(x,y):
        return bool(x.shape == y.shape and x.dtype == y.dtype and torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)))
    def check(phase, x, y, **kw):
        passed = raw_equal(x,y) and bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all())
        event(phase, passed=passed, shape=list(x.shape), dtype=str(x.dtype), **kw)
        if not passed:
            torch.save(dict(expected=x.detach().cpu(),actual=y.detach().cpu(),case=kw),a.out/'mismatch.pt')
            raise AssertionError(f'{phase} raw-bit or finite-output check failed: {kw}')
    def status(phase):
        save('status.json',dict(state='running',phase=phase,counts=counts))
        print(phase, counts, flush=True)
    save('environment.json',dict(python=sys.version, packages={n:md.version(n) for n in ['torch','torchvision','triton','transformers']},
         cuda=torch.version.cuda, device=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0)))
    save('code_provenance.json',{str(f.relative_to(a.source)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((a.source/'respect').rglob('*.py'))})
    save('script_provenance.json',dict(sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    seeds=(17,23); rows=(1,2,31,32,33,63,64,65,127,128,129)
    with torch.inference_mode():
        status('A1_linear')
        for seed in seeds:
            torch.manual_seed(seed)
            for K,N in [(128,128),(4096,512),(4096,4096)]:
                w=torch.randn(N,K,device='cuda',dtype=torch.bfloat16)*0.1
                probe=torch.randn(1,K,device='cuda',dtype=torch.bfloat16)
                for od in [torch.bfloat16,torch.float32]:
                    ref=linear(probe,w,out_dtype=od,**GEMM_CFG)
                    for m in rows:
                        for pos in sorted({0,m-1}):
                            x=torch.randn(m,K,device='cuda',dtype=torch.bfloat16)
                            x[pos]=probe[0]
                            got=linear(x,w,out_dtype=od,**GEMM_CFG)[pos:pos+1]
                            check('A1_linear',ref,got,seed=seed,K=K,N=N,rows=m,row=pos,out_dtype=str(od))
        status('A1_rmsnorm')
        for seed in seeds:
            torch.manual_seed(seed)
            for d in [128,512,4096]:
                w=torch.randn(d,device='cuda',dtype=torch.bfloat16)
                probe=torch.randn(1,d,device='cuda',dtype=torch.bfloat16)
                ref=rmsnorm(probe,w,1e-6)
                for m in rows:
                    for pos in sorted({0,m-1}):
                        x=torch.randn(m,d,device='cuda',dtype=torch.bfloat16);x[pos]=probe[0]
                        check('A1_rmsnorm',ref,rmsnorm(x,w,1e-6)[pos:pos+1],seed=seed,width=d,rows=m,row=pos)
        status('A2_attention')
        paths=[[0,1,2],[0,15,31],[0,16,32],[0,63,64],[0,127,128]]
        for seed in seeds:
            torch.manual_seed(seed)
            for d in [64,128]:
                for nprompt in [1,127,128,129]:
                    H,HK=4,2
                    q0=torch.randn(H,1,d,device='cuda',dtype=torch.bfloat16)*0.2
                    kp=torch.randn(HK,nprompt,d,device='cuda',dtype=torch.bfloat16)*0.2
                    vp=torch.randn_like(kp)*0.2
                    kvis=torch.randn(HK,3,d,device='cuda',dtype=torch.bfloat16)*0.2
                    vvis=torch.randn_like(kvis)*0.2
                    kr=torch.zeros(HK,32,d,device='cuda',dtype=torch.bfloat16);vr=torch.zeros_like(kr)
                    kr[:,:3]=kvis;vr[:,:3]=vvis
                    mr=torch.zeros(1,32,device='cuda',dtype=torch.bool);mr[:,:3]=True
                    ref=fused_attn_hyb(q0,kp,vp,kr,vr,mr,**dispatch.CFG,BNB=dispatch.BNB)
                    for path in paths:
                        nn=((max(path)+1+31)//32)*32
                        for m in [1,31,32,33,63,64,65,129]:
                            for pos in sorted({0,m-1}):
                                q=torch.randn(H,m,d,device='cuda',dtype=torch.bfloat16)*0.2;q[:,pos:pos+1]=q0
                                mask=torch.zeros(m,nn,device='cuda',dtype=torch.bool);mask[pos,path]=True
                                for fill in ['random_finite','large_signed_finite']:
                                    if fill=='random_finite':
                                        kn=torch.randn(HK,nn,d,device='cuda',dtype=torch.bfloat16);vn=torch.randn_like(kn)
                                    else:
                                        kn=torch.full((HK,nn,d),1e10,device='cuda',dtype=torch.bfloat16);vn=torch.full_like(kn,-1e10)
                                        kn[:,::2]*=-1;vn[:,::2]*=-1
                                        kn[:,:,0]=0.0;vn[:,:,0]=-0.0
                                    kn[:,path]=kvis;vn[:,path]=vvis
                                    got=fused_attn_hyb(q,kp,vp,kn,vn,mask,**dispatch.CFG,BNB=dispatch.BNB)[:,pos:pos+1]
                                    check('A2_attention',ref,got,seed=seed,head_dim=d,prompt=nprompt,path=path,slots=nn,rows=m,row=pos,fill=fill)
        status('A3_commit')
        for seed in seeds:
            torch.manual_seed(seed)
            for base in [0,4]:
                for path in [[0],[0,1,2,3],[0,1,17,63],[4,5,6,7],[0,31,64,128]]:
                    layers=[]
                    for li in range(36):
                        # Arbitrary bit patterns include signed zeros/NaN payloads: this is a copy-only test.
                        bits=torch.randint(-32768,32768,(1,2,200,8),device='cuda',dtype=torch.int16)
                        bits[:,:,0,0]=-32768;bits[:,:,1,0]=0
                        layers.append(SimpleNamespace(keys=bits.view(torch.bfloat16).clone(),values=bits.roll(1,-1).view(torch.bfloat16).clone()))
                    pl=5;src=torch.tensor([pl+base+s for s in path],device='cuda')
                    selected=[(l.keys.index_select(2,src),l.values.index_select(2,src)) for l in layers]
                    prefix=[(l.keys[:,:,:pl+base].clone(),l.values[:,:,:pl+base].clone()) for l in layers]
                    compact(SimpleNamespace(layers=layers),pl,base,path)
                    okay=all(raw_equal(k,l.keys[:,:,pl+base:pl+base+len(path)]) and raw_equal(v,l.values[:,:,pl+base:pl+base+len(path)]) and raw_equal(pk,l.keys[:,:,:pl+base]) and raw_equal(pv,l.values[:,:,:pl+base]) for l,(k,v),(pk,pv) in zip(layers,selected,prefix))
                    event('A3_commit',passed=okay,seed=seed,base=base,path=path,layers=36,raw_copy_including_nonfinite_bits=True)
                    assert okay,'Commit byte/prefix mismatch'
        status('model_load')
        target=load_target(local_files_only=True)
        model=target.model
        cid='0b929729-8240-4685-b22d-68233f52e024'
        inp_path=a.inputs/f'{cid}_0140.pt'
        inp=torch.load(inp_path,map_location='cpu',weights_only=False)
        save('input.json',dict(clip_id=cid,frame_idx=140,sha256=hashlib.sha256(inp_path.read_bytes()).hexdigest()))
        prepared,_=make_inputs(target,inp); pf=prefill(target,prepared);pl=prompt_length(pf)
        token=first_token(pf,pl); cache=clone_cache(pf.past_key_values);tokens=[]; logits=[]
        active={}
        def validate_hook(module,args,kw):
            if not active: return
            tree=active['tree'];base=active['base'];q=len(tree.nodes);cap=active['capacity']
            expected_pos=(pl+base+torch.tensor([n.depth for n in tree.nodes],device='cuda').view(1,1,q)+model.vlm.model.rope_deltas.view(1,1,1)).expand(3,-1,-1)
            assert raw_equal(expected_pos,kw['position_ids']), 'logical position mismatch'
            expected_mask=torch.zeros((q,pl+cap),device='cuda',dtype=torch.bool)
            expected_mask[:,:pl+base]=True
            expected_mask[:,pl+base:pl+base+q]=torch.from_numpy(trie_ancestry(tree)).to('cuda')
            assert torch.equal(expected_mask,kw['attention_mask'][0,0]==0),'mask mismatch'
            active['position_mask_checked']=True
        hook=model.vlm.register_forward_pre_hook(validate_hook,with_kwargs=True)
        with dedicated_kernels(model,pl):
            stats0=dict(dispatch.STATS)
            for k in range(16):
                tokens.append(token)
                cache,lg=forward_tokens(model,torch.tensor([[token]],device='cuda'),cache,pl+k)
                logits.append(lg[:,0].clone())
                if token==target.eos: break
                token=int(greedy_token(lg[:,-1],target.offset,target.size).item())
            event('model_reference',passed=dispatch.STATS['fallback']==stats0['fallback'],
                  kernel_calls=dispatch.STATS['kernel']-stats0['kernel'],fallback_calls=dispatch.STATS['fallback']-stats0['fallback'],tokens=len(tokens))
            assert dispatch.STATS['fallback']==stats0['fallback']
            assert len(tokens)>=12,'reference too short for planned prefix/path coverage'
            status('model_paths')
            for base in [0,4]:
                path_tokens=tokens[base:base+8]
                for q in [8,31,32,33,63,64,65,127,128,129]:
                    siblings=[];alt=3
                    while len(siblings)<q-len(path_tokens):
                        if alt not in [path_tokens[1],target.eos] and not target.offset<=alt<target.offset+target.size:
                            siblings.append((path_tokens[0],alt))
                        alt+=1
                    for order in ['path_first','path_last']:
                        seqs=[tuple(path_tokens)]+siblings if order=='path_first' else siblings+[tuple(path_tokens)]
                        tree=build_trie(seqs);assert len(tree.nodes)==q
                        slots=[];u=tree.roots[path_tokens[0]];slots.append(u)
                        for tok in path_tokens[1:]:u=tree.nodes[u].children[tok];slots.append(u)
                        buf=FixedKVBuffer(pl,(192,256,512,1024));buf.allocate(pf.past_key_values);buf.write_prefill(pf.past_key_values)
                        for i,l in enumerate(cache.layers):
                            buf.base_k[i][:,:,pl:pl+base].copy_(l.keys[:,:,pl:pl+base]);buf.base_v[i][:,:,pl:pl+base].copy_(l.values[:,:,pl:pl+base])
                        cap=buf.fit(base+q)
                        active.update(tree=tree,base=base,capacity=cap,position_mask_checked=False)
                        before=dict(dispatch.STATS)
                        out=verify_trie(model,prepared,buf.window(cap),tree,pl,base,cap)
                        assert active['position_mask_checked']
                        active.clear()
                        kcalls=dispatch.STATS['kernel']-before['kernel'];fcalls=dispatch.STATS['fallback']-before['fallback']
                        ref_lg=torch.stack(logits[base:base+8],dim=1)
                        got_lg=out.logits[:,slots].float()
                        check('model_path_logits',ref_lg,got_lg,base=base,nodes=q,order=order,slots=slots,kernel_calls=kcalls,fallback_calls=fcalls)
                        assert fcalls==0 and kcalls==len(cache.layers),'fallback/target layer count mismatch'
                        ix=torch.tensor([pl+base+s for s in slots],device='cuda')
                        kv=True
                        for i,l in enumerate(cache.layers):
                            for expected,actual in [(l.keys[:,:,pl+base:pl+base+8],buf.base_k[i].index_select(2,ix)),(l.values[:,:,pl+base:pl+base+8],buf.base_v[i].index_select(2,ix))]:
                                if not raw_equal(expected,actual):
                                    torch.save(dict(expected=expected.cpu(),actual=actual.cpu(),base=base,nodes=q,order=order,layer=i),a.out/'mismatch.pt');kv=False;break
                            if not kv:break
                        event('model_path_kv',passed=kv,base=base,nodes=q,order=order,layers=len(cache.layers),position_mask_checked=True)
                        assert kv,'model path KV mismatch'
                        del out,buf
        hook.remove()
    save('summary.json',dict(passed=True,counts=counts,unique_recorded_clips=1,unique_recorded_frames=1,
         scope='finite configurations only; final attention BF16 bits, not a universal FP32-accumulator proof; no Flow, safety or speed claim'))
    save('status.json',dict(state='complete',counts=counts));(a.out/'DONE').write_text('Finite-domain checks passed\n')
    print('DONE',counts,flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc()
        try:
            out=Path(sys.argv[sys.argv.index('--out')+1])
            (out/'failure.json').write_text(json.dumps(dict(traceback=traceback.format_exc()),indent=2)+'\n')
            (out/'status.json').write_text(json.dumps(dict(state='failed'))+'\n')
            (out/'FAILED').write_text('Stopped at first unexpected failure\n')
        except Exception:pass
        raise
