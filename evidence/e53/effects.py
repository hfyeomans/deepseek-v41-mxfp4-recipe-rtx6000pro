import sys, json, os, struct
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from sglang.srt.environ import envs
arm=sys.argv[1]
if arm=='t38d-stage2':
    import sglang.srt.eplb.expert_distribution as ed
    import sglang.srt.layers.moe.runtime_expert_mask as masks
    ed.get_exec=lambda:NS(moe=NS(kt_num_gpu_experts=2))
    count=torch.zeros((5,2,8),dtype=torch.int64);count[:,:,6:]=2
    torch.save({'logical_count':count},'/tmp/expert_distribution_recorder_test.pt')
    obj=NS(_accumulator=NS(dump=lambda **kw:None),_reset=lambda:None)
    for flag,folder in [(0,''),(1,''),(1,'/tmp/out')]:
        os.environ['SGLANG_DSV41_RUNTIME_EXPERT_MASK']=str(flag)
        os.environ['SGLANG_DSV41_RUNTIME_EXPERT_MASK_DIR']=folder
        masks._GLOBAL=None
        ed._ExpertDistributionRecorderReal.dump_record(obj)
        fed=masks._GLOBAL.passes_fed if masks._GLOBAL is not None else 0
        output=Path('/tmp/out/runtime-mask.jsonl')
        print('mask',flag,folder,'fed',fed,'file',output.exists())
        assert fed==flag*5 and output.exists()==bool(folder)
        if folder: assert json.loads(output.read_text())['gpu_ids_per_layer']==[[6,7],[6,7]]
    sys.exit(0)
from sglang.srt.layers.engram import _FileTable
names=['layers.1.engram.embed.'+s for s in ('weight','scale')]
header=json.dumps({n:dict(dtype=d,shape=[32,w],data_offsets=offs) for n,d,w,offs in zip(names,['F8_E4M3','F8_E8M0'],[256,8],[[0,8192],[8192,8448]])}).encode().ljust(320)
Path('/tmp/model.safetensors.index.json').write_text(json.dumps({'weight_map':dict.fromkeys(names,'t.bin')}))
Path('/tmp/t.bin').write_bytes(struct.pack('<Q',len(header))+header+bytes(i%251 for i in range(8448)))
os.environ['SGLANG_DSV41_ENGRAM_FILE_PREFETCH']='ahead'
ids=torch.tensor([7,15,29])
if arm=='t349-admission-prefetch':
    import sglang.srt.managers.scheduler as sched
    sched.get_schedule=lambda:NS(chunked_prefill_size=3)
for flag in [0,1]:
    os.environ['SGLANG_DSV41_ENGRAM_ROW_CACHE_MB']=str(flag if arm=='t348-rowcache' else 0)
    os.environ['SGLANG_DSV41_ENGRAM_ADMISSION_PREFETCH']=str(flag if arm=='t349-admission-prefetch' else 0)
    tbl=_FileTable('/tmp',1,0,32)
    if arm=='t349-admission-prefetch':
        hasher=NS(history=torch.zeros(1),max_ngram_size=4,hash_chunk=lambda x:x.tokens[:,None,None])
        model=NS(engram_hasher=hasher,engram_ahead_layers=[NS(embed=NS(file_table=tbl),layer_hash_index=0)])
        sched.Scheduler._engram_admission_prefetch(NS(tp_worker=NS(model_runner=NS(model=model))),NS(full_untruncated_fill_ids=[7,15,29,30]))
    for _ in range(2):
        tbl.submit(ids); w,s=tbl.gather(ids)
        assert torch.equal(w.view(torch.uint8),tbl.weight.view(torch.uint8)[ids]) and torch.equal(s.view(torch.uint8),tbl.scale.view(torch.uint8)[ids])
    print(arm,flag,{k:v for k,v in tbl.stats.items() if 'hit' in k or 'miss' in k})
    if arm=='t348-rowcache': assert tbl.stats['cache_hit']==3*flag and tbl.stats['cache_miss']==3*flag
    else: assert tbl.stats['adm_hit']==flag
