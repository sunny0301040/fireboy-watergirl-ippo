"""Held-out evaluation only. Cross-play pairs two intact, frozen networks."""
from wait5_train import *
from types import SimpleNamespace
from pathlib import Path
import json
def pair(f,w):
    assert f.feature_names==w.feature_names
    v=SimpleNamespace(models={F:f.models[F],W:w.models[W]},device=f.device)
    v.act=lambda obs,deterministic=False: IndependentPPO.act(v,obs,deterministic)
    assert digest(v)=={F:digest(f)[F],W:digest(w)[W]}
    return v

def audit(path):
    with (path/'episodes.csv').open() as f:eps=list(csv.DictReader(f))
    with (path/'actions.csv').open() as f:actions=list(csv.DictReader(f))
    assert len(eps)==30 and [int(r['seed']) for r in eps]==list(range(TEST3,TEST3+30))
    assert [int(r['variant']) for r in eps]==list(range(3))*10
    assert sum(int(r['steps']) for r in eps)==len(actions)
    assert all(r['rf']==r['rw'] for r in actions)
    assert all(not int(r['wait_ok']) or (r['first_off'] and r['first_supported'] and int(r['first_off'])>=int(r['first_supported'])) for r in eps)
    first=[r for r in actions if r['step']=='1']
    assert len(first)==30
    held=sum(int(r['b22']) for r in first)
    wait_ties=sum(r['first_off']==r['first_supported'] and bool(r['first_off']) for r in eps)
    return dict(held_first=held,ties=wait_ties,cuts=sum(int(r['cut']) for r in actions),
        overlap_eps=sum(int(r['overlap'])>0 for r in eps),steps=len(actions),
        no_off=sum(not r['first_off'] for r in eps),first_step_ride=sum(int(r['ride']) for r in first))

@torch.no_grad()
def test():
    lock=read(D/'locked.json')
    assert lock['test']==[TEST3,TEST3+29] and sha(DT/'checkpoints'/('u%03d.pt'%lock['checkpoint']))==lock['sha']
    q=restore_3(lock['checkpoint'])
    assert digest(q)==lock['weights']
    src=load_source()
    d=D/'test'
    d.mkdir(exist_ok=True)
    before=digest(src),digest(q)
    t0=time.time()
    table=[]
    with long_session() as s:
        assert s.b.version==read(DT/'effective_config.json')['chrome']
        def cell(label,model,k,pol):
            if (D/'PAUSE').exists():raise SystemExit('evaluation pause')
            base=d/label
            path=base/f's{k}'/pol
            g=evaluate_3(s,model,base,k,pol,30,TEST3)
            cols=['n','skill','ride','board','top','safe','early','wait_ok','death','timeout','first_off','first_supported','after_wait','strict_assist','v2_assist']
            table.append(dict(pair=label,stage=k,policy=pol,**{key:g[key] for key in cols},**audit(path)))
        for k in (1.5,2,1,.5,0):
            for pol in ('sample','max','random'):
                cell('selected',None if pol=='random' else q,k,pol)
        for name,f,w in [('old_old',src,src),('new_old',q,src),('old_new',src,q)]:
            for k in (1.5,2):cell(name,pair(f,w),k,'sample')
    assert before==(digest(src),digest(q))
    log=Log(d/'metrics.csv')
    for row in table:log.add(row)
    log.file.close()
    save(d/'audit.json',dict(hashes=before,eval_sha=sha('wait5_test.py'),minutes=(time.time()-t0)/60,episodes=sum(r['n'] for r in table),test=[TEST3,TEST3+29]))
    print('held-out evaluation done',len(table),flush=True)

if __name__=='__main__':test()
