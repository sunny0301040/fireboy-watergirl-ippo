"""New frozen validation on native Chrome for Wait8. No updates, no old test selection."""
import wait7_train as w7
from wait7_train import *
D=Path('experiments/pure_ippo_from_scratch/20261220_wait8_s2036')
DT=D/'train'
CHOICES={'w7u3':(w7,3),'w5u13':(w5,13),'w6u3':(w6,3),'w6u4':(w6,4),'w6u5':(w6,5)}
PRIOR=(0,.5,1)
WAIT=(1.1,1.2,1.25)
def get8(name):
    m,u=CHOICES[name]
    src=m.DT/'checkpoints'/f'u{u:03d}.pt'
    q=m.restore_3(u)
    assert asdict(q.cfg)==asdict(PPO_W) and all(q.optimizers[r].state for r in ROLES)
    return q,dict(label=name,path=str(src),sha=sha(src),weights=digest(q))
def retention(g):
    a=[g[str(k)]['sample']['skill'] for k in PRIOR]
    b=[g[str(k)]['max']['skill'] for k in PRIOR]
    return a,b,min(a)>=6 and sum(a)>=23 and min(b)>=2
def rank(g):
    a,b,ok=retention(g)
    def cnt(k,key):return g[str(k)]['sample'][key]
    complete=sum(cnt(k,'skill') for k in WAIT)
    wait=sum(cnt(k,'wait_ok') for k in WAIT)
    overlaps=sum(cnt(k,'overlap') for k in WAIT)
    return [int(ok),complete,wait,sum(a),min(a),sum(b),overlaps]
def compare():
    d=D/'selection'
    d.mkdir(parents=True,exist_ok=True)
    proto=dict(candidates=list(CHOICES),stages=PRIOR+WAIT,sample_prior=9,max_prior=3,sample_wait_each=21,
        first_seed=197026,rank='Gate: each retained sample >=6/9, total >=23/27, max >=2/3 each. Rank eligible models by complete waits, valid release waits, old-skill total, minimum, old max total, supported overlap ticks, then list order. Never select on test.',
        eval='W7 short, medium, S2b. All prior checkpoints whole. Matched seed and variant per cell. 21 samples per waiting stage, 63 per model.',
        source=sha('wait8_select.py'))
    if not (d/'plan.json').exists():save(d/'plan.json',proto)
    assert read(d/'plan.json')['source']==proto['source']
    result=[]
    with long_session() as s:
        # Only output path formatting is adjusted. Identical environment and policy sampling.
        for name in CHOICES:
            q,meta=get8(name)
            g={}
            for k in (*PRIOR,*WAIT):
                g[str(k)]={p:measure(s,q,d/name,k,p,n,197026,begin7,take7) for p,n in ([('sample',9),('max',3)] if k in PRIOR else [('sample',21)])}
            assert digest(q)==meta['weights']
            entry=dict(**meta,stages=g,rank=rank(g))
            result.append(entry)
            print(name,entry['rank'],flush=True)
    pick=max(result,key=lambda r:r['rank'])
    save(d/'chosen.json',dict(label=pick['label'],sha=pick['sha'],eligible=bool(pick['rank'][0]),all=result))
    print('selected',pick['label'],pick['rank'],flush=True)
@torch.no_grad()
def measure(s,q,d,k,pol,n,first,factory=start7,stepper=take6):
    # evaluate_c with S2a resets (frozen policy, no updates). Reward penalties do not affect evaluation metrics.
    path=d/f's{k}'/pol
    h=digest(q) if q else None
    if (path/'summary.json').exists():
        g=read(path/'summary.json')
        assert g['weights']==h and g['first_seed']==first and g['n']==n
        return g
    path.mkdir(parents=True)
    actions=Log(path/'actions.csv');eps=Log(path/'episodes.csv')
    a=[]
    assert (q is None)==(pol=='random')
    with frozen(q) if q else nullcontext():
        for i in range(n):
            m=first+i;seed(m);ep=factory(s,k,i%3,m);c=Counter()
            while True:
                ob=expand_obs(ep.obs)
                stat=stats(q,ob) if q else None
                act=q.act(ob,deterministic=pol=='max')[0] if q else tuple(map(int,ep.e.action_space.sample()))
                z,r,end=stepper(ep,act,i+1,stat)
                actions.add(dict(seed=m,**z))
                c.update({'credit_'+key:z[key] for key in CAP2})
                if end:break
            a.append(dict(seed=m,episode=i+1,**ep.result(),**c))
            eps.add(a[-1])
    actions.file.close();eps.file.close()
    assert q is None or h==digest(q)
    g=dict(stage=k,policy=pol,first_seed=first,weights=h,**metrics(a))
    save(path/'summary.json',g)
    print(path.relative_to(D),'n top safe skill wait_ok early_release',n,g['top'],g['safe'],g['skill'],g['wait_ok'],g['early'],flush=True)
    return g


if __name__=='__main__':compare()
