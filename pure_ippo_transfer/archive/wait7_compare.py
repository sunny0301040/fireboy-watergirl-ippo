"""Pre-registered comparison of complete Pure IPPO checkpoints. No PPO updates."""
import wait6_train as w6, wait5_train as w5
from wait6_train import *
from wait7_probe import P7
D=P7
DT=D/'train'
INIT=187026
V=188026
TEST7=192026
CAND={'wait5_u005':(w5,5),'wait5_u013':(w5,13),'wait6_u005':(w6,5)}
BASE=(0,.5,1,1.25,1.5,2)
def get_base(name):
    module,u=CAND[name]
    src=module.DT/'checkpoints'/f'u{u:03d}.pt'
    q=module.restore_3(u)
    assert all(q.optimizers[r].state for r in ROLES)
    assert len({id(x) for r in ROLES for x in (q.models[r].actor,q.models[r].critic,q.optimizers[r])})==6
    assert asdict(q.cfg)==asdict(PPO_W)
    return q,dict(label=name,source=str(src),sha=sha(src),weights=digest(q))
def start7(s,k,j,m=None):return start6(s,k,j,m)
@torch.no_grad()
def assess(s,q,d,k,pol,n,first,factory=start7,stepper=take6):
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

def compare():
    meta=read(D/'physics/manifest.json')
    assert sha(D/'physics/paired.csv')==meta['pairs']
    folder=D/'comparison'
    folder.mkdir(exist_ok=True)
    rule=dict(labels=list(CAND),stages=BASE,seed=INIT,sample=9,deterministic=3,
        rank='Pass each retained sample >=7/9 and max >=2/3. Among eligible, 50% old mean, 40% S2b/S2a mean, 10% S2. Waiting tasks score 2/3 skill + 1/3 wait_ok. Then worst old sample, total old max, then earlier list entry. Without eligible models retain best minimum and pause.',
        sha=sha('wait7_compare.py'),test=[TEST7,TEST7+29])
    if not (folder/'plan.json').exists():save(folder/'plan.json',rule)
    assert read(folder/'plan.json')['sha']==sha('wait7_compare.py')
    results=[]
    with long_session() as s:
        assert s.b.version==meta['chrome']
        for name in CAND:
            q,src=get_base(name)
            d=folder/name
            g={str(k):{pol:assess(s,q,d,k,pol,n,INIT) for pol,n in [('sample',9),('max',3)]} for k in BASE}
            old=[g[str(k)]['sample']['skill'] for k in (0,.5,1)]
            mx=[g[str(k)]['max']['skill'] for k in (0,.5,1)]
            w=[2*g[str(k)]['sample']['skill']+g[str(k)]['sample']['wait_ok'] for k in (1.25,1.5,2)]
            ok=min(old)>=7 and min(mx)>=2
            score=(50*sum(old)+20*(w[0]+w[1])+10*w[2])/27
            rank=[int(ok),score if ok else min(old),min(old),sum(mx),score]
            results.append(dict(**src,rank=rank,stages=g))
            print(name,old,mx,w,rank,flush=True)
    pick=max(results,key=lambda r:r['rank'])
    save(folder/'selected.json',dict(pick=pick['label'],eligible=bool(pick['rank'][0]),sha=pick['sha'],candidates=results))
    print('chosen',pick['label'],pick['rank'],flush=True)
if __name__=='__main__':compare()
