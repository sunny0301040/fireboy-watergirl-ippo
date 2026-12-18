"""Protocol, initialization comparison and frozen evaluation only."""
from backward_env import *
from contextlib import nullcontext
PROT=NEW/'protocol.json'
PROTO=dict(seed=2026,rollout=512,max_joint_steps=20480,repeat=8,horizon=64,observation=120,ppo=asdict(PPO),reward='backward_shared_1',caps=CAP,step=-.005,death=-12,timeout=-1,reset=START,
    init='S1 10 samples and 1 max per initialization. Rank by sample skill, max skill, sample top, summed rise, releases, then fresh preferred.',
    initialization_seeds=[23026,23035],validation_seeds=[32026,32035],validation_max=3,test=[82026,82055],
    promotion='two consecutive 7/10 or higher sample skills, then 75% new and 25% uniformly previous lessons',
    ranking='highest validated stage, sample skills, max skills, sample tops, summed rise, releases, earliest',
    plateau='diagnose after two non-improving validation intervals. Stop after four with no progress on rank or if all 3 last evaluations had zero rise.',
    transfer='frozen selected model, stage4 validation 10 sample vs uniform. >=2 distinct strict successes above random required before audit and ABC. Test never used for eligibility.',
    controls='stage4 sample and uniform, no helper input or delay Watergirl for 8 decisions then resume live policy; primary score strict, V2 secondary only')
def model(label):
    seed(2026)
    q=IndependentPPO(120,read(NEW/'reset_obs.json')['names'],PPO)
    if label!='fresh':
        item=next(x for x in read(RUN/'locked.json')['models'] if x['stage']==label)
        p=RUN/item['path']
        assert sha(p)==item['sha']==read(p.with_suffix('.json'))['sha256']
        old,c=IndependentPPO.load(p)
        cfg=c['run_config']
        assert cfg['pure_rl'] and cfg['source']=='random' and cfg['condition']=='A' and cfg['stage']==label
        assert all(sha(k)==h for k,h in cfg['sources'].items()) and q.feature_names==old.feature_names
        for r in ROLES:q.models[r].load_state_dict(old.models[r].state_dict())
    assert all(not a.state for a in q.optimizers.values())
    assert len({id(x) for r in ROLES for x in (q.models[r].actor,q.models[r].critic,q.optimizers[r])})==6
    return q
def step(ep,a,idx):
    z=dict(episode=idx,stage=ep.stage,step=ep.e.steps+1,fa=int(a[0]),wa=int(a[1]))
    for r,k in zip(ROLES,'fw'):
        for name,n in zip(('x','y','vx','vy'),ep.xy[r]):z[k+name]=n
    re,end,c=ep.play(a)
    v=ep.lastz
    z.update(lift=v['lift'],b22=v['b22'],button=v[F]['button'],ride=int(supported(v)),support=int(v[W]['support']),frames=len(ep.frames),**c,rf=re[F],rw=re[W])
    return z,re,end
def totals(a):
    t=dict(n=len(a))
    for k in 'steps frames operated hold wait overlap off ride ride_frames board released top safe skill mechanical strict_assist v2_assist death timeout'.split():
        t[k]=total(a,k)
    for k in ['release_tick','ride_tick','top_tick']:
        t[k]=avg([z for z in a if z[k] not in (None,'')],k)
    t['rise']=round(sum(float(v['credit_rise']) for v in a),6)
    return t
@torch.no_grad()
def evaluate_set(s,q,d,k,policy,n,start_seed,control='normal'):
    dest=d/('s'+str(k))/(policy if control=='normal' else policy+'_'+control)
    if (dest/'summary.json').exists():
        old=read(dest/'summary.json')
        assert old['n']==n and old['start_seed']==start_seed and old['weights']==(digest(q) if q else None)
        return old
    dest.mkdir(parents=True)
    actions=Log(dest/'actions.csv');eps=Log(dest/'episodes.csv')
    a=[]
    weights=digest(q) if q else None
    with frozen(q) if q else nullcontext():
        for i in range(n):
            m=start_seed+i;seed(m);ep=lesson(s,k,m)
            c=Counter()
            while True:
                req=q.act(ep.obs,deterministic=policy=='max')[0] if q else tuple(map(int,ep.e.action_space.sample()))
                actual=(0,req[1]) if control=='block' else ((req[0],0) if control=='delay' and ep.e.steps<8 else req)
                z,re,end=step(ep,actual,i+1)
                actions.add(dict(seed=m,requested_f=req[0],requested_w=req[1],**z))
                for key in CAP:c['credit_'+key]+=z[key]
                if end:break
            a.append(dict(seed=m,episode=i+1,**ep.result(),**c));eps.add(a[-1])
    assert not q or weights==digest(q)
    g=dict(**totals(a),weights=weights,stage=k,policy=policy,control=control,start_seed=start_seed)
    save(dest/'summary.json',g)
    print(dest.relative_to(NEW),*[g[key] for key in ('n','ride','released','rise','top','safe','skill','mechanical')],flush=True)
    return g
def score(s,m):
    return [s['skill'],m['skill'],s['top'],s['rise'],s['released']]
def compare():
    assert len(rows(NEW/'resets.csv'))==8 and total(rows(NEW/'resets.csv'),'skill')==8
    save(PROT,PROTO)
    d=NEW/'init'
    with long_session() as s:
        options=[]
        for label in ('fresh','warm1','warm2'):
            q=model(label)
            a,b=[evaluate_set(s,q,d/label,1,pol,n,23026) for pol,n in [('sample',10),('max',1)]]
            options.append(dict(label=label,weights=digest(q),rank=score(a,b)))
        pick=max(options,key=lambda z:z['rank'])
        save(NEW/'init_selection.json',dict(selected=pick,candidates=options,previous=read(RUN/'locked.json')['models']))
        print(pick)
if __name__=='__main__':compare()

