"""Frozen comparisons. Run once per output location."""
from train_pure_ippo import *
def read(p):return json.loads(p.read_text(encoding='utf8'))
@torch.no_grad()
def evaluate(e,p,d,m,policy,test=False):
    d.mkdir(parents=True)
    q=None
    if p:
        assert sha(p)==read(p.with_suffix('.json'))['sha256']
        q,ck=IndependentPPO.load(p)
        cfg=ck['run_config']
        assert cfg['pure_rl'] and cfg['sources']==sources() and q.feature_names==e.encoder.names
        for model in q.models.values():model.eval().requires_grad_(False)
    eps,steps=[Log(d/(n+'.csv')) for n in ('episodes','actions')]
    a=[]
    for i in range(30 if test else 20):
        n=(42026 if test else 12026)+i
        seed(n)
        ep=Episode(e,m,i+1,i%len(PHASES[m]),n)
        while True:
            act=q.act(ep.obs,deterministic=policy=='max')[0] if q else e.action_space.sample()
            z=trace(ep,act)
            for r,k in zip(ROLES,'fw'):
                prob=q.models[r].distribution(torch.from_numpy(ep.obs[r])).probs.numpy() if q else np.ones(6)/6
                z.update({k+str(j):float(v) for j,v in enumerate(prob)})
                z[k+'H']=float(-sum(prob*np.log(prob+1e-20)))
            _,end,t=ep.step(act)
            attach(z,ep)
            steps.add(dict(seed=n,**z,**t))
            if end:break
        eps.add(ep.row);a.append(ep.row)
        if test and m=='full':print(policy,i+1,ep.row['steps'],ep.row['reason'])
    v=summarise(a)
    save(d/'evaluation_summary.json',dict(argv=sys.argv,policy=policy,test=test,mode=m,limit=LIMIT[m],repeat=8,sha256=sha(p) if p else None,**v))
    print(d,v,flush=True)
def batch(stage):
    test=stage=='test'
    for u in ([0] if stage=='baseline' or test else [20,40]):
        if test:
            lock=read(AUD/'locked.json')
            p=ROOT/lock['checkpoint']
            assert sha(p)==lock['sha256']
        else:p=ROOT/stage/f'checkpoints/u{u:02d}.pt' if u else None
        base=ROOT/stage if not u else ROOT/stage/f'validation/u{u:02d}'
        for m in (['pool','early','full'] if test else ['origin','pool','early']):
            for policy in (['sample','max'] if p else ['random']):
                d=base/(m+'_'+policy)
                if (d/'evaluation_summary.json').exists():continue
                with browser() as e:
                    install(e)
                    evaluate(e,p,d,m,policy,test)
if __name__=='__main__':batch(sys.argv[1])

