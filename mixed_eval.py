"""One fixed actor per player. The extra channels only change numerical scale."""
from mixed_env import *
OBS=['lift_centered_y','lift_local_vy']
INIT=107026
VAL=108026
TEST=112026
PROTO_M=dict(seed=2026,rollout=512,steps=20480,updates=40,repeat=8,horizons={'0':32,'0.5':64,'1-4':64},
    reward=REWARD2,caps=CAP2,cost=-.008,death=-12,timeout=-1,ppo=asdict(PPO),step_target={str(k):v/10 for k,v in WEIGHT.items()},
    resets={str(k):[(init_path(1,0)+ascent(j) if k==.5 else init_path(k,j)) for j in range(3)] for k in (*ST,2,3,4)},
    features=OBS,scales=['(lift_y-448)/48','lift_vy/64'],migration='zero new columns, all existing parameters intact, empty Adam',
    initial=[INIT,INIT+8],validation=[VAL,VAL+8],test=[TEST,TEST+29],
    criterion='Both rankings lexicographic: S1 sample complete, S1 max complete, min(S0, S0.5) sample complete, sum S0 + S0.5 sample complete, S1 sample top, S0.5 sample top, S0 max complete, S0.5 max complete. Ties prefer earlier listed initialization or earliest validated update. No inference from a lone skill.',
    candidates=['e10','e15','b35','fresh'],validation_schedule='Every five updates, 9 stochastic and 3 deterministic for each of 0/0.5/1; same for initial comparison. Cycle 3 variants. Validation rank chooses from U05 to U40.',
    test_plan='U locked before test. Each of 0/0.5/1/2/3/4: 30 per policy, random/sample/max, variants cyclic. Only S4 counts as full local cooperation. No ABC.',
    early_exit='S0.5 and S1: first lost physical ride before credited top; a missing top with continuous contact is not early exit.',
    readiness='Engineering gate only: S0, S0.5 and S1 >= 70% sampled on last two validations and selected independent test, plus repeatable S1 successes above random.')
def expand_obs(ob):
    return {r:np.append(x,[(float(x[37])*928-448)/48,float(x[39])*8]).astype('f') for r,x in ob.items()}
def make(label):
    old=initial(label)
    assert old.feature_names[37]=='device_30.y' and old.feature_names[39]=='device_30.vy'
    q=IndependentPPO(122,old.feature_names+OBS,PPO)
    with torch.no_grad():
        for r in ROLES:
            params=old.models[r].state_dict()
            for name in ['actor.0.weight','critic.0.weight']:
                params[name]=torch.nn.functional.pad(params[name],(0,2))
            q.models[r].load_state_dict(params,strict=True)
        for state in read(M/'native/probe_obs.json').values():
            ex=expand_obs(state)
            for r in ROLES:
                for name in ('actor','critic'):
                    a=getattr(old.models[r],name)(torch.tensor(state[r]))
                    b=getattr(q.models[r],name)(torch.tensor(ex[r]))
                    torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-6)
    assert not any(opt.state for opt in q.optimizers.values())
    assert len({id(module) for r in ROLES for module in (q.models[r].actor,q.models[r].critic,q.optimizers[r])})==6
    return q
def rank(g):
    a,b,c=[g[str(k)] for k in ST]
    x,y=[i['sample']['skill'] for i in (a,b)]
    return [c['sample']['skill'],c['max']['skill'],min(x,y),x+y,c['sample']['top'],b['sample']['top'],a['max']['skill'],b['max']['skill']]
def take_m(ep,act,i,info):
    lift=ep.lastz['lift'];ride=ep.lastz[W]['ride'];vy=float(ep.obs[W][39])*512
    z,r,end=take(ep,act,i,info)
    z.update(lift_before=lift,lift_vy=vy,ride_before=int(ride),early_exit=int(ep.left_early))
    return z,r,end
def metrics(data):
    return dict(**summarize(data),early_exit=total(data,'early_exit'))
@torch.no_grad()
def evaluate_m(s,q,d,k,pol,n,first):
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
            m=first+i;seed(m);ep=begin(s,k,i%3,m);c=Counter()
            while True:
                ob=expand_obs(ep.obs)
                stat=stats(q,ob) if q else None
                act=q.act(ob,deterministic=pol=='max')[0] if q else tuple(map(int,ep.e.action_space.sample()))
                z,r,end=take_m(ep,act,i+1,stat)
                actions.add(dict(seed=m,**z))
                c.update({'credit_'+key:z[key] for key in CAP2})
                if end:break
            a.append(dict(seed=m,episode=i+1,**ep.result(),**c))
            eps.add(a[-1])
    actions.file.close();eps.file.close()
    assert q is None or h==digest(q)
    g=dict(stage=k,policy=pol,first_seed=first,weights=h,**metrics(a))
    save(path/'summary.json',g)
    print(path.relative_to(M),'n top safe skill early',n,g['top'],g['safe'],g['skill'],g['early_exit'],flush=True)
    return g
def validation(s,q,d,first):
    return {str(k):{pol:evaluate_m(s,q,d,k,pol,n,first) for pol,n in [('sample',9),('max',3)]} for k in ST}
def compare_m():
    assert read(M/'native/pass.json')['n']==24
    if not (M/'protocol.json').exists():save(M/'protocol.json',PROTO_M)
    assert read(M/'protocol.json')==json.loads(json.dumps(PROTO_M))
    scores=[]
    with long_session() as s:
        for name in PROTO_M['candidates']:
            q=make(name)
            g=validation(s,q,M/'initial'/name,INIT)
            p=source(name)
            scores.append(dict(label=name,rank=rank(g),weights=digest(q),source=str(p) if p else 'random',sha=sha(p) if p else None))
            print('candidate',name,rank(g),flush=True)
    pick=max(scores,key=lambda e:e['rank'])
    save(M/'initial.json',dict(selected=pick,candidates=scores))
    print('selected',pick,flush=True)
if __name__=='__main__':compare_m()

