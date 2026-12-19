"""Compare initial policies and run identical frozen conditions. Evaluation never calls update."""
from exit_env import *
PLAN2=Z/'protocol.json'
SETTINGS=dict(seed=2026,maximum=20480,rollout=512,repeat=8,horizon=LIMIT2,ppo=asdict(PPO),reward=REWARD2,caps=CAP2,step_cost=-.008,death=-12,timeout=-1,
    variants={k:[init_path(k,j) for j in range(3)] for k in range(5)},initial_seeds=[91026,91034],validation=[92026,92037],test=[102026,102055],
    initialization='9 stochastic and 3 deterministic per stage 0 and 1. Rank by 2*S0 skill + S1 top + 3*S1 skill (sample), then S0 skill, S1 top, S0 max skill, fresh.',
    promotion='Every 5 updates, 12 sample and 3 max per tested stage. Need two consecutive sample results >=9/12 on current stage. Retain 25% earlier lessons uniformly. Validate S0 and S1 at each checkpoint.',
    selection='S4 strict count if evaluated, highest active stage, sample skill count there, S0 skills plus S1 skills, S1 top, current deterministic skills, earliest.',
    stop='Four successive validations without better rank on the same active stage, or three consecutive validations with no positive progress (S0 actual exits, S1 top, S2 credited boarding, S3-4 operation). Log diagnostics after two stalls.',
    controls='New strict V1 unchanged. V2 diagnostic only. S4 compare normal vs no helper inputs and delayed W for first 8 decisions. S2 test all variants paired by policy RNG for same seed; standard test cycles j=i%3. No ABC updates.')
def build(label):
    seed(2026)
    q=IndependentPPO(120,read(NEW/'reset_obs.json')['names'],PPO)
    if label!='fresh':
        old=restore_b(int(label[1:]))
        assert q.feature_names==old.feature_names
        for r in ROLES:q.models[r].load_state_dict(old.models[r].state_dict())
        assert digest(q)==digest(old)
    assert not any(opt.state for opt in q.optimizers.values())
    assert len({id(m) for r in ROLES for m in [q.models[r].actor,q.models[r].critic,q.optimizers[r]]})==6
    return q
def take(ep,act,index,obsinfo=None):
    after=int(ep.stage==0 or ep.tracker.top_at is not None)
    z,re,end=step(ep,act,index)
    z.update(variant=ep.var,after_top=after)
    if obsinfo:z.update(obsinfo)
    assert re[F]==re[W]
    if ep.stage==0:assert not any(z[k] for k in ['descent','board','rise','top'])
    return z,re,end
def summarize(a):
    g=totals(a)
    for key in ['early','wait_ok','v1_physical']:
        g[key]=total(a,key)
    for key in ['first_off','first_supported','after_wait','stable_tick']:
        g[key]=avg([v for v in a if v[key] not in (None,'')],key)
    return g
@torch.no_grad()
def check_policy(s,q,d,k,pol,n,first,control='normal',fixed=None):
    sub=pol if control=='normal' else pol+'_'+control
    path=d/f's{k}'/(sub if fixed is None else sub+'_v'+str(fixed))
    h=digest(q) if q else None
    if (path/'summary.json').exists():
        g=read(path/'summary.json')
        assert g['weights']==h and g['first_seed']==first and g['n']==n and g['variant']==fixed
        return g
    path.mkdir(parents=True)
    actions=Log(path/'actions.csv');eps=Log(path/'episodes.csv')
    allrows=[]
    with frozen(q) if q else nullcontext():
        for i in range(n):
            m=first+i;seed(m);ep=begin_exit(s,k,i%3 if fixed is None else fixed,m)
            c=Counter()
            while True:
                opt=stats(q,ep.obs) if q else None
                req=q.act(ep.obs,deterministic=pol=='max')[0] if q else tuple(map(int,ep.e.action_space.sample()))
                actual=(0,req[1]) if control=='block' else ((req[0],0) if control=='delay' and ep.e.steps<8 else req)
                z,re,end=take(ep,actual,i+1,opt)
                actions.add(dict(seed=m,requested_f=req[0],requested_w=req[1],**z))
                for key in CAP2:c['credit_'+key]+=z[key]
                if end:break
            allrows.append(dict(seed=m,episode=i+1,**ep.result(),**c))
            eps.add(allrows[-1])
    assert q is None or digest(q)==h
    g=dict(**summarize(allrows),stage=k,policy=pol,weights=h,first_seed=first,control=control,variant=fixed)
    save(path/'summary.json',g)
    print(path.relative_to(Z),*[g[key] for key in ['n','operated','ride','board','released','top','safe','skill','mechanical']],flush=True)
    return g
def pair(s,q,d,k,n,base):
    return {pol:check_policy(s,q,d,k,pol,count,base) for pol,count in [('sample',n),('max',3)]}
def compare_exit():
    verify=[*rows(Z/'controls.csv'),*rows(Z/'reach.csv')]
    if (Z/'extra.csv').exists():verify+=rows(Z/'extra.csv')
    assert {(int(v['stage']),int(v['variant'])) for v in verify if int(v['skill'])}==set(itertools.product(range(5),range(3)))
    assert sha('backward_assist.py')==read(Z/'git_initial.json')['assist']
    save(PLAN2,SETTINGS)
    scores=[]
    with long_session() as s:
        for label in ('fresh','u10','u35'):
            q=build(label)
            a,b=[pair(s,q,Z/'initial'/label,k,9,91026) for k in (0,1)]
            x=a['sample']['skill'];y=b['sample']['top'];z=b['sample']['skill']
            scores.append(dict(label=label,weights=digest(q),rank=[2*x+y+3*z,x,y,a['max']['skill'],int(label=='fresh')]))
    pick=max(scores,key=lambda x:x['rank'])
    save(Z/'selected_initial.json',dict(candidates=scores,selected=pick))
    print('selected',pick)
if __name__=='__main__':compare_exit()

