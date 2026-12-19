"""Common pretraining, gated credit assignment, and held-out lift evaluation."""
from coop_lift import *
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from coop_preflight import protect
from contextlib import contextmanager
import time
PPO=replace(CFG,entropy_coef=.025)
PROTOCOL=RUN/'protocol.json'
def code():
    return {**version(),**{p:sha(p) for p in ('adaptive_lift.py','adaptive_browser.py','adaptive_env.py','adaptive_eval.py','coop_lift.py','coop_train.py','coop_preflight.py')}}
def digest(q):
    return {r:hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in q.models[r].state_dict().values())).hexdigest() for r in ROLES}
def load_local(p):
    assert RUN in p.parents and sha(p)==read(p.with_suffix('.json'))['sha256']
    q,ck=IndependentPPO.load(p)
    assert ck['run_config']['sources']==code() and ck['run_config']['pure_rl']
    return q
def new_episode(s,mode,cond,n=None):
    for j in range(3):
        try:return OneWay(s,n,cond,mode)
        except Timeout:
            print('retry reset before action',j,flush=True)
            if j==2:raise
            s.close();s.open()
def roll(buf,obs,act,lp,values,re,nv,end):
    for i,r in enumerate(ROLES):
        buf[r].add(obs[r],act[i],lp[r],values[r],re[r],nv[r],end,False)
        assert np.isclose(buf[r].rewards[buf[r].size-1],re[r])
def record(ep,act,idx):
    z=dict(episode=idx,step=ep.e.steps+1)
    for k,r,v in zip('fw',ROLES,act):
        z[k+'action']=int(v)
        z.update({k+n:t for n,t in zip(('x','y','vx','vy'),ep.xy[r])})
    re,end,p=ep.transition(act)
    last=ep.frames[-1]
    z.update(lift=last['lift'],b22=last['b22'],b20=last['b20'],ride=int(last[W]['ride']),frames=len(ep.frames),**p)
    return z,re,end
def summary(a):
    z=dict(n=len(a))
    for k in 'steps frames init ops22 operated contact wait ride ride_frames board released top safe assists success bidirectional death timeout'.split():
        z[k]=sum(int(v[k]) for v in a)
    z['success_steps']=avg([v for v in a if int(v['success'])],'steps')
    return z
@torch.no_grad()
def evaluate(s,q,d,policy,mode,cond='A',test=False,control='normal'):
    d=d/(policy if control=='normal' else policy+'_'+control)
    d.mkdir(parents=True)
    eps=Log(d/'episodes.csv');steps=Log(d/'actions.csv')
    n=30 if test else (3 if policy=='max' else 10)
    v=[]
    for i in range(n):
        t=(72026 if test else 12026)+i;seed(t)
        ep=new_episode(s,mode,cond,t)
        while True:
            requested=q.act(ep.obs,deterministic=policy=='max')[0] if q else tuple(int(b) for b in ep.e.action_space.sample())
            act=requested
            if control=='block':act=(0,act[1])
            if control=='delay' and ep.e.steps<8:act=(act[0],0)
            z,re,end=record(ep,act,i+1)
            steps.add(dict(seed=t,requested_f=requested[0],requested_w=requested[1],**z))
            if end:break
        a=dict(episode=i+1,seed=t,**ep.row())
        eps.add(a);v.append(a)
    g=summary(v)
    g.update(mode=mode,policy=policy,condition=cond,control=control,test=test)
    save(d/'summary.json',g)
    print(d.relative_to(RUN),*[g[k] for k in ['n','operated','ride','board','released','top','safe','success','timeout']],flush=True)
    return g
def setup_validation():
    global valctx,val
    valctx=long_session();val=valctx.__enter__()
def close_validation():valctx.__exit__(None,None,None)
def validate(q,d,mode,cond):
    with frozen(q):
        return [evaluate(val,q,d,p,mode,cond) for p in ('sample','max')]
def branch(stage):
    cond=stage if stage in ['A','B','C'] else 'A'
    plan=read(PROTOCOL)
    base=None;mode=plan['mode'];cfg=PPO
    if stage=='warm2':
        alt=read(RUN/'second.json')
        mode=alt['mode']
        base=RUN/alt['init'] if alt['init'] else None
        if base:assert RUN/'warm1' in base.parents
    if stage in ['A','B','C']:
        gate=read(RUN/'gate.json')
        assert gate['pass'] and gate['success']>=2 and gate['success']>gate['random'] and gate['audit']
        base=RUN/gate['path'];mode=gate['mode']
        assert sha(base)==gate['sha']
    return cond,base,mode,cfg
def train(stage):
    assert stage in ['warm1','warm2','A','B','C']
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()==BASE
    cond,base,mode,cfg=branch(stage)
    d=RUN/stage;d.mkdir()
    seed(2026)
    with long_session() as s,ThreadPoolExecutor(max_workers=1) as pool:
        names=s.env.encoder.names+EXTRA+NAMES
        q=IndependentPPO(len(names),names,cfg)
        if base:
            prev=load_local(base)
            assert prev.feature_names==names
            for r in ROLES:q.models[r].load_state_dict(prev.models[r].state_dict())
        assert len(names)==120 and all(not o.state for o in q.optimizers.values())
        assert len({id(n) for r in ROLES for n in [q.models[r].actor,q.models[r].critic,q.optimizers[r]]})==6
        conf=dict(argv=sys.argv,base=BASE,pure_rl=True,seed=2026,stage=stage,condition=cond,mode=mode,source=str(base) if base else 'random',parent_sha=sha(base) if base else None,initial=digest(q),optimizer='fresh Adam',horizon=H,features=names,ppo=asdict(cfg),reward=VER,repeat=8,rollout=512,protocol=read(PROTOCOL),sources=code(),chrome=s.b.version,torch=str(torch.__version__))
        if stage in ('B','C'):assert conf['initial']==read(RUN/'A/effective_config.json')['initial']
        save(d/'effective_config.json',conf)
        checkpoint(q,d,0,conf)
        eps,x,u=[Log(d/(n+'.csv')) for n in ('episodes','steps','updates')]
        ep=None;a=[];gates=[];frames=0
        if stage.startswith('warm'):
            with frozen(q):evaluate(s,None,d/'validation','random',mode)
        pool.submit(setup_validation).result()
        try:
            seed(2026)
            for update in range(1,41):
                buf={r:Rollout(512,len(names)) for r in ROLES}
                group=[];agg=Counter()
                for j in range(512):
                    if ep is None:ep=new_episode(s,mode,cond)
                    obs=ep.obs;act,lp,v=q.act(obs)
                    z,re,end=record(ep,act,len(a)+1)
                    x.add(dict(update=update,**z))
                    frames+=z['frames']
                    for k in ['press','lower','approach','board','rise','top','land','assist','time','death','timeout','common','extraF','extraW','rf','rw']:agg[k]+=z[k]
                    nv=dict.fromkeys(ROLES,0.) if end else q.values(ep.obs)
                    roll(buf,obs,act,lp,v,re,nv,end)
                    if end:
                        row=dict(episode=len(a)+1,update=update,**ep.row())
                        a.append(row);group.append(row);eps.add(row);ep=None
                stats=q.update(buf)
                for r in ROLES:
                    for k,v in stats[r].items():
                        assert np.isfinite(v);agg[r+'_'+k]=v
                    for k in ['actor','critic']:assert stats[r][k+'_parameter_change']>0
                    for j in range(6):agg[r+'_a'+str(j)]=float(np.mean(buf[r].actions==j))
                u.add(dict(update=update,steps=update*512,frames=frames,**agg,**{'complete_'+k:v for k,v in summary(group).items()}))
                print(stage,update,len(a),*[sum(y[k] for y in a) for k in ('operated','ride','board','released','top','success')],flush=True)
                if update==1 or not update%5:checkpoint(q,d,update,conf)
                if not update%5:
                    vals=pool.submit(validate,q,d/'validation'/f'u{update:02d}',mode,cond).result()
                    gates.append(dict(update=update,sample=vals[0],maximum=vals[1]))
        finally:pool.submit(close_validation).result()
        save(d/'training_summary.json',dict(steps=update*512,frames=frames,updates=update,complete=summary(a),partial=ep.row() if ep else None,validation=gates))
if __name__=='__main__':train(sys.argv[1])

