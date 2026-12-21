"""Wait9. Frozen Wait8 U003 + state features, one independent PPO per role.
Always load Wait9 through load9, including its state-dependent softmax temperature.
"""
from wait9_probe import *
D9=Path('experiments/pure_ippo_from_scratch/20261220_wait9_s2037_b')
T9=D9/'train'
N9=256
P9=replace(PPO_W,minibatch_size=64)
SEED9=2037
V9=208026
TEST9=212026
TR_END=datetime.datetime.fromisoformat("2026-12-20T19:31:00+08:00").timestamp()
TEST_END=datetime.datetime.fromisoformat("2026-12-20T19:55:30+08:00").timestamp()
MAX9=7
ST9=(0,.5,1,1.1,1.2,2)
MIX9=(6,9,17,8,10,50)
ADD9=[f'button22_unmounted_{k}_{v}' for k in ('ground','air') for v in ('active','xrel','yrel','vx','vy')]
DIMS=152
TEMP=3.5
def source9():
    return {**w8.sources_3(),**{p:sha(p) for p in ('wait9b_train.py','wait9_probe.py','ippo_core.py')}}
def view9(ep):
    orig=observe8(ep)
    z=ep.lastz
    w=z[W]
    extra=np.zeros(10,dtype='f')
    if z['b22'] and not w['ride']:
        i=0 if w['support'] else 5
        x=w['x']-float(orig[W][36])*1248
        extra[i:i+5]=[1,math.tanh(x/96),math.tanh((w['y']-z['lift'])/96),math.tanh(w['vx']/200),math.tanh(w['vy']/200)]
    return {r:np.concatenate((orig[r],extra*np.array(([24]*5+[10]*5) if r==F else ([48]*5+[4]*5),dtype='f'))) for r in ROLES}
def bind9(q,temp=TEMP):
    assert q.obs_dim==DIMS and q.feature_names[142:]==ADD9 and not hasattr(q,'temp9')
    q.temp9=temp
    def soften(module,inputs,out):
        # Same distribution used by sampling, log-probs, entropy, PPO and all Wait9 tests.
        return out/(1+(temp-1)*(inputs[0][...,142:143]>0).to(out.dtype))
    q.models[W].actor.register_forward_hook(soften)
    def mask9(g):return torch.cat([torch.zeros_like(g[:,:142]),g[:,142:]],dim=1)
    for r in ROLES:
        for name,p in q.models[r].named_parameters():
            p.requires_grad_(name in ('actor.0.weight','critic.0.weight'))
            if p.requires_grad:p.register_hook(mask9)
    return q
def expand9(old,temp=TEMP):
    assert old.obs_dim==142
    q=IndependentPPO(DIMS,old.feature_names+ADD9,P9)
    for r in ROLES:
        sd=old.models[r].state_dict()
        for name in ['actor.0.weight','critic.0.weight']:
            sd[name]=torch.nn.functional.pad(sd[name],(0,10))
        q.models[r].load_state_dict(sd,strict=True)
    assert not any(x.state for x in q.optimizers.values())
    assert len({id(a) for r in ROLES for a in (q.optimizers[r],q.models[r].actor,q.models[r].critic)})==6
    return bind9(q,temp)
def audit9(old,q):
    norms={}
    for r in ROLES:
        base=old.models[r].state_dict()
        for k,p in q.models[r].state_dict().items():
            if k in ('actor.0.weight','critic.0.weight'):
                norms[r+'_'+k.split('.')[0]]=float(p[:,142:].norm())
                p=p[:,:142]
            assert torch.equal(base[k],p)
    return norms
def pick9(u):return T9/'checkpoints'/('u%03d.pt'%u)
def load9(u):
    p=pick9(u)
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,c=IndependentPPO.load(p)
    assert c['run_config']['pure_rl'] and c['run_config']['sources']==source9() and c['updates']==u and c['run_config']['temperature']==TEMP
    return bind9(q)
def step9(ep,act,i,info):
    w=ep.lastz[W]
    ground=int(w['support'] and not w['ride'])
    row,r,end=take8(ep,act,i,info)
    jump=int(ground and any(not f[W]['support'] and f[W]['vy'] < -50 for f in ep.frames))
    row.update(ground_before=ground,jump_action=int(ground and act[1]>=3),takeoff=jump,platform_ticks=sum(int(supported(f)) for f in ep.frames))
    assert r[F]==r[W]
    return row,r,end
def result9(ep,g):
    r=ep.result()
    off=r['first_off']
    a=g[(off-1)//8] if off else None
    return dict(**r,ground_launch=int(any(e['takeoff'] for e in g)),jump_action=int(any(e['jump_action'] for e in g)),
        p_jump=sum(g[0]['wp'+str(i)] for i in (3,4,5)) if 'wp3' in g[0] else None,
        held1=int(g[0]['b22']),seen_at_release=a['w_supported_before'] if a else None,
        launch_board=int(bool(r['board']) and any(e['takeoff'] for e in g)),
        held2=int(len(g)>1 and g[0]['b22'] and g[1]['b22']))
@torch.no_grad()
def play9(s,q,k,j,m,policy,acts,i):
    seed(m)
    ep=begin7(s,k,j,m);g=[]
    while True:
        x=view9(ep)
        info=stats(q,x) if q else None
        a=q.act(x,deterministic=policy=='max')[0] if q else tuple(map(int,ep.e.action_space.sample()))
        row,_,end=step9(ep,a,i,info)
        acts.add(dict(seed=m,**row));g.append(row)
        if end:break
    return dict(seed=m,episode=i,**result9(ep,g))
@torch.no_grad()
def preflight9(s,q,b):
    log=Log(D9/'physics'/'equivalence.csv')
    for k in ST9:
        for j in range(3 if k==2 else 1):
            ep=begin7(s,k,j,207126+j)
            old=observe8(ep);new=view9(ep)
            assert not ep.tracker.events and not ep.tracker.done()
            if k==2:assert new[W][142]>0 and ep.lastz['b22'] and not ep.tracker.trip
            for r in ROLES:
                src=b.models[r];dst=q.models[r]
                x,y=torch.tensor(old[r]),torch.tensor(new[r])
                assert torch.equal(x,y[:142])
                t=TEMP if r==W and y[142]>0 else 1.
                diff=float((src.actor(x)-dst.actor(y)*t).abs().max())
                val=float((src.value(x)-dst.value(y)).abs().max())
                assert max(diff,val)<1e-5
                log.add(dict(stage=k,variant=j,role=r,temp=t,logits_difference_before_temperature=diff,value_delta=val,
                    old_jump=float(src.distribution(x).probs[3:].sum()),new_jump=float(dst.distribution(y).probs[3:].sum())))
    log.file.close()
    print('physical preflight OK',flush=True)
def save9(u,q,old,cfg):
    norms=audit9(old,q)
    if u:assert min(norms.values())>0
    p=pick9(u);q.save(p,steps=N9*u,updates=u,run_config=cfg)
    save(p.with_suffix('.json'),dict(sha256=sha(p),base_identical=True,norms=norms))
@torch.no_grad()
def valid9(s,q,u):
    d=T9/'validation'/('u%03d'%u)
    d.mkdir(parents=True)
    a=Log(d/'steps.csv');e=Log(d/'episodes.csv');g=[]
    before=digest(q)
    with frozen(q):
        for k in (0,.5,1,1.1,1.2,2):
            pol='max' if k in (0,.5,1,1.1) else 'sample'
            for i in range(6 if k==2 else 3):
                r=play9(s,q,k,i%3,V9+i,pol,a,len(g)+1)
                e.add(dict(policy=pol,**r));g.append(r)
    a.file.close();e.file.close()
    assert before==digest(q)
    def n(k,key='skill'):return sum(int(x[key]) for x in g if x['stage']==k)
    prior=[n(k) for k in (0,.5,1,1.1)]
    rank=[int(min(prior)>=2),n(2),n(2,'wait_ok'),n(2,'launch_board'),n(2,'ground_launch'),n(1.2),sum(prior)]
    v=dict(update=u,old_max=prior,rank=rank,weights=before)
    save(d/'decision.json',v)
    print('validation',u,prior,rank,flush=True)
    return v

def fit9():
    t0=time.time();seed(SEED9)
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    D9.mkdir()
    shutil.copytree(ROOT9/'physics',D9/'physics',ignore=shutil.ignore_patterns('equivalence.csv'))
    p=D9/'physics'
    v=read(p/'done.json')
    assert v['src']==sha('wait9_probe.py') and v['trials']==sha(p/'trials.csv') and v['frames']==sha(p/'frames.csv')
    assert len([r for r in rows(p/'trials.csv') if int(r['wait_ok'])])==4
    old=w8.restore_3(3)
    src=read(w8.D/'locked.json')
    assert digest(old)==src['weights'] and src['sha']==sha(w8.DT/'checkpoints/u003.pt')
    q=expand9(old)
    cfg=dict(aborted_ppo_steps=256,aborted_dir=str(ROOT9),aborted_reason="duplicate log field after first optimizer step; no updated checkpoint retained",seed=SEED9,rollout=N9,max_updates=MAX9,ppo=asdict(P9),pure_rl=True,temperature=TEMP,
        source_run=str(w8.D),initial=src,sources=source9(),features=q.feature_names,
        deadline_train=TR_END,deadline_test=TEST_END,validation=V9,test=TEST9,chrome=v['chrome'],
        head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),
        treatment='W temperature 3.5 for ground support with active B22 and not riding. All 6 actions equally temperature scaled, including in log_probs, no labels. Load via wait9b_train.load9. Original 142 inputs and parameters frozen. Fresh Adam. Ground and air state-only extra blocks, gains F=24/10 W=48/4.',
        stages=ST9,percent=MIX9,ground_variants='0,1 uniform first 768 joint steps then 0,1,2 uniform; original native resets',
        reward='safe_exit_shared_v5 unchanged, repeat=8. Ground launch detection only for logging, no reward.',
        select_rule='U4 and final completed update. Prior max (0,0.5,1,short) all >=2/3 first; S2 sampled full, wait, launch+board, takeoff, medium full, prior total; ties earlier. Stop if retention fails. No test selection.',
        test_plan='Frozen 212026+ cyclic 3 variants. Priority matched S2 Wait8 / untrained T3.5 / Wait9, retention and short/medium. Max one per variant. Paired early/late and no-cut S2 if time. No ABC.')
    T9.mkdir();save(D9/'protocol.json',cfg)
    (D9/'source').mkdir()
    for f in source9():
        if Path(f).is_file():shutil.copyfile(f,D9/'source'/Path(f).name)
    with long_session() as s:
        assert v['chrome']==s.b.version
        preflight9(s,q,old)
        save9(0,q,old,cfg)
        steps,eps,updates,adv=[Log(T9/(v+'.csv')) for v in ('steps','episodes','updates','advantage')]
        seed(SEED9);rng=random.Random(SEED9);counts=Counter()
        hist=[];done=[];ep=None;g=[];elapsed=[];val=None;reason='update cap'
        for u in range(1,MAX9+1):
            if elapsed and (time.time()+max(elapsed[-3:])*1.12+180>TR_END or (D9/'PAUSE').exists()):
                reason='time reserve or pause';break
            ts=time.time()
            buf={r:Rollout(N9,DIMS) for r in ROLES}
            group=[];agg=Counter()
            for j in range(N9):
                idx=(u-1)*N9+j+1
                if ep is None:
                    k=ST9[max(range(len(ST9)),key=lambda x:MIX9[x]*idx/100-counts[ST9[x]])]
                    variant=rng.randrange(2 if k==2 and idx<=768 else 3)
                    ep=begin7(s,k,variant);g=[]
                ob=view9(ep)
                with torch.no_grad():info=stats(q,ob)
                act,lp,vs=q.act(ob)
                row,re,end=step9(ep,act,len(done)+1,info)
                steps.add(dict(update=u,joint_step=idx,**row));g.append(row)
                nv=dict.fromkeys(ROLES,0.) if end else q.values(view9(ep))
                roll(buf,ob,act,lp,vs,re,nv,end)
                counts[k]+=1
                agg.update({n:row[n] for n in [*CAP2,'exit_penalty','wait_penalty','failed_wait_cost','cost','death_cost','timeout_cost','rf','rw']})
                if end:
                    r=dict(episode=len(done)+1,update=u,**result9(ep,g))
                    eps.add(r);group.append(r);done.append(r);ep=None;g=[]
            for r,b in buf.items():
                assert b.size==N9
                with torch.no_grad():
                    dist=q.models[r].distribution(torch.tensor(b.observations))
                    err=(dist.log_prob(torch.tensor(b.actions))-torch.tensor(b.log_probs)).abs().max().item()
                    assert err<1e-5,err
                av,rt=compute_gae(b.rewards,b.values,b.next_values,b.terminated,b.truncated,P9.gamma,P9.gae_lambda)
                adv.add(dict(update=u,agent=r,mean=float(av.mean()),sd=float(av.std()),value=float(b.values.mean()),target=float(rt.mean()),logp_err=err))
            info=q.update(buf)
            for r in ROLES:
                for key,x in info[r].items():
                    assert np.isfinite(x);agg[r+'_'+key]=x
                for j in range(6):agg[r+'_a'+str(j)]=float(np.mean(buf[r].actions==j))
            assert all(info[r][k+'_parameter_change']>0 for r in ROLES for k in ('actor','critic'))
            ground=[r for r in group if r['stage']==2]
            metric={key:sum(int(r[key]) for r in ground) for key in ('ground_launch','board','wait_ok','skill','early','held2')}
            elapsed.append(time.time()-ts)
            updates.add(dict(update=u,steps=u*N9,seconds=elapsed[-1],episodes=len(group),s2_n=len(ground),**{'s2_'+key:value for key,value in metric.items()},**{'steps'+str(k):counts[k] for k in ST9},**agg))
            save9(u,q,old,cfg)
            print('u',u,'steps',u*N9,'s2',len(ground),metric,'seconds',round(elapsed[-1]),flush=True)
            if u==4:
                val=copy.copy(s);val.open()
                hist.append(valid9(val,q,u))
                if not hist[-1]['rank'][0]:
                    reason='retention guard';break
        last=len(elapsed)
        assert last and sum(counts.values())==last*N9==sum(r['steps'] for r in done)+len(g)
        for h in [eps,steps,updates,adv]:h.file.close()
        if not hist or hist[-1]['update']!=last:
            hist.append(valid9(s,q,last))
        best=max(hist,key=lambda r:r['rank'])
        num=best['update'];b=load9(num)
        assert digest(b)==best['weights']
        lock=dict(checkpoint=num,last=last,weights=best['weights'],sha=sha(pick9(num)),test=TEST9,rank=best['rank'])
        save(T9/'training_summary.json',dict(steps=N9*last,updates=last,episodes=len(done),partial_steps=len(g),counts={str(k):counts[k] for k in ST9},duration=time.time()-t0,reason=reason,validation=hist,selected=lock))
        save(D9/'locked.json',lock)
        print('locked',lock,flush=True)
if __name__=='__main__':fit9()
