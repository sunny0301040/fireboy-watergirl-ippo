"""Single-factor pilot. Retain wait4 tasks, optimizer and step distribution."""
from wait5_env import *
import csv,shutil,wait4_train as wt4
MAX3=15
VAL3=168026
TEST3=172026
PROTO_3=dict(PROTO_W,seed=2033,max_updates=MAX3,step_target={str(k):v/10 for k,v in WEIGHT_3.items()},
    validation=[VAL3,VAL3+8],test=[TEST3,TEST3+29],validation_every=5,
    s2a=wt4.PROTO_3['s2a'],criterion=wt4.PROTO_3['criterion'],initial=dict(run=str(wt.REFINE_TRAIN),update=80,sha256=HASH80),
    reward='safe_exit_shared_v5',base_reward='safe_exit_shared_v4',failed_wait_cost=-1.,
    cut='As wait4. Unmounted early release terminates. Add -1 once on top of -0.6 unless already charged timeout/death.',
    prior='Wait4 U6 validation sample 9/9 each S0/0.5/1, no S2a/S2 waits. 12/15 S2a timeouts are ties, not continuous holds.',
    hypothesis='Reduce the relative benefit of cutting before contact. Release -1.608 vs empty timeout -1.512. Ties could become more frequent. No action credit.',
    risk='Late release could degrade S1. Track S0/S0.5/S1 jointly. No automatic promotion.',
    stop_rule='Check after 10 updates: stop on two zero S2a sampled wait_ok and no >0.5 percentage point rise in first-step hold probability between validations. Stop on two validation passes (S2a and each retention task >=7/9 sample).',
    test_plan='After lock, 30 matched random/sample/max per stage. Frozen S2a/S2 cross-play with source. Report off/support ties and first release. No ABC.',
    budget='up to 15 x 512, 150 minute training window including validations with reserve before new update',
    changes_vs_refine=None,changes_vs_wait4='one terminal cost, new seeds, same optimizer and settings',
    remote='931d4aff01270e2cddd6e32e21ffac896f8fdf57',aborted_attempts=None)
def sources_3():
    return {**wt4.sources_3(),**{n:sha(n) for n in ('wait5_env.py','wait5_checks.py','wait5_train.py')}}
def opening(d):
    keys=read(D/'controls/verified.json')['kept']
    with (d/'s1.5/sample/actions.csv').open() as f:
        x=[sum(float(r['fp'+str(a)]) for a in keys[r['variant']]) for r in csv.DictReader(f) if int(r['step'])==1]
    assert len(x)==9
    return float(np.mean(x))
@torch.no_grad()
def evaluate_3(s,q,d,k,pol,n,first):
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
            m=first+i;seed(m);ep=start5(s,k,i%3,m);c=Counter()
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
    print(path.relative_to(D),'n top safe skill wait_ok early_release',n,g['top'],g['safe'],g['skill'],g['wait_ok'],g['early'],flush=True)
    return g
def rank_3(g):
    s0,s05,s1,a,b=[g[str(k)] for k in STG]
    s=[x['sample']['skill'] for x in (s0,s05,s1)]
    return [a['sample']['skill'],a['sample']['wait_ok'],b['sample']['skill'],a['max']['skill'],min(s),sum(s),b['sample']['wait_ok'],b['sample']['ride']]
def validate_3(s,q,d,u):
    h=digest(q);before=torch.get_rng_state()
    g={str(k):{pol:evaluate_3(s,q,d,k,pol,n,VAL3) for pol,n in [('sample',9),('max',3)]} for k in STG}
    assert digest(q)==h and torch.equal(before,torch.get_rng_state())
    result=dict(update=u,rank=rank_3(g),stages=g,p_keep=opening(d))
    save(d/'decision.json',result)
    return result
def restore_3(u):
    p=DT/'checkpoints'/f'u{u:03d}.pt'
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,c=IndependentPPO.load(p)
    assert c['run_config']['pure_rl'] and c['run_config']['sources']==sources_3() and c['updates']==u and q.obs_dim==122
    q.cfg=PPO_W
    return q
def ckpt_3(q,u,cfg):
    p=DT/'checkpoints'/f'u{u:03d}.pt'
    q.save(p,steps=u*512,updates=u,run_config=cfg)
    save(p.with_suffix('.json'),dict(sha256=sha(p)))
def fit_3(deadline):
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    checks=read(D/'controls/verified.json')
    assert checks['env']==sha('wait5_env.py') and checks['test']==sha('wait5_checks.py') and checks['csv']==sha(D/'controls/native.csv')
    assert not DT.exists() and not (D/'protocol.json').exists()
    q=load_source()
    DT.mkdir()
    (D/'source').mkdir()
    for f in sources_3():
        if Path(f).is_file():shutil.copyfile(f,D/'source'/Path(f).name)
    save(D/'protocol.json',PROTO_3)
    src=wt.REFINE_TRAIN/'checkpoints'/'u080.pt'
    cfg=dict(seed=2033,head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),pure_rl=True,
        initial=dict(path=str(src),sha=sha(src),weights=digest(q)),features=q.feature_names,
        optimizer='Adam states continued from refine R080',sources=sources_3(),settings=PROTO_3,
        deadline=deadline.isoformat(),torch=str(torch.__version__))
    t0=time.time()
    with long_session() as s:
        cfg['chrome']=s.b.version
        save(DT/'effective_config.json',cfg)
        ckpt_3(q,0,cfg)
        eps,steps,updates,progress,advlog,choices=[Log(DT/(n+'.csv')) for n in ('episodes','steps','updates','progress','advantages','schedule')]
        seed(2033);rng=random.Random(2033);counts=Counter()
        ep=val=best=None;hist=[];trained=[];durations=[];u=0
        def validate(u):
            nonlocal val,best
            if val is None:
                val=copy.copy(s);val.open()
            g=validate_3(val,q,DT/'validation'/f'u{u:03d}',u)
            hist.append(g)
            if best is None or g['rank']>best['rank']:best=g
            line=dict(update=u,p_keep=g['p_keep'],best=best['update'],minutes=round((time.time()-t0)/60,2))
            for l in STG:
                key=str(l);line['steps'+key]=counts[l]
                for pol in ('sample','max'):
                    for item in ['skill','safe','top','early_exit','released','ride','wait_ok','early']:
                        line[pol+'_'+item+key]=g['stages'][key][pol][item]
            progress.add(line)
            print('validation',u,g['rank'],'best',best['update'],flush=True)
        reason='budget'
        while u<MAX3:
            if (D/'PAUSE').exists():
                print('Paused at',u,flush=True)
                return
            need=(max(durations[-5:]) if durations else 650)*1.15+420
            if datetime.datetime.now().astimezone()+datetime.timedelta(seconds=need)>deadline:
                reason='deadline reserve';print('deadline reached before update',u+1,flush=True);break
            u+=1;ts=time.time()
            buf={r:Rollout(512,122) for r in ROLES}
            group=[];agg=Counter()
            for j in range(512):
                idx=(u-1)*512+j+1
                assert sum(counts.values())==idx-1
                if ep is None:
                    k=plan_3(counts);var=rng.randrange(3)
                    choices.add(dict(episode=len(trained)+1,first=idx,stage=k,variant=var,**{'need'+str(l):round((idx-1)*WEIGHT_3[l]/10-counts[l],2) for l in STG}))
                    ep=start5(s,k,var)
                    credit=Counter()
                ob=expand_obs(ep.obs)
                with torch.no_grad():info=stats(q,ob)
                act,lp,v=q.act(ob)
                z,re,end=take_m(ep,act,len(trained)+1,info)
                counts[k]+=1
                steps.add(dict(update=u,joint_step=idx,**z))
                nv=dict.fromkeys(ROLES,0.) if end else q.values(expand_obs(ep.obs))
                roll(buf,ob,act,lp,v,re,nv,end)
                credit.update({'credit_'+key:z[key] for key in CAP2})
                credit['exit_penalty']+=z['exit_penalty'];credit['wait_penalty']+=z['wait_penalty']
                credit['failed_wait_cost']+=z['failed_wait_cost']
                agg.update({key:z[key] for key in [*CAP2,'failed_wait_cost','exit_penalty','wait_penalty','cost','death_cost','timeout_cost','rf','rw']})
                if end:
                    row=dict(episode=len(trained)+1,update=u,**ep.result(),**credit)
                    trained.append(row);eps.add(row);group.append(row)
                    ep=None
            for r,b in buf.items():
                assert b.size==512
                av,ret=compute_gae(b.rewards,b.values,b.next_values,b.terminated,b.truncated,PPO_W.gamma,PPO_W.gae_lambda)
                assert np.isfinite(av).all()
                advlog.add(dict(update=u,agent=r,mean=float(av.mean()),sd=float(av.std()),min=float(av.min()),max=float(av.max()),value=float(b.values.mean()),target=float(ret.mean())))
            assert q.cfg.entropy_coef==PPO_W.entropy_coef
            info=q.update(buf)
            for r in ROLES:
                for key,x in info[r].items():
                    assert np.isfinite(x);agg[r+'_'+key]=x
                for j in range(6):agg[r+'_a'+str(j)]=float(np.mean(buf[r].actions==j))
            assert all(info[r][k+'_parameter_change']>0 for r in ROLES for k in ('actor','critic'))
            updates.add(dict(update=u,steps=u*512,**{'s'+str(l):counts[l] for l in STG},**agg,**{'complete_'+key:v for key,v in metrics(group).items()}))
            ckpt_3(q,u,cfg)
            save(DT/'checkpoints'/f'u{u:03d}_state.json',dict(counts={str(k):counts[k] for k in STG},curriculum_rng=rng.getstate(),episodes=len(trained),partial=ep.result() if ep else None))
            durations.append(time.time()-ts)
            def cnt(l,key):return sum(x[key] for x in group if x['stage']==l)
            print('update',u,'counts',dict(counts),'episodes',len(trained),'skills',[cnt(l,'skill') for l in STG],
                'S2a wait_ok',cnt(1.5,'wait_ok'),'early',cnt(1.5,'early'),'S2 wait_ok',cnt(2,'wait_ok'),'ride',cnt(2,'ride'),'sec',round(durations[-1]),flush=True)
            if (D/'PAUSE').exists():
                print('Paused at',u,flush=True)
                return
            if u%5==0:
                validate(u)
                if u>=10:
                    last=hist[-2:]
                    if all(h['rank'][0]>=7 and h['rank'][4]>=7 for h in last):
                        reason='validation target';break
                    if all(h['rank'][1]==0 and h['rank'][0]==0 for h in last) and last[1]['p_keep']<=last[0]['p_keep']+.005:
                        reason='stagnation';break
        if u and (not hist or hist[-1]['update']!=u):validate(u)
        n=sum(counts.values())
        assert n==u*512 and total(trained,'steps')+(ep.e.steps if ep else 0)==n
        p=DT/'checkpoints'/f'u{best["update"]:03d}.pt'
        result=dict(stop=reason,steps=n,updates=u,by_stage={str(k):counts[k] for k in STG},completed=metrics(trained),partial=ep.result() if ep else None,
            validations=hist,best=best['update'],sha=sha(p),minutes=round((time.time()-t0)/60,1))
        save(DT/'training_summary.json',result)
        b=restore_3(best['update'])
        lock=dict(checkpoint=best['update'],last=u,sha=sha(p),weights=digest(b),test=[TEST3,TEST3+29],rank=best['rank'])
        save(D/'locked.json',lock)
        print('locked',lock,flush=True)

if __name__=='__main__':
    fit_3(datetime.datetime.now().astimezone()+datetime.timedelta(minutes=150))
