"""Refinement segment (Pure RL IPPO, exploratory pilot), authorised by the user 2026-12-19.

Goal: raise sampled S0.5 / S1 complete skill (step 1 of the continuation report).
Starts from continuation C085 (weights + both Adam states). Reward safe_exit_shared_v3
unchanged. Changes fixed before training: step shares S0/S0.5/S1 = 10/45/45 %, entropy
coefficient annealed linearly 0.015 -> 0.005 over MAXR updates. New seeds: training 2029,
validation 128026-128034, test 132026-132055. Validation every 10 updates with the same
rank(); stops at MAXR updates or the deadline. Only PPO samples enter the rollouts.
"""
import cont_train as ct
from cont_train import *
D=M.parent/'20261219_refine_s2029'
DT=D/'train'
INIT2=85
MAX2=80
VALR=128026
TEST2=132026
WEIGHT_R={0:1,0.5:4.5,1:4.5}
def ent(u):return round(.015-(.015-.005)*min(u-1,MAX2-1)/(MAX2-1),6)
PROTO2=dict(PROTO_C,seed=2029,max_updates=MAX2,step_target={str(k):v/10 for k,v in WEIGHT_R.items()},
    entropy_schedule='linear 0.015 -> 0.005 over update 1..%d'%MAX2,validation=[VALR,VALR+8],test=[TEST2,TEST2+29],
    initial=dict(run=str(C),update=INIT2,reason='final state of continuation s2027, as proposed in the report before any refine data'))
def sources2():
    return {**sources_c(),'refine_train.py':sha('refine_train.py')}
def plan_r(count):
    n=sum(count.values())
    return max(ST,key=lambda k:(n*WEIGHT_R[k]-10*count[k],WEIGHT_R[k]))
def validate_r(s,q,d,u):
    h=digest(q);before=torch.get_rng_state()
    g={str(k):{pol:evaluate_c(s,q,d,k,pol,n,VALR) for pol,n in [('sample',9),('max',3)]} for k in ST}
    assert digest(q)==h and torch.equal(before,torch.get_rng_state())
    result=dict(update=u,rank=rank(g),stages=g)
    save(d/'decision.json',result)
    return result
def restore2(u):
    p=DT/'checkpoints'/f'u{u:03d}.pt'
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,c=IndependentPPO.load(p)
    assert c['run_config']['pure_rl'] and c['run_config']['sources']==sources2() and c['updates']==u and q.obs_dim==122
    q.cfg=PPO_C
    return q
def ckpt2(q,u,cfg):
    p=DT/'checkpoints'/f'u{u:03d}.pt'
    q.save(p,steps=u*512,updates=u,run_config=cfg)
    save(p.with_suffix('.json'),dict(sha256=sha(p)))
def fit2(deadline):
    ct.C=D  # evaluate_c prints paths relative to ct.C; only that print uses it here
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert (C/'locked.json').exists() and not D.exists()
    q=restore_c(INIT2)
    q.cfg=PPO_C
    D.mkdir();DT.mkdir()
    save(D/'protocol.json',PROTO2)
    src=CT/'checkpoints'/f'u{INIT2:03d}.pt'
    cfg=dict(seed=2029,head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),pure_rl=True,
        initial=dict(path=str(src),sha=sha(src),weights=digest(q)),features=q.feature_names,
        optimizer='Adam states continued from continuation C085',sources=sources2(),settings=PROTO2,
        deadline=deadline.isoformat(),torch=str(torch.__version__))
    t0=time.time()
    with long_session() as s:
        cfg['chrome']=s.b.version
        save(DT/'effective_config.json',cfg)
        ckpt2(q,0,cfg)
        eps,steps,updates,progress,advlog,choices=[Log(DT/(n+'.csv')) for n in ('episodes','steps','updates','progress','advantages','schedule')]
        seed(2029);rng=random.Random(2029);counts=Counter()
        ep=val=best=None;hist=[];trained=[];durations=[];u=0
        def validate(u):
            nonlocal val,best
            if val is None:
                val=copy.copy(s);val.open()
            g=validate_r(val,q,DT/'validation'/f'u{u:03d}',u)
            hist.append(g)
            if best is None or g['rank']>best['rank']:best=g
            line=dict(update=u,best=best['update'],minutes=round((time.time()-t0)/60,2))
            for l in ST:
                key=str(l);line['steps'+key]=counts[l]
                for pol in ('sample','max'):
                    for item in ['skill','safe','top','early_exit','released']:
                        line[pol+'_'+item+key]=g['stages'][key][pol][item]
            progress.add(line)
            print('validation',u,g['rank'],'best',best['update'],flush=True)
        while u<MAX2:
            need=(max(durations[-5:]) if durations else 200)*1.3
            if datetime.datetime.now().astimezone()+datetime.timedelta(seconds=need)>deadline:
                print('deadline reached before update',u+1,flush=True);break
            u+=1;ts=time.time()
            buf={r:Rollout(512,122) for r in ROLES}
            group=[];agg=Counter()
            for j in range(512):
                idx=(u-1)*512+j+1
                assert sum(counts.values())==idx-1
                if ep is None:
                    k=plan_r(counts);var=rng.randrange(3)
                    choices.add(dict(episode=len(trained)+1,first=idx,stage=k,variant=var,**{'need'+str(l):round((idx-1)*WEIGHT_R[l]/10-counts[l],2) for l in ST}))
                    ep=begin_c(s,k,var)
                    credit=Counter()
                ob=expand_obs(ep.obs)
                with torch.no_grad():info=stats(q,ob)
                act,lp,v=q.act(ob)
                z,re,end=take_m(ep,act,len(trained)+1,info)
                counts[k]+=1
                steps.add(dict(update=u,joint_step=idx,**z))
                nv=dict.fromkeys(ROLES,0.) if end else q.values(expand_obs(ep.obs))
                roll(buf,ob,act,lp,v,re,nv,end)
                credit.update({'credit_'+key:z[key] for key in CAP2});credit['exit_penalty']+=z['exit_penalty']
                agg.update({key:z[key] for key in [*CAP2,'exit_penalty','cost','death_cost','timeout_cost','rf','rw']})
                if end:
                    row=dict(episode=len(trained)+1,update=u,**ep.result(),**credit)
                    trained.append(row);eps.add(row);group.append(row)
                    ep=None
            for r,b in buf.items():
                assert b.size==512
                av,ret=compute_gae(b.rewards,b.values,b.next_values,b.terminated,b.truncated,PPO_C.gamma,PPO_C.gae_lambda)
                assert np.isfinite(av).all()
                advlog.add(dict(update=u,agent=r,mean=float(av.mean()),sd=float(av.std()),min=float(av.min()),max=float(av.max()),value=float(b.values.mean()),target=float(ret.mean())))
            q.cfg=replace(PPO_C,entropy_coef=ent(u));agg['entropy_coef']=q.cfg.entropy_coef
            info=q.update(buf)
            for r in ROLES:
                for key,x in info[r].items():
                    assert np.isfinite(x);agg[r+'_'+key]=x
                for j in range(6):agg[r+'_a'+str(j)]=float(np.mean(buf[r].actions==j))
            updates.add(dict(update=u,steps=u*512,**{'s'+str(l):counts[l] for l in ST},**agg,**{'complete_'+key:v for key,v in metrics(group).items()}))
            ckpt2(q,u,cfg)
            durations.append(time.time()-ts)
            print('update',u,'counts',dict(counts),'episodes',len(trained),'skills',[sum(x['skill'] for x in group if x['stage']==l) for l in ST],
                'early',[sum(x['early_exit'] for x in group if x['stage']==l) for l in ST],'sec',round(durations[-1]),flush=True)
            if u%10==0:validate(u)
        if u and (not hist or hist[-1]['update']!=u):validate(u)
        n=sum(counts.values())
        assert n==u*512 and total(trained,'steps')+(ep.e.steps if ep else 0)==n
        p=DT/'checkpoints'/f'u{best["update"]:03d}.pt'
        result=dict(steps=n,updates=u,by_stage={str(k):counts[k] for k in ST},completed=metrics(trained),partial=ep.result() if ep else None,
            validations=hist,best=best['update'],sha=sha(p),minutes=round((time.time()-t0)/60,1))
        save(DT/'training_summary.json',result)
        b=restore2(best['update'])
        lock=dict(checkpoint=best['update'],last=u,sha=sha(p),weights=digest(b),test=[TEST2,TEST2+29],rank=best['rank'])
        save(D/'locked.json',lock)
        print('locked',lock,flush=True)

CELLS_R=CELLS
def test_r():
    ct.C=D
    lock=read(D/'locked.json')
    q=restore2(lock['checkpoint']);assert digest(q)==lock['weights']
    out=[]
    with long_session() as s:
        for k,pol in CELLS_R:out.append(evaluate_c(s,None if pol=='random' else q,D/'test',k,pol,30,TEST2))
    assert digest(q)==lock['weights']
    save(D/'test_complete.json',dict(unchanged=True,cells=[[k,p] for k,p in CELLS_R],results=out))
    print('test complete',len(out)*30,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='train':fit2(datetime.datetime.fromisoformat(sys.argv[2]))
    elif sys.argv[1]=='test':test_r()
    else:raise ValueError(sys.argv[1])
