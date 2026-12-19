"""Pure RL IPPO continuation of the mixed curriculum (exploratory pilot, seed 2027).

Two independent actors, critics, Adam optimizers and rollouts. Every training action is
sampled from the role's own PPO policy. Only the legal reset prefixes of mixed_env are
reused. No BC, demonstrations, teacher, scripted policy, action labels or weight splicing.

Changes against the mixed run, fixed before training:
  * initial weights and Adam states: Mixed U40 (final state of the mixed run, chosen
    without looking at held-out test results);
  * step shares S0 / S0.5 / S1 = 20 / 40 / 40 %;
  * reward safe_exit_shared_v3 = v2 plus a one-time shared -0.6 the first time Watergirl
    loses the platform ride before a credited top in S0.5 / S1 (early exit);
  * entropy coefficient 0.025 -> 0.015;
  * new seeds: training 2027, validation 118026-118034, test 122026-122055.
Validation every 10 updates and at the last update, same rank() as the mixed run.
Training stops at MAX_UPDATES or when the wall-clock deadline would be passed.
"""
from mixed_train import *
from dataclasses import replace
import datetime,time
C=M.parent/'20261219_cont_s2027'
CT=C/'train'
WEIGHT_C={0:2,0.5:4,1:4}
EXIT_PENALTY=-.6
PPO_C=replace(PPO,entropy_coef=.015)
MAX_UPDATES=160
VAL_C=118026
TEST_C=122026
INIT_U=40
REWARD3='safe_exit_shared_v3'
PROTO_C=dict(seed=2027,rollout=512,max_updates=MAX_UPDATES,repeat=8,reward=REWARD3,base_reward=REWARD2,caps=CAP2,
    exit_penalty=EXIT_PENALTY,cost=-.008,death=-12,timeout=-1,ppo=asdict(PPO_C),step_target={str(k):v/10 for k,v in WEIGHT_C.items()},
    initial=dict(run=str(M),update=INIT_U,reason='final state of the authorised mixed run; held-out test not used'),
    validation=[VAL_C,VAL_C+8],test=[TEST_C,TEST_C+29],validation_every=10,
    criterion='Same lexicographic rank() as the mixed run over validations; ties prefer the earliest update.',
    stop='MAX_UPDATES or wall-clock deadline (no new update if it cannot finish before the deadline).',
    pure_rl='Independent actor/critic/Adam/rollout per role. Only PPO samples enter rollouts. Reset prefixes only before the first decision.')
def sources_c():
    return {**sources_m(),'cont_train.py':sha('cont_train.py')}
def plan_c(count):
    n=sum(count.values())
    return max(ST,key=lambda k:(n*WEIGHT_C[k]-10*count[k],WEIGHT_C[k]))
class ContEpisode(MixedEpisode):
    def play(self,a):
        before=self.left_early
        r,end,p=super().play(a)
        pen=EXIT_PENALTY if self.stage in (.5,1) and self.left_early and not before else 0.
        p['exit_penalty']=pen
        if pen:r={k:v+pen for k,v in r.items()}
        assert r[F]==r[W]
        return r,end,p
def begin_c(s,k,j,n=None):
    for i in range(3):
        try:return ContEpisode(s,k,j,n)
        except Timeout:
            if i==2:raise
            print('retry before first decision',k,j,n,flush=True)
            s.close();s.open()
@torch.no_grad()
def evaluate_c(s,q,d,k,pol,n,first):
    # Same logic as mixed_eval.evaluate_m (frozen, no updates, MixedEpisode resets), paths under C.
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
    print(path.relative_to(C),'n top safe skill early',n,g['top'],g['safe'],g['skill'],g['early_exit'],flush=True)
    return g
def validate_c(s,q,d,u):
    h=digest(q);before=torch.get_rng_state()
    g={str(k):{pol:evaluate_c(s,q,d,k,pol,n,VAL_C) for pol,n in [('sample',9),('max',3)]} for k in ST}
    assert digest(q)==h and torch.equal(before,torch.get_rng_state())
    result=dict(update=u,rank=rank(g),stages=g)
    save(d/'decision.json',result)
    return result
def restore_c(u):
    p=CT/'checkpoints'/f'u{u:03d}.pt'
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,c=IndependentPPO.load(p)
    assert c['run_config']['pure_rl'] and c['run_config']['sources']==sources_c()
    assert c['updates']==u and q.obs_dim==122
    q.cfg=PPO_C
    return q
def checkpoint_c(q,u,cfg):
    p=CT/'checkpoints'/f'u{u:03d}.pt'
    q.save(p,steps=u*512,updates=u,run_config=cfg)
    save(p.with_suffix('.json'),dict(sha256=sha(p)))
def fit_c(deadline):
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert (M/'test_complete.json').exists(),'mixed test must finish first'
    assert not C.exists()
    q=restore_m(INIT_U)
    q.cfg=PPO_C
    init_digest=digest(q)
    C.mkdir();CT.mkdir()
    save(C/'protocol.json',PROTO_C)
    cfg=dict(seed=2027,head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),pure_rl=True,
        initial=dict(path=str(TR/'checkpoints'/f'u{INIT_U:02d}.pt'),sha=sha(TR/'checkpoints'/f'u{INIT_U:02d}.pt'),weights=init_digest),
        features=q.feature_names,optimizer='Adam states continued from Mixed U40',sources=sources_c(),settings=PROTO_C,
        deadline=deadline.isoformat(),torch=str(torch.__version__))
    t0=time.time()
    with long_session() as s:
        cfg['chrome']=s.b.version
        save(CT/'effective_config.json',cfg)
        checkpoint_c(q,0,cfg)
        eps,steps,updates,progress,advlog,choices=[Log(CT/(n+'.csv')) for n in ('episodes','steps','updates','progress','advantages','schedule')]
        seed(2027);rng=random.Random(2027);counts=Counter()
        ep=val=best=None;hist=[];trained=[];durations=[];u=0
        def validate(u):
            nonlocal val,best
            if val is None:
                val=copy.copy(s);val.open()
            g=validate_c(val,q,CT/'validation'/f'u{u:03d}',u)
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
        while u<MAX_UPDATES:
            need=(max(durations[-5:]) if durations else 150)*1.3
            if datetime.datetime.now().astimezone()+datetime.timedelta(seconds=need)>deadline:
                print('deadline reached before update',u+1,flush=True);break
            u+=1;ts=time.time()
            buf={r:Rollout(512,122) for r in ROLES}
            group=[];agg=Counter()
            for j in range(512):
                idx=(u-1)*512+j+1
                assert sum(counts.values())==idx-1
                if ep is None:
                    k=plan_c(counts);var=rng.randrange(3)
                    choices.add(dict(episode=len(trained)+1,first=idx,stage=k,variant=var,**{'need'+str(l):round((idx-1)*WEIGHT_C[l]/10-counts[l],2) for l in ST}))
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
            assert q.cfg.entropy_coef==PPO_C.entropy_coef
            info=q.update(buf)
            for r in ROLES:
                for key,x in info[r].items():
                    assert np.isfinite(x);agg[r+'_'+key]=x
                for j in range(6):agg[r+'_a'+str(j)]=float(np.mean(buf[r].actions==j))
            updates.add(dict(update=u,steps=u*512,**{'s'+str(l):counts[l] for l in ST},**agg,**{'complete_'+key:v for key,v in metrics(group).items()}))
            checkpoint_c(q,u,cfg)
            durations.append(time.time()-ts)
            print('update',u,'counts',dict(counts),'episodes',len(trained),'skills',[sum(x['skill'] for x in group if x['stage']==l) for l in ST],
                'early',[sum(x['early_exit'] for x in group if x['stage']==l) for l in ST],'sec',round(durations[-1]),flush=True)
            if u%10==0:validate(u)
        if u and (not hist or hist[-1]['update']!=u):validate(u)
        n=sum(counts.values())
        assert n==u*512 and total(trained,'steps')+(ep.e.steps if ep else 0)==n
        p=CT/'checkpoints'/f'u{best["update"]:03d}.pt'
        result=dict(steps=n,updates=u,by_stage={str(k):counts[k] for k in ST},completed=metrics(trained),partial=ep.result() if ep else None,
            validations=hist,best=best['update'],sha=sha(p),minutes=round((time.time()-t0)/60,1))
        save(CT/'training_summary.json',result)
        b=restore_c(best['update'])
        lock=dict(checkpoint=best['update'],last=u,sha=sha(p),weights=digest(b),test=[TEST_C,TEST_C+29],rank=best['rank'])
        save(C/'locked.json',lock)
        print('locked',lock,flush=True)
def independent_c(cells):
    lock=read(C/'locked.json')
    q=restore_c(lock['checkpoint'])
    assert digest(q)==lock['weights']
    out=[]
    with long_session() as s:
        for k,pol in cells:
            out.append(evaluate_c(s,None if pol=='random' else q,C/'test',k,pol,30,TEST_C))
    assert digest(q)==lock['weights']
    return out
CELLS=[(k,p) for k in (0,.5,1) for p in ('sample','max','random')]+[(k,p) for k in (2,3,4) for p in ('sample','random')]
if __name__=='__main__':
    if sys.argv[1]=='train':
        fit_c(datetime.datetime.fromisoformat(sys.argv[2]))
    elif sys.argv[1]=='test':
        g=independent_c(CELLS)
        save(C/'test_complete.json',dict(unchanged=True,cells=[[k,p] for k,p in CELLS],results=g))
        print('test complete',len(g)*30,flush=True)
    else:raise ValueError(sys.argv[1])
