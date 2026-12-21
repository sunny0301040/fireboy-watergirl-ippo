"""Wait-for-partner stage (Pure RL IPPO, exploratory pilot), authorised by the user 2026-12-19.

Goal: Fireboy keeps Button 22 pressed until Watergirl has boarded Platform 30 (Stage 2),
without forgetting S0 / S0.5 / S1. Starts from refine R080 (weights + both Adam states).
Fixed before training:
  * stage shares S0 / S0.5 / S1 / S2 = 10 / 20 / 25 / 45 % (guide: main task 40-60, previous stage 20-30, others 10-30);
  * reward safe_exit_shared_v4 = v3 plus a one-time shared -0.6 when, in S2, Button 22 is
    first released before Watergirl is supported by the platform (no button reward);
  * entropy coefficient 0.01;
  * seeds: training 2030, validation 138026-138034, test 142026-142055;
  * validation every 10 updates, 9 sample + 3 max per stage, rank_w() below;
  * budget: user limit of 2-3 hours per training session -> at most MAXW=40 updates (20,480 joint
    steps) and a hard wall-clock deadline about 2.5 h after launch; validation of the last update always runs.
Two independent actors / critics / Adam / rollouts. Only PPO samples enter rollouts.
"""
import cont_train as ct
from cont_train import *
from refine_train import restore2 as restore_refine,DT as REFINE_TRAIN
D=M.parent/'20261219_wait2_s2030'
DT=D/'train'
STG=(0,.5,1,2)
WEIGHT_W={0:1,.5:2,1:2.5,2:4.5}
WAIT_PENALTY=-.6
PPO_W=replace(PPO_C,entropy_coef=.01)
INITW=80
MAXW=40
VALW=138026
TESTW=142026
PROTO_W=dict(seed=2030,rollout=512,max_updates=MAXW,repeat=8,reward='safe_exit_shared_v4',base_reward=REWARD3,caps=CAP2,
    exit_penalty=EXIT_PENALTY,wait_penalty=WAIT_PENALTY,cost=-.008,death=-12,timeout=-1,ppo=asdict(PPO_W),
    step_target={str(k):v/10 for k,v in WEIGHT_W.items()},validation=[VALW,VALW+8],test=[TESTW,TESTW+29],validation_every=10,
    initial=dict(run=str(REFINE_TRAIN),update=INITW,reason='final state of refine s2029; held-out test not used to choose it'),
    criterion='Lexicographic: S2 sample skill, S2 max skill, min(S0,S0.5,S1 sample skill), their sum, S2 sample wait_ok, S2 sample ride, S1 max skill, S0.5 max skill. Ties prefer earliest.',
    budget='user limit 2-3 h per session: max 40 updates, deadline 2.5 h after launch',
    guide='reports/long_term_training_guide.md (user, 2026-12-19)',
    aborted_attempts=dict(steps=1348,runs=['20261219_wait_s2030_stopped_budget_change (501 steps, budget changed)','20261219_wait_s2030_paused_u001_plan_revised (847 steps, user pause, plan revised to guide)'],note='counted, not reused'),
    changes_vs_refine=dict(main='Stage 2 added as the main task with the release-before-boarding penalty (one task definition)',secondary='entropy 0.005 -> 0.01 because Watergirl must explore a new boarding route; within guide range 0.005-0.025'),
    stop_rule='after validation at update >= 20: stop if the last two validations both show S2 sample ride 0 and wait_ok 0 (no learning signal); never stop or reselect on test data',
    pure_rl='Independent actor/critic/Adam/rollout per role. Only PPO samples enter rollouts. Reset prefixes only before the first decision.')
def sources_w():
    return {**sources_c(),'refine_train.py':sha('refine_train.py'),'wait_train.py':sha('wait_train.py')}
def plan_w(count):
    n=sum(count.values())
    return max(STG,key=lambda k:(n*WEIGHT_W[k]-10*count[k],WEIGHT_W[k]))
class WaitEpisode(ContEpisode):
    def __init__(self,*a,**k):
        super().__init__(*a,**k)
        self.wait_pen=False
    def play(self,a):
        r,end,p=super().play(a)
        t=self.tracker;pen=0.
        if self.stage==2 and not self.wait_pen and t.off_tick is not None and (t.board_time is None or t.off_tick<t.board_time):
            self.wait_pen=True;pen=WAIT_PENALTY
        p['wait_penalty']=pen
        if pen:r={k:v+pen for k,v in r.items()}
        assert r[F]==r[W]
        return r,end,p
def begin_w(s,k,j,n=None):
    for i in range(3):
        try:return WaitEpisode(s,k,j,n)
        except Timeout:
            if i==2:raise
            print('retry before first decision',k,j,n,flush=True)
            s.close();s.open()
def rank_w(g):
    a,b,c,d=[g[str(k)] for k in STG]
    s=[x['sample']['skill'] for x in (a,b,c)]
    return [d['sample']['skill'],d['max']['skill'],min(s),sum(s),d['sample']['wait_ok'],d['sample']['ride'],c['max']['skill'],b['max']['skill']]
def validate_w(s,q,d,u):
    h=digest(q);before=torch.get_rng_state()
    g={str(k):{pol:evaluate_c(s,q,d,k,pol,n,VALW) for pol,n in [('sample',9),('max',3)]} for k in STG}
    assert digest(q)==h and torch.equal(before,torch.get_rng_state())
    result=dict(update=u,rank=rank_w(g),stages=g)
    save(d/'decision.json',result)
    return result
def restore_w(u):
    p=DT/'checkpoints'/f'u{u:03d}.pt'
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,c=IndependentPPO.load(p)
    assert c['run_config']['pure_rl'] and c['run_config']['sources']==sources_w() and c['updates']==u and q.obs_dim==122
    q.cfg=PPO_W
    return q
def ckpt_w(q,u,cfg):
    p=DT/'checkpoints'/f'u{u:03d}.pt'
    q.save(p,steps=u*512,updates=u,run_config=cfg)
    save(p.with_suffix('.json'),dict(sha256=sha(p)))
def fit_w(deadline):
    ct.C=D  # evaluate_c prints paths relative to ct.C
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert not D.exists()
    q=restore_refine(INITW)
    q.cfg=PPO_W
    D.mkdir();DT.mkdir()
    save(D/'protocol.json',PROTO_W)
    src=REFINE_TRAIN/'checkpoints'/f'u{INITW:03d}.pt'
    cfg=dict(seed=2030,head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),pure_rl=True,
        initial=dict(path=str(src),sha=sha(src),weights=digest(q)),features=q.feature_names,
        optimizer='Adam states continued from refine R080',sources=sources_w(),settings=PROTO_W,
        deadline=deadline.isoformat(),torch=str(torch.__version__))
    t0=time.time()
    with long_session() as s:
        cfg['chrome']=s.b.version
        save(DT/'effective_config.json',cfg)
        ckpt_w(q,0,cfg)
        eps,steps,updates,progress,advlog,choices=[Log(DT/(n+'.csv')) for n in ('episodes','steps','updates','progress','advantages','schedule')]
        seed(2030);rng=random.Random(2030);counts=Counter()
        ep=val=best=None;hist=[];trained=[];durations=[];u=0
        def validate(u):
            nonlocal val,best
            if val is None:
                val=copy.copy(s);val.open()
            g=validate_w(val,q,DT/'validation'/f'u{u:03d}',u)
            hist.append(g)
            if best is None or g['rank']>best['rank']:best=g
            line=dict(update=u,best=best['update'],minutes=round((time.time()-t0)/60,2))
            for l in STG:
                key=str(l);line['steps'+key]=counts[l]
                for pol in ('sample','max'):
                    for item in ['skill','safe','top','early_exit','released','ride','wait_ok','early']:
                        line[pol+'_'+item+key]=g['stages'][key][pol][item]
            progress.add(line)
            print('validation',u,g['rank'],'best',best['update'],flush=True)
        while u<MAXW:
            need=(max(durations[-5:]) if durations else 300)*1.3
            if datetime.datetime.now().astimezone()+datetime.timedelta(seconds=need)>deadline:
                print('deadline reached before update',u+1,flush=True);break
            u+=1;ts=time.time()
            buf={r:Rollout(512,122) for r in ROLES}
            group=[];agg=Counter()
            for j in range(512):
                idx=(u-1)*512+j+1
                assert sum(counts.values())==idx-1
                if ep is None:
                    k=plan_w(counts);var=rng.randrange(3)
                    choices.add(dict(episode=len(trained)+1,first=idx,stage=k,variant=var,**{'need'+str(l):round((idx-1)*WEIGHT_W[l]/10-counts[l],2) for l in STG}))
                    ep=begin_w(s,k,var)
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
                agg.update({key:z[key] for key in [*CAP2,'exit_penalty','wait_penalty','cost','death_cost','timeout_cost','rf','rw']})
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
            updates.add(dict(update=u,steps=u*512,**{'s'+str(l):counts[l] for l in STG},**agg,**{'complete_'+key:v for key,v in metrics(group).items()}))
            ckpt_w(q,u,cfg)
            durations.append(time.time()-ts)
            print('update',u,'counts',dict(counts),'episodes',len(trained),'skills',[sum(x['skill'] for x in group if x['stage']==l) for l in STG],
                'early_release_s2',sum(x['early'] for x in group if x['stage']==2),'wait_ok',sum(x['wait_ok'] for x in group if x['stage']==2),'sec',round(durations[-1]),flush=True)
            if u%10==0:
                validate(u)
                if u>=20 and all(h['stages']['2']['sample']['ride']==0 and h['stages']['2']['sample']['wait_ok']==0 for h in hist[-2:]):
                    print('stagnation stop after update',u,flush=True);break
        if u and (not hist or hist[-1]['update']!=u):validate(u)
        n=sum(counts.values())
        assert n==u*512 and total(trained,'steps')+(ep.e.steps if ep else 0)==n
        p=DT/'checkpoints'/f'u{best["update"]:03d}.pt'
        result=dict(steps=n,updates=u,by_stage={str(k):counts[k] for k in STG},completed=metrics(trained),partial=ep.result() if ep else None,
            validations=hist,best=best['update'],sha=sha(p),minutes=round((time.time()-t0)/60,1))
        save(DT/'training_summary.json',result)
        b=restore_w(best['update'])
        lock=dict(checkpoint=best['update'],last=u,sha=sha(p),weights=digest(b),test=[TESTW,TESTW+29],rank=best['rank'])
        save(D/'locked.json',lock)
        print('locked',lock,flush=True)
CELLS_W=[(k,p) for k in STG for p in ('sample','max','random')]+[(k,p) for k in (3,4) for p in ('sample','random')]
def test_w():
    ct.C=D
    lock=read(D/'locked.json')
    q=restore_w(lock['checkpoint']);assert digest(q)==lock['weights']
    out=[]
    with long_session() as s:
        for k,pol in CELLS_W:out.append(evaluate_c(s,None if pol=='random' else q,D/'test',k,pol,30,TESTW))
    assert digest(q)==lock['weights']
    save(D/'test_complete.json',dict(unchanged=True,cells=[[k,p] for k,p in CELLS_W],results=out))
    print('test complete',len(out)*30,flush=True)
def smoke():
    # One S2 episode with uniform random actions in a scratch page: checks the penalty path only.
    with long_session() as s:
        ep=begin_w(s,2,0,1);tot=Counter()
        while True:
            r,end,p=ep.play(tuple(map(int,ep.e.action_space.sample())))
            tot.update({k:p[k] for k in ('wait_penalty','exit_penalty','board','rise')})
            if end:break
        print('smoke',dict(tot),ep.result()['early'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='train':fit_w(datetime.datetime.fromisoformat(sys.argv[2]))
    elif sys.argv[1]=='test':test_w()
    elif sys.argv[1]=='smoke':smoke()
    else:raise ValueError(sys.argv[1])
