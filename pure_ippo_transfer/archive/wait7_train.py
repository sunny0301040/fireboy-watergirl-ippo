"""Wait7: randomized arrival curriculum and joint-step retention, unchanged Wait5 reward/independent PPO."""
from wait7_compare import *
import wait7_compare as cmp
MAX3=5
TEST3=TEST7
STG=(0,.5,1,1.1,1.2,2)
ALL=(*STG,1.25,1.5)
# Short: 7-8 ticks to contact in the physics control. Medium: 9-11 ticks.
# Control-only timing is NOT fed to either actor.
TIMES={1.1:((0,7),(0,6),(1,7)),1.2:((0,4),(0,3),(1,5))}
TARGETS=[(1024,[8,17,25,30,10,10]),(1024,[8,17,25,20,20,10]),(512,[8,17,25,15,25,10])]
def target_count(n,k):
    v=0
    for length,pct in TARGETS:
        amount=min(n,length)
        v+=amount*pct[STG.index(k)]
        n-=amount
    assert n==0
    return v/100
def schedule(counts):
    n=sum(counts.values())
    return max(STG,key=lambda k:target_count(n+1,k)-counts[k])
def sources_3():
    return {**w6.sources_3(),**{p:sha(p) for p in ['wait7_probe.py','wait7_compare.py','wait7_train.py']}}
class Approach(Wait5Episode):
    def __init__(self,s,k,j,n=None):
        base,ticks=TIMES[k][j]
        super().__init__(s,1.5,base,n,ticks)
        self.var=j
        self.report_stage=k
        t=self.tracker
        assert t.board_time is None and t.off_tick is None and not t.trip and not t.events and not t.arrivals
        assert not supported(self.lastz) and self.lastz['b22'] and not self.init_credit['board'] and not self.init_credit['rise']
    def result(self):return dict(super().result(),stage=self.report_stage)
def begin7(s,k,j,n=None):
    if k not in TIMES:return start6(s,k,j,n)
    for i in range(3):
        try:return Approach(s,k,j,n)
        except Timeout:
            if i==2:raise
            s.close();s.open()
def take7(ep,a,i,stat):
    z,r,end=take6(ep,a,i,stat)
    if isinstance(ep,Approach):z['stage']=ep.report_stage
    return z,r,end
def verify(s):
    meta=read(D/'physics/manifest.json')
    assert meta['chrome']==s.b.version and meta['pairs']==sha(D/'physics/paired.csv') and meta['frames']==sha(D/'physics/frames.csv')
    controls=rows(D/'physics/paired.csv')
    for k in TIMES:
        for v,t in TIMES[k]:
            r=[a for a in controls if int(a['variant'])==v and int(a['prefix_ticks'])==t]
            assert len(r)==3 and r[0]['skill']=='0' and any(a['skill']=='1' for a in r[1:])
            assert int(r[1]['first_supported']) in (range(7,9) if k==1.1 else range(9,12))
    trace=Log(D/'physics/recheck.csv')
    for k in TIMES:
        for j in range(3):
            for f in (0,4):
                ep=begin7(s,k,j,186036+j)
                r,end,p=ep.play((f,2))
                result=ep.result()
                trace.add(dict(k=k,j=j,f=f,off=result['first_off'],contact=result['first_supported'],cut=p['cut'],rf=r[F],rw=r[W]))
                if f==4:assert end and p['cut'] and np.isclose(r[F],-1.608)
                else:assert not end and not p['cut']
    trace.file.close()
    print('training reset and one-time costs verified',flush=True)
def validate_3(s,q,d,u):
    h=digest(q);before=torch.get_rng_state()
    g={str(k):{pol:assess(s,q,d,k,pol,n,V,begin7,take7) for pol,n in [('sample',9),('max',3)]} for k in ALL}
    assert digest(q)==h and torch.equal(before,torch.get_rng_state())
    old=[g[str(k)]['sample']['skill'] for k in (0,.5,1)]
    det=[g[str(k)]['max']['skill'] for k in (0,.5,1)]
    def stat(keys,name):return sum(g[str(k)]['sample'][name] for k in keys)
    x=(1.1,1.2)
    rank=[int(min(old)>=7 and min(det)>=2),stat((2,),'skill'),stat(x,'skill'),stat(x,'wait_ok'),
          stat((1.25,1.5),'skill'),min(old),sum(old),sum(det)]
    acts=[a for k in x for a in rows(d/f's{k}/sample/actions.csv') if a['step']=='1']
    hold=float(np.mean([float(a['fp0'])+float(a['fp2']) for a in acts]))
    result=dict(update=u,rank=rank,stages=g,p_keep=hold)
    save(d/'decision.json',result)
    return result

def specification(src):
    return dict(seed=2035,initial=src,ppo=asdict(PPO_W),rollout=512,max_updates=MAX3,repeat=8,reward='safe_exit_shared_v5',base=w5.PROTO_3['base_reward'],
        caps=CAP2,wait_penalty=-.6,failed_wait_cost=-1,timeout=-1,death=-12,cost=-.008,exit_penalty=-.6,
        step_target_stages=STG,step_blocks=TARGETS,training_variants={str(k):v for k,v in TIMES.items()},training='Largest cumulative joint-step deficit at each new episode, uniform randomized legal variant. No truncation at rollout boundaries.',
        training_budget='<=2560 joint steps, 120 minutes with final validation reserve, no further PPO or ABC',
        prior='W6 held/issued release at matching times across all 30 S2 variants despite different first supports. S1 retention degraded with reactivation.',
        hypothesis='Randomized short/medium approach and 50 percent retention increase opportunities to observe the partner and preserve S1. No action hints. Test generalization on unseen starts.',
        validation=[V,V+8],validation_updates=[0,3,5],test=[TEST3,TEST3+29],challenge=[193026,193055],
        rank='Among updated models: each old sample >=7/9 and max >=2/3, then S2 complete, short+medium complete, short+medium waits, S2a+b complete, min old sample, sum old sample, sum old max. Earliest tie. Baseline U000 never promoted.',
        stop='Any old skill <=5/9 or deterministic 0/3 after update, or at U3 no correct waits in training/validation and no >0.5 pp first hold improvement. Do not deploy if gate fails.',
        tests='Frozen sample/max/random 30 each, earlier/later arrival held-out prefixes (1,10)/(0,2), W neutral input interruption only in external control, other frozen partner. Compare actual first release and support under paired seeds. No local reset is full cooperation.',
        pure_rl=True)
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
    assert not DT.exists() and not (D/'protocol.json').exists()
    sel=read(D/'comparison/selected.json')
    assert sel['eligible'] and read(D/'comparison/plan.json')['sha']==sha('wait7_compare.py')
    q,init=get_base(sel['pick'])
    assert init['sha']==sel['sha']
    PROTO_3=specification(init)
    DT.mkdir()
    (D/'source').mkdir()
    for f in sources_3():
        if Path(f).is_file():shutil.copyfile(f,D/'source'/Path(f).name)
    save(D/'protocol.json',PROTO_3)
    src=Path(init["source"])
    cfg=dict(seed=2035,head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),pure_rl=True,
        initial=dict(path=str(src),sha=sha(src),weights=digest(q)),features=q.feature_names,
        optimizer='Adam states continued from checked initialization',sources=sources_3(),settings=PROTO_3,
        deadline=deadline.isoformat(),torch=str(torch.__version__))
    t0=time.time()
    with long_session() as s:
        cfg['chrome']=s.b.version
        verify(s)
        save(DT/'effective_config.json',cfg)
        ckpt_3(q,0,cfg)
        eps,steps,updates,progress,advlog,choices=[Log(DT/(n+'.csv')) for n in ('episodes','steps','updates','progress','advantages','schedule')]
        seed(2035);rng=random.Random(2035);counts=Counter()
        ep=val=best=None;hist=[];trained=[];durations=[];u=0
        def validate(u):
            nonlocal val,best
            if val is None:
                val=copy.copy(s);val.open()
            g=validate_3(val,q,DT/'validation'/f'u{u:03d}',u)
            hist.append(g)
            if u and (best is None or g['rank']>best['rank']):best=g
            line=dict(update=u,p_keep=g['p_keep'],best=best['update'] if best else 0,minutes=round((time.time()-t0)/60,2))
            for l in ALL:
                key=str(l);line['steps'+key]=counts[l]
                for pol in ('sample','max'):
                    for item in ['skill','safe','top','early_exit','released','ride','wait_ok','early']:
                        line[pol+'_'+item+key]=g['stages'][key][pol][item]
            progress.add(line)
            print('validation',u,g['rank'],'best',line['best'],flush=True)
        validate(0)
        reason='budget'
        while u<MAX3:
            if (D/'PAUSE').exists():
                print('Paused at',u,flush=True)
                return
            need=(max(durations[-5:]) if durations else 900)*1.1+655
            if datetime.datetime.now().astimezone()+datetime.timedelta(seconds=need)>deadline:
                reason='deadline reserve';print('deadline reached before update',u+1,flush=True);break
            u+=1;ts=time.time()
            buf={r:Rollout(512,122) for r in ROLES}
            group=[];agg=Counter()
            for j in range(512):
                idx=(u-1)*512+j+1
                assert sum(counts.values())==idx-1
                if ep is None:
                    k=schedule(counts);var=rng.randrange(3)
                    choices.add(dict(episode=len(trained)+1,first=idx,stage=k,variant=var,**{'need'+str(l):round(target_count(idx-1,l)-counts[l],2) for l in STG}))
                    ep=begin7(s,k,var)
                    credit=Counter()
                ob=expand_obs(ep.obs)
                with torch.no_grad():info=stats(q,ob)
                act,lp,v=q.act(ob)
                z,re,end=take7(ep,act,len(trained)+1,info)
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
                'wait short medium',cnt(1.1,'wait_ok'),cnt(1.2,'wait_ok'),'S2 wait_ok',cnt(2,'wait_ok'),'ride',cnt(2,'ride'),'sec',round(durations[-1]),flush=True)
            if (D/'PAUSE').exists():
                print('Paused at',u,flush=True)
                return
            if u in (3,5):
                validate(u)
                if hist[-1]['rank'][5]<=5 or any(hist[-1]['stages'][k]['max']['skill']==0 for k in ['0','0.5','1']):
                    reason='retention guard';break
                if u==3 and not hist[-1]['rank'][3] and not any(e['wait_ok'] for e in trained if e['stage'] in TIMES) and hist[-1]['p_keep']<=hist[0]['p_keep']+.005:
                    reason='no training wait, no validation wait, hold stagnation';break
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
    fit_3(datetime.datetime.now().astimezone()+datetime.timedelta(minutes=120))
