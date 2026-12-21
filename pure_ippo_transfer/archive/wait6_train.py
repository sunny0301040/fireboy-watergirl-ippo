"""Wait6: transfer from Wait5 final weights and Adam states. The treatment is a new reset distribution only."""
import wait5_train as prev
from wait5_train import *
from wait6_probe import P6
D=P6
DT=D/'train'
STG=(0,.5,1,1.25,2)
ALL=(0,.5,1,1.25,1.5,2)
WEIGHT_3={0:.8,.5:1.2,1:2,1.25:4.5,2:1.5}
CV=((0,6),(0,5),(1,7))
SRC=prev.DT/'checkpoints/u013.pt'
HASH13='c1a428b21c522b0add63dcb8f416b3aa158f2e57d2df4116058d5271cc7f7cce'
MAX3=10
VAL3=178026
TEST3=182026
PROTO_3=dict(prev.PROTO_3,seed=2034,max_updates=MAX3,step_target={str(k):v/10 for k,v in WEIGHT_3.items()},
    validation=[VAL3,VAL3+8],test=[TEST3,TEST3+29],validation_every=5,
    s2b=dict(key=1.25,reset_variant_ticks=CV,physical_checks='physics/paired.csv',base='S2a, exercise only. Button already pressed. Reset actions excluded.'),
    initial=dict(source=str(SRC),update=13,sha256=HASH13,reason='Continue latest PPO optimizer and weights, before any new test selection. W5 selected U005 remains archived.'),
    prior='Wait5: 23 physical S2a arrivals, all simultaneous contact and release. 5 credited boards followed by loss of support. No correct waits. Last validation: S0/0.5/1 sample 9/9/8.',
    hypothesis='Separate release from contact. Use one medium approach requiring waiting on matched controls plus two timing drills. Preserve the original S2a as an untrained transfer check.',
    risk='A one-decision delay can be memorized. No adaptive or independent cooperation claim from S2b. Guard old S0/0.5/1.',
    criterion='Lexicographic among updated checkpoints: retain each >=7/9 sample, S2b skill, S2b valid wait, S2a and S2 skill sum, S2a and S2 wait sum, minimum and sum retention, S2b max skill. Earliest tie. U0 descriptive only.',
    stop_rule='Stop immediately on any old skill <=5/9 sample at validation. At U5 stop for zero training and validation S2b waits AND no >0.005 first-step hold gain vs U0. Hard cap U10 or deadline reserve. No automatic promotion.',
    test_plan='Frozen 30 sample/max/random per stage incl. unchanged S2a. Same seed and variant schedule. No tuning or promotion on test.',
    budget='At most 10 x 512 or 150 min including validation, plus held-out evaluation. No ABC.',
    changes_vs_wait4=None,changes_vs_wait5='S2b replaces S2a in training only, same step allocation, PPO, reward, physics, observation, no extra reward. New seeds.')
def sources_3():
    return {**prev.sources_3(),**{p:sha(p) for p in ['wait5_resume_v2.py','wait6_train.py','wait6_probe.py']}}
def plan_3(count):
    n=sum(count.values())
    return max(STG,key=lambda k:(n*WEIGHT_3[k]-10*count[k],WEIGHT_3[k]))
class Bridge(Wait5Episode):
    def __init__(self,s,j,n=None):
        base,ticks=CV[j]
        super().__init__(s,1.5,base,n,ticks)
        # Detector and reward deliberately retain original S2a semantics.
        self.var=j
        assert not supported(self.lastz) and self.lastz['b22'] and self.tracker.off_tick is None
        assert not self.tracker.trip and not self.tracker.events and self.tracker.board_time is None
        assert not self.init_credit['board'] and not self.init_credit['rise'] and not self.init_credit['land']
    def result(self):
        return dict(super().result(),stage=1.25)
def start6(s,k,j,n=None):
    if k!=1.25:return start5(s,k,j,n)
    for i in range(3):
        try:return Bridge(s,j,n)
        except Timeout:
            if i==2:raise
            s.close();s.open()
def take6(ep,a,i,stat):
    z,r,end=take_m(ep,a,i,stat)
    if isinstance(ep,Bridge):z['stage']=1.25
    return z,r,end
def opening(d):
    with (d/'s1.25/sample/actions.csv').open() as f:
        x=[float(r['fp0'])+float(r['fp2']) for r in csv.DictReader(f) if int(r['step'])==1]
    assert len(x)==9
    return float(np.mean(x))

def controls(s):
    meta=read(D/'physics/manifest.json')
    assert meta['chrome']==s.b.version and meta['pairs']==sha(D/'physics/paired.csv') and meta['frames']==sha(D/'physics/frames.csv')
    log=Log(D/'physics/recheck.csv')
    for v in range(3):
        for f in range(6):
            ep=start6(s,1.25,v,176026+v)
            r,end,p=ep.play((f,2))
            z=ep.result()
            held=z['first_off'] is None
            log.add(dict(variant=v,fa=f,held=int(held),cut=p['cut'],first_off=z['first_off'],contact=z['first_supported'],rf=r[F],rw=r[W]))
            assert held==(f in (0,2)),(v,f,z)
            if f==4:assert p['cut'] and end and abs(r[F]+1.608)<1e-5
            if f==0:
                assert not end
                ep.play((4,2))
                assert ep.result()['wait_ok']
    log.file.close()
    print('18 verified native controls, no rollout',flush=True)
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
            m=first+i;seed(m);ep=start6(s,k,i%3,m);c=Counter()
            while True:
                ob=expand_obs(ep.obs)
                stat=stats(q,ob) if q else None
                act=q.act(ob,deterministic=pol=='max')[0] if q else tuple(map(int,ep.e.action_space.sample()))
                z,r,end=take6(ep,act,i+1,stat)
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
    vals=[g[str(k)]['sample']['skill'] for k in (0,.5,1)]
    b=g['1.25']
    xy=[g[k]['sample'] for k in ('1.5','2')]
    return [int(min(vals)>=7),b['sample']['skill'],b['sample']['wait_ok'],sum(v['skill'] for v in xy),sum(v['wait_ok'] for v in xy),min(vals),sum(vals),b['max']['skill']]
def validate_3(s,q,d,u):
    h=digest(q);before=torch.get_rng_state()
    g={str(k):{pol:evaluate_3(s,q,d,k,pol,n,VAL3) for pol,n in [('sample',9),('max',3)]} for k in ALL}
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
    assert not DT.exists() and not (D/'protocol.json').exists()
    assert read(prev.D/'test/audit.json')['episodes']==630
    assert sha(SRC)==HASH13 and read(prev.D/'locked.json')['last']==13
    q=prev.restore_3(13)
    assert all(q.optimizers[r].state for r in ROLES)
    DT.mkdir()
    (D/'source').mkdir()
    for f in sources_3():
        if Path(f).is_file():shutil.copyfile(f,D/'source'/Path(f).name)
    assert sha('wait6_train.py')==read(D/'physics/design.json')['runner_sha']
    save(D/'protocol.json',PROTO_3)
    src=SRC
    cfg=dict(seed=2034,head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),pure_rl=True,
        initial=dict(path=str(src),sha=sha(src),weights=digest(q)),features=q.feature_names,
        optimizer='Adam states continued from Wait5 U013',sources=sources_3(),settings=PROTO_3,
        deadline=deadline.isoformat(),torch=str(torch.__version__))
    t0=time.time()
    with long_session() as s:
        cfg['chrome']=s.b.version
        controls(s)
        save(DT/'effective_config.json',cfg)
        ckpt_3(q,0,cfg)
        eps,steps,updates,progress,advlog,choices=[Log(DT/(n+'.csv')) for n in ('episodes','steps','updates','progress','advantages','schedule')]
        seed(2034);rng=random.Random(2034);counts=Counter()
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
            need=(max(durations[-5:]) if durations else 950)*1.15+540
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
                    ep=start6(s,k,var)
                    credit=Counter()
                ob=expand_obs(ep.obs)
                with torch.no_grad():info=stats(q,ob)
                act,lp,v=q.act(ob)
                z,re,end=take6(ep,act,len(trained)+1,info)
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
                'S2b wait_ok',cnt(1.25,'wait_ok'),'early',cnt(1.25,'early'),'S2 wait_ok',cnt(2,'wait_ok'),'ride',cnt(2,'ride'),'sec',round(durations[-1]),flush=True)
            if (D/'PAUSE').exists():
                print('Paused at',u,flush=True)
                return
            if u%5==0:
                validate(u)
                if hist[-1]['rank'][5]<=5:
                    reason='retention guard';break
                if u==5 and not hist[-1]['rank'][2] and not any(e['wait_ok'] for e in trained if e['stage']==1.25) and hist[-1]['p_keep']<=hist[0]['p_keep']+.005:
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
    fit_3(datetime.datetime.now().astimezone()+datetime.timedelta(minutes=150))
