"""S2a + early end of failed waiting attempts (Pure RL IPPO, short learnability test), 2026-12-19.

Copy of wait3_train.py with one main change. wait3 showed that S2a/S2 failures run the full 64 decisions, so
Fireboy's first decision in S2a was sampled only 48 times in 20 updates (held once). Here, in S2a and S2, the
episode ENDS (terminal, no bootstrap, no timeout cost) at the first release of Button 22 before Watergirl is
supported, i.e. exactly when the -0.6 release-before-boarding penalty fires. This is a local-task failure
condition of the curriculum, not a game death/win rule; game physics are untouched. Stage shares
S0/S0.5/S1/S2a/S2 = 8/12/20/45/15 %. Budget: the remaining 10 updates of this session's 40-update authorisation.
Starts from refine R080 again (same start as wait2/wait3). See reports/long_term_training_guide.md.
"""
import wait_train as wt
import wait3_train as w3
from wait_train import *
from exit_env import init_path,ExitTrack,LIMIT2
import mixed_env
D=M.parent/'20261219_wait4_s2032'
DT=D/'train'
STG=(0,.5,1,1.5,2)
A2=8
WEIGHT_3={0:.8,.5:1.2,1:2,1.5:4.5,2:1.5}
MAX3=10
VAL3=158026
TEST3=162026
PROTO_3=dict(PROTO_W,seed=2032,max_updates=MAX3,step_target={str(k):v/10 for k,v in WEIGHT_3.items()},validation=[VAL3,VAL3+8],test=[TEST3,TEST3+29],
    s2a=dict(key=1.5,prefix='Stage 2 prefix + (fireboy idle, watergirl right-jump, %d ticks)'%A2,limit=64,tracker='ExitTrack(2) semantics'),
    initial=dict(run=str(wt.REFINE_TRAIN),update=80,reason='same start as wait2 so the only main change is S2a; held-out test not used'),
    criterion='Lexicographic: S2a sample skill, S2a sample wait_ok, S2 sample skill, S2a max skill, min(S0,S0.5,S1 sample skill), their sum, S2 sample wait_ok, S2 sample ride. Ties prefer earliest.',
    stop_rule='MAX3=10 updates or deadline; validation every 5 updates',
    cut='S2a and S2 end at the first release before Watergirl is supported (terminal, penalty -0.6 kept, no timeout cost)',
    changes_vs_wait3=dict(main='failed waiting attempts end immediately (more first decisions per update)',secondary='S2a share 30->45%, new seeds, validation every 5 updates'),
    budget='remaining 10 of the 40 updates authorised for this 2-3 h session (wait3 attempt1 10 + wait3 20 used)',
    aborted_attempts=None)
def sources_3():
    return {**sources_w(),'wait3_train.py':sha('wait3_train.py'),'wait4_train.py':sha('wait4_train.py')}
def plan_3(count):
    n=sum(count.values())
    return max(STG,key=lambda k:(n*WEIGHT_3[k]-10*count[k],WEIGHT_3[k]))
class S2aEpisode(WaitEpisode):
    def __init__(self,s,k,var,n=None,ticks=A2):
        if k!=1.5:
            super().__init__(s,k,var,n);return
        s.env.action_repeat=8
        OneWay.__init__(self,s,n,'A','closer')
        self.stage=1.5;self.var=var
        self.tracker=t=ExitTrack(2)
        e=self.e;z=None
        for f,w,tk in init_path(2,var)+[(0,5,ticks)]:
            e._release()
            for group,a in zip(KEYS,[f,w]):
                for i in ACTION_KEYS[a]:e.page.keyboard.down(group[i])
            x=e.page.evaluate('n=>__fwEnv.advance(n)',tk)
            assert not x['ending'] and x['physics_frames']==tk
            frames=e.page.evaluate('()=>__fwEnv.trace')
            assert len(frames)==tk
            for v in frames:t.observe(v)
            z=frames[-1];e._last_live=x['snapshot']
        e._release()
        assert all(z[r]['alive'] for r in ROLES) and z[F]['support'] and not z['b20'],z
        assert z['b22'] and z[F]['button']==22 and z['lift']>=490 and not supported(z) and not z[W]['support'],z
        assert not t.events and not t.arrivals
        self.init_frames+=t.t
        t.ready(z)
        e.steps=e.episode_physics_frames=0;e.episode_physics_seconds=0.
        e.max_steps=e._episode_step_limit=LIMIT2[2]
        e.rewards.reset(e._last_live)
        self.xy=pos(e._last_live)
        self.obs=self.encode(e._observations(e._last_live),z,(-1,-1))
        self.lastz=z
        self.init_credit=t.credits.copy()
        self.left_early=False
        self.wait_pen=False
        assert e.steps==0 and not t.done()
    def play(self,a):
        if self.stage!=1.5:return super().play(a)
        r,end,p=ContEpisode.play(self,a)
        t=self.tracker;pen=0.
        if not self.wait_pen and t.off_tick is not None and (t.board_time is None or t.off_tick<t.board_time):
            self.wait_pen=True;pen=WAIT_PENALTY
        p['wait_penalty']=pen
        if pen:r={k:v+pen for k,v in r.items()}
        assert r[F]==r[W]
        return r,end,p
    def result(self):
        z=super().result()
        if self.stage==1.5:
            t=self.tracker;board=t.board_time;off=t.off_tick
            z['wait_ok']=int(board is not None and off is not None and off>=board and t.released==off)
        return z
class CutEpisode(S2aEpisode):
    def play(self,a):
        r,end,p=super().play(a)
        if self.stage in (1.5,2) and p['wait_penalty']<0 and not end:
            end=True;self.ended=True
        p['cut']=int(self.stage in (1.5,2) and p['wait_penalty']<0)
        return r,end,p
def begin_3(s,k,j,n=None):
    for i in range(3):
        try:return CutEpisode(s,k,j,n)
        except Timeout:
            if i==2:raise
            print('retry before first decision',k,j,n,flush=True)
            s.close();s.open()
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
            m=first+i;seed(m);ep=begin_3(s,k,i%3,m);c=Counter()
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
    result=dict(update=u,rank=rank_3(g),stages=g)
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
    assert not D.exists()
    q=restore_refine(80)
    q.cfg=PPO_W
    D.mkdir();DT.mkdir()
    save(D/'protocol.json',PROTO_3)
    src=wt.REFINE_TRAIN/'checkpoints'/'u080.pt'
    cfg=dict(seed=2032,head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),pure_rl=True,
        initial=dict(path=str(src),sha=sha(src),weights=digest(q)),features=q.feature_names,
        optimizer='Adam states continued from refine R080',sources=sources_3(),settings=PROTO_3,
        deadline=deadline.isoformat(),torch=str(torch.__version__))
    t0=time.time()
    with long_session() as s:
        cfg['chrome']=s.b.version
        save(DT/'effective_config.json',cfg)
        ckpt_3(q,0,cfg)
        eps,steps,updates,progress,advlog,choices=[Log(DT/(n+'.csv')) for n in ('episodes','steps','updates','progress','advantages','schedule')]
        seed(2032);rng=random.Random(2032);counts=Counter()
        ep=val=best=None;hist=[];trained=[];durations=[];u=0
        def validate(u):
            nonlocal val,best
            if val is None:
                val=copy.copy(s);val.open()
            g=validate_3(val,q,DT/'validation'/f'u{u:03d}',u)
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
        while u<MAX3:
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
                    k=plan_3(counts);var=rng.randrange(3)
                    choices.add(dict(episode=len(trained)+1,first=idx,stage=k,variant=var,**{'need'+str(l):round((idx-1)*WEIGHT_3[l]/10-counts[l],2) for l in STG}))
                    ep=begin_3(s,k,var)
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
            ckpt_3(q,u,cfg)
            durations.append(time.time()-ts)
            def cnt(l,key):return sum(x[key] for x in group if x['stage']==l)
            print('update',u,'counts',dict(counts),'episodes',len(trained),'skills',[cnt(l,'skill') for l in STG],
                'S2a wait_ok',cnt(1.5,'wait_ok'),'early',cnt(1.5,'early'),'S2 wait_ok',cnt(2,'wait_ok'),'ride',cnt(2,'ride'),'sec',round(durations[-1]),flush=True)
            if u%5==0:
                validate(u)
                if False and all(h['stages']['1.5']['sample']['wait_ok']==0 and h['stages']['1.5']['sample']['skill']==0 for h in hist[-2:]):
                    print('stagnation stop after update',u,flush=True);break
        if u and (not hist or hist[-1]['update']!=u):validate(u)
        n=sum(counts.values())
        assert n==u*512 and total(trained,'steps')+(ep.e.steps if ep else 0)==n
        p=DT/'checkpoints'/f'u{best["update"]:03d}.pt'
        result=dict(steps=n,updates=u,by_stage={str(k):counts[k] for k in STG},completed=metrics(trained),partial=ep.result() if ep else None,
            validations=hist,best=best['update'],sha=sha(p),minutes=round((time.time()-t0)/60,1))
        save(DT/'training_summary.json',result)
        b=restore_3(best['update'])
        lock=dict(checkpoint=best['update'],last=u,sha=sha(p),weights=digest(b),test=[TEST3,TEST3+29],rank=best['rank'])
        save(D/'locked.json',lock)
        print('locked',lock,flush=True)
def physics():
    # Scripted physics verification only: nothing is trained or saved by this function.
    with long_session() as s:
        for ticks in (8,12):
            for var in (0,1,2):
                for fa,wa in [(0,0),(0,5),(4,0),(4,5)]:
                    try:ep=S2aEpisode(s,1.5,var,1,ticks)
                    except AssertionError as x:
                        print('ticks',ticks,'var',var,'reset rejected',str(x)[:120],flush=True);break
                    out=[]
                    for i in range(8):
                        r,end,p=ep.play((fa if i<2 else 0,wa if i<2 else 0))
                        z=ep.lastz
                        out.append(f"{i+1}:b{z['b22']} L{round(z['lift'])} w({round(z[W]['x'])},{round(z[W]['y'])}) r{int(z[W]['ride'])} s{int(z[W]['support'])} pen{p['wait_penalty']} brd{round(p['board'],2)} rise{round(p['rise'],2)}")
                        if end:break
                    res=ep.result()
                    print('ticks',ticks,'var',var,'fa',fa,'wa',wa,'early',res['early'],'wait_ok',res['wait_ok'],'ride',res['ride'],'|',' | '.join(out[:5]),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='train':fit_3(datetime.datetime.fromisoformat(sys.argv[2]))
    elif sys.argv[1]=='physics':physics()
    else:raise ValueError(sys.argv[1])
