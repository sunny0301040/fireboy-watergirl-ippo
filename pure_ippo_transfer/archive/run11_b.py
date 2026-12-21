"""Separate Run11 native bank/flight experiment. Only PPO after the reset boundary."""
from firewater_env import KEYS,ACTION_KEYS
from run10_train import *
R11=Path('experiments/pure_ippo_from_scratch/20261221_run11_s2039_b')
TR11=R11/'train'
SEED=2039
VALID=228026
HELD=232026
MAXU=16
N=256
MODES=('pool','launch','early','origin','full')
ADD11=[f'local_{h}_{s}_{key}' for h in ('free','held') for s in ('air','floor') for key in ('scale','x','y','vx','vy','x2')]
WIDTH11=WIDTH10+len(ADD11)
def source11():
    return {**source10(),**{p:sha(p) for p in ['run11_b.py','run11_train.py','run11_check159.py','run11_compat159.json']}}
def features11(orig,z):
    base=features10(orig,z)
    v={}
    for r in ROLES:
        a=z[r];dist=a['x']-LEFT[r]
        gate=np.clip(min((dist+210)/112,(295-dist)/100,(a['y']-708)/52),0,1)
        idx=2*int(bool(a['keys']&4))+int(bool(a['support']))
        extra=np.zeros((4,6),dtype='f')
        extra[idx]=gate*22*np.array([1,math.tanh(dist/90),math.tanh((a['y']-860)/72),a['vx']/300,a['vy']/480,math.tanh(dist/30)])
        v[r]=np.concatenate((base[r],extra.ravel()))
    return v
def bind11(q):
    assert q.obs_dim==WIDTH11 and q.feature_names[WIDTH10:]==ADD11
    def temp(r):
        def soft(mod,inputs,out):
            x=inputs[0]
            factor=1.+.55*x[...,152:153]/11.
            if r==W:factor=factor+(TEMP-1)*(x[...,142:143]>0).to(out.dtype)
            return out/factor
        return soft
    def mask(g):return torch.cat((torch.zeros_like(g[:,:WIDTH10]),g[:,WIDTH10:]),dim=1)
    for r in ROLES:
        q.models[r].actor.register_forward_hook(temp(r))
        for key,p in q.models[r].named_parameters():
            p.requires_grad_(key in ('actor.0.weight','critic.0.weight'))
            if p.requires_grad:p.register_hook(mask)
    return q
def migrate11(old):
    q=IndependentPPO(WIDTH11,old.feature_names+ADD11,CFG10)
    for r in ROLES:
        sd=old.models[r].state_dict()
        for k in ('actor.0.weight','critic.0.weight'):
            sd[k]=torch.nn.functional.pad(sd[k],(0,len(ADD11)))
        q.models[r].load_state_dict(sd,strict=True)
    assert all(not v.state for v in q.optimizers.values())
    assert len({id(y) for r in ROLES for y in (q.models[r].actor,q.models[r].critic,q.optimizers[r])})==6
    return bind11(q)
def audit11(q,old):
    norms={}
    for r in ROLES:
        base=old.models[r].state_dict()
        for k,v in q.models[r].state_dict().items():
            if k in ('actor.0.weight','critic.0.weight'):
                norms[r+'_'+k.split('.')[0]]=float(v[:,WIDTH10:].norm())
                v=v[:,:WIDTH10]
            assert torch.equal(base[k],v)
    return norms
def path11(u):return TR11/'checkpoints'/('u%03d.pt'%u)
def load11(u):
    p=path11(u)
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,c=IndependentPPO.load(p)
    assert c['updates']==u and c['run_config']['pure_rl'] and c['run_config']['sources']==source11()
    return bind11(q)
def checkpoint11(q,u,cfg,old):
    norms=audit11(q,old)
    if u:assert min(norms.values())>0
    p=path11(u);q.save(p,steps=u*N,updates=u,run_config=cfg)
    save(p.with_suffix('.json'),dict(sha256=sha(p),base_exact=True,norms=norms))
def aerial(r,b):
    if not b['alive'] or b['support'] or b['y']>=848:return 0.
    return min(1.,max(0.,(b['x']-LEFT[r]+8)/168))
class Run11(Run10):
    def __init__(self,s,m,i,n=None,launch_index=None):
        super().__init__(s,'pool' if m=='launch' else m,i,n)
        self.m=m
        if m=='launch':
            ep=self.ep;e=ep.e
            tk=(4,8,12)[(i-1 if launch_index is None else launch_index)%3]
            try:
                for group in KEYS:
                    for j in ACTION_KEYS[5]:e.page.keyboard.down(group[j])
                res=e.page.evaluate('n=>__fwEnv.advance(n)',tk)
                assert res['physics_frames']==tk and not res['ending']
                trace=e.page.evaluate('()=>__fwEnv.trace')
            finally:e._release()
            assert len(trace)==tk
            for f in trace:
                for r in ROLES:
                    assert f[r]['alive'] and not f[r]['ride'] and not f[r]['button']
                    ep.routes[r].observe(f[r])
                    self.track[r].measure(f[r])
                    assert not ep.routes[r].hit and not self.track[r].bank
            z=trace[-1]
            assert all(not z[r]['support'] and z[r]['vy']<0 and z[r]['keys']&4 for r in ROLES)
            snap=e._last_live=res['snapshot'];e.rewards.reset(snap)
            ep.xy=pos(snap);ep.start=ep.xy.copy()
            for r in ROLES:self.track[r].bestx=max(self.track[r].bestx,min(LEFT[r],ep.xy[r][0]))
            ep.obs=e._observations(snap);ep.state=[z[r] for r in ROLES]
            ep.hold=[bool(v['keys']&4) for v in ep.state]
            ep.expand([-1,-1]);ep.lastz=z
            ep.row['init_frames']+=tk;ep.row['mode']=m
            assert e.steps==0 and ep.row['total']==0
            self.original=bridge(ep);ep.lastz=z
        self.ob=features11(self.original,self.ep.lastz)
        for r in ROLES:
            actor=self.ep.e._last_live['actors'][r]
            assert actor['alive'] and not actor['is_dead']
            self.ep.lastz[r]['alive']=bool(actor['alive'] and not actor['is_dead'])
        self.air={r:aerial(r,self.ep.lastz[r]) for r in ROLES}
    def take(self,a,info):
        row,re,end=super().take(a,info)
        frames=self.ep.e.page.evaluate('()=>__fwEnv.trace')
        gain={}
        for r,k in zip(ROLES,'fw'):
            best=max(self.air[r],max(aerial(r,z[r]) for z in frames))
            gain[r]=2.*(best-self.air[r])
            self.air[r]=best
            row[k+'air_bonus']=gain[r]
            row[k+'progress']+=gain[r]
        for r,k,o in [(F,'f',W),(W,'w',F)]:
            b=gain[r]+.2*gain[o];re[r]+=b;self.sum[r]+=b;row['r'+k]=re[r]
        if not end:self.ob=features11(self.original,self.ep.lastz)
        return row,re,end
@torch.no_grad()
def case11(s,q,m,i,n,pol,actions,prior=False):
    seed(n);env=Run11(s,m,i,n)
    while True:
        ob=features10(env.original,env.ep.lastz) if prior else env.ob
        info=stats(q,ob)
        a=q.act(ob,deterministic=pol=='max')[0]
        row,_,end=env.take(a,info)
        if actions:actions.add(dict(policy=pol,**row))
        if end:break
    return dict(policy=pol,**env.result())
@torch.no_grad()
def lift11(s,q,k,j,n,pol):
    seed(n);ep=begin7(s,k,j,n)
    g=[]
    while True:
        orig=view9(ep)
        ob=features11(orig,ep.lastz)
        act=q.act(ob,deterministic=pol=='max')[0]
        z,re,end=step9(ep,act,1,stats(q,ob));g.append(z)
        if end:break
    return dict(seed=n,policy=pol,**result9(ep,g))

@torch.no_grad()
def validate11(s,q,u):
    d=TR11/'validation'/('u%03d'%u);d.mkdir(parents=True)
    before=digest(q)
    log=Log(d/'episodes.csv');acts=Log(d/'actions.csv');c=Log(d/'lift.csv')
    g=[];lift=[]
    with frozen(q):
        for m in ('origin','early','pool'):
            for i in range(5 if m=='origin' else 3):
                pol='max' if i==0 else 'sample'
                row=case11(s,q,m,i+1,VALID+i,pol,acts);log.add(row);g.append(row)
        for j in range(3):
            z=lift11(s,q,2,j,VALID+j,'max');c.add(z);lift.append(z)
    for x in (log,acts,c):x.file.close()
    assert digest(q)==before
    orig=[r for r in g if r['mode']=='origin']
    def number(k):return sum(int(r[k]) for r in orig)
    def success(r):return int(r['both2'] or r['both'])
    hold=sum(int(a['skill']) for a in lift)
    rank=[number('win'),int(hold>=2),number('fgoo')+number('wgoo'),number('fupper')+number('wupper'),
        sum(success(r) for r in orig),number('fbank2')+number('wbank2')+number('fireboy')+number('watergirl'),
        sum(success(r) for r in g),round(sum(min(r['fmax']/736.,r['wmax']/480.,1.) for r in orig),4)]
    out=dict(update=u,rank=rank,lift=hold,weights=before)
    save(d/'rank.json',out)
    print('validation',u,rank,'lift',hold,flush=True)
    return out
def train11():
    starttime=time.time();seed(SEED)
    deadline=starttime+22*60
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    meta=read(R10/'protocol.json')
    prior=read(R10/'locked.json')
    check=read(Path("run11_compat159.json"))
    assert check['weights']==prior['weights'] and check['original']==meta['chrome'] and check['matched']>40 and check['max_abs']<.05 and len(check['starts'])==9
    meta['chrome']=check['current']
    old=load10(prior['checkpoint']);q=migrate11(old)
    assert digest(old)==prior['weights'] and not any(audit11(q,old).values())
    cfg=dict(seed=SEED,pure_rl=True,source_run=str(R10),initial=prior,sources=source11(),features=q.feature_names,
        ppo=asdict(CFG10),head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),chrome=meta['chrome'],
        rollout=N,max_updates=MAXU,deadline=deadline,validation=VALID,test=HELD,
        policy='Only 24 new local kinematic columns train per actor and critic. Original Run10 U016, independent new Adam. Temperature adds 0.55 * continuous lower level scale. load11 for exact replay.',
        reward='New: bounded +2 for best airborne clearance progress, no reset credit. Plus run10 progression. Own best x/88 plus 0.2 partner. Past hazard only on 3 living support ticks. One time +3 for right bank, +4 for pair. Bounded ascent and upper route. Time -.005 death -2.5 timeout -.45 win 50. No action rewards.',
        curriculum='pool/launch/early/origin/full cumulative targets 20/35/10/25/10 first 2048 then 15/15/10/40/20. Launch prefixes only for local practice, matched original controls outside rollouts. Full=unmodified 1200 steps from original spawn. No cutoff at update.',
        rank='Check every 8 updates and last. Origin wins, S2 max retention >=2/3, goo, upper, paired strict or bank, individual crossings, any start paired, min progress. Earlier ties. No test selection.',
        stop='Pause marker or deadline. End if S2 max <2/3, two validation blocks after best with no improvement and no origin pair, or solved origin.')
    R11.mkdir();TR11.mkdir();save(R11/'protocol.json',cfg)
    (R11/'source').mkdir()
    for f in source11():
        if Path(f).is_file():shutil.copyfile(f,R11/'source'/Path(f).name)
    acts,eps,up,ad=[Log(TR11/(n+'.csv')) for n in ('steps','episodes','updates','advantages')]
    with long_session() as s:
        assert s.b.version==meta['chrome']
        # Check logits before temperature, and verify the existing collaboration pathway.
        with torch.no_grad():
            checks=[]
            for k,j in [('origin',1),('pool',1),('early',1),('full',1),('launch',1),('launch',5),('launch',9),(2,1)]:
                if k==2:
                    ep=begin7(s,2,0,227126);v=view9(ep);orig=features10(v,ep.lastz);ext=features11(v,ep.lastz)
                else:
                    t=Run11(s,k,j,227126,(j-1)//3);orig=features10(t.original,t.ep.lastz);ext=t.ob
                    checks.append(dict(mode=k,j=j,frames=t.ep.row['init_frames'],air=t.air,xy=t.ep.xy))
                for r in ROLES:
                    x=torch.tensor(orig[r]);y=torch.tensor(ext[r])
                    assert torch.equal(x,y[:WIDTH10])
                    if k==2:assert float(y[WIDTH10:].abs().max())==0.
                    torch.testing.assert_close(old.models[r].actor(x),q.models[r].actor(y),atol=3e-6,rtol=1e-5)
                    torch.testing.assert_close(old.models[r].value(x),q.models[r].value(y),atol=3e-6,rtol=1e-5)
        save(R11/'verified_starts.json',checks)
        checkpoint11(q,0,cfg,old);seed(SEED)
        print('preflight ok',flush=True)
        counts=Counter();launch_count=0;hist=[];env=None;done=[];val=None;reason='budget';durs=[]
        def target(idx,l):
            return (min(idx,2048)*[20,35,10,25,10][l]+max(0,idx-2048)*[15,15,10,40,20][l])/100
        for u in range(1,MAXU+1):
            if durs and (time.time()+max(durs[-3:])*1.1+200>deadline or (R11/'PAUSE').exists()):
                reason='time reserve or pause';break
            ts=time.time();group=[]
            buf={r:Rollout(N,WIDTH11) for r in ROLES}
            for j in range(N):
                idx=(u-1)*N+j+1
                if env is None:
                    k=MODES[max(range(len(MODES)),key=lambda l:target(idx,l)-counts[MODES[l]])]
                    env=Run11(s,k,len(done)+1,320000+len(done),launch_count)
                    launch_count+=int(k=='launch')
                ob=env.ob
                with torch.no_grad():info=stats(q,ob)
                act,lp,vs=q.act(ob)
                row,re,end=env.take(act,info)
                counts[k]+=1;acts.add(dict(update=u,joint_step=idx,**row))
                nv=dict.fromkeys(ROLES,0.) if end else q.values(env.ob)
                roll(buf,ob,act,lp,vs,re,nv,end)
                if end:
                    g=dict(update=u,**env.result());done.append(g);eps.add(g);group.append(g);env=None
            for r,b in buf.items():
                assert b.size==N
                with torch.no_grad():
                    err=float((q.models[r].distribution(torch.tensor(b.observations)).log_prob(torch.tensor(b.actions))-torch.tensor(b.log_probs)).abs().max())
                av,rt=compute_gae(b.rewards,b.values,b.next_values,b.terminated,b.truncated,CFG10.gamma,CFG10.gae_lambda)
                assert err<1e-5 and np.isfinite(av).all()
                ad.add(dict(update=u,agent=r,logp_delta=err,adv_mean=float(av.mean()),adv_std=float(av.std()),value=float(b.values.mean()),return_mean=float(rt.mean())))
            stats_u=q.update(buf)
            info={}
            for r in ROLES:
                for name,z in stats_u[r].items():
                    assert np.isfinite(z);info[r+'_'+name]=z
                assert min(stats_u[r][k+'_parameter_change'] for k in ('actor','critic'))>0
                for l in range(6):info[r+'_a'+str(l)]=float(np.mean(buf[r].actions==l))
            checkpoint11(q,u,cfg,old)
            durs.append(time.time()-ts)
            stats_ep={a:sum(e[a] for e in group) for a in ('fbank2','wbank2','both2','both','fupper','wupper','death','timeout','win')}
            up.add(dict(update=u,steps=u*N,duration=durs[-1],episodes=len(group),**{m:counts[m] for m in MODES},**stats_ep,**info))
            print('update',u,'n',len(group),stats_ep,'time',round(durs[-1]),flush=True)
            if u%8==0:
                if val is None:val=copy.copy(s);val.open()
                hist.append(validate11(val,q,u))
                best=max(hist,key=lambda x:x['rank'])
                if hist[-1]['lift']<2:reason='retention';break
                if hist[-1]['rank'][0]>=2:reason='wins';break
                if u-best['update']>=16 and not hist[-1]['rank'][4]:reason='plateau';break
        last=len(durs)
        for h in [acts,eps,up,ad]:h.file.close()
        partial=env.result() if env is not None else None
        assert sum(counts.values())==last*N==sum(v['steps'] for v in done)+(partial['steps'] if partial else 0)
        if not hist or hist[-1]['update']!=last:hist.append(validate11(s,q,last))
        best=max(hist,key=lambda x:x['rank']);num=best['update']
        lock=dict(checkpoint=num,last=last,rank=best['rank'],sha=sha(path11(num)),weights=best['weights'],test=HELD)
        assert digest(load11(num))==lock['weights']
        save(TR11/'summary.json',dict(steps=last*N,updates=last,completed=len(done),counts=dict(counts),validation=hist,reason=reason,partial=partial,elapsed=time.time()-starttime))
        save(R11/'locked.json',lock);print('locked',lock,flush=True)
if __name__=='__main__':train11()
