"""Run10. One continuous policy per role, full-level and native-start IPPO.
No actions other than onboard policy samples after reset. Use load10 for inference.
"""
from run10_baseline import *
from collections import defaultdict
import math
TR10=R10/'train'
SEED=2038
VALID=218026
HELD=222026
MAXU=32
N=256
MODES=('pool','early','origin','full')
RANGES=[-700,-520,-360,-240,-152,-96,-56,-24,8,56,128,192,264,352,480,592]
EXTRA10=['lower','x','y','vx','vy','support','held','lift_x','partner_x','partner_y','elevated']+['range_'+str(i) for i in RANGES]+['ground_range_'+str(i) for i in RANGES]
WIDTH10=152+len(EXTRA10)
CFG10=replace(P9,entropy_coef=.015)
def source10():
    return {**source9(),**{p:sha(p) for p in ['run10_baseline.py','run10_train.py','pure_ippo_env.py','jump_env.py','adaptive_eval.py']}}
def features10(obs,z):
    out={}
    for r,other in [(F,W),(W,F)]:
        b=z[r];x=b['x'];y=b['y'];o=z[other]
        dx=x-LEFT[r]
        scale=max(0.,min(1.,(y-550.)/62.))
        tile=[max(0.,1-abs(dx-c)/max(38,min(164,abs(c)*.5))) for c in RANGES]
        vals=[1,(x-608)/608,(y-758)/110,b['vx']/300,b['vy']/500,float(b['support']),float(bool(b['keys']&4)),
            math.tanh((x-1100)/160),(o['x']-x)/900,(o['y']-y)/320,float(y<704)]
        # Distances to the native hazard are continuous and contain no target action or countdown.
        vals+=tile+[j*float(b['support']) for j in tile]
        extra=np.array(vals,dtype='f')*scale*11.
        out[r]=np.concatenate([obs[r],extra])
        assert len(out[r])==WIDTH10 and np.isfinite(out[r]).all()
    return out
def bind10(q):
    assert q.obs_dim==WIDTH10 and q.feature_names[152:]==EXTRA10
    def temp(role):
        def soft(mod,inputs,out):
            x=inputs[0]
            factor=1.+.55*x[...,152:153]/11.
            if role==W:factor=factor+(TEMP-1)*(x[...,142:143]>0).to(out.dtype)
            return out/factor
        return soft
    def mask(g):return torch.cat((torch.zeros_like(g[:,:152]),g[:,152:]),dim=1)
    for r in ROLES:
        q.models[r].actor.register_forward_hook(temp(r))
        for key,p in q.models[r].named_parameters():
            p.requires_grad_(key in ('actor.0.weight','critic.0.weight'))
            if p.requires_grad:p.register_hook(mask)
    return q
def migrate10(old):
    q=IndependentPPO(WIDTH10,old.feature_names+EXTRA10,CFG10)
    for r in ROLES:
        sd=old.models[r].state_dict()
        for k in ('actor.0.weight','critic.0.weight'):
            sd[k]=torch.nn.functional.pad(sd[k],(0,len(EXTRA10)))
        q.models[r].load_state_dict(sd,strict=True)
    assert all(not opt.state for opt in q.optimizers.values())
    assert len({id(v) for r in ROLES for v in (q.models[r].actor,q.models[r].critic,q.optimizers[r])})==6
    return bind10(q)
def audit10(q,old):
    norms={}
    for r in ROLES:
        base=old.models[r].state_dict()
        for k,v in q.models[r].state_dict().items():
            if k in ('actor.0.weight','critic.0.weight'):
                norms[r+'_'+k.split('.')[0]]=float(v[:,152:].norm())
                v=v[:,:152]
            assert torch.equal(base[k],v)
    return norms
def path10(u):return TR10/'checkpoints'/('u%03d.pt'%u)
def load10(u):
    p=path10(u)
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,c=IndependentPPO.load(p)
    assert c['updates']==u and c['run_config']['pure_rl'] and c['run_config']['sources']==source10()
    return bind10(q)
def checkpoint(q,u,cfg,old):
    norms=audit10(q,old)
    if u:assert min(norms.values())>0
    p=path10(u);q.save(p,steps=u*N,updates=u,run_config=cfg)
    save(p.with_suffix('.json'),dict(sha256=sha(p),base_exact=True,norms=norms))
class Track10:
    def __init__(self,r,z):
        self.left=LEFT[r]
        self.start=z['x'];self.bestx=self.start;self.bestup=0.;self.bestback=0.
        self.bank=self.upper=self.green=False
        self.streak=self.upcount=0;self.prev=False;self.mounted=False
    def measure(self,z):
        rew=0.
        if not z['alive']:return rew
        x,y=z['x'],z['y']
        # Award only best-so-far advances. Cap pool approach at the near edge until a live crossing.
        floor=z['support'] and abs(z['vy'])<35
        self.prev|=x<self.left and y>700
        self.mounted|=self.prev and self.left<=x<=self.left+160 and y<850
        right=floor and 852<=y<=881 and x>=self.left+176
        self.streak=self.streak+1 if self.mounted and right else 0
        if self.streak>=3 and not self.bank:self.bank=True;rew+=3.
        cap=1136 if self.bank else self.left
        p=min(x,cap)
        if p>self.bestx:
            rew+=(p-self.bestx)/88.
            self.bestx=p
        if self.bank:
            if floor and x>960:
                h=max(0.,min(192.,860-y))
                if h>self.bestup:rew+=(h-self.bestup)/48.;self.bestup=h
            self.upcount=self.upcount+1 if floor and x>925 and 662<y<676 else 0
            if self.upcount>=3 and not self.upper:self.upper=True;rew+=3.
            if self.upper and y<=680:
                back=max(0,min(736,1060-x))
                if back>self.bestback:rew+=(back-self.bestback)/100;self.bestback=back
        return rew
class Run10:
    def __init__(self,s,m,i,n=None):
        self.m=m;self.i=i;self.n=n
        self.ep=start(s,m,i,n)
        # Keep the actual game terminal condition in full. Shorter lessons are capped.
        self.ep.e.max_steps=self.ep.e._episode_step_limit={'pool':48,'early':80,'origin':112,'full':1200}[m]
        self.original=bridge(self.ep)
        self.ob=features10(self.original,self.ep.lastz)
        self.track={r:Track10(r,self.ep.lastz[r]) for r in ROLES}
        self.mechanism=LiftTracker()
        self.sum=dict.fromkeys(ROLES,0.)
        self.done=False
        self.joint=False
    def take(self,a,info):
        assert not self.done
        e=self.ep;z=e.lastz
        row=dict(episode=self.i,mode=self.m,seed=self.n,step=e.e.steps+1,fa=a[0],wa=a[1],**info)
        for r,k in zip(ROLES,'fw'):
            row.update({k+t:z[r][t] for t in ('x','y','vx','vy','support','keys')})
        _,end,_=e.step(a)
        frames=e.e.page.evaluate('()=>__fwEnv.trace')
        assert frames and all(len(g)>0 for g in frames)
        progress=dict.fromkeys(ROLES,0.)
        for v in frames:
            self.mechanism.observe(v)
            for r in ROLES:progress[r]+=self.track[r].measure(v[r])
        both=all(t.bank for t in self.track.values())
        # Only true game success is a win. No action-dependent rewards.
        joint=4.*(both and not self.joint);self.joint|=both
        base=-.005-2.5*e.row['death']-.45*e.row['timeout']+50.*e.row['win']+joint
        rew={}
        for r,k,o in [(F,'f',W),(W,'w',F)]:
            rew[r]=base+progress[r]+.2*progress[o]
            self.sum[r]+=rew[r]
            row.update({k+'progress':progress[r],k+'bank2':int(self.track[r].bank),k+'upper':int(self.track[r].upper),'r'+k:rew[r]})
        row.update(common=base,joint=joint,death=e.row['death'],timeout=e.row['timeout'],win=e.row['win'],frames=len(frames))
        if not end:
            self.original=bridge(e);self.ob=features10(self.original,e.lastz)
        self.done=end
        return row,rew,end
    def result(self):
        e=self.ep;a=e.row
        return dict(**{k:a[k] for k in ('episode','mode','seed','steps','frames','fireboy','watergirl','both','death','timeout','win','fmax','wmax','fgoo','wgoo','operations','reason')},
            fbank2=int(self.track[F].bank),wbank2=int(self.track[W].bank),both2=int(self.joint),
            fupper=int(self.track[F].upper),wupper=int(self.track[W].upper),assists_strict=len(self.mechanism.events),
            ret_f=self.sum[F],ret_w=self.sum[W],reset_frames=a['init_frames'])
@torch.no_grad()
def run_case(s,q,m,i,n,pol,actions,prior=False):
    seed(n);env=Run10(s,m,i,n)
    while True:
        ob=env.original if prior else env.ob
        info=stats(q,ob)
        a=q.act(ob,deterministic=pol=='max')[0]
        row,_,end=env.take(a,info)
        if actions:actions.add(dict(policy=pol,**row))
        if end:break
    return dict(policy=pol,**env.result())
@torch.no_grad()
def lift10(s,q,k,j,n,pol):
    seed(n);ep=begin7(s,k,j,n)
    g=[]
    while True:
        orig=view9(ep)
        ob=features10(orig,ep.lastz)
        act=q.act(ob,deterministic=pol=='max')[0]
        z,re,end=step9(ep,act,1,stats(q,ob));g.append(z)
        if end:break
    return dict(seed=n,policy=pol,**result9(ep,g))

@torch.no_grad()
def validate10(s,q,u):
    d=TR10/'validation'/('u%03d'%u);d.mkdir(parents=True)
    before=digest(q)
    log=Log(d/'episodes.csv');acts=Log(d/'actions.csv');c=Log(d/'lift.csv')
    g=[];lift=[]
    with frozen(q):
        for m in ('origin','early','pool'):
            for i in range(5 if m=='origin' else 3):
                pol='max' if i==0 else 'sample'
                row=run_case(s,q,m,i+1,VALID+i,pol,acts);log.add(row);g.append(row)
        for j in range(3):
            z=lift10(s,q,2,j,VALID+j,'max');c.add(z);lift.append(z)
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
def train10():
    starttime=time.time();seed(SEED)
    deadline=starttime+41*60
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    meta=read(R10/'baseline/audit.json')
    assert meta['source']==sha('run10_baseline.py')
    old=load9(7);q=migrate10(old)
    assert digest(old)==meta['weights'] and not any(audit10(q,old).values())
    cfg=dict(seed=SEED,pure_rl=True,source_run=str(D9),initial=read(D9/'locked.json'),sources=source10(),features=q.feature_names,
        ppo=asdict(CFG10),head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),chrome=meta['chrome'],
        rollout=N,max_updates=MAXU,deadline=deadline,validation=VALID,test=HELD,
        policy='Only 43 physical input columns train per actor and critic. Original Wait9 U007, independent new Adam. Temperature adds 0.55 * continuous lower level scale. load10 for exact replay.',
        reward='run10 progression. Own best x/88 plus 0.2 partner. Past hazard only on 3 living support ticks. One time +3 for right bank, +4 for pair. Bounded ascent and upper route. Time -.005 death -2.5 timeout -.45 win 50. No action rewards.',
        curriculum='pool/early/origin/full cumulative targets 35/20/35/10 for 2048, 20/20/40/20 for 2048 then 10/10/45/35. Full=unmodified 1200 steps from original spawn. No cutoff at update.',
        rank='Check every 8 updates and last. Origin wins, S2 max retention >=2/3, goo, upper, paired strict or bank, individual crossings, any start paired, min progress. Earlier ties. No test selection.',
        stop='Pause marker or deadline. End if S2 max <2/3, two validation blocks after best with no improvement and no origin pair, or solved origin.')
    TR10.mkdir();save(R10/'protocol.json',cfg)
    (R10/'source').mkdir()
    for f in source10():
        if Path(f).is_file():shutil.copyfile(f,R10/'source'/Path(f).name)
    acts,eps,up,ad=[Log(TR10/(n+'.csv')) for n in ('steps','episodes','updates','advantages')]
    with long_session() as s:
        assert s.b.version==meta['chrome']
        # Check logits before temperature, and verify the existing collaboration pathway.
        with torch.no_grad():
            for k in ['origin','pool',2]:
                if k==2:
                    ep=begin7(s,2,0,217126);orig=view9(ep);ext=features10(orig,ep.lastz)
                else:
                    t=Run10(s,k,1,217126);orig=t.original;ext=t.ob
                for r in ROLES:
                    x=torch.tensor(orig[r]);y=torch.tensor(ext[r])
                    assert torch.equal(x,y[:152])
                    if k==2:assert float(y[152:].abs().max())==0.
                    torch.testing.assert_close(old.models[r].actor(x),q.models[r].actor(y)*(1+.55*y[152]/11.),atol=3e-6,rtol=1e-5)
                    torch.testing.assert_close(old.models[r].value(x),q.models[r].value(y),atol=3e-6,rtol=1e-5)
        checkpoint(q,0,cfg,old);seed(SEED)
        print('preflight ok',flush=True)
        counts=Counter();hist=[];env=None;done=[];val=None;reason='budget';durs=[]
        def target(idx,l):
            return (min(idx,2048)*[35,20,35,10][l]+min(2048,max(0,idx-2048))*[20,20,40,20][l]+max(0,idx-4096)*[10,10,45,35][l])/100
        for u in range(1,MAXU+1):
            if durs and (time.time()+max(durs[-3:])*1.1+200>deadline or (R10/'PAUSE').exists()):
                reason='time reserve or pause';break
            ts=time.time();group=[]
            buf={r:Rollout(N,WIDTH10) for r in ROLES}
            for j in range(N):
                idx=(u-1)*N+j+1
                if env is None:
                    k=MODES[max(range(4),key=lambda l:target(idx,l)-counts[MODES[l]])]
                    env=Run10(s,k,len(done)+1,SEED+len(done))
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
            checkpoint(q,u,cfg,old)
            durs.append(time.time()-ts)
            stats_ep={a:sum(e[a] for e in group) for a in ('fbank2','wbank2','both2','both','fupper','wupper','death','timeout','win')}
            up.add(dict(update=u,steps=u*N,duration=durs[-1],episodes=len(group),**{m:counts[m] for m in MODES},**stats_ep,**info))
            print('update',u,'n',len(group),stats_ep,'time',round(durs[-1]),flush=True)
            if u%8==0:
                if val is None:val=copy.copy(s);val.open()
                hist.append(validate10(val,q,u))
                best=max(hist,key=lambda x:x['rank'])
                if hist[-1]['lift']<2:reason='retention';break
                if hist[-1]['rank'][0]>=2:reason='wins';break
                if u-best['update']>=16 and not hist[-1]['rank'][4]:reason='plateau';break
        last=len(durs)
        for h in [acts,eps,up,ad]:h.file.close()
        partial=env.result() if env is not None else None
        assert sum(counts.values())==last*N==sum(v['steps'] for v in done)+(partial['steps'] if partial else 0)
        if not hist or hist[-1]['update']!=last:hist.append(validate10(s,q,last))
        best=max(hist,key=lambda x:x['rank']);num=best['update']
        lock=dict(checkpoint=num,last=last,rank=best['rank'],sha=sha(path10(num)),weights=best['weights'],test=HELD)
        assert digest(load10(num))==lock['weights']
        save(TR10/'summary.json',dict(steps=last*N,updates=last,completed=len(done),counts=dict(counts),validation=hist,reason=reason,partial=partial,elapsed=time.time()-starttime))
        save(R10/'locked.json',lock);print('locked',lock,flush=True)
if __name__=='__main__':train10()
