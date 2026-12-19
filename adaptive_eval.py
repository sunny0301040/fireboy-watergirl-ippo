from adaptive_env import *
from playwright.sync_api import TimeoutError as Timeout
# Number of original-physics ticks for each role, coast interval on fire, water coast at end,
# whether jump was held on approach, number of released frames at end.
SPEC={'middle':(171,118,0,0,0,0),'farF':(171,118,4,0,0,0),
      'fartherF':(170,118,4,0,0,0),'slowW':(171,119,0,3,0,0),
      'edgeW':(171,114,0,0,0,0),'fallW':(171,110,0,0,0,0),
      'flightF':(160,118,0,0,0,0),'flight':(160,110,0,0,0,0),
      'held':(172,118,0,0,1,0),'released':(172,118,0,0,1,1),
      'near':(160,110,0,0,1,0)}
def init(e,m,i,n):
    ep=Jump(e,m if m not in SPEC else 'origin',i,(i-1)%3 if m=='pool' else 0,n)
    if m in SPEC:
        f,w,coast,slow,h,release=SPEC[m]
        events={0:[('ArrowRight',1)],f-w:[('d',1)],f:[]}
        def add(t,k,a):events.setdefault(t,[]).append((k,a))
        if coast:add(163-coast,'ArrowRight',0);add(163,'ArrowRight',1)
        if slow:add(f-slow,'d',0)
        if h:
            for t,k in [(0,'ArrowUp'),(f-w,'w')]:
                add(t,k,1)
                if release:add(f-release,k,0)
        seq=sorted(events);frames=[]
        try:
            for l,u in zip(seq,seq[1:]):
                for k,on in events[l]:(e.page.keyboard.down if on else e.page.keyboard.up)(k)
                z=e.page.evaluate('n=>__fwEnv.advance(n)',u-l)
                assert z['physics_frames']==u-l and not z['ending']
                frames+=e.page.evaluate('()=>__fwEnv.trace')
        finally:e._release()
        assert len(frames)==f
        ep.state=[frames[-1][r] for r in ROLES]
        ep.hold=[bool(v['keys']&4) for v in ep.state]
        for r in ROLES:
            assert all(v[r]['alive'] and v[r]['x']<LEFT[r] for v in frames)
            for v in frames[-8:]:ep.routes[r].observe(v[r])
            assert not ep.routes[r].hit
        s=e._last_live=z['snapshot']
        ep.start=ep.xy=pos(s)
        ep.reward=Reward({r:ep.xy[r][0] for r in ROLES})
        e.rewards.reset(s)
        ep.mode=m;ep.row.update(mode=m,init_frames=f)
        e.max_steps=e._episode_step_limit=32
        ep.obs=e._observations(s);ep.expand([-1,-1])
    assert not e.steps and ep.row['total']==0 and all(v.shape==(116,) and v[107]==1 and not any(v[110:]) and np.isfinite(v).all() for v in ep.obs.values())
    return ep
def start(s,m,i,n=None):
    for j in range(3):
        try:return init(s.env,m,i,n)
        except Timeout:
            print('pre-episode reset timeout',m,i)
            if j==2:raise
            s.close();s.open()

def features(ep):
    info={}
    for k,r,b in zip('fw',ROLES,ep.state):
        x,y,vx,vy=ep.xy[r]
        info.update({k+key:v for key,v in dict(x0=x,y0=y,dx=LEFT[r]-x,vx0=vx,vy0=vy,support=int(b['support']),jump0=int(bool(b['keys']&4))).items()})
    return info
@torch.no_grad()
def evaluate(s,q,base,m,policy='sample',test=False):
    d=base/(m+'_'+policy)
    d.mkdir(parents=True)
    eps,x=[Log(d/(n+'.csv')) for n in ('episodes','actions')]
    a=[];tot=Counter()
    for i in range(30 if test else 20):
        n=(62026 if test else 12026)+i
        seed(n)
        ep=start(s,m,i+1,n)
        state=features(ep)
        while True:
            act=q.act(ep.obs,deterministic=policy=='max')[0] if q else ep.e.action_space.sample()
            z=trace(ep,act)
            for r,k in zip(ROLES,'fw'):
                prob=q.models[r].distribution(torch.from_numpy(ep.obs[r])).probs.numpy() if q else np.ones(6)/6
                z.update({k+str(j):float(v) for j,v in enumerate(prob)})
                if ep.e.steps==0:state.update({k+'p'+str(j):float(v) for j,v in enumerate(prob)})
                tot[k+'rightjump']+=int(act[ROLES.index(r)]==5)
            _,end,t=ep.step(act)
            attach(z,ep)
            x.add(dict(seed=n,**z,**t))
            for k in 'fw':
                for key in ['release','bank_retry','hold_frames','ground','retry']:tot[k+key]+=t[k+key]
            if end:break
        eps.add(dict(**ep.row,**state));a.append(ep.row)
    v=summarise(a)
    for k in 'fw':
        for key in ['jump_vx','jump_x']:v[k+key]=avg([b for b in a if b[k+key]!=None],k+key)
        v[k+'bank']=total(a,k+'bank')
    save(d/'summary.json',dict(model=base.name,policy=policy,mode=m,**v,**tot))
    print(base.name,m,policy,*[v[k] for k in ['fireboy','watergirl','both','death','timeout']],flush=True)
    return v
def compare():
    seed(2026)
    with session() as s:
        for m in ['pool',*SPEC,'early','origin']:
            for i in range(1,4 if m=='pool' else 2):
                ep=start(s,m,i)
                print('reset',m,i,features(ep))
        for label,q in {**candidates(),'random':None}.items():
            for m in ['pool','early','origin',*SPEC]:
                evaluate(s,q,OUT/'diagnosis'/label,m,'sample' if q else 'random')
                if q and m in ['pool','early','origin']:evaluate(s,q,OUT/'diagnosis'/label,m,'max')
if __name__=='__main__':compare()

