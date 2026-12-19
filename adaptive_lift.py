"""Local purple lift task. Original key prefix ends before either button is touched."""
from adaptive_browser import *
from verify_pure_lift import expand,STAIR_APPROACH_ACTIONS
COOP=OUT/'cooperation'
PREFIX=list(zip(*STAIR_APPROACH_ACTIONS))+list(expand('41 44*5 11*2 14*3 44*3 41*3 11*3 44*6 11*8 10*2 00*6 44*4 00*5 55*5 22'))
def rewards(condition,events,death=False,timeout=False):
    if condition not in 'ABC' or len(condition)!=1:raise ValueError(condition)
    common=-.009+4*len(events)-10*death-1*timeout
    z=dict.fromkeys(ROLES,common)
    for ev in events:
        assert ev['helper']!=ev['rider']
        if condition=='B':
            for r in ROLES:z[r]+=1
        if condition=='C':z[ev['helper']]+=2
    return z
class LiftTracker:
    def __init__(self):
        self.used=set();self.events=[];self.press=None;self.trip=None
        self.t=0;self.ops=0;self.rides=0;self.releases=0
        self.active=set();self.arrivals=set();self.safe=dict.fromkeys(ROLES,0)
    def observe(self,v):
        self.t+=1
        if not all(v[r]['alive'] for r in ROLES):
            self.trip=None;self.press=None;return
        y=v['lift']
        down={j for j in (20,22) if v['b'+str(j)]==1}
        self.ops+=len(down-self.active);self.active=down
        for r in ROLES:
            a=v[r]
            ok=a['support'] and abs(a['vy'])<=30 and 928<=a['x']<=1072 and 312<=a['y']<=322
            self.safe[r]=self.safe[r]+1 if ok else 0
            if self.safe[r]>=3:self.arrivals.add(r)
        owners=[(r,v[r]['button']) for r in ROLES if v[r]['button'] in down]
        if len(down)>1 or len(owners)>1:
            self.trip=None;self.press=None;return
        if not down:self.press=None
        if owners and y<=420 and not self.trip and self.press is None:
            self.press=(*owners[0],self.t)
        if self.press and owners and owners[0]!=self.press[:2]:self.press=None
        if not self.trip and self.press and owners and y>=490:
            h,b,t=self.press
            r=W if h==F else F
            if v[r]['ride'] and r not in self.arrivals and (30,r) not in self.used:
                self.trip=dict(helper=h,rider=r,button=b,press=t,board=self.t,release=None,top=None)
                self.rides+=1
        trip=self.trip
        if not trip:return
        r=trip['rider'];a=v[r]
        if not trip['release']:
            if not a['ride'] or (owners and owners[0]!=(trip['helper'],trip['button'])):
                self.trip=None;return
            if not down:trip['release']=self.t;self.releases+=1
        elif not trip['top']:
            if down or not a['ride'] or self.t-trip['release']>180:
                self.trip=None;return
            if y<405:trip['top']=self.t
        elif self.t-trip['top']>160 or a['y']>370:
            self.trip=None
        elif self.safe[r]>=3 and not a['ride']:
            self.used.add((30,r));self.events.append(dict(**trip,land=self.t))
            self.trip=None
class LocalLift:
    def __init__(self,s,n,condition='A',horizon=144):
        self.condition=condition
        ep=start(s,'origin',1,n)
        e=ep.e
        e.max_steps=e._episode_step_limit=1200
        for pair in PREFIX:
            _,_,term,to,h=e.step(tuple(map(int,pair)))
            assert not term and not to
        self.init_frames=e.episode_physics_frames
        z=e.page.evaluate('()=>__fwEnv.trace.at(-1)')
        assert z['lift']==400 and z['b22']==z['b20']==0
        assert all(z[r]['alive'] and z[r]['support'] and not z[r]['button'] and not z[r]['ride'] and 240<z[r]['x']<280 and 440<z[r]['y']<450 for r in ROLES)
        self.e=e
        e.steps=e.episode_physics_frames=0;e.episode_physics_seconds=0.
        e.max_steps=e._episode_step_limit=horizon
        e.rewards.reset(h['snapshot'])
        self.xy=pos(h['snapshot'])
        self.obs=self.encode(e._observations(h['snapshot']),z,(-1,-1))
        self.tracker=LiftTracker()
        self.ended=False
    def encode(self,obs,v,act):
        for i,r in enumerate(ROLES):
            obs[r][-1]=max(0,1-self.e.steps/1200)
            obs[r]=np.append(obs[r],[v[r]['support'],bool(v[r]['keys']&4),*[act[i]==j for j in range(6)]]).astype('f')
            assert len(obs[r])==116
        return obs
    def step(self,act):
        if self.ended:raise RuntimeError('reset required')
        obs,_,term,to,h=self.e.step(act)
        self.xy=pos(h['snapshot'])
        self.frames=self.e.page.evaluate('()=>__fwEnv.trace')
        t=self.tracker;before=len(t.events)
        for v in self.frames:t.observe(v)
        new=t.events[before:]
        self.obs=self.encode(obs,self.frames[-1],act)
        death=bool(term and not h['success'])
        complete=len(t.events)==2
        timeout=bool(to and not complete and not term)
        self.ended=term or to or complete
        return self.obs,rewards(self.condition,new,death,timeout),self.ended,dict(new=new,death=death,timeout=timeout,complete=complete)

