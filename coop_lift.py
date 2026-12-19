"""Independent one-way lift practice. No model-guided or scripted post-reset actions."""
from adaptive_lift import *
from coop_preflight import RUN
import itertools
VER='shared_lift_oneway_v1'
NAMES=['self_button22','partner_button22','self_ride30','partner_ride30']
H=64
def prefix(e,route):
    # Advance repeated original input in batches. Keep all initialization outside PPO.
    count=0
    try:
        for pair,group in itertools.groupby(route):
            n=sum(8 for _ in group)
            e._release()
            for keys,action in zip(KEYS,pair):
                for idx in ACTION_KEYS[int(action)]:e.page.keyboard.down(keys[idx])
            while n:
                size=min(n,120)
                z=e.page.evaluate('n=>__fwEnv.advance(n)',size)
                assert not z['ending'] and z['physics_frames']==size
                count+=size;n-=size
    finally:e._release()
    return count,z['snapshot'],e.page.evaluate('()=>__fwEnv.trace.at(-1)')
def target(ev):
    return ev['helper']==F and ev['rider']==W and ev['button']==22
def allocate(condition,parts,events):
    assert condition in ['A','B','C']
    base=sum(parts.values())
    bonus=dict.fromkeys(ROLES,0.)
    for ev in events:
        assert ev['helper']!=ev['rider']
        if condition=='B':
            for r in ROLES:bonus[r]+=1.
        if condition=='C':bonus[ev['helper']]+=2.
    return {r:base+bonus[r] for r in ROLES},bonus
def clip(x):return max(0.,min(1.,x))
class Progress(LiftTracker):
    def __init__(self):
        super().__init__()
        self.best=dict(press=0.,lower=0.,approach=0.,board=0.,rise=0.,top=0.,land=0.,assist=0.)
        self.down_frames=self.contact=self.ride_frames=self.wait_frames=self.ops22=0
        self.first_board=self.first_release=self.first_press=self.first_top=None
        self.was=False
    def give(self,k,v):self.best[k]=max(self.best[k],v)
    def observe(self,v):
        super().observe(v)
        if not all(v[r]['alive'] for r in ROLES):return
        f,w,y=v[F],v[W],v['lift']
        on=v['b22']==1
        self.ops22+=int(on and not self.was);self.was=on
        self.down_frames+=int(on)
        self.ride_frames+=int(w['ride'])
        if on and f['button']==22:
            if self.first_press is None:self.first_press=self.t
            self.contact+=1
            self.give('press',.25)
            self.give('lower',1.5*clip((y-400)/96))
            self.wait_frames+=int(not w['ride'])
        self.give('approach',.45*clip((w['x']-1000)/155))
        trip=self.trip
        if trip and target(trip):
            if self.first_board is None:self.first_board=self.t
            self.give('board',2.)
            if trip['release']:
                if self.first_release is None:self.first_release=self.t
                if w['ride']:self.give('rise',2.*clip((496-y)/96))
            if trip['top']:
                if self.first_top is None:self.first_top=self.t
                self.give('top',1.)
        if any(target(ev) for ev in self.events):
            self.give('land',3.);self.give('assist',4.)
class OneWay(LocalLift):
    def __init__(self,s,n=None,condition='A',mode='approach'):
        assert mode in ('approach','original','closer')
        e=start(s,'origin',1,n).e
        self.e=e;self.condition=condition;self.ended=False
        # Both buttons and the unoccupied platform must be in the initial state.
        route=PREFIX.copy()
        if mode!='original':
            route+=list(expand('02 05*2 02*19 00*4'))
            if mode=='closer':route+=list(expand('22*2'))
        self.init_frames,snap,z=prefix(e,route)
        assert abs(z['lift']-400)<.01 and z['b22']==z['b20']==0
        assert all(z[r]['alive'] and z[r]['support'] and not z[r]['button'] and not z[r]['ride'] for r in ROLES)
        assert 240<z[F]['x']<318 and (240<z[W]['x']<280 if mode=='original' else 990<z[W]['x']<1104),z
        self.xy=pos(snap)
        self.tracker=Progress()
        e.steps=e.episode_physics_frames=0;e.episode_physics_seconds=0.
        e.max_steps=e._episode_step_limit=H
        e._last_live=snap;e.rewards.reset(snap)
        self.obs=self.encode(e._observations(snap),z,(-1,-1))
        self.tracker.best['approach']=.45*clip((z[W]['x']-1000)/155)
        self.mode=mode
    def encode(self,obs,v,act):
        out=super().encode(obs,v,act)
        for r,o in [(F,W),(W,F)]:
            out[r]=np.append(out[r],[v[r]['button']==22,v[o]['button']==22,v[r]['ride'],v[o]['ride']]).astype('f')
            assert len(out[r])==120 and np.isfinite(out[r]).all()
        return out
    def transition(self,act):
        t=self.tracker;prev=t.best.copy()
        _,_,end,i=super().step(act)
        hits=[ev for ev in i['new'] if target(ev)]
        success=bool(hits)
        self.ended=bool(end or success)
        p={k:v-prev[k] for k,v in t.best.items()}
        p.update(time=-.005,death=-12.*i['death'],timeout=-1.*(i['timeout'] and not success))
        re,bonus=allocate(self.condition,p,hits)
        self.last=dict(death=int(i['death']),timeout=int(i['timeout'] and not success),success=int(success),bidirectional=int(i['complete']),full_win=None)
        return re,self.ended,dict(**p,common=sum(p.values()),extraF=bonus[F],extraW=bonus[W],rf=re[F],rw=re[W])
    def row(self):
        t=self.tracker
        return dict(steps=self.e.steps,frames=t.t,init=self.init_frames,ops22=t.ops22,operated=int(t.contact>0),contact=t.contact,wait=t.wait_frames,ride=int(t.ride_frames>0),ride_frames=t.ride_frames,board=int(t.first_board is not None),released=int(t.first_release is not None),top=int(t.first_top is not None),safe=int(W in t.arrivals),press_tick=t.first_press,board_tick=t.first_board,release_tick=t.first_release,top_tick=t.first_top,events=str(t.events),assists=sum(target(ev) for ev in t.events),**self.last)

