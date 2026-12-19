"""Four physical resets and a shared one-way objective. No PPO updates here."""
from backward_assist import *
# From the previous complete local spawn. Initialisation only, with both buttons off at t=0.
SETTLE=[(0,0)]*4
LOWER=[(2,0)]+[(0,0)]*13
START={1:LOWER+[(0,5)]*4+[(0,0)]*4,2:LOWER,3:SETTLE,4:[]}
CAP=dict(descent=.5,board=1.,rise=4.,top=1.,exit=1.,land=6.)
def supported(v):
    return v[W]['ride'] and v[W]['support']
class Track(LiftTracker):
    def __init__(self):
        super().__init__()
        self.alt=AssistV2()
        self.best=dict.fromkeys(CAP,0.)
        self.start=None
        self.hold=self.wait=self.ride=self.owned=self.falls=self.overlap=0
        self.first=self.mounted=self.released=self.top_at=self.contact_at=None
        self.laston=False
    def give(self,k,x):
        self.best[k]=max(self.best[k],CAP[k]*clip(x))
    def observe(self,v):
        super().observe(v)
        self.alt.observe(v)
        if not all(v[r]['alive'] for r in ROLES):return
        f,w,y=v[F],v[W],v['lift']
        on=v['b22']==1
        touch=on and f['button']==22
        if self.start is not None:
            dt=self.t-self.start
            self.falls+=int(self.laston and not on)
            self.hold+=int(touch)
            self.wait+=int(touch and not supported(v))
            self.overlap+=int(touch and supported(v))
            self.ride+=int(supported(v))
            if touch and self.first is None:self.first=dt
            if supported(v) and self.contact_at is None:self.contact_at=dt
        self.laston=on
        if touch and self.press and self.press[:2]==(F,22):
            self.give('descent',(y-400)/96)
        tr=self.trip
        if tr and target(tr):
            if supported(v):
                self.give('board',1)
                if self.start is not None and self.mounted is None:self.mounted=self.t-self.start
                if tr['release']:
                    self.give('rise',(496-y)/96)
                    if self.released is None:self.released=self.t-self.start
            if tr['top']:
                if self.top_at is None:self.top_at=self.t-self.start
                self.give('top',1)
                if w['y']<=355:self.give('exit',(1168-w['x'])/96)
        if any(target(ev) for ev in self.events):self.give('land',1)
    def begin(self):
        assert not self.events and not self.alt.events and not self.arrivals
        self.start=self.t
        self.was_board=bool(self.trip)
        self.was_held=self.laston
        if self.was_held:self.best['descent']=CAP['descent']
        if self.was_board:self.best['board']=CAP['board']
class Lesson(OneWay):
    def __init__(self,s,stage,n=None):
        s.env.action_repeat=8
        super().__init__(s,n,'A','closer')
        self.stage=stage
        self.tracker=t=Track()
        e=self.e
        z=e.page.evaluate('()=>__fwEnv.trace.at(-1)')
        for pair,g in itertools.groupby(START[stage]):
            ticks=8*len(list(g))
            e._release()
            for group,a in zip(KEYS,pair):
                for k in ACTION_KEYS[a]:e.page.keyboard.down(group[k])
            x=e.page.evaluate('n=>__fwEnv.advance(n)',ticks)
            assert x['physics_frames']==ticks and not x['ending']
            frames=e.page.evaluate('()=>__fwEnv.trace')
            assert len(frames)==ticks
            for v in frames:t.observe(v)
            z=frames[-1]
            e._last_live=x['snapshot']
        e._release()
        assert all(z[r]['alive'] and z[r]['support'] for r in ROLES),z
        assert not z['b20'] and bool(z['b22'])==(stage<=2)
        assert bool(t.trip)==supported(z)==(stage==1)
        if stage<=2:assert z[F]['button']==22 and z['lift']>=490 and t.press[:2]==(F,22)
        else:assert not t.ops and not z[F]['button'] and abs(z['lift']-400)<.01
        t.begin();self.init_frames+=t.start
        e.steps=e.episode_physics_frames=0;e.episode_physics_seconds=0.
        e.max_steps=e._episode_step_limit=64
        e.rewards.reset(e._last_live)
        self.xy=pos(e._last_live)
        self.obs=self.encode(e._observations(e._last_live),z,(-1,-1))
        self.lastz=z
    def play(self,a):
        t=self.tracker
        before=t.best.copy()
        _,_,end,inf=LocalLift.step(self,a)
        self.lastz=self.frames[-1]
        self.success=any(target(ev) for ev in t.events)
        self.death=int(inf['death'])
        self.timeout=int(inf['timeout'] and not self.success)
        self.ended=end or self.success
        parts={k:t.best[k]-before[k] for k in CAP}
        parts.update(cost=-.005,death_cost=-12*self.death,timeout_cost=-1*self.timeout)
        re={r:sum(parts.values()) for r in ROLES}
        return re,self.ended,parts
    def result(self):
        t=self.tracker
        v2=int(bool(t.alt.events))
        return dict(stage=self.stage,steps=self.e.steps,frames=t.t-t.start,init=self.init_frames,pre_held=int(t.was_held),pre_board=int(t.was_board),operated=int(t.first is not None and not t.was_held),hold=t.hold,wait=t.wait,overlap=t.overlap,off=t.falls,ride=int(t.ride>0),ride_frames=t.ride,board=int(t.mounted is not None and not t.was_board),released=int(t.released is not None),top=int(t.top_at is not None),safe=int(W in t.arrivals),first=t.first,ride_tick=t.contact_at,release_tick=t.released,top_tick=t.top_at,skill=int(self.success),mechanical=v2,strict_assist=int(self.stage==4 and self.success),v2_assist=int(self.stage==4 and v2),death=self.death,timeout=self.timeout,strict_trace=str(t.events),v2_trace=str(t.alt.events))
def lesson(s,k,n=None):
    for i in range(3):
        try:return Lesson(s,k,n)
        except Timeout:
            if i==2:raise
            print('reset retry',k,n,i)
            s.close();s.open()

