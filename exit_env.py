"""Independent safe-exit curriculum. Only the reset prefix uses native control inputs."""
from exit_diagnose import *
REWARD2='safe_exit_shared_v2'
LIMIT2={0:32,1:64,2:64,3:64,4:64}
CAP2=dict(descent=.35,board=.8,rise=1.35,top=.4,exit=1.2,land=7.)
def init_path(stage,variant):
    # Tuples specify the two real actions and number of native ticks, before policy control.
    assert variant in [0,1,2]
    lower=[(2,0,8),(0,0,104)]
    aboard=lower+[(0,5,32),(0,0,32)]
    if stage==0:
        return aboard+[(0,0,8),(1,0,32),(0,0,112)]+([] if not variant else [(0,variant,8)])
    if stage==1:return aboard+([] if not variant else [(0,variant,8)])
    if stage==2:
        return lower if not variant else [(2,0,8),(0,1,8*variant),(0,0,104-8*variant)]
    if stage==3:return [(0,0,32)] if not variant else [(0,0,24),(0,1,variant*8),(0,0,32)]
    if stage==4:return [] if not variant else [(0,0,variant*2)]
    raise ValueError(stage)
def proximity(w):
    # Distance to the nearest point of the destination rectangle. Use only new best distances.
    dx=max(0,928-w['x'],w['x']-1072);dy=max(0,312-w['y'],w['y']-322)
    return clip(1-(dx**2+dy**2)**.5/160)
class ExitTrack(Track):
    def __init__(self,k):
        super().__init__()
        self.k=k;self.credits=dict.fromkeys(CAP2,0.)
        self.stable=0;self.arrived=self.left_platform=False
        self.off_tick=self.board_time=self.shelf_tick=None
        self.pre_position=None
    def credit(self,key,v):
        self.credits[key]=max(self.credits[key],CAP2[key]*clip(v))
    def ready(self,z):
        assert self.start is None
        self.begin()
        self.pre_position=z[W]['x']
        self.credit('exit',proximity(z[W]) if self.k==0 else 0.)
        if self.k in (0,1,2):self.credit('descent',1.)
        if self.k in (0,1):self.credit('board',1.)
        if self.k==0:
            self.credit('rise',1.);self.credit('top',1.)
        self.previous=bool(z['b22'])
    def observe(self,v):
        # Never feed the pre-episode arrival or a fictitious button event to either detector.
        if self.k==0 and self.start is None:raise RuntimeError('stage 0 has a separate reset tracker')
        super().observe(v)
        if self.start is None:return
        dt=self.t-self.start
        if not all(v[r]['alive'] for r in ROLES):
            self.stable=0;return
        w=v[W]
        if self.previous and not v['b22'] and self.off_tick is None:self.off_tick=dt
        self.previous=bool(v['b22'])
        if supported(v) and self.board_time is None:self.board_time=dt
        if not w['ride']:self.left_platform=True
        ok=(not w['ride'] and w['ground'] and w['support'] and abs(w['vy'])<=30
            and 928<=w['x']<=1072 and 312<=w['y']<=322)
        self.stable=self.stable+1 if ok else 0
        if self.stable>=3 and not self.arrived:
            self.arrived=True;self.shelf_tick=dt
        if self.k!=0:
            for c in ('descent','board','rise','top'):
                self.credit(c,self.best[c]/CAP[c])
        if self.k==0 or (self.trip and target(self.trip) and self.trip['top']):
            self.credit('exit',proximity(w))
        if self.done():self.credit('land',1.)
    def done(self):
        if self.k==0:return self.left_platform and self.arrived
        return self.arrived and any(target(ev) for ev in self.events)
class ExitEpisode(Lesson):
    def __init__(self,s,k,var,n=None):
        s.env.action_repeat=8
        OneWay.__init__(self,s,n,'A','closer')
        self.stage=k;self.var=var
        self.tracker=t=ExitTrack(k)
        e=self.e;z=e.page.evaluate('()=>__fwEnv.trace.at(-1)')
        history=LiftTracker() if k==0 else t
        for f,w,ticks in init_path(k,var):
            e._release()
            for group,a in zip(KEYS,[f,w]):
                for i in ACTION_KEYS[a]:e.page.keyboard.down(group[i])
            x=e.page.evaluate('n=>__fwEnv.advance(n)',ticks)
            assert not x['ending'] and x['physics_frames']==ticks
            frames=e.page.evaluate('()=>__fwEnv.trace')
            assert len(frames)==ticks
            for v in frames:history.observe(v)
            z=frames[-1];e._last_live=x['snapshot']
        e._release()
        assert all(z[r]['alive'] and z[r]['support'] for r in ROLES) and not z['b20'],z
        assert not history.events and not history.arrivals
        assert bool(z['b22'])==(k in (1,2)) and supported(z)==(k in (0,1)),z
        if k==0:
            assert history.trip and target(history.trip) and history.trip['top'] and z['lift']<405
            assert not z[F]['button'] and not z[W]['button'] and z[W]['x']>1072
            assert abs(z[W]['vy'])<30 and not t.events and t.t==0
        if k==1:assert t.trip and target(t.trip) and not t.trip['release']
        if k in [1,2]:assert z[F]['button']==22 and z['lift']>=490
        if k>=3:assert not t.ops and not z[F]['button'] and abs(z['lift']-400)<.01
        self.init_frames+=history.t
        t.ready(z)
        e.steps=e.episode_physics_frames=0;e.episode_physics_seconds=0.
        e.max_steps=e._episode_step_limit=LIMIT2[k]
        e.rewards.reset(e._last_live)
        self.xy=pos(e._last_live)
        self.obs=self.encode(e._observations(e._last_live),z,(-1,-1))
        self.lastz=z
    def play(self,a):
        t=self.tracker;before=t.credits.copy()
        _,_,end,inf=LocalLift.step(self,a)
        self.lastz=self.frames[-1]
        self.death=int(inf['death'])
        self.success=bool(t.done() and not self.death)
        self.timeout=int(inf['timeout'] and not self.success)
        self.ended=end or self.success
        parts={k:t.credits[k]-before[k] for k in CAP2}
        if self.death:parts['land']=0.
        parts.update(cost=-.008,death_cost=-12*self.death,timeout_cost=-1.*self.timeout)
        return dict.fromkeys(ROLES,sum(parts.values())),self.ended,parts
    def result(self):
        z=super().result();t=self.tracker
        z['safe']=int(t.arrived)
        if self.stage==0:
            z.update(top=0,board=0,operated=0,mechanical=0,released=0,strict_trace='[]',v2_trace='[]')
        board=t.board_time;off=t.off_tick
        z.update(variant=self.var,first_off=off,first_supported=board,stable_tick=t.shelf_tick,
            early=int(off is not None and (board is None or off<board)),
            after_wait=off-board if off is not None and board is not None and off>=board else None,
            wait_ok=int(self.stage==2 and board is not None and off is not None and off>=board and t.released==off),
            v1_physical=int(self.stage>0 and any(target(ev) for ev in t.events)))
        return z
def begin_exit(s,k,j,n=None):
    for i in range(3):
        try:return ExitEpisode(s,k,j,n)
        except Timeout:
            if i==2:raise
            print('reset timeout before first action',k,j,n)
            s.close();s.open()

