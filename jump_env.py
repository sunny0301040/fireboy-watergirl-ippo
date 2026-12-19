from train_pure_ippo import *
from evaluate_pure_ippo import read
from firewater_env import KEYS,ACTION_KEYS
D=Path('experiments/pure_ippo_from_scratch/20261217_jump_s2026')
OLD=ROOT/'pilot2/checkpoints/u40.pt'
HASH='b702ef9dd35399cb26be1fb8a219ff8b02bd20e029f2507e937ba63570b7e1b4'
EXTRA=['support','jump_last_tick']+['previous_'+str(i) for i in range(6)]
JS="""()=>{
 const keys=new Set();
 window.addEventListener('keydown',e=>keys.add(e.code),true);
 window.addEventListener('keyup',e=>keys.delete(e.code),true);
 window.jread=p=>{
 const b=p.body.data,res={support:false,roof:false,keys:0};
 const group=p===__firewaterLiveReader.state.pers1?['ArrowLeft','ArrowRight','ArrowUp']:['KeyA','KeyD','KeyW'];
 group.forEach((k,i)=>{if(keys.has(k))res.keys|=1<<i});
 for(let edge=b.GetContactList();edge;edge=edge.next){
 const c=edge.contact;
 if(!c.IsTouching()||!c.IsEnabled()||c.GetFixtureA().IsSensor()||c.GetFixtureB().IsSensor())continue;
 const a=new box2d.b2WorldManifold();c.GetWorldManifold(a);
 const y=a.normal.y*(c.GetFixtureA().GetBody()===b?1:-1);
 if(y<-.55)res.support=true;
 if(y>.55)res.roof=true;
 }
 return res;
 };
}"""
def setup(e):
    e.page.evaluate(JS)
    src=Path('pure_contacts.js').read_text().replace('return out;','return Object.assign(out,jread(p));')
    e.page.evaluate(src)
def now(e):return e.page.evaluate('()=>[1,2].map(i=>jread(__firewaterLiveReader.state["pers"+i]))')

# Additional resets only. No control once a scored episode begins.
STARTS={'near':(160,110,True),'approach':(148,96,False),'running':(112,72,True),'air':(5,5,True)}
class Jump(Episode):
 def __init__(self,e,m,i,phase=0,n=None):
    custom=m in STARTS
    super().__init__(e,'origin' if custom else m,i,phase,n)
    self.state=now(e)
    if custom:
        f,w,held=STARTS[m]
        self.mode=m
        self.row.update(mode=m,init_frames=f)
        e._episode_step_limit=e.max_steps=32 if m=='near' else 64
        try:
            for j,t in enumerate((f-w,w)):
                for k in ([1,2] if held else [1]):e.page.keyboard.down(KEYS[j][k])
                if t:
                    z=e.page.evaluate('n=>__fwEnv.advance(n)',t)
                    assert not z['ending'] and z['physics_frames']==t
            self.state=now(e)
        finally:e._release()
        s=e._last_live=z['snapshot']
        e.rewards.reset(s)
        self.obs=e._observations(s)
        self.xy=self.start=pos(s)
        self.reward=Reward({r:self.xy[r][0] for r in ROLES})
        for v in e.page.evaluate('()=>__fwEnv.trace.slice(-8)'):
            for r in ROLES:
                assert v[r]['alive'] and v[r]['x']<LEFT[r]
                self.routes[r].observe(v[r])
        assert all(not q.hit for q in self.routes.values())
    self.hold=[bool(a['keys']&4) for a in self.state]
    self.released=[False,False]
    self.expand([-1,-1])
 def expand(self,acts):
    for i,r in enumerate(ROLES):
        self.obs[r][-1]=max(0,1-self.e.steps/1200)
        self.obs[r]=np.append(self.obs[r],[self.state[i]['support'],self.hold[i],*[acts[i]==j for j in range(6)]]).astype('f')
 def mechanism(self,v):
    super().mechanism(v)
    for i,r in enumerate(ROLES):
        a=v[r]
        assert a['keys']==self.masks[i]
        if a.get('vy',0)<-300 and self.prev[i]>=-30:
            self.jumped[i]=True
        self.prev[i]=a.get('vy',0)
        self.last[i]=a
 def step(self,acts):
    self.masks=[sum(1<<k for k in ACTION_KEYS[j]) for j in acts]
    self.prev=[self.xy[r][3] for r in ROLES]
    self.jumped=[False]*2;self.last=[None]*2
    before=[self.routes[r].jump for r in ROLES]
    score,end,t=super().step(acts)
    for i,(r,k) in enumerate(zip(ROLES,'fw')):
        h=bool(self.masks[i]&4)
        release=self.hold[i] and not h
        self.released[i]|=release
        retry=self.released[i] and self.jumped[i] and h
        if retry:self.released[i]=False
        t.update({k+key:int(v) for key,v in dict(ground=self.state[i]['support'],roof=self.state[i]['roof'],held=h,hold_frames=h*t['frames'],release=release,takeoff=self.jumped[i],retry=retry,bank_retry=retry and before[i]!=self.routes[r].jump).items()})
        self.hold[i]=h
    self.state=self.last
    self.expand(acts)
    return score,end,t

def migrate():
    assert sha(OLD)==HASH
    old,c=IndependentPPO.load(OLD)
    cfg=c['run_config']
    assert cfg['pure_rl'] and cfg['sources']==sources() and not any(cfg[v] for v in ['bc','anchor','options']) and old.obs_dim==108
    q=IndependentPPO(116,old.feature_names+EXTRA,CFG)
    with torch.no_grad():
        for r in ROLES:
            for key,v in q.models[r].state_dict().items():
                src=old.models[r].state_dict()[key]
                if v.shape!=src.shape:
                    assert key in ('actor.0.weight','critic.0.weight')
                    v.zero_();v[:,:108].copy_(src)
                else:v.copy_(src)
            assert not q.optimizers[r].state
    return old,q

from contextlib import contextmanager
from playwright.sync_api import TimeoutError as ChromeTimeout
class Session:
 def __init__(self):self.open()
 def open(self):
    self.ctx=browser()
    self.env=self.ctx.__enter__()
    setup(self.env)
 def close(self):self.ctx.__exit__(None,None,None)
 def start(self,*args):
    for i in range(3):
        try:return Jump(self.env,*args)
        except ChromeTimeout:
            print('Reset timeout before first decision',self.env.page.evaluate('()=>__fwEnv.status()'),flush=True)
            if i==2:raise
            self.close();self.open()
@contextmanager
def session():
    s=Session()
    try:yield s
    finally:s.close()

