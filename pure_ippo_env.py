"""獨立的 forest_01 過池計分。原始環境只負責物理及觀察。"""
import csv,json,hashlib,random,sys
from pathlib import Path
from statistics import mean
from collections import Counter
from features import ROLES
from workflow_utils import game_environment,save_json_new as save

ROOT=Path('experiments/pure_ippo_from_scratch/20261216_v1_s2026')
AUD=ROOT/'audit'
BASE='9b0c4391e3b44b35df799595ff468c33a672f237'
REWARD='shared_pure_ippo_curriculum_v1'
LIMIT={'origin':96,'pool':32,'early':64,'full':1200}
PHASES={'origin':[(0,0)],'pool':[(170,116),(171,118),(172,120)],'early':[(112,72)],'full':[(0,0)]}
F,W=ROLES
LEFT={F:832,W:576}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
class Log:
    def __init__(self,p):
        self.file=p.open('x',newline='',encoding='utf-8')
        self.writer=None
    def add(self,row):
        if self.writer is None:
            self.writer=csv.DictWriter(self.file,fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()

def browser(repeat=8):
    return game_environment(max_steps=1200,action_repeat=repeat,headless=True,on_error=print)
def install(e):
    assert e.encoder.names[-1]=='steps_remaining_fraction'
    e.page.evaluate(Path('pure_contacts.js').read_text(encoding='utf8'))
def pos(s):
    return {r:tuple(b[k][axis] for k in ('position','velocity') for axis in 'xy')
            for r in ROLES for b in [s['actors'][r]['body']]}

class Route:
    def __init__(self,r):
        self.left=LEFT[r]
        self.limit=1104 if r==F else 816
        self.bank=self.armed=self.over=self.hit=False
        self.stable=0
        self.jump=None
        self.goo=self.high=self.air=False
        self.left_ground=0
        self.prev=None
    def observe(self,v):
        if not v['alive']:
            self.stable=0
            self.armed=self.over=False
            return
        x,y,vy=v['x'],v['y'],v['vy']
        l=self.left
        floor=v['ground'] and 856<=y<=865 and abs(vy)<=30
        if not self.hit:
            if floor and l-128<=x<=l-16:
                self.bank=self.armed=True
                self.over=False
            if self.prev and l-128<=self.prev['x']<=l+16 and 850<=self.prev['y']<=865 and self.prev['vy']>=-30 and vy<-300:
                self.jump=(self.prev['x'],self.prev['vx'])
            if not l-128<=x<=self.limit or not 740<=y<=872 or (l<=x<=l+160 and (y>=850 or (v['ground'] and not 756<=y<=761))):
                self.armed=self.over=False
            if l<=x<=l+160 and self.armed:self.over=True
            self.stable=self.stable+1 if self.over and floor and l+176<=x<=self.limit else 0
            self.hit=self.stable>=3
        self.prev=v
        # Second level is traversed right to left.
        upper=v['ground'] and abs(y-668.5)<5 and abs(vy)<=30
        if upper and 928<x<1100:self.high=True
        if self.high and 768<=x<=928 and 530<y<656:self.air=True
        if y>680 or y<500:self.high=self.air=False
        self.left_ground=self.left_ground+1 if self.air and upper and 500<x<760 else 0
        self.goo|=self.left_ground>=3

class Reward:
    def __init__(self,xs):
        self.best={r:self.p(r,xs[r]) for r in ROLES}
        self.done=set()
    @staticmethod
    def p(r,x):
        l=LEFT[r]
        clip=lambda z:min(1.,max(0.,z))
        return .8*clip((x-96)/(l-112))+clip((x-l+16)/192)
    def score(self,xs,hits,dead,timeout,win=False):
        added=hits-self.done
        out={'time':-.009,'death':-10.*dead,'timeout':-9.*timeout,'win':20.*win,
             'joint':8.*(len(hits)==2 and len(self.done)<2)}
        for r in ROLES:
            inc=max(0.,self.p(r,xs[r])-self.best[r])
            self.best[r]+=inc
            out[r+'_move']=inc
            out[r+'_land']=4.*(r in added)
        self.done.update(hits)
        return out

class Episode:
    def __init__(self,e,mode,index,phase=0,seed=None):
        self.e=e
        self.mode=mode
        self.routes={r:Route(r) for r in ROLES}
        e.max_steps=LIMIT[mode]
        self.obs,h=e.reset(seed=seed)
        s=h['snapshot']
        f,w=PHASES[mode][phase]
        if f:
            try:
                e.page.keyboard.down('ArrowRight')
                a=e.page.evaluate('n=>__fwEnv.advance(n)',f-w)
                e.page.keyboard.down('d')
                b=e.page.evaluate('n=>__fwEnv.advance(n)',w)
            finally:e._release()
            assert not a['ending'] and not b['ending'] and a['physics_frames']+b['physics_frames']==f
            s=e._last_live=b['snapshot']
            e.rewards.reset(s)
            self.obs=e._observations(s)
            trace=e.page.evaluate('()=>__fwEnv.trace.slice(-8)')
            for r,x0 in zip(ROLES,(547,365)):
                for v in trace:self.routes[r].observe(v[r])
                v=trace[-1][r]
                assert v['alive'] and v['ground'] and abs(v['vy'])<1 and not self.routes[r].hit
                if mode=='pool':assert self.routes[r].armed and LEFT[r]-48<v['x']<LEFT[r]
                else:assert abs(v['x']-x0)<2
        self.xy=pos(s)
        self.start=self.xy.copy()
        self.reward=Reward({r:self.xy[r][0] for r in ROLES})
        assert e.steps==e.episode_physics_frames==0 and e.observation_space.contains(self.obs)
        self.row=dict(episode=index,mode=mode,phase=phase,init_frames=f,seed=seed,steps=0,frames=0,total=0.,discounted=0.,
            fireboy=0,watergirl=0,both=0,death=0,timeout=0,win=0,contacts=0,operations=0,assists=0,reason='')
        self.used=set()
        self.holder=None
        self.rider=None
        self.trigger=None
        self.active=set()
        for k in 'fw':
            self.row.update({k+n:0 for n in ['bank','max','goo','reach','ceiling']})
            self.row.update({k+n:None for n in ['jump_x','jump_vx','land_step']})
    def mechanism(self,v):
        a=self.row
        for r,other in ((F,W),(W,F)):
            key=v[r]['button']
            a['contacts']+=int(bool(key or v[r]['ride']))
            if key and v['b'+str(key)]==1:
                if (r,key) not in self.active:a['operations']+=1
                self.active.add((r,key))
                if v[other]['ride'] and v['lift']>490:
                    self.holder=r;self.rider=other;self.trigger=key
            else:self.active.difference_update({(r,20),(r,22)})
        if self.rider:
            rider=v[self.rider]
            if not rider['alive'] or not v[self.holder]['alive']:self.rider=None
            elif rider['ride'] and v['lift']<405:self.trigger=-abs(self.trigger)
            elif not rider['ride']:
                if self.trigger<0 and rider['ground'] and 928<=rider['x']<=1072 and 312<=rider['y']<=322:
                    self.used.add((30,self.rider))
                    a['assists']=len(self.used)
                elif self.trigger>0 or rider['y']>355:self.rider=None
    def step(self,acts):
        e=self.e
        obs,_,term,to,h=e.step(acts)
        frames=e.page.evaluate('()=>__fwEnv.trace')
        assert len(frames)==h['physics_frames']
        a=self.row
        a['steps']+=1;a['frames']+=len(frames)
        xy=pos(h['snapshot'])
        dead=term and not h['success']
        hits=set()
        for v in frames:
            self.mechanism(v)
            for r,k in zip(ROLES,'fw'):
                m=v[r]
                route=self.routes[r]
                if m['alive']:
                    a[k+'max']=max(a[k+'max'],m['x']-self.start[r][0])
                    a[k+'reach']|=int(m['x']>=LEFT[r]-80)
                    a[k+'ceiling']+=int(m['ground'] and 756<=m['y']<=761)
                route.observe(m)
        for r,k in zip(ROLES,'fw'):
            q=self.routes[r]
            if q.hit:
                hits.add(r)
                if not a[r]:a[k+'land_step']=a['steps']
                a[r]=1
            a[k+'bank']=int(q.bank)
            a[k+'goo']=int(q.goo)
            if q.jump:a[k+'jump_x'],a[k+'jump_vx']=q.jump
        goal=len(hits)==2 and self.mode!='full' and not term
        end=goal or term or to
        a.update(both=int(len(hits)==2),win=int(bool(h['success'])),death=int(dead),timeout=int(to and not goal))
        parts=self.reward.score({r:xy[r][0] for r in ROLES},hits,dead,a['timeout'],a['win'])
        score=sum(parts.values())
        a['total']+=score;a['discounted']+=score*.999**(a['steps']-1)
        if end:
            deaths=[r for r,b in h['snapshot']['actors'].items() if b['is_dead'] or not b['alive']]
            a['reason']='dead_'+'_'.join(deaths) if dead else 'both' if goal else 'win' if a['win'] else 'timeout'
        self.xy=xy;self.obs=obs
        # Consistent time input across all training and evaluation limits.
        for o in obs.values():o[-1]=max(0,1-e.steps/1200)
        detail=dict(frames=len(frames),reward=score,reason=a['reason'],**parts)
        return score,end,detail

