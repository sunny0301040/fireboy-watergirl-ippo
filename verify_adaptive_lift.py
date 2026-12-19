"""Physics controls only. No trainer or model weights."""
from adaptive_lift import *
import unittest
AFTER=list(expand('02 05*2 02*4 22*3 02*13 05*3 00*5 10*4 00*14 04*4 00*6'))
EXTRA=list(expand('01*3 00*4 20*4 50*2 20*18 50*4 00*4 50*4 00*3 02*3 00*15 40*4 00*6'))
def frame(key=0,lift=400,ride=False,goal=False):
    a=dict(x=324,y=444,vy=0,alive=True,support=True,ride=False,button=key)
    b=dict(a,button=0,ride=ride,x=1000 if goal else 1180,y=317 if goal else lift-48)
    return {F:a,W:b,'lift':lift,'b20':int(key==20),'b22':int(key==22)}
class Checks(unittest.TestCase):
    def test_reward(self):
        for r in ROLES:
            ev=[dict(helper=r,rider=W if r==F else F)]
            a,b,c=[rewards(k,ev) for k in 'ABC']
            for j in ROLES:
                self.assertAlmostEqual(b[j]-a[j],1)
                self.assertAlmostEqual(c[j]-a[j],2*(r==j))
            self.assertAlmostEqual(sum(b.values()),sum(c.values()))
    def test_none(self):
        self.assertEqual(rewards('A',[]),rewards('B',[]))
        self.assertEqual(rewards('A',[]),rewards('C',[]))
    def test_self(self):
        with self.assertRaises(AssertionError):rewards('B',[dict(helper=F,rider=F)])
    def test_tracker(self):
        seq=[frame(22),frame(22,496,True),frame(0,496,True),frame(0,400,True)]+[frame(goal=True)]*3
        t=LiftTracker()
        for v in seq*2:t.observe(v)
        self.assertEqual(len(t.events),1)
        for idx in range(7):
            t=LiftTracker()
            for i,v in enumerate(seq):
                if i!=idx:t.observe(v)
            self.assertFalse(t.events)
    def test_single(self):
        for v in [frame(22),frame(goal=True),frame(20,496,True)]:
            t=LiftTracker()
            for _ in range(15):t.observe(v)
            self.assertFalse(t.events)
def run(s,name,actions=None,n=12026):
    ep=LocalLift(s,n)
    t=ep.tracker
    rowslog=Log(COOP/(name+'.csv'))
    totalreward=Counter()
    log=Log(COOP/(name+'_physical.csv')) if actions else None
    for j in range(len(actions) if actions else 144):
        a=actions[j] if actions else ep.e.action_space.sample()
        obs,r,end,info=ep.step(a)
        totalreward.update(r)
        if log:
            for v in ep.frames:
                log.add(dict(step=j+1,frame=v['frame'],b20=v['b20'],b22=v['b22'],lift=v['lift'],fire=str(v[F]),water=str(v[W])))
        rowslog.add(dict(step=j+1,fire=a[0],water=a[1],fx=ep.xy[F][0],fy=ep.xy[F][1],wx=ep.xy[W][0],wy=ep.xy[W][1],lift=ep.frames[-1]['lift'],operations=t.ops,assists=len(t.events),**r))
        if end:break
    out=dict(name=name,seed=n,steps=ep.e.steps,frames=t.t,init=ep.init_frames,ops=t.ops,board=t.rides,releases=t.releases,assists=len(t.events),landed=len(t.arrivals),uncredited=len(t.arrivals-{a['rider'] for a in t.events}),complete=int(info['complete']),death=int(info['death']),timeout=int(info['timeout']),events=str(t.events))
    print(out,flush=True)
    return out
def controls(s):
    aa=AFTER+EXTRA
    cases={'normal':aa,
      'blocked22':[(0,w) for f,w in AFTER],
      'hold22':[(0 if i>=28 else f,w) for i,(f,w) in enumerate(AFTER)],
      'blocked20':AFTER+[(f,0) for f,w in EXTRA],
      'delayed22':[(0,w) for f,w in AFTER[:8]]+[(f,w) for (f,_),(_,w) in zip(AFTER,AFTER[8:])],
      'solo_jump':[(0,w) for f,w in AFTER[:20]]+[(0,2)]*3+[(0,5)]*5+[(0,4)]*5+[(0,1)]*12+[(0,0)]*10}
    a=[run(s,k,v) for k,v in cases.items()]
    csvout(COOP/'controls.csv',a)
    assert [r['assists'] for r in a[:4]]==[2,0,0,1],a
def baseline(s):
    a=[run(s,'random'+str(n),None,n) for n in range(12026,12046)]
    csvout(COOP/'random.csv',a)
    save(COOP/'random_summary.json',{k:total(a,k) for k in ['steps','frames','init','ops','board','releases','assists','landed','uncredited','complete','death','timeout']})
if __name__=='__main__':
    if 'unit' in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:
        COOP.mkdir()
        with long_session() as s:
            controls(s)
            baseline(s)

