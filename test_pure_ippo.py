import unittest
from pure_ippo_env import *
from firewater_env import ACTION_KEYS
from ippo_core import IndependentPPO,PPOConfig,Rollout,compute_gae
import numpy as np,torch
def cases():
    for label,n in [('idle',96),('cycle',96),('edge',96),('advance_die',27),('single_die',40),('both',30),('fast',1),('single_wait',96)]:
        task=Reward({F:96,W:96});seq=[]
        for i in range(1,n+1):
            success=label=='both' and i==30
            hits=set(ROLES) if success else {F} if label.startswith('single') and i>=30 else set()
            xs={r:96 for r in ROLES}
            if label in ('cycle','edge') and (label=='edge' or i%2):xs={F:816,W:560}
            if label=='advance_die' or label.startswith('single'):xs={F:890,W:610}
            for r in hits:xs[r]=LEFT[r]+180
            seq.append(sum(task.score(xs,hits,n!=96 and not success and i==n,n==96 and i==n).values()))
        yield label,(sum(seq),sum(v*.999**i for i,v in enumerate(seq)))
class PureTests(unittest.TestCase):
    def test_rewards(self):
        z=dict(cases())
        for i in [0,1]:
            self.assertGreater(z['both'][i],0)
            for k,v in z.items():
                if k!='both':self.assertLess(v[i],0)
            self.assertAlmostEqual(z['cycle'][i],z['edge'][i])
            self.assertLess(z['single_die'][i],z['single_wait'][i])
        self.assertLess(7.6-10*.999**95,0)
    def test_no_repeat(self):
        a={F:1200,W:1200};t=Reward(a)
        t.score(a,set(ROLES),False,False)
        self.assertAlmostEqual(sum(t.score(a,set(ROLES),False,False).values()),-.009)
    def test_actions(self):self.assertEqual(ACTION_KEYS,((),(0,),(1,),(2,),(0,2),(1,2)))
    def test_contact(self):
        q=Route(W)
        def frame(x,y,g=True):q.observe(dict(x=x,y=y,vx=200,vy=0,ground=g,alive=True))
        frame(555,861);frame(650,758);frame(765,861,False)
        self.assertFalse(q.hit)
        frame(770,861);frame(774,861)
        self.assertFalse(q.hit)
        frame(778,861)
        self.assertTrue(q.hit)
    def test_bad(self):
        q=Route(F)
        for x,y in [(815,861),(900,870),(1010,861),(1012,861),(1014,861)]:
            q.observe(dict(x=x,y=y,vx=150,vy=0,ground=True,alive=True))
        self.assertFalse(q.hit)
    def test_gae(self):
        a,_=compute_gae([1,1],[0,0],[3,3],[True,False],[False,True],.999,.95)
        np.testing.assert_allclose(a,[1,3.997])
    def test_pair(self):
        torch.manual_seed(2026);torch.set_num_threads(1)
        from features import ObservationEncoder
        names=ObservationEncoder(json.loads(Path('parsed_level/level_map.json').read_text(encoding='utf-8-sig'))).names
        q=IndependentPPO(len(names),names)
        self.assertEqual(len({id(m) for r in ROLES for m in (q.models[r].actor,q.models[r].critic,q.optimizers[r])}),6)
        b={r:Rollout(2,len(names)) for r in ROLES}
        self.assertFalse(np.shares_memory(b[F].rewards,b[W].rewards))
        self.assertTrue(all(not v.state for v in q.optimizers.values()))
if __name__=='__main__':
    print(dict(cases()))
    unittest.main()

