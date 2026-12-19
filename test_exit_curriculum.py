from exit_env import *
import unittest,ast
def seq(name):
    return [{F:ast.literal_eval(v[F]),W:ast.literal_eval(v[W]),'lift':float(v['lift']),'b22':int(v['b22']),'b20':int(v['b20'])} for v in rows(Z/'controls'/(name+'.csv'))]
def testtrack(v):
    t=ExitTrack(0)
    t.ready(v)
    return t
class Tests(unittest.TestCase):
    def test_zero(self):
        for j in range(3):
            data=seq(f'reach_s0v{j}')
            t=testtrack(data[0]);a=t.credits.copy()
            for v in data:t.observe(v)
            self.assertTrue(t.done());self.assertEqual(t.credits['land'],7.)
            for key in ('board','top','descent','rise'):self.assertEqual(t.credits[key],a[key])
            self.assertFalse(t.events or t.alt.events)
    def test_idle(self):
        a=seq('s0_v0_2_hold');t=testtrack(a[0]);before=t.credits.copy()
        for v in a:t.observe(v)
        self.assertFalse(t.done())
        self.assertAlmostEqual(sum(t.credits.values())-sum(before.values()),0,places=3)
    def test_stable(self):
        a=seq('reach_s0v0');t=testtrack(a[0])
        for v in a:
            if t.stable==2:break
            t.observe(v)
        self.assertEqual(t.stable,2);self.assertFalse(t.done())
        v[W]['alive']=False;t.observe(v)
        self.assertFalse(t.done())
    def test_repeat(self):
        a=seq('reach_s0v0');t=testtrack(a[0])
        for v in a:t.observe(v)
        x=t.credits.copy()
        for v in a:t.observe(v)
        self.assertEqual(t.credits,x)
    def test_holdout(self):
        for j in range(3):
            for key,n in [(f'reach_s4v{j}',1),(f's4_v{j}_3_block',0),(f's4_v{j}_2_hold',0)]:
                a=seq(key);v1=LiftTracker();v2=AssistV2()
                for v in a:v1.observe(v);v2.observe(v)
                self.assertEqual(len(v1.events),n);self.assertEqual(len(v2.events),n)
    def test_provenance(self):
        cfg=read(Z/'git_initial.json')
        self.assertEqual(sha('adaptive_lift.py'),cfg['strict'])
        self.assertEqual(sha('backward_assist.py'),cfg['assist'])
        self.assertEqual(sum(int(v['skill']) for v in rows(Z/'reach.csv')),15)
if __name__=='__main__':unittest.main()

