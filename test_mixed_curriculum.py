from mixed_eval import *
import unittest
class MixedTests(unittest.TestCase):
    def test_step_deficits(self):
        a=Counter()
        for i in range(500):
            k=plan(a)
            self.assertEqual(sum(a.values())*WEIGHT[k]-10*a[k],max(sum(a.values())*WEIGHT[j]-10*a[j] for j in ST))
            a[k]+={0:16,.5:45,1:64}[k]
        for k in ST:self.assertLess(abs(a[k]-sum(a.values())*WEIGHT[k]/10),64)
    def test_migration(self):
        for label in PROTO_M['candidates']:
            q=make(label)
            for r in ROLES:
                for net in [q.models[r].actor,q.models[r].critic]:
                    self.assertEqual(net[0].weight[:,120:].abs().sum().item(),0)
    def test_partial(self):
        g=rows(M/'native/controls.csv')
        mid=[x for x in g if x['mode']=='repeat' and x['k']=='0.5']
        self.assertEqual(len({x['lift'] for x in mid}),3)
        for x in mid:
            self.assertEqual(int(x['released'])+int(x['strict_assist'])+int(x['v2_assist']),0)
            self.assertAlmostEqual(float(x['pre_rise'])+float(x['paid_rise']),1.35)
            self.assertAlmostEqual(float(x['pre_rise']),1.35*(496-float(x['lift']))/96)
            self.assertTrue(0<float(x['paid_rise'])<1.35)
    def test_reset_credit(self):
        for row in rows(M/'native/controls.csv'):
            self.assertEqual(int(row['skill']),1)
            for key in CAP2:
                self.assertLessEqual(float(row['pre_'+key])*(CAP2[key] if key=='board' else 1)+float(row['paid_'+key]),CAP2[key]+1e-6)
            if float(row['k'])<=1:self.assertEqual(float(row['paid_board'])+float(row['paid_descent']),0)
            if float(row['k'])==0:self.assertEqual(float(row['paid_rise'])+float(row['paid_top']),0)
    def test_rank(self):
        def g(x,y,z):return {str(k):{'sample':{'skill':v,'top':0},'max':{'skill':0}} for k,v in zip(ST,[x,y,z])}
        self.assertGreater(rank(g(4,4,1)),rank(g(9,9,0)))
        self.assertGreater(rank(g(5,5,1)),rank(g(9,0,1)))
    def test_disjoint(self):
        self.assertTrue(INIT+8<VAL and VAL+8<TEST)
        self.assertNotIn(102026,range(TEST,TEST+30))
if __name__=='__main__':unittest.main()


