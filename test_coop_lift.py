from coop_lift import *
import ast, unittest
class Checks(unittest.TestCase):
    def test_owner(self):
        for h,r in [(F,W),(W,F)]:
            e=[dict(helper=h,rider=r)]
            a,b,c=[allocate(k,dict(reward=3.),e)[0] for k in 'ABC']
            self.assertEqual((a[h],b[h],b[r],c[h],c[r]),(3,4,4,5,3))
            self.assertEqual(sum(b.values()),sum(c.values()))
    def test_replay(self):
        for case,count in [('normal',1),('blocked22',0),('hold22',0),('blocked20',1),('delayed22',0),('solo_jump',0)]:
            t=Progress()
            for y in rows(RUN/'controls'/(case+'_physical.csv')):
                t.observe(dict(fireboy=ast.literal_eval(y['fire']),watergirl=ast.literal_eval(y['water']),b20=int(y['b20']),b22=int(y['b22']),lift=float(y['lift'])))
            self.assertEqual(sum(target(v) for v in t.events),count)
            self.assertEqual(t.best['assist'],count*4.)
            self.assertLessEqual(sum(t.best.values()),14.21)
    def test_press(self):
        from verify_adaptive_lift import frame
        t=Progress()
        t.best["approach"]=.45 # synthetic rider already at x=1180
        for _ in range(50):
            for y in (400,496):t.observe(frame(22,y))
            t.observe(frame())
        self.assertAlmostEqual(sum(t.best.values())-.45,1.75)
        self.assertFalse(t.events)
        for c in 'ABC':
            self.assertEqual(allocate(c,{'time':-.005},[])[0][F],-.005)
            self.assertLess(allocate(c,{'death':-12,'time':-.005},[])[0][F],-12)
    def test_bank(self):
        from coop_preflight import BankV2
        a=BankV2()
        def b(x,y=861):a.observe(dict(alive=True,support=y==861,x=x,y=y,vy=0))
        b(560);b(650,780);b(734);b(752);b(755)
        self.assertFalse(a.hit);b(759);self.assertTrue(a.hit)
        a=BankV2()
        for _ in range(4):b(765)
        self.assertFalse(a.hit)
if __name__=='__main__':
    if 'live' in sys.argv:
        with long_session() as s:
            for m in ['original','approach','closer']:
                for i in range(3 if m=='original' else 6):
                    ep=OneWay(s,i,mode=m)
                    print(m,i,ep.xy,ep.tracker.t)
                    assert not ep.tracker.events and not ep.tracker.ops22
                    if m=='original':
                        from verify_adaptive_lift import AFTER
                        for pair in AFTER:
                            re,end,z=ep.transition(pair)
                            if end:break
                        print(ep.row());assert ep.row()['success']==1
    else:unittest.main()

