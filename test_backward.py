from backward_env import *
import unittest, copy
def trace(tag):return list(stream(NEW/'physics'/(tag+'.csv')))
def result(a):
    t=Track()
    t.begin()
    for v in a:t.observe(v)
    return len(t.events),len(t.alt.events)
class Cases(unittest.TestCase):
    def test_normal(self):
        for tag in ['normal8','normal4','pulse4','pulse8']:self.assertEqual(result(trace(tag)),(1,1))
    def test_controls(self):
        for tag in ['hold','delay','block','169_block','307_block','169_delay','307_delay']:self.assertEqual(result(trace(tag)),(0,0))
    def test_self(self):
        a=trace('normal8')
        for v in a:v[F]['button'],v[W]['button']=0,v[F]['button']
        self.assertEqual(result(a),(0,0))
    def test_death(self):
        a=trace('normal8')
        for v in a[260:]:v[F]['alive']=False
        self.assertEqual(result(a),(0,0))
    def test_incomplete(self):
        self.assertEqual(result(trace('normal8')[:340]),(0,0))
    def test_uncredited(self):
        self.assertEqual(result(trace('169_recorded')),(0,0))
        self.assertEqual(result(trace('307_recorded')),(0,1))
    def test_repeat(self):
        a=trace('normal8')
        self.assertEqual(result(a*2),(1,1))
        t=Track();t.begin()
        for v in trace('hold')*3:t.observe(v)
        self.assertEqual(sum(t.best.values()),1.5)
    def test_no_carry(self):
        a=trace('normal8')
        for v in a[195:]:v[W]['ride']=False
        self.assertEqual(result(a),(0,0))
    def test_interrupt(self):
        a=trace('normal8')
        a[196]['b22']=1
        self.assertEqual(result(a),(0,0))
def live():
    from verify_adaptive_lift import AFTER
    end=[(0,5)]*4+AFTER[26:]
    seq={1:AFTER[30:],2:end,3:[(2,0)]*2+[(0,0)]*13+end,4:LOWER+end}
    cases=[];starts={}
    with long_session() as s:
        for k in range(1,5):
            for j in range(2):
                ep=lesson(s,k,22026+j)
                state=(ep.xy,ep.tracker.start,ep.lastz['lift'],ep.obs[F].tolist(),ep.obs[W].tolist())
                if not j:starts[k]=state
                else:
                    a=starts[k]
                    for r in ROLES:np.testing.assert_allclose(a[0][r],state[0][r],atol=1e-6,rtol=0)
                    assert a[1]==state[1] and abs(a[2]-state[2])<1e-6
                    for h in (3,4):
                        diff=np.abs(np.array(a[h])-state[h])
                        print('max obs difference',float(max(diff)),int(diff.argmax()))
                        assert max(diff)<1e-5
                print('reset',k,ep.xy,ep.tracker.start,ep.lastz['lift'],ep.tracker.best)
                names=s.env.encoder.names+EXTRA+NAMES
                assert len(names)==120 and set(['self.x','self.vy','device_30.vy','device_30.y','device_22.state','support','jump_last_tick']+NAMES)<=set(names)
                acc=Counter()
                for a in seq[k]:
                    re,done,parts=ep.play(a)
                    assert re[F]==re[W]
                    acc.update(parts)
                    if done:break
                row=ep.result()
                print('control',k,row['steps'],row['strict_trace'],acc)
                assert not (k<=2 and acc['descent']) and not (k==1 and acc['board'])
                assert not (k<4 and (row['strict_assist'] or row['v2_assist']))
                cases.append(dict(trial=j,**row,**{"reward_"+name:amount for name,amount in acc.items()}))
    save(NEW/'reset_obs.json',dict(names=names,states=starts))
    csvout(NEW/'resets.csv',cases)
    assert all(v['skill'] for v in cases)
if __name__=='__main__':
    if 'live' in sys.argv:live()
    else:unittest.main()

