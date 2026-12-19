"""Second pretraining arm. Replace only the descent term."""
import coop_train as tr
import coop_lift as env

class Continuous(env.Progress):
    descent_owner = None
    def give(self,k,v):
        if k!='lower':
            super().give(k,v)

    def observe(self,v):
        super().observe(v)
        if not self.press or self.press[:2]!=(env.F,22) or v['b22']!=1:
            self.descent_owner=None
            return
        if self.descent_owner!=self.press:
            self.descent_owner=self.press
            self.start_y=v['lift']
        if v[env.F]['button']==22:
            super().give('lower',1.5*env.clip((v['lift']-self.start_y)/96))

def install():
    assert env.Progress is Continuous.__base__
    env.Progress=Continuous
    tr.VER='shared_lift_oneway_v2'
    tr.PROTOCOL=tr.RUN/'second.json'
    base=tr.code
    tr.code=lambda:{**base(),'coop_duration.py':tr.sha('coop_duration.py')}

def verify():
    import ast
    from verify_adaptive_lift import frame
    for cls in [env.Progress,Continuous]:
        t=cls()
        for _ in range(10):
            for y in [400,416,432]:t.observe(frame(22,y))
            t.observe(frame(0,432))
            t.observe(frame(22,496))
            t.observe(frame())
        assert t.best['lower']==(.5 if cls==Continuous else 1.5)
        for y in range(400,497):t.observe(frame(22,y))
        assert t.best['lower']==1.5
    for p in sorted((tr.RUN/'controls').glob('*_physical.csv')):
        a,b=env.Progress(),Continuous()
        for y in tr.rows(p):
            v=dict(fireboy=ast.literal_eval(y['fire']),watergirl=ast.literal_eval(y['water']),b20=int(y['b20']),b22=int(y['b22']),lift=float(y['lift']))
            for t in [a,b]:t.observe(v)
        print(p.name,a.best['lower'],b.best['lower'],len(b.events))
        assert a.events==b.events and all(a.best[k]==b.best[k] for k in a.best if k!='lower')
        if p.name=='normal_physical.csv':assert b.best['lower']>1.3 and len(b.events)==2

if __name__=='__main__':
    import sys
    if sys.argv[1]=='verify':verify()
    else:
        if sys.argv[1]=='warm2':
            x=tr.read(tr.PROTOCOL)
            assert tr.read(tr.RUN/'warm1/training_summary.json')['complete']['success']==0
            x.update(init=None,reason='22/320 reached lift y>=490, 9 rides, zero attributed boards. Those 9 averaged 8.44 button activations and 1.4975 of 1.5 descent credit. Test credit only for a single valid press displacement.',reward=x['reward'].replace('v1','v2').replace('peak descent with holder','max single uninterrupted press displacement / 96 with holder'))
            tr.save(tr.RUN/'second.json',x)
        install()
        tr.train(sys.argv[1])

