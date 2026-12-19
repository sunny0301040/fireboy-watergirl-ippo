from adaptive_browser import *
import verify_adaptive_lift as check
from adaptive_lift import LocalLift
RUN=Path('experiments/pure_ippo_from_scratch/20261217_coop_s2026')
def protect():
    files={str(p):sha(p) for root in ['checkpoints','experiments','demonstrations','reports'] for p in Path(root).rglob('*') if p.is_file() and RUN not in p.parents and p.name!='pure_ippo_autonomous_cooperation.md' and '__pycache__' not in p.parts}
    if (RUN/'before.json').exists():assert read(RUN/'before.json')==files
    else:save(RUN/'before.json',files)
    assert sha(T/'checkpoints/u20.pt')=='c9f51ebc298647d8f952576a3b0342ee16e0130853becc5ecec34aee864fb011'
    print('protected',len(files))
class BankV2:
    """Companion endpoint measure, independent of v1 midair clearance."""
    def __init__(self):
        self.left=self.over=self.stable=self.hit=0
    def observe(self,b):
        if not b['alive']:
            self.stable=self.over=self.left=0;return
        x=b['x']
        support=b['support'] and abs(b['vy'])<=30 and 856<=b['y']<=865
        if support and 448<=x<=560:self.left=1
        if self.left and 576<=x<=736 and b['y']<850:self.over=1
        self.stable=self.stable+1 if self.over and support and 752<=x<=816 else 0
        if self.stable>=3:self.hit=1
def pool(s):
    q=restore('u20')
    old=rows(OUT/'test/u20/slowW_sample/episodes.csv')
    z=Log(RUN/'bank_frames.csv')
    out=Log(RUN/'bank_v2.csv')
    with frozen(q):
        for i in range(30):
            n=62026+i;seed(n)
            ep=start(s,'slowW',i+1,n);b=BankV2()
            b.observe(ep.state[1])
            while True:
                a=q.act(ep.obs)[0];_,end,_=ep.step(a)
                for v in ep.e.page.evaluate('()=>__fwEnv.trace'):
                    w=v[W];b.observe(w)
                    z.add(dict(seed=n,step=ep.row['steps'],frame=v['frame'],strict=ep.row[W],stable=b.stable,hit=b.hit,**w))
                if end:break
            r=ep.row
            out.add(dict(seed=n,old=int(old[i][W]),strict=r[W],right=b.hit,water_alive=int(ep.frames[-1][W]['alive']) if hasattr(ep,'frames') else int(ep.last[1]['alive']),death=r['death'],timeout=r['timeout'],steps=r['steps'],frames=r['frames'],reason=r['reason']))
    print('pool',len(rows(RUN/'bank_v2.csv')),total(rows(RUN/'bank_v2.csv'),'strict'),total(rows(RUN/'bank_v2.csv'),'right'))
if __name__=='__main__':
    protect()
    check.COOP=RUN/'controls';check.COOP.mkdir()
    with long_session() as s:
        check.controls(s)
        ep=LocalLift(s,12026)
        assert not ep.tracker.events and not ep.tracker.used and not ep.tracker.press and not ep.tracker.t
        names=s.env.encoder.names
        assert len(names)==108 and all('device_'+str(i)+'.state' in names for i in (20,22,30))
        print('reset',ep.xy,ep.init_frames,ep.obs[F].shape)
        pool(s)

