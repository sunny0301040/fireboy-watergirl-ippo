"""Track a stable, living right-bank arrival separately from v1 air clearance."""
from coop_preflight import *
class ArrivalV2(BankV2):
    def __init__(self,left_confirmed=False):
        super().__init__();self.left=int(left_confirmed)
def review():
    old=rows(OUT/'test/u20/slowW_sample/episodes.csv')
    raw=rows(RUN/'bank_frames.csv')
    live=rows(RUN/'bank_v2.csv');out=[]
    for ep,rec in zip(old,live):
        assert ep['seed']==rec['seed'] and ep['steps']==rec['steps']
        assert ep['wbank']=='1' and ep['wsupport']=='1' and float(ep['wx0'])<576
        z=ArrivalV2(True)
        frames=[r for r in raw if r['seed']==ep['seed']]
        assert len(frames)==int(rec['frames'])
        first=None;best=0
        for i,row in enumerate(frames):
            b=dict(x=float(row['x']),y=float(row['y']),vy=float(row['vy']),support=row['support']=='True',alive=row['alive']=='True')
            z.observe(b)
            if z.hit and first is None:first=i+1
            best=max(best,z.stable)
        out.append(dict(seed=rec['seed'],left_confirmed=ep['wbank'],strict=rec['strict'],arrival=z.hit,first_arrival_frame=first,stable_frames=best,water_alive_at_end=rec['water_alive']))
    assert len(out)==30
    csvout(RUN/'arrival_v2.csv',out)
    print('v1 / arrival / alive',*[total(out,k) for k in ['strict','arrival','water_alive_at_end']])
    for left,dead,expected in [(True,False,1),(False,False,0),(True,True,0)]:
        z=ArrivalV2(left)
        for x,y in [(620,800),(732,860),(752,861),(756,861),(760,861)]:
            z.observe(dict(x=x,y=y,vy=0,support=y>=860,alive=not (dead and x==732)))
            if x<760:assert not z.hit
        assert z.hit==expected
if __name__=='__main__':review()

