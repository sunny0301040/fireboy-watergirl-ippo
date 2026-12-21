"""Wait5. Same physical resets, observations and release detector as wait4."""
from wait4_train import *
D=M.parent/'20261219_wait5_s2033'
DT=D/'train'
HASH80='d42801e27fe3233634e72991ef85efc20500562f0e79a493323bd8bf983b55de'
def load_source():
    assert sha(wt.REFINE_TRAIN/'checkpoints/u080.pt')==HASH80
    q=restore_refine(80)
    assert len({id(m) for r in ROLES for m in (q.models[r].actor,q.models[r].critic,q.optimizers[r])})==6
    assert all(q.optimizers[r].state for r in ROLES)
    q.cfg=PPO_W
    return q

def charge(cut,timeout,death):
    return -1. if cut and not timeout and not death else 0.

class Wait5Episode(CutEpisode):
    def play(self,a):
        assert not getattr(self,'ended',False)
        r,end,p=super().play(a)
        extra=p['failed_wait_cost']=charge(p['cut'],self.timeout,self.death)
        if p['cut']:assert end and self.ended
        r={role:v+extra for role,v in r.items()}
        assert r[F]==r[W] and np.isclose(r[F],sum(p.values())-p['cut'])
        return r,end,p

def start5(s,k,j,n=None):
    for i in range(3):
        try:return Wait5Episode(s,k,j,n)
        except Timeout:
            if i==2:raise
            print('timeout before first decision',k,j,n,flush=True)
            s.close();s.open()
