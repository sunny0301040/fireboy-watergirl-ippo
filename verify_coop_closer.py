"""Physics-only checks on the training reset. Never imported in training."""
from coop_train import *
from verify_adaptive_lift import AFTER
import coop_duration
def probe(s,d,tag,seq):
    ep=new_episode(s,'closer','A',12026)
    actions=Log(d/(tag+'.csv'))
    for step,act in enumerate(seq,1):
        z,re,end=record(ep,act,1)
        actions.add(z)
        if end:break
    row=ep.row()
    print(tag,row,flush=True)
    return dict(case=tag,**row)

def main():
    d=RUN/'closer_physics';d.mkdir()
    with long_session() as s:
        cases=[]
        for n in (4,3,5):
            seq=[(2,0)]+[(0,0)]*13+[(0,5)]*n+AFTER[26:]
            e=probe(s,d,'normal'+str(n),seq)
            cases.append(e)
            if e['success']:break
        if e['success']:
            for tag,seq2 in [('no_helper',[(0,w) for f,w in seq]),('hold',[(2 if i==0 else 0,w) for i,(f,w) in enumerate(seq)]),('delay_water',[(a,b) for (a,_),(_,b) in zip(seq,[(0,0)]*8+seq)])]:
                cases.append(probe(s,d,tag,seq2))
        csvout(d/'summary.csv',cases)
        coop_duration.install()
        for label,n in [('u30',12029),('u05',12026)]:
            q=load_local(RUN/f'warm2/checkpoints/{label}.pt')
            traj=[v for v in rows(RUN/f'warm2/validation/{label}/sample/actions.csv') if int(v['seed'])==n]
            stream=Log(d/f'{label}_seed{n}_physics.csv')
            seed(n)
            ep=new_episode(s,'closer','A',n)
            t=LiftTracker()
            with torch.no_grad(),frozen(q):
                for i,row in enumerate(traj):
                    a=q.act(ep.obs)[0]
                    assert tuple(a)==(int(row['faction']),int(row['waction']))
                    _,done,_=ep.transition(a)
                    assert abs(ep.frames[-1]['lift']-float(row['lift']))<.001
                    for v in ep.frames:
                        t.observe(v)
                        stream.add(dict(t=t.t,step=i+1,b22=v['b22'],owner=v[F]['button'],lift=v['lift'],ride=int(v[W]['ride']),press=str(t.press),trip=str(t.trip),fx=v[F]['x'],wx=v[W]['x'],wy=v[W]['y']))
                    if done:break
            print('frozen physical detail',ep.row())
if __name__=='__main__':main()

