"""Optional post-lock evaluation only: remove the exploration temperature on U007, no selection."""
from wait9b_test import *
@torch.no_grad()
def check():
    lock=read(D9/'locked.json')
    assert read(E9/'audit.json')['unchanged'] and sha(pick9(lock['checkpoint']))==lock['sha']
    p=D9/'temperature_ablation'
    p.mkdir()
    q,meta=IndependentPPO.load(pick9(lock['checkpoint']))
    assert meta['run_config']['sources']==source9() and digest(q)==lock['weights']
    bind9(q,1.)
    save(p/'plan.json',dict(lock=lock,temperature=1.,policy='sample',start=TEST9,max_n=30,
        test_only='Exploratory sensitivity. No reselection or tuning. All six logits and learned weights unchanged, unit temperature for all states. Matched S2 seeds.'))
    act=Log(p/'actions.csv');f=Log(p/'frames.csv');e=Log(p/'episodes.csv')
    batch=[]
    with long_session() as s,frozen(q):
        for j in range(0,30,3):
            if time.time()+42>TEST_END+60:break
            for i in range(j,j+3):
                row=case(s,q,'sensitivity','unit_temperature',2,'sample',TEST9+i,i%3,act,f,i+1)
                batch.append(row);e.add(row)
    for L in (act,f,e):L.file.close()
    assert digest(q)==lock['weights']
    result=dict(n=len(batch),unchanged=True,**{k:sum(int(x[k]) for x in batch) for k in ('ground_launch','held2','board','wait_ok','skill','early','safe','death','timeout')})
    save(p/'audit.json',result);print(result,flush=True)
if __name__=='__main__':check()
