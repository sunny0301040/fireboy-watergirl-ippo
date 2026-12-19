"""Do not import in learner. Native positive controls for each distinct physical state."""
from exit_env import *
def extra(k,j):
    leave=[(0,4)]*5+[(0,0)]*8
    up=[(0,0)]*3+[(1,0)]*4+[(0,0)]*15+leave
    if k==0:return leave
    if k==1:return up
    if k==2:return [(0,2)]*j+[(0,5)]*4+[(0,0)]*4+up
    if k==3:return [(2,0)]*2+[(0,0)]*14+[(0,2)]*j+[(0,5)]*4+[(0,0)]*4+up
    return [(2,0)]*2+[(0,0)]*14+[(0,5)]*4+[(0,0)]*4+up
def run(s,k,j,seq,tag):
    ep=begin_exit(s,k,j,90726+j);c=Counter()
    log=Log(Z/'controls'/f'{tag}_s{k}v{j}.csv')
    for a in seq:
        re,end,p=ep.play(a)
        for v in ep.frames:log.add(dict(step=ep.e.steps,**v))
        c.update(p)
        if end:break
    r=ep.result()
    if k==0:assert all(not c[x] for x in ['descent','board','rise','top']) and r['mechanical']==0
    print(tag,k,j,r['skill'],r['v1_physical'],r['mechanical'],r['steps'],r['board'],r['top'],ep.xy[W][0],flush=True)
    return dict(tag=tag,**r)
if __name__=='__main__':
    results=[]
    with long_session() as s:
        for k in [0,4,1,2,3]:
            for j in range(3):
                results.append(run(s,k,j,extra(k,j),'reach'))
    csvout(Z/'reach.csv',results)

