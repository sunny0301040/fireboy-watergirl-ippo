"""Counterfactual physics playback for uncredited training arrivals only.
No model updates, sampling, imitation, or reclassification of PPO outcomes.
"""
from coop_train import *
def replay(s,idx,kind,src):
    ep=new_episode(s,'closer','A',12026)
    d=RUN/'uncredited'
    log=Log(d/f'episode{idx}_{kind}.csv')
    track=LiftTracker()
    for j,z in enumerate(src):
        f,w=int(z['faction']),int(z['waction'])
        if kind=='no_helper':f=0
        if kind=='delay_water':w=int(src[j-8]['waction']) if j>=8 else 0
        _,end,_=ep.transition((f,w))
        if kind=='recorded':
            assert abs(float(z['lift'])-ep.frames[-1]['lift'])<.001
        for v in ep.frames:
            track.observe(v)
            b=v[W]
            log.add(dict(step=j+1,t=track.t,lift=v['lift'],b22=v['b22'],owner=v[F]['button'],ride=int(b['ride']),y=b['y'],x=b['x'],vy=b['vy'],support=b['support'],safe_ticks=track.safe[W],press=str(track.press),trip=str(track.trip)))
        if end:break
    a=dict(episode=idx,case=kind,**ep.row())
    if kind=='recorded':assert a['safe'] and not a['success']
    print(idx,kind,a['operated'],a['ride'],a['board'],a['safe'],a['success'])
    return a
if __name__=='__main__':
    (RUN/'uncredited').mkdir()
    candidates=[int(e['episode']) for e in rows(RUN/'warm2/episodes.csv') if int(e['safe']) and not int(e['success'])]
    with long_session() as s:
        src=rows(RUN/'warm2/steps.csv')
        cases=[replay(s,i,k,[z for z in src if int(z['episode'])==i]) for i in candidates for k in ('recorded','no_helper','delay_water')]
        csvout(RUN/'uncredited/summary.csv',cases)

