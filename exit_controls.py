"""Held-out event controls and physical reachability only. Never imported by training."""
from exit_env import *
from verify_adaptive_lift import AFTER
def check(s,k,j,trial,variant='normal'):
    ep=begin_exit(s,k,j,90526+trial)
    t=ep.tracker;z=ep.lastz
    print('reset',k,j,ep.xy,z['lift'],t.start,flush=True)
    if k==0:assert not t.trip and not t.alt.events and not t.events
    a=0 if variant=='hold' else 1
    # Separate, newly timed controls with a variable dwell after boarding.
    route=[(2,0)]+[(0,0)]*13+[(0,5)]*4+[(0,0)]*(6+j+trial)+[(a,0)]*4+[(0,0)]*14+[(0,4)]*4+[(0,0)]*8
    if variant=='block':route=[(0,w) for f,w in route]
    if k==0:route=[(0,4)]*4+[(0,0)]*13 if variant=='normal' else [(0,0)]*32
    log=Log(Z/'controls'/f's{k}_v{j}_{trial}_{variant}.csv')
    c=Counter()
    for act in route:
        re,end,parts=ep.play(act)
        assert re[F]==re[W]
        c.update(parts)
        for v in ep.frames:log.add(dict(step=ep.e.steps,**v))
        if end:break
    r=ep.result()
    if k==0:assert not any(c[key] for key in ('descent','board','rise','top')) and not r['strict_assist'] and not r['v2_assist']
    print('case',k,j,trial,variant,r['skill'],r['safe'],r['strict_assist'],r['v2_assist'],c['land'])
    return dict(trial=trial,control=variant,fx0=z[F]['x'],fv0=z[F]['vx'],wx0=z[W]['x'],wv0=z[W]['vx'],wy0=z[W]['y'],lift0=z['lift'],**r,**{'reward_'+x:v for x,v in c.items()})
if __name__=='__main__':
    assert sha('backward_assist.py')==read(Z/'git_initial.json')['assist']
    (Z/'controls').mkdir()
    out=[]
    with long_session() as s:
        for k in [0,4,1,2,3]:
            for j in range(3):
                for trial in [0,1]:
                    out.append(check(s,k,j,trial))
                if k in [0,4]:out.append(check(s,k,j,2,'hold'))
                if k==4:out.append(check(s,k,j,3,'block'))
    csvout(Z/'controls.csv',out)

