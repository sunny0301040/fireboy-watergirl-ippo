"""Paired native mechanics: control runs only, NOT training/evaluation data.
Run the full local physics despite early releases, since otherwise a cut would
artificially make waiting look necessary. The same Watergirl inputs in both trials.
"""
from wait5_train import *
P6=Path('experiments/pure_ippo_from_scratch/20261220_wait6_s2034')
@torch.no_grad()
def trial(s,v,ticks,run,delay,logs):
    ep=S2aEpisode(s,1.5,v,174026,ticks=ticks) # no training early-cut
    w=ep.lastz[W]
    base=dict(variant=v,prefix_ticks=ticks,move_steps=run,delay=delay)
    assert not supported(ep.lastz) and ep.lastz['b22'] and not ep.tracker.events
    row=dict(**base,x=w['x'],y=w['y'],vx=w['vx'],vy=w['vy'])
    high=0;longest=current=0;last_board=0;released_live=False
    for j in range(27):
        # First h decisions stay; leave via same action. Fixed route for physics controls only.
        a=(4 if j==delay else 0,2 if j<run else 0 if j<15 else 4 if j==15 else 1 if j<20 else 0)
        r,end,p=ep.play(a)
        for z in ep.frames:
            tick=last_board+1;last_board=tick
            on=bool(supported(z))
            if on and z['lift']<=405:high=1
            current=current+1 if on else 0
            longest=max(longest,current)
            if ep.tracker.off_tick==tick:released_live=on
            logs.add(dict(**base,decision=j+1,tick=tick,fa=a[0],wa=a[1],b22=z['b22'],lift=z['lift'],x=z[W]['x'],y=z[W]['y'],ride=int(z[W]['ride']),supported=int(on)))
        if end or ep.tracker.arrived:break
    g=ep.result()
    row.update(**{k:g[k] for k in ('first_off','first_supported','overlap','ride_frames','board','early','wait_ok','top','safe','skill','death')},
               supported_on_release=int(released_live),max_continuous=longest,physical_top=high)
    print(v,ticks,run,delay,'off board wait top safe skill',*[row[k] for k in ('first_off','first_supported','wait_ok','physical_top','safe','skill')],flush=True)
    return row
def probe():
    assert (D/'locked.json').exists()
    P6.mkdir(exist_ok=True)
    folder=P6/'physics'
    folder.mkdir()
    plan=[(0,8),(0,7),(0,6),(0,5),(0,4),(0,3),(1,8),(1,7),(1,6),(1,5),(1,4),(2,7)]
    save(folder/'plan.json',dict(candidates=plan,paired='Identical W actions. F leaves immediately or after 1/2 decisions. No early cut. Compare real supported ascent, safety and strict skill separately.',
        prefer='Not initially riding, strict wait under 1-step delay, physical arrival requires delay. If no separating candidates, label as timing practice only, do not claim causal cooperation.',
        timing='Each decision 8 native frames. Control-only. No PPO or training labels.',script=sha('wait6_probe.py')))
    log=Log(folder/'frames.csv');tab=Log(folder/'paired.csv')
    with long_session() as s:
        for v,t in plan:
            for h in (0,1,2):
                row=trial(s,v,t,1,h,log)
                tab.add(row)
        for v,t in [(0,7),(0,6),(0,5),(1,7),(1,6),(2,7)]:
            for h in (0,1):
                tab.add(trial(s,v,t,2,h,log))
        for v,t in [(0,7),(0,6),(1,7)]:
            for h in (0,1):
                tab.add(trial(s,v,t,0,h,log))
        log.file.close();tab.file.close()
        save(folder/'manifest.json',dict(chrome=s.b.version,rows=len(rows(folder/'paired.csv')),frames=sha(folder/'frames.csv'),pairs=sha(folder/'paired.csv')))
if __name__=='__main__':probe()
