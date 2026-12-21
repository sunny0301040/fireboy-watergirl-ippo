"""Paired native mechanics: control runs only, NOT training/evaluation data.
Run the full local physics despite early releases, since otherwise a cut would
artificially make waiting look necessary. The same Watergirl inputs in both trials.
"""
from wait5_train import *
P7=Path('experiments/pure_ippo_from_scratch/20261220_wait7_s2035')
@torch.no_grad()
def trial(s,v,ticks,run,delay,logs):
    ep=S2aEpisode(s,1.5,v,186026,ticks=ticks) # no training early-cut
    w=ep.lastz[W]
    base=dict(variant=v,prefix_ticks=ticks,move_steps=run,delay=delay)
    assert not ep.tracker.trip and not supported(ep.lastz) and ep.lastz['b22'] and not ep.tracker.events
    row=dict(**base,x=w['x'],y=w['y'],vx=w['vx'],vy=w['vy'])
    high=0;longest=current=0;last_board=0;released_live=False
    for j in range(27):
        # First h decisions stay; leave via same action. Fixed route for physics controls only.
        a=(4 if j==delay else 0,2 if j<run else 0 if j<16 else 4 if j==16 else 1 if j<21 else 0)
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
    P7.mkdir()
    folder=P7/'physics'
    folder.mkdir()
    plan=[(0,t) for t in [11,10,9,7,6,5,4,3,2,1]]+[(1,t) for t in (10,9,7,6,5,4,3,2)]+[(2,4)]
    save(folder/'plan.json',dict(candidates=plan,delay=[0,1,2],move_steps=2,frames_per_action=8,
        purpose='Mechanics only, no update. Matched W controls, F release onset varied. No in-game rule edits, no training cutoff. Reject invalid reset or credited ride at entry.',
        source=sha('wait7_probe.py')))
    log=Log(folder/'frames.csv');tab=Log(folder/'paired.csv')
    with long_session() as s:
        for v,t in plan:
            for h in (0,1,2):
                try:row=trial(s,v,t,2,h,log)
                except AssertionError as ex:
                    print('invalid',v,t,h,str(ex)[:130],flush=True)
                    break
                tab.add(row)
        log.file.close();tab.file.close()
        save(folder/'manifest.json',dict(chrome=s.b.version,rows=len(rows(folder/'paired.csv')),frames=sha(folder/'frames.csv'),pairs=sha(folder/'paired.csv')))
if __name__=='__main__':probe()
