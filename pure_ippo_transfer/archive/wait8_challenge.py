"""Wait8 preregistered counterfactual probes. Never added to PPO or used for model selection."""
from wait8_test import *
N=30
BASE_SEED=203026
SETS=('early','late','interrupt','partner')
def control(s,kind,m):
    # No curriculum cutoff here. Even after release, observe what happened to W.
    v,tk=(1,10) if kind=='early' else (0,2)
    for i in range(3):
        try:
            ep=S2aEpisode(s,1.5,v,m,ticks=tk)
            assert ep.tracker.trip is None and ep.tracker.board_time is None
            return ep
        except Timeout:
            if i==2:raise
            s.close();s.open()
@torch.no_grad()
def diagnose():
    lock=read(D/'locked.json')
    q=restore_3(lock['checkpoint'])
    sel=read(D/'selection/chosen.json')['label']
    alt='w7u3' if sel.startswith('w6') else 'w6u5'
    base,src=get8(alt)
    other=migrate(base)
    assert not any(check_backbone(base,other).values())
    mixed=pair(q,other)
    before=digest(q),digest(other)
    assert before[0]==lock['weights']
    out=D/'challenge'
    out.mkdir(exist_ok=True)
    cases={}
    with long_session() as s:
        assert s.b.version==read(DT/'effective_config.json')['chrome']
        for kind in SETS:
            path=out/kind
            if (path/'result.json').exists():
                old=read(path/'result.json')
                assert old['sha']==lock['sha'] and old['source']==sha('wait8_challenge.py')
                cases[kind]=old['cases'];continue
            path.mkdir()
            a=Log(path/'steps.csv')
            e=Log(path/'episodes.csv')
            model=mixed if kind=='partner' else q
            batch=[]
            with frozen(model):
                for i in range(N):
                    m=BASE_SEED+i;seed(m)
                    ep=control(s,kind,m)
                    exposure=0;grounded=0;before_off=None;first=None;stopped=0;last_mid=None
                    while True:
                        obs=observe8(ep)
                        info=stats(model,obs)
                        req=model.act(obs)[0]
                        # External control only. Remove W's input on decisions 1-4, keep physics and F intact.
                        pause=kind=='interrupt' and ep.e.steps<4
                        act=(req[0],0 if pause else req[1])
                        before_ride=int(supported(ep.lastz))
                        if ep.e.steps==0:first=info['fp0']+info['fp2']
                        if pause and ep.tracker.off_tick is None:exposure+=1
                        z,r,end=take8(ep,act,i+1,info)
                        if before_off is None and ep.tracker.off_tick is not None:before_off=before_ride
                        if pause:
                            for f in ep.frames:
                                stationary=abs(f[W]['vx'])<=1
                                stopped+=int(stationary)
                                grounded+=int(stationary and abs(f[W]['vy'])<1 and f[W]['support'])
                            last_mid=ep.lastz[W]['vx']
                        a.add(dict(seed=m,requested_w=int(req[1]),intervention=int(pause),supported_before=before_ride,**z))
                        if end:break
                    g=ep.result()
                    row=dict(seed=m,kind=kind,policy_partner=alt if kind=='partner' else 'self',step1_hold_prob=first,
                        supported_before_release_decision=before_off,interrupt_exposure=exposure,
                        no_horiz_ticks=stopped,stationary_support_ticks=grounded,pause_end_vx=last_mid,
                        **{k:g[k] for k in ['steps','first_supported','first_off','after_wait','early','wait_ok','ride','board','top','safe','skill','death','timeout']})
                    e.add(row);batch.append(row)
            a.file.close();e.file.close()
            save(path/'result.json',dict(source=sha('wait8_challenge.py'),sha=lock['sha'],weights=digest(model),cases=batch))
            cases[kind]=batch
            print(kind,'success/wait',sum(r['skill'] for r in batch),sum(r['wait_ok'] for r in batch),flush=True)
    assert before==(digest(q),digest(other))
    tbl=Log(out/'paired.csv')
    comparisons={}
    for a,b in [('early','late'),('late','interrupt'),('late','partner')]:
        c=Counter()
        for v,w in zip(cases[a],cases[b]):
            assert v['seed']==w['seed']
            x,y=v['first_off'],w['first_off']
            t,u=v['first_supported'],w['first_supported']
            c['n']+=1
            if x is not None and y is not None:
                c['both_released']+=1
                c['same' if x==y else 'later' if y>x else 'earlier']+=1
                if t is not None and u is not None and u>t:
                    c['actually_later']+=1;c['adjusted_later']+=int(y>x)
            if b=='interrupt':
                c['release_by_first_decision']+=int(y is not None and y<=8)
                c['stationary']+=int(w['stationary_support_ticks']>=3)
            tbl.add(dict(a=a,b=b,seed=v['seed'],off_a=x,off_b=y,support_a=t,support_b=u,wait_a=v['wait_ok'],wait_b=w['wait_ok'],skill_a=v['skill'],skill_b=w['skill']))
        comparisons[a+'-'+b]=dict(c)
    tbl.file.close()
    save(out/'summary.json',dict(pairs=comparisons,alternative=src,unchanged=True,n=4*N,
        timings='Early prefix (1,10) vs late (0,2), no training cut. Interrupt removes Watergirl input on decisions 1-4 only, with real inertia. Partner uses another full frozen Pure IPPO W.'))
    print(comparisons,flush=True)
if __name__=='__main__':diagnose()
