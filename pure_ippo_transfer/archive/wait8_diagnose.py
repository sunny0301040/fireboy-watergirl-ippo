"""Post-hoc diagnostics only. No changes to frozen metrics or model selection."""
from wait8_analysis import *
def rows_for(path,label,k,pol):
    a=data(path/'actions.csv')
    e=data(path/'episodes.csv')
    episodes=defaultdict(list)
    for r in a:episodes[r['seed']].append(r)
    for r in e:
        g=episodes[r['seed']]
        assert len(g)==int(r['steps'])
        first_off=int(r['first_off']) if r['first_off'] else None
        rel_step=(first_off-1)//8 if first_off else None
        before=int(g[rel_step]['ride_before']) if rel_step is not None else None
        lost=next((i for i,v in enumerate(g) if int(v['early_exit'])),None)
        react=next((i for i,v in enumerate(g) if i and int(v['b22']) and not int(g[i-1]['b22'])),None)
        # Strictly before top, recorded in native ticks. Detect same decision only, no claim of sub-frame ordering.
        yield dict(run=label,stage=k,policy=pol,seed=r['seed'],variant=r['variant'],steps=len(g),skill=int(r['skill']),safe=int(r['safe']),
            wait_ok=int(r['wait_ok']),early=int(r['early']),first_supported=r['first_supported'],first_off=r['first_off'],
            decision_start=rel_step*8 if first_off else None,saw_ride_at_release_step=before,
            first_reactivation_step=react+1 if react is not None else None,
            lost_step=lost+1 if lost is not None else None,
            same_step=int(lost is not None and lost==react),
            reversal=int(lost is not None and lost+1<len(g) and float(g[lost]['lift_vy'])<0 and float(g[lost+1]['lift_vy'])>0))
def diagnose():
    a=[]
    for name,d in [('pre',T/'validation/u000'),('post',T/'validation'/('u%03d'%read(D/'locked.json')['checkpoint'])),('test',D/'test/selected')]:
        for k in (1,1.1,1.2,1.25,1.5,2):
            for pol in (['sample','max','random'] if name=='test' else ['sample','max']):
                a.extend(rows_for(d/f's{k}'/pol,name,k,pol))
    emit(D/'analysis/timing_diagnostics.csv',a)
    sample=defaultdict(dict)
    for v in a:
        if v['run']=='test' and v['policy']=='sample':sample[v['seed']][v['stage']]=v
    pairs=[]
    for seed,x in sample.items():
        off=[x[k]['first_off'] for k in [1.1,1.2,1.25,1.5,2]]
        pairs.append(dict(seed=seed,same=int(all(off) and len(set(off))==1),**{str(k)+'_'+f:r[f] for k,r in x.items() for f in ('first_off','first_supported','wait_ok','skill')}))
    emit(D/'analysis/paired_release.csv',pairs)
    print('exactly same release short/medium/S2b/S2a/S2',sum(r['same'] for r in pairs),len(pairs))
    for name in ('pre','post','test'):
        for pol in ('sample','max'):
            r=[v for v in a if v['run']==name and v['policy']==pol and v['stage']==1]
            b=[v for v in r if not v['skill']]
            print(name,pol,'S1 n, failed, reactivation==loss, both and reversed, reactivation==loss in successes',
                len(r),len(b),sum(v['same_step'] for v in b),sum(v['same_step']*v['reversal'] for v in b),sum(v['same_step']*v['skill'] for v in r))
            r=[v for v in a if v['run']==name and v['policy']==pol and v['stage']==1.25]
            print('S2b wait / with observed ride / skill',sum(v['wait_ok'] for v in r),sum(v['saw_ride_at_release_step'] or 0 for v in r if v['wait_ok']),sum(v['skill'] for v in r))
if __name__=='__main__':diagnose()
