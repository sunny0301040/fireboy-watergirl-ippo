"""Post-lock analysis of autonomous, pre-action state samples. No game or optimizer calls."""
from collections import defaultdict,Counter
from statistics import mean
from pathlib import Path
import csv,json,sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
R=[Path('experiments/pure_ippo_from_scratch/20261220_run10_s2038'),Path('experiments/pure_ippo_from_scratch/20261221_run11_s2039_b')][int(sys.argv[1])-10]
A=R/'analysis'
def rows(p):
    with (R/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def put(name,x):
    with (A/(name+'.csv')).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=x[0]);w.writeheader();w.writerows(x)
def split(xs,key):
    d=defaultdict(list)
    for x in xs:d[key(x)].append(x)
    return d
def audit():
    ep=rows('test/episodes.csv');X=split(rows('test/steps.csv'),lambda v:v['episode'])
    groups=split(ep,lambda v:(v['model'],v['policy']))
    T=split(rows('train/steps.csv'),lambda v:v['episode'])
    U=rows('train/updates.csv'); b=rows('test/lift.csv')
    assert len(ep)==62 and len(b)==60
    summary=[];stats=[];rewards=[]
    for k,p in [('f','fireboy'),('w','watergirl')]:
        for m,v in split([r for g in T.values() for r in g],lambda x:x['mode']).items():
            rewards.append(dict(agent=p,mode=m,n=len(v),total=sum(float(y['r'+k]) for y in v),progress=sum(float(y[k+'progress']) for y in v),air_included=sum(float(y.get(k+'air_bonus',0)) for y in v),base=sum(float(y['common']) for y in v),joint_included=sum(float(y['joint']) for y in v)))
        for g in T.values():
            if k+'air_bonus' in g[0]:
                assert all(float(r[k+'air_bonus'])>=0 for r in g)
                assert sum(float(r[k+'air_bonus']) for r in g)<=2.000001
        stats.append(dict(agent=p,updates=len(U),**{key:mean(float(v[p+'_'+key]) for v in U) for key in ('entropy','approx_kl','policy_loss','value_loss','actor_parameter_change','critic_parameter_change')},**{'a'+str(i):mean(float(v[p+'_a'+str(i)]) for v in U) for i in range(6)}))
        L=832 if k=='f' else 576
        for e in ep:
            g=X[e['episode']]
            assert len(g)==int(e['steps']) and all(v['seed']==e['seed'] for v in g)
            edge=[v for v in g if L-80<=float(v[k+'x'])<L+16 and float(v[k+'y'])>700]
            over=[v for v in g if L<=float(v[k+'x'])<L+160 and float(v[k+'y'])<850 and v[k+'support']=='False']
            tail=g[-100:]
            summary.append(dict(agent=p,model=e['model'],policy=e['policy'],seed=e['seed'],dx=float(e[k+'max']),
                near=int(float(e[k+'max'])+96>=L-80),edge_samples=len(edge),held=sum(bool(int(v[k+'keys'])&4) for v in edge),
                release=sum(bool(int(v[k+'keys'])&4) and int(v[k+'a'])<3 for v in edge),
                over=int(bool(over)),mid=int(any(float(v[k+'x'])>=L+80 for v in over)),strict=e[p],bank=e[k+'bank2'],reason=e['reason'],
                tail_x_min=min(float(v[k+'x']) for v in tail),tail_x_max=max(float(v[k+'x']) for v in tail),tail_action_counts=json.dumps(dict(Counter(v[k+'a'] for v in tail))),last_x=g[-1][k+'x'],last_y=g[-1][k+'y']))
    put('per_agent',summary);put('ppo_stats',stats);put('reward_parts',rewards)
    S=[]
    for (role,m,pol),g in split(summary,lambda v:(v['agent'],v['model'],v['policy'])).items():
        S.append(dict(role=role,model=m,policy=pol,n=len(g),**{t:sum(int(v[t]) for v in g) for t in ('near','edge_samples','held','release','over','mid','strict','bank')}))
    put('approach',S)
    fig,axs=plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
    names=list(dict.fromkeys(v['model'] for v in ep))
    for idx,k,L in [(0,'f',832),(1,'w',576)]:
        for nm,col in zip(names,['#596483','#008574']):
            a=groups[nm,'sample'];d=groups[nm,'max'][0]
            assert [v['seed'] for v in a]==[v['seed'] for v in groups[names[0],'sample']]
            axs[0,idx].plot(range(1,len(a)+1),[float(y[k+'max'])+96 for y in a],marker='.',c=col,lw=1,label=nm)
            v=X[d['episode']][:120]
            axs[1,idx].plot([int(z['step']) for z in v],[float(z[k+'x']) for z in v],c=col,lw=2,label=nm)
        for ax in axs[:,idx]:
            ax.axhspan(L,L+160,color='#ffbb57',alpha=.24);ax.set_ylim(0,1260);ax.grid(alpha=.15);ax.legend(loc='lower right')
        axs[0,idx].set_title(('Fireboy','Watergirl')[idx]+' | sampled max x, paired seeds')
        axs[0,idx].set_xlabel('Test pair')
        axs[1,idx].set_title('Greedy policy | first 120 decisions')
        axs[1,idx].set_xlabel('Joint step')
    for ax in axs[:,0]:ax.set_ylabel('Game x (px)')
    fig.suptitle('Original spawn | shaded band = first lethal pool for that agent. Position alone is not a crossing.')
    fig.savefig(A/'test_paths.png',dpi=145)
    print('checked',len(ep),len(T),len(U),len(summary))
if __name__=='__main__':audit()
