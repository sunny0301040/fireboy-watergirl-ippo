"""Compute paired comparisons from all original seed/variant combinations."""
from exit_audit import *
def finish():
    verify=read(Z/'test_complete.json')
    assert verify['unchanged'] and verify['weights']==read(Z/'locked.json')['weights']
    data=[analyze(p.parent) for p in sorted((Z/'test').rglob('summary.json'))]
    assert len(data)==21 and sum(r['n'] for r in data)==630
    for v in data:assert v['first_seed']==102026 and v['n']==30
    csvout(AN/'independent.csv',data)
    conditions=[]
    for p in sorted((Z/'test').rglob('episodes.csv')):
        a=rows(p)
        for j in range(3):
            e=[v for v in a if int(v['variant'])==j]
            assert len(e)==10
            conditions.append(dict(path=p.parent.relative_to(Z).as_posix(),variant=j,**summarize(e)))
    csvout(AN/'by_reset.csv',conditions)
    matched=rows(Z/'test/s2/sample/episodes.csv')+rows(Z/'paired/episodes.csv')
    assert len(matched)==90
    joint=[]
    for n in range(102026,102056):
        a=sorted((v for v in matched if int(v['seed'])==n),key=lambda v:int(v['variant']))
        assert [int(v['variant']) for v in a]==[0,1,2]
        b=dict(seed=n,off_same=int(len({v['first_off'] for v in a})==1))
        for j,e in enumerate(a):
            for k in ['first_off','first_supported','early','wait_ok','ride','skill','top','safe','after_wait']:
                b[k+str(j)]=e[k]
        joint.append(b)
    csvout(AN/'wait_pairs.csv',joint)
    groups=[dict(variant=j,**summarize([v for v in matched if int(v['variant'])==j])) for j in range(3)]
    csvout(AN/'wait_by_reset.csv',groups)
    print('equal',total(joint,'off_same'),'of',len(joint))
    for g in groups:print(*[g[k] for k in ['variant','first_off','early','ride','board','released','wait_ok','after_wait','safe']])
    for v in data:print(v['path'],*[v[k] for k in ['operated','ride','released','top','safe','skill','mechanical','early','wait_ok','completion_steps','distinct','wjump','no_jump']])
    # Two different milestones, reported separately from the strict completion metric.
    fig,(a,b)=plt.subplots(1,2,figsize=(11.5,4.7),layout='constrained',gridspec_kw={'width_ratios':[3,2]})
    def metric(l,k,pol):return next(r[k] for r in data if r['stage']==l and r['control']=='normal' and r['policy']==pol)
    for i,(pol,label,color) in enumerate([('random','Random','#788598'),('sample','Sample','#00867f'),('max','Argmax','#db793d')]):
        for ax,fields in [(a,[(0,'skill'),(1,'released'),(1,'top'),(1,'safe'),(1,'skill')]),(b,[(2,'ride'),(3,'operated'),(4,'operated'),(4,'skill')])]:
            bars=ax.bar(np.arange(len(fields))+.25*(i-1),[metric(k,v,pol) for k,v in fields],.23,label=label,color=color)
            ax.bar_label(bars,fontsize=9)
    a.set_xticks(range(5),['S0\nExit','S1\nRelease','S1\nTop','S1\nShelf','S1\nStrict'])
    b.set_xticks(range(4),['S2\nRide','S3\nSwitch','S4\nSwitch','S4\nStrict'])
    for ax in (a,b):
        ax.set_ylim(0,34);ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    b.legend(ncol=3,fontsize=8,frameon=False,loc='upper center')
    fig.suptitle('Frozen U15   /   independent test   •   episodes out of 30',size=15)
    savefig(fig,'test')
if __name__=='__main__':finish()

