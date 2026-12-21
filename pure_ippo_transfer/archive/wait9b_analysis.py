"""Recompute Wait9 metrics from raw CSV data. Read-only with respect to models."""
from wait8_analysis import data,read,emit,sha,plt,mean,Counter,defaultdict,Path,math
D=Path('experiments/pure_ippo_from_scratch/20261220_wait9_s2037_b')
T=D/'train'
A=D/'analysis'
E=D/'test'
def ssum(g,k):return sum(int(r[k]) for r in g)
def stats9(g):
    return dict(n=len(g),**{k:ssum(g,k) for k in 'steps held1 held2 ground_launch jump_action board launch_board wait_ok early top safe skill timeout death strict_assist v2_assist'.split()},
        contact=sum(bool(e['first_supported']) for e in g),seen_wait=sum(int(e['wait_ok']) and e['seen_at_release']=='1' for e in g),
        p_jump=mean(float(e['p_jump']) for e in g),first_off_mean=mean([int(r['first_off']) for r in g if r['first_off']] or [0]))
def strata(g,keys):
    groups=defaultdict(list)
    for row in g:groups[tuple(row[k] for k in keys)].append(row)
    return [dict(zip(keys,k),**stats9(v)) for k,v in groups.items()]
def training():
    cfg=read(D/'protocol.json');summary=read(T/'training_summary.json');u=summary['updates']
    lock=read(D/'locked.json');assert lock['last']==u
    steps=data(T/'steps.csv');eps=data(T/'episodes.csv');upd=data(T/'updates.csv')
    assert len(steps)==u*256==ssum(eps,'steps')+summary['partial_steps']
    initial=Path(cfg['aborted_dir'])
    billed=len(steps)+len(data(initial/'train/steps.csv'))
    assert billed==len(steps)+256<=2048
    assert all(int(r['joint_step'])==i for i,r in enumerate(steps,1))
    parts='descent board rise top exit land cost death_cost timeout_cost exit_penalty wait_penalty failed_wait_cost'.split()
    for r in steps:
        assert float(r['rf'])==float(r['rw']) and abs(float(r['rf'])-sum(float(r[k]) for k in parts))<1e-5
    for t in upd:
        for r in ('fireboy','watergirl'):
            for mod in ('actor','critic'):assert float(t[r+'_'+mod+'_parameter_change'])>0
    assert len(upd)==u
    checks=[]
    for i in range(u+1):
        p=T/'checkpoints'/('u%03d.pt'%i);meta=read(p.with_suffix('.json'))
        assert sha(p)==meta['sha256'] and meta['base_identical']
        checks.append(dict(update=i,sha256=meta['sha256'],**meta['norms']))
    assert checks[lock['checkpoint']]['sha256']==lock['sha']
    out=[]
    for k in ('0','0.5','1','1.1','1.2','2'):
        a=[r for r in steps if r['stage']==k]
        value=dict(stage=k,steps=len(a),**{f'reward_{p}':round(sum(float(x[p]) for x in a),6) for p in parts})
        out.append(value)
    openings=[]
    for i in range(1,u+1):
        g=[r for r in steps if int(r['update'])==i and r['stage']=='2' and r['step']=='1']
        if g:openings.append(dict(update=i,n=len(g),hold_p=mean(float(r['fp0'])+float(r['fp2']) for r in g),
                jump_p=mean(sum(float(r['wp'+str(a)]) for a in (3,4,5)) for r in g),
                **{k:mean(float(r[k]) for r in g) for k in [p+str(i) for p in ('fp','wp') for i in range(6)]}))
    A.mkdir(exist_ok=True)
    for name,tab in [('training',strata(eps,['stage'])),('by_variant',strata([r for r in eps if r['stage']=='2'],['variant'])),('checkpoints',checks),('credits',out),('openings',openings)]:
        emit(A/(name+'.csv'),tab)
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for k,t in [('hold_p','F hold proxy'),('jump_p','W all jumps')]:
        axes[0,0].plot([r['update'] for r in openings],[100*r[k] for r in openings],'o-',label=t)
    axes[0,0].set_title('S2 first action probability (%)')
    for k in ('ground_launch','board','wait_ok','skill'):
        axes[0,1].plot(range(1,u+1),[100*int(r['s2_'+k])/max(1,int(r['s2_n'])) for r in upd],'o-',label=k)
    axes[0,1].set_title('S2 completed episodes (%)')
    for role in ('fireboy','watergirl'):
        for ax,key in zip(axes[1],('entropy','approx_kl')):
            ax.plot(range(1,u+1),[float(r[role+'_'+key]) for r in upd],'o-',label=role)
            ax.set_title(key)
    for ax in axes.flat:
        ax.grid(alpha=.2);ax.legend(fontsize=8);ax.set_xlabel('Update')
    fig.savefig(A/'training_curves.png',dpi=145)
    print('Step and model audit OK',len(steps),billed,len(eps),summary['partial_steps'])
def tests():
    audit=read(E/'audit.json')
    assert audit['unchanged'] and read(D/'locked.json')==audit['locked']
    plan=read(E/'plan.json')
    eps=data(E/'episodes.csv')
    st=data(E/'actions.csv');frames=data(E/'frames.csv')
    assert len(eps)==audit['episodes'] and len(st)==ssum(eps,'steps')
    assert all(float(r['rf'])==float(r['rw']) for r in st)
    summary=strata(eps,['experiment','stage','model','policy'])
    pairs=[];timing=[]
    cases=defaultdict(list)
    for item in frames:cases[int(item['case_id'])].append(item)
    for e in eps:
        i=int(e['case_id'])
        if i in cases:
            g=cases[i]
            assert len(g)==int(e['frames'])
            assert all(int(r['t'])==j for j,r in enumerate(g,1))
            b=next((r['t'] for r in g if r['mounted']=='1'),'')
            off=next((r['t'] for r in g if r['b22']=='0'),'')
            assert b==e['first_supported'] and off==e['first_off'],(i,b,off)
            if e['stage']=='2' and e['skill']=='1':
                assert e['ground_launch']=='1' and e['board']=='1' and e['safe']=='1'
                assert any(int(r['wa'])>=3 and float(r['wvy']) < -50 for r in g)
                assert int(b)<int(e['top_tick'])<int(e['stable_tick'])
        assert e['strict_assist']==e['v2_assist']=='0'
    def subset(label,k,model,pol='sample'):
        return {r['seed']:r for r in eps if r['experiment']==label and r['stage']==k and r['model']==model and r['policy']==pol}
    for k in ('0','0.5','1','1.1','1.2','2'):
        curr=subset('primary',k,'wait9')
        for name in (['wait8','temp_only'] if k=='2' else ['wait8']):
            ref=subset('primary',k,name)
            assert ref.keys()==curr.keys()
            for key in ('skill','ground_launch','wait_ok','held2','board','early'):
                vals=Counter((ref[i][key],curr[i][key]) for i in ref)
                pairs.append(dict(stage=k,reference=name,metric=key,n=len(ref),both=vals['1','1'],gained=vals['0','1'],lost=vals['1','0'],neither=vals['0','0']))
    for l,h in [('early','late'),('1.1','1.2')]:
        if l=='early':
            a=subset('arrival','1.5',l);b=subset('arrival','1.5',h)
        else:
            a=subset('primary',l,'wait9');b=subset('primary',h,'wait9')
        for seed in sorted(a.keys()&b.keys()):
            x,y=a[seed],b[seed]
            bo,co=x['first_off'],y['first_off'];p,q=x['first_supported'],y['first_supported']
            delta=int(co)-int(bo) if bo and co else None
            later=bool(p and q and int(q)>int(p))
            timing.append(dict(comparison=l+'-'+h,seed=seed,contact_a=p,contact_b=q,off_a=bo,off_b=co,off_delta=delta,later=int(later),same=int(delta==0),delayed_release=int(later and delta is not None and delta>0),both_skill=int(x['skill'])*int(y['skill'])))
    g=[e for e in eps if e['experiment']=='primary' and e['stage']=='2' and e['policy']=='sample']
    emit(A/'evaluation.csv',summary)
    emit(A/'s2_variants.csv',strata(g,['model','variant']))
    emit(A/'paired.csv',pairs)
    if timing:emit(A/'timing.csv',timing)
    print('test audited',len(eps),len(st),len(frames))
    for c in sorted({r['comparison'] for r in timing}):
        v=[r for r in timing if r['comparison']==c]
        print(c,len(v),{k:ssum(v,k) for k in ('later','same','delayed_release','both_skill')})
    fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    colors=['#8998ac','#db8a33','#007e71']
    for j,label in enumerate(['wait8','temp_only','wait9']):
        r=next(v for v in summary if v['stage']=='2' and v['experiment']=='primary' and v['model']==label and v['policy']=='sample')
        vals=[r[k] for k in ('ground_launch','held2','contact','board','wait_ok','skill')]
        bars=axs[0].bar([i+.255*(j-1) for i in range(6)],vals,.24,label=['Wait8','Temperature only','Wait9'][j],color=colors[j])
        axs[0].bar_label(bars,fontsize=8,padding=2)
    axs[0].set_xticks(range(6),['Launch','Held x2','Contact','Board','Wait','Finish'])
    axs[0].set_title('Ground start / sampled policy (n = %d each)'%r['n'])
    axs[0].set_ylabel('Episode count')
    for j,label in enumerate(['wait8','wait9']):
        vals=[]
        for k in ('0','0.5','1','1.1','1.2'):
            v=subset('primary',k,label)
            vals.append(100*ssum(v.values(),'skill')/len(v) if v else 0)
        bars=axs[1].bar([i+.35*(j-.5) for i in range(5)],vals,.33,label=['Wait8','Wait9'][j],color=colors[2*j])
        axs[1].bar_label(bars,fmt='%.0f',fontsize=9,padding=2)
    axs[1].set_xticks(range(5),['S0','S0.5','S1','Short','Medium'])
    axs[1].set_title('Retention / paired sampled policy')
    axs[1].set_ylabel('Local completion (%)')
    for ax in axs:
        ax.set_ylim(0,max(1,ax.get_ylim()[1])*1.16);ax.legend(loc='upper center',ncols=3,fontsize=8,frameon=False)
        ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
    fig.savefig(A/'outcomes.png',dpi=145)
if __name__=='__main__':
    import sys
    if 'test' in sys.argv:tests()
    else:training()
