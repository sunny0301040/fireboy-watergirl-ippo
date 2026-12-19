"""Aggregate the locked run without learning or choosing any new model."""
from exit_train import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
AN=Z/'analysis'
def nmean(v):
    a=list(v)
    return round(float(np.mean(a)),5) if a else None
def analyze(path):
    a=rows(path/'episodes.csv');x=rows(path/'actions.csv')
    g=read(path/'summary.json')
    assert {k:g[k] for k in summarize(a)}==summarize(a) and len(x)==g['steps']
    assert [int(v['seed']) for v in a]==list(range(g['first_seed'],g['first_seed']+g['n']))
    if g['weights']:assert g['weights']==read(Z/'locked.json')['weights'] or Z/'test' not in path.parents
    assert all(int(v['variant'])==i%3 for i,v in enumerate(a))
    for v in x:
        assert float(v['rf'])==float(v['rw'])
        if g['control']=='normal':assert v['fa']==v['requested_f'] and v['wa']==v['requested_w']
        elif g['control']=='block':assert v['fa']=='0' and v['wa']==v['requested_w']
        else:assert v['fa']==v['requested_f'] and v['wa']==('0' if int(v['step'])<=8 else v['requested_w'])
    seqs=set();timing=[];landing=[];immediate=[];first_jump=[]
    for i,gg in itertools.groupby(x,key=lambda z:z['episode']):
        v=list(gg);e=a[int(i)-1]
        assert len(v)==int(e['steps'])
        assert all(0<=float(e['credit_'+c])<=cap+1e-5 for c,cap in CAP2.items())
        if g['stage']<4:assert e['strict_assist']==e['v2_assist']=='0'
        if g['stage']==0:
            assert all(float(e['credit_'+k])==0 for k in ['descent','board','rise','top'])
            assert e['skill']==e['safe'] and e['v1_physical']==e['mechanical']=='0'
        if g['stage']==4:assert e['skill']==e['strict_assist']
        seqs.add(tuple((z['fa'],z['wa']) for z in v))
        if e['skill']=='1':timing.append(len(v))
        if e['safe']=='1' and e['top']=='0':landing.append(i)
        immediate.append(int(v[0]['wa'])>=3)
        first_jump.append(next((int(z['step']) for z in v if int(z['wa'])>=3),None))
    out=dict(path=path.relative_to(Z).as_posix(),**{k:v for k,v in g.items() if k!='weights'},distinct=len(seqs),completion_steps=nmean(timing),safe_without_top=len(landing),first_jump_n=sum(immediate),no_jump=first_jump.count(None))
    for k in 'fw':
        count=Counter(v[k+'a'] for v in x)
        for i in range(6):out[k+'a'+str(i)]=count[str(i)]
        out[k+'jump']=nmean(int(v[k+'a'])>=3 for v in x)
        for key in ['H','V']+['p'+str(i) for i in range(6)]:out[k+key]=avg(x,k+key) if g['weights'] else None
    return out
def lines():
    fig,ax=plt.subplots(2,2,figsize=(11,6.8),layout='constrained')
    for a in ax.flat:
        a.set_xlabel('PPO update');a.grid(axis='y',alpha=.23);a.spines[['top','right']].set_visible(False)
        a.axvline(10.5,ls=':',color='#3b4350')
    return fig,ax.flat
def savefig(fig,name):
    p=AN/(name+'.png');assert not p.exists()
    fig.savefig(p,dpi=155,bbox_inches='tight');plt.close(fig)
def audit_train():
    AN.mkdir()
    c=read(DEST/'training_summary.json');u=rows(DEST/'updates.csv');x=rows(DEST/'steps.csv');ep=rows(DEST/'episodes.csv')
    assert len(u)==c['updates'] and len(x)==len(u)*512==c['steps']<=20480
    assert len(x)==total(ep,'steps')+(c['partial']['steps'] if c['partial'] else 0)
    assert all(float(r['rf'])==float(r['rw']) and int(r['joint_step'])==i+1 for i,r in enumerate(x))
    assert all(all(float(r[k])==0 for k in ('descent','board','rise','top')) for r in x if r['stage']=='0')
    for r in ROLES:
        for k in ['actor_parameter_change','critic_parameter_change']:assert min(float(z[r+'_'+k]) for z in u)>0
    for i,g in itertools.groupby(x,key=lambda r:r['episode']):
        b=list(g)
        assert all(-1e-7<=sum(float(r[k]) for r in b)<=cap+1e-6 for k,cap in CAP2.items())
        assert sum(float(r['land'])>0 for r in b)<=1
    out=[]
    for j in range(len(u)+1):
        q=restore_exit(j)
        out.append(dict(update=j,step=j*512,sha=sha(DEST/'checkpoints'/f'u{j:02d}.pt'),**digest(q)))
    csvout(AN/'checkpoints.csv',out)
    sel=[analyze(p.parent) for d in [Z/'initial',DEST/'validation',Z/'transfer'] for p in sorted(d.rglob('summary.json'))]
    csvout(AN/'selection.csv',sel)
    blocks=[]
    for j in range(5,len(u)+1,5):
        vs=u[j-5:j];b=[r for r in x if j-5<int(r['update'])<=j]
        rec=dict(through=j,s0_steps=sum(z['stage']=='0' for z in b),s1_steps=sum(z['stage']=='1' for z in b),**{k:round(sum(float(r[k]) for r in vs),4) for k in [*CAP2,'cost','timeout_cost','rf']})
        for r in ROLES:
            for y in ['actor_parameter_change','critic_parameter_change','approx_kl','entropy','policy_loss','value_loss']:rec[r+'_'+y]=avg(vs,r+'_'+y)
        blocks.append(rec)
    csvout(AN/'blocks.csv',blocks)
    vs=[dict(stage=k,**summarize([r for r in ep if int(r['stage'])==k])) for k in sorted(set(int(r['stage']) for r in ep))]
    csvout(AN/'train_stages.csv',vs)
    print('complete',len(out),vs)
    fig,ax=lines();ticks=np.arange(1,len(u)+1)
    for a,key in zip(ax,['policy_loss','value_loss','entropy','approx_kl']):
        for r,color in zip(ROLES,['#c8513f','#117895']):a.plot(ticks,[float(z[r+'_'+key]) for z in u],label=r,c=color)
        a.set_title(key.replace('_',' ').title())
    ax[0].legend()
    fig.suptitle('Independent PPO diagnostics   /   512 joint steps per update')
    savefig(fig,'optimizer')
    fig,ax=lines()
    for i,k in enumerate([0,1]):
        va=[r for r in sel if r['stage']==k and r['path'].startswith('train') and r['policy']=='sample']
        for key,col in zip((['skill'] if k==0 else ['released','top','safe','skill']),['#088678','#ca6835','#6960a0','#273b58']):
            ax[i].plot(ticks[4::5],[z[key] for z in va],marker='o',color=col,label=key)
        ax[i].set_title('Stage '+str(k)+'   /   frozen sampling (out of 12)');ax[i].set_ylim(-.4,12.8)
        if not i:ax[i].axhline(9,color='#ca6835',ls='--',label='promotion threshold')
        ax[i].legend(ncol=2,fontsize=8)
    for j,r in enumerate(ROLES):
        ax[j+2].stackplot(ticks,*[[float(v[r+'_a'+str(i)]) for v in u] for i in range(6)],labels=['Idle','Left','Right','Jump','Left + J','Right + J'],colors=['#253957','#008479','#65becb','#cd5651','#ffb75b','#957cb4'])
        ax[j+2].set_title(r.title()+' action share');ax[j+2].set_ylim(0,1)
    ax[2].legend(ncol=3,fontsize=8)
    fig.suptitle('Safe exit pilot   /   Stage 1 training starts after update 10',size=15)
    savefig(fig,'curves')
if __name__=='__main__':audit_train()

