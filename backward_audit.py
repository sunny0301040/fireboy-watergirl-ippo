"""Recompute published metrics and verify rollouts, files and controls."""
from backward_train import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=NEW/'analysis'
def metrics(d):
    g=read(d/'summary.json')
    a=rows(d/'episodes.csv');x=rows(d/'actions.csv')
    assert totals(a)=={k:g[k] for k in totals(a)}
    assert len(a)==g['n'] and len(x)==g['steps']
    seq=set()
    for i,sub in itertools.groupby(x,key=lambda v:v['episode']):
        actions=list(sub)
        e=a[int(i)-1]
        assert len(actions)==int(e['steps']) and int(e['seed'])==g['start_seed']+int(i)-1
        assert not (int(e['stage'])<4 and (int(e['v2_assist']) or int(e['strict_assist'])))
        seq.add(tuple((v['fa'],v['wa']) for v in actions))
        if g['control']=='normal':assert all(v['fa']==v['requested_f'] and v['wa']==v['requested_w'] for v in actions)
        if g['control']=='block':assert all(v['fa']=='0' for v in actions)
        if g['control']=='delay':assert all(v['wa']=='0' for v in actions[:8])
    r=dict(path=d.relative_to(NEW).as_posix(),**{k:v for k,v in g.items() if k!='weights'},distinct=len(seq))
    for key in ('fa','wa'):
        for i in range(6):r[key+str(i)]=sum(v[key]==str(i) for v in x)
    r['x_end']=round(mean(float(v['wx']) for v in x if int(v['step'])==int(a[int(v['episode'])-1]['steps'])),2)
    r['jump_after_top']=sum(int(v['wa'])>=3 for v in x if (tick:=a[int(v['episode'])-1]['top_tick']) and (int(v['step'])-1)*8>=int(tick))
    return r
def chart(name,fig):
    p=P/(name+'.png');assert not p.exists()
    fig.savefig(p,dpi=155,bbox_inches='tight');plt.close(fig)
def grid():
    fig,ax=plt.subplots(2,2,figsize=(11,6.5),layout='constrained')
    for a in ax.flat:
        a.spines[['top','right']].set_visible(False)
        a.grid(axis='y',alpha=.2);a.set_xlabel('PPO update')
    return fig,list(ax.flat)
def training():
    P.mkdir()
    protect_old()
    u=rows(TRAIN/'updates.csv');ep=rows(TRAIN/'episodes.csv');x=rows(TRAIN/'steps.csv')
    assert len(u)==40 and len(ep)==320 and len(x)==20480
    assert [int(v['update']) for v in x]==[1+i//512 for i in range(20480)]
    assert all(float(v['rf'])==float(v['rw']) and float(v['descent'])==float(v['board'])==0 for v in x)
    assert all(int(v['stage'])==1 and all(float(v['credit_'+k])<=cap+1e-6 for k,cap in CAP.items()) for v in ep)
    hashes=[]
    for j in range(41):
        q=restore_b(j)
        p=TRAIN/'checkpoints'/f'u{j:02d}.pt'
        hashes.append(dict(u=j,steps=j*512,sha256=sha(p),**digest(q)))
    csvout(P/'checkpoints.csv',hashes)
    assert all(hashes[4][r]==read(NEW/'demo_u04/summary.json')['models'][r] for r in ROLES)
    for r in ROLES:
        for k in ['actor_parameter_change','critic_parameter_change']:assert min(float(t[r+'_'+k]) for t in u)>0
    frozen=[metrics(p.parent) for folder in [NEW/'init',TRAIN/'validation',NEW/'transfer'] for p in sorted(folder.rglob('summary.json'))]
    assert len(frozen)==24
    csvout(P/'selection.csv',frozen)
    blocks=[]
    for start in range(0,40,5):
        e=ep[start*8:start*8+40];z=u[start:start+5]
        b=dict(through=start+5,**totals(e))
        for r in ROLES:
            for k in ['entropy','approx_kl','actor_parameter_change','critic_parameter_change']:b[r+'_'+k]=avg(z,r+'_'+k)
            b[r+'_jump']=round(sum(avg(z,r+'_a'+str(i)) for i in [3,4,5]),4)
        blocks.append(b)
    csvout(P/'blocks.csv',blocks)
    fig,ax=grid()
    colors=['#14867a','#e98236','#556cb1','#8e3976']
    xs=np.arange(1,41)
    for a,k in zip(ax,['policy_loss','value_loss','entropy','approx_kl']):
        for i,r in enumerate(ROLES):a.plot(xs,[float(v[r+'_'+k]) for v in u],color=colors[i],label=r)
        a.set_title(k.replace('_',' ').title())
    ax[0].legend();fig.suptitle('Independent PPO   /   Optimization diagnostics',size=15)
    chart('optimizer_diagnostics',fig)
    fig,ax=grid()
    for j,v in enumerate([blocks,[r for r in frozen if r['path'].startswith('train/') and r['policy']=='sample']]):
        for k,c in zip(['released','top','safe','skill'],colors):
            ax[j].plot(xs[4::5],[100*float(r[k])/r['n'] for r in v],'-o',ms=4,label=k,color=c)
        ax[j].set_title(['Training   /   last 40 episodes (%)','Frozen stochastic validation   /   10 episodes (%)'][j]);ax[j].set_ylim(-4,104)
    ax[0].legend(ncol=2,fontsize=8)
    for j,r in enumerate(ROLES):
        ax[j+2].stackplot(xs,*[[float(v[r+'_a'+str(i)]) for v in u] for i in range(6)],labels=['Idle','Left','Right','Jump','Left + J','Right + J'],colors=['#253957','#00a48a','#77bfd3','#a24760','#ffae52','#9e91c9'])
        ax[j+2].set_title(r.title()+'   /   action share');ax[j+2].set_ylim(0,1)
    ax[2].legend(ncol=3,fontsize=8,loc='lower left')
    fig.suptitle('Stage 1   /   Release and ride   •   seed 2026',size=15)
    chart('training_curves',fig)
    print('checked',len(hashes),len(x),len(frozen),totals(ep))
def test():
    assert read(NEW/'frozen_test.json')['unchanged']
    data=[metrics(p.parent) for p in sorted((NEW/'test').rglob('summary.json'))]
    assert len(data)==16 and all(z['start_seed']==82026 and z['n']==30 for z in data)
    csvout(P/'independent.csv',data)
    fig,axes=plt.subplots(2,2,figsize=(11.5,7),layout='constrained')
    for k,a in enumerate(axes.flat,1):
        keys=['ride','released','top','safe','skill']
        y=np.arange(len(keys))
        for i,(label,col) in enumerate(zip(['random','sample','max'],['#8697ad','#147c74','#dc732b'])):
            m=next(v for v in data if v['stage']==k and v['policy']==label and v['control']=='normal')
            bars=a.bar(y+.25*(i-1),[m[key] for key in keys],width=.245,label=label,color=col)
            a.bar_label(bars,fontsize=8)
        a.set_xticks(y,['Ride','Release','Top','Shelf','Strict']);a.set_ylim(0,35)
        a.set_title(['S1   /   Already aboard','S2   /   Already lowered','S3   /   Near controls','S4   /   Full local task'][k-1])
        a.spines[['top','right']].set_visible(False)
    axes[0,0].legend(ncol=3,loc='upper right',fontsize=8)
    fig.suptitle('Held-out test   /   episodes out of 30 per policy',size=15)
    chart('independent',fig)
    print('test',len(data),sum(x['n'] for x in data))
if __name__=='__main__':(training if sys.argv[1]=='training' else test)()

