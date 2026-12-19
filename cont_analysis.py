"""Read-only analysis of the continuation run. Writes only new files under C/analysis."""
from cont_train import *
import mixed_audit as MA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
A=C/'analysis'
COL={0:'#007E7D',0.5:'#DC7F11',1:'#315492'}
def fig_save(fig,name):
    fig.tight_layout(pad=1.4)
    with (A/name).open('xb') as f:fig.savefig(f,format='png',dpi=140,bbox_inches='tight')
    plt.close(fig)
def train_part():
    A.mkdir(exist_ok=True)
    h=read(CT/'training_summary.json');lock=read(C/'locked.json')
    upd=rows(CT/'updates.csv');ep=rows(CT/'episodes.csv');st=rows(CT/'steps.csv')
    assert len(st)==h['steps']==512*h['updates']==512*len(upd)
    for i,z in enumerate(st,1):
        assert int(z['joint_step'])==i and float(z['rf'])==float(z['rw'])
        assert abs(float(z['rf'])-sum(float(z[j]) for j in [*CAP2,'exit_penalty','cost','death_cost','timeout_cost']))<1e-6
    hashes=[];probe=[];val=[]
    last=h['updates']
    for i in range(last+1):
        p=CT/'checkpoints'/f'u{i:03d}.pt'
        hashes.append(dict(update=i,steps=i*512,sha256=sha(p)))
        if i%10==0 or i==last:
            q=restore_c(i)
            probe+=MA.state_probe(q,'C%03d'%i)
            d=CT/'validation'/f'u{i:03d}'
            if d.exists():
                v=read(d/'decision.json')
                for k in ST:
                    for pol in ('sample','max'):
                        assert v['stages'][str(k)][pol]['weights']==digest(q)
                        val.append(dict(update=i,**MA.annotate(d/f's{k}'/pol)))
    stg=[]
    for k in ST:
        y=[e for e in ep if float(e['stage'])==k]
        stg.append(dict(stage=k,joint_steps=h['by_stage'][str(k)],percent=100*h['by_stage'][str(k)]/h['steps'],**metrics(y)))
    blocks=[]
    for k in ST:
        for thru in range(10,last+10,10):
            xx=[z for z in st if float(z['stage'])==k and thru-10<int(z['update'])<=thru]
            if not xx:continue
            row=dict(stage=k,through=min(thru,last),steps=len(xx))
            for key in [*CAP2,'exit_penalty','cost','timeout_cost','death_cost','rw']:row[key]=round(sum(float(z[key]) for z in xx),4)
            for r in 'fw':
                for key in ['H',*['p'+str(j) for j in range(6)]]:row[r+key]=avg(xx,r+key)
            blocks.append(row)
    for name,z in [('validation',val),('probes',probe),('stages',stg),('reward_blocks',blocks),('checkpoints',hashes)]:csvout(A/(name+'.csv'),z)
    # curves
    fig,axs=plt.subplots(2,2,figsize=(12,7))
    for ax,(field,label) in zip(axs.flat,[('skill','Complete skill (val, sample, n=9)'),('top','Reached top while riding'),('early_exit','Lost ride before top'),('safe','Stable arrival (any path)')]):
        for k in ST:
            if k==0 and field in ('top','early_exit'):continue
            b=[x for x in val if x['stage']==k and x['policy']=='sample']
            ax.plot([x['update'] for x in b],[100*x[field]/x['n'] for x in b],'o-',color=COL[k],label='Stage '+str(k),ms=3)
        ax.set(xlabel='PPO update (continuation)',ylabel='%',title=label,ylim=(-4,104));ax.grid(axis='y',alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('Continuation s2027  /  frozen stochastic validation 118026-118034',fontweight='bold')
    fig_save(fig,'training_curves.png')
    fig,axs=plt.subplots(3,2,figsize=(11,9))
    for ax,key in zip(axs.flat,['entropy','approx_kl','policy_loss','value_loss','actor_parameter_change','critic_parameter_change']):
        for r,c in zip(ROLES,['#B94C27','#2C689B']):
            ax.plot([int(x['update']) for x in upd],[float(x[r+'_'+key]) for x in upd],color=c,label=r)
        ax.set(title=key.replace('_',' ').title(),xlabel='PPO update');ax.legend();ax.grid(alpha=.2)
    fig_save(fig,'optimizer.png')
    # training-rollout success per 10 updates
    roll=[]
    for thru in range(10,last+10,10):
        for k in ST:
            y=[e for e in ep if float(e['stage'])==k and thru-10<int(e['update'])<=thru]
            if y:roll.append(dict(stage=k,through=min(thru,last),n=len(y),skill=total(y,'skill'),top=total(y,'top'),safe=total(y,'safe'),early_exit=total(y,'early_exit')))
    csvout(A/'rollout_blocks.csv',roll)
    print('train analysis ok',lock,flush=True)
def test_part():
    lock=read(C/'locked.json')
    assert read(C/'test_complete.json')['unchanged']
    data=[];sub=[]
    for k,pol in CELLS:
        d=C/'test'/f's{k}'/pol
        g=MA.annotate(d)
        assert g['n']==30 and g['first_seed']==TEST_C
        assert read(d/'summary.json')['weights']==(None if pol=='random' else lock['weights'])
        data.append(g)
        for j in range(3):
            a=[x for x in rows(d/'episodes.csv') if int(x['variant'])==j]
            sub.append(dict(stage=k,policy=pol,variant=j,**metrics(a)))
        print(k,pol,'skill top early safe',g['skill'],g['top'],g['early_exit'],g['safe'],flush=True)
    csvout(A/'independent.csv',data);csvout(A/'by_reset.csv',sub)
if __name__=='__main__':
    train_part() if sys.argv[1]=='train' else test_part()
