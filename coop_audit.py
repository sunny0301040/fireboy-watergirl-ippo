"""Cross-check raw rows, aggregate and plot the local pilot. No PPO calls."""
from coop_train import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ast
import itertools
import coop_duration
import coop_train as tr
P=RUN/'analysis'
def figures(stage,u):
    labels=['Idle','Left','Right','Jump','L + J','R + J']
    col=['#007f82','#ef823a']
    x=np.arange(1,41)
    arr=lambda k:np.array([float(v[k]) for v in u])
    def setup():
        fig,axs=plt.subplots(2,2,figsize=(11,6.5),layout='constrained')
        for ax in axs.flat:
            ax.spines[['top','right']].set_visible(False)
            ax.set_xlim(1,40);ax.set_xlabel('PPO update');ax.grid(axis='y',alpha=.2)
        return fig,axs.flat
    fig,axs=setup()
    for ax,k in zip(axs,['policy_loss','value_loss','entropy','approx_kl']):
        for r,c in zip(ROLES,col):ax.plot(x,arr(r+'_'+k),label=r,color=c)
        ax.set_title(k.replace('_',' ').title())
    axs[0].legend()
    fig.suptitle(stage+'   /   Optimizer diagnostics',fontsize=15)
    fig.savefig(P/(stage+'_optimizer_diagnostics.png'),dpi=150);plt.close(fig)
    fig,axs=setup()
    for k,c in zip(['operated','ride','board','success'],['#007f82','#ef823a','#9c43d1','#253855']):
        axs[0].plot(x,arr('complete_'+k).cumsum(),label=k,color=c)
    axs[0].set_title('Cumulative episodes');axs[0].legend()
    for k,c in zip(['press','lower','approach','board','rise'],['#007f82','#ef823a','#9c43d1','#253855','#a89d77']):
        axs[1].plot(x,arr(k),label=k,color=c)
    axs[1].set_title('Progress credit per rollout');axs[1].legend(ncol=2)
    for i,r in enumerate(ROLES):
        ax=axs[2+i];ax.set_title(r.title()+' action share')
        ax.stackplot(x,*[arr(r+'_a'+str(j)) for j in range(6)],labels=labels,colors=['#39445c','#71c6c6','#008080','#e47335','#fbbd61','#b682ab'])
        ax.set_ylim(0,1)
    axs[2].legend(ncol=3,fontsize=8,loc='lower left')
    fig.suptitle(stage+'   /   Local training, seed 2026',fontsize=15)
    fig.savefig(P/(stage+'_training_curves.png'),dpi=150);plt.close(fig)

def collect(d,training=False):
    a=rows(d/'episodes.csv')
    t=rows(d/('steps.csv' if training else 'actions.csv'))
    if not training:
        g=read(d/'summary.json')
        assert summary(a)=={k:g[k] for k in summary(a)}
        if g['test']:assert [int(e['seed']) for e in a]==list(range(72026,72056))
        if g['control']=='normal':assert all(v['faction']==v['requested_f'] and v['waction']==v['requested_w'] for v in t)
    name=d.relative_to(RUN).as_posix()
    s=dict(name=name,**summary(a))
    s.update(peak490=0,held11=0,off_edges=0,contact_per_ep=avg(a,'contact'),wait_per_ep=avg(a,'wait'),overlap=sum(int(v['contact'])-int(v['wait']) for v in a),distinct_actions=0)
    seq=set()
    for n,gp in itertools.groupby(t,key=lambda y:y['episode']):
        v=list(gp)
        if int(n)>len(a):continue
        e=a[int(n)-1]
        assert int(e['steps'])==len(v)
        assert int(e['assists'])==int(e['success'])==sum(target(ev) for ev in ast.literal_eval(e['events']))
        assert all(float(j['rf'])==float(j['rw'])==float(j['common']) and float(j['extraF'])==float(j['extraW'])==0 for j in v)
        for k,cap in dict(press=.25,lower=1.5,approach=.45,board=2,rise=2,top=1,land=3,assist=4).items():
            assert sum(float(j[k]) for j in v)<=cap+1e-6
        s['peak490']+=int(max(float(j['lift']) for j in v)>=490)
        states=[int(j['b22']) for j in v]
        s['off_edges']+=sum(a0>b0 for a0,b0 in zip(states,states[1:]))
        s['held11']+=int(max([len(list(gg)) for val,gg in itertools.groupby(states) if val] or [0])>=11)
        seq.add(tuple((j['faction'],j['waction']) for j in v))
    s['distinct_actions']=len(seq)
    print(name,*[s[k] for k in ['n','operated','ride','board','released','safe','success','peak490','held11','overlap','wait_per_ep','off_edges','distinct_actions']])
    return s

def finish():
    protect();P.mkdir()
    scores=[];hashes=[];opts=[];evals=[]
    for stage in ('warm1','warm2'):
        if stage=='warm2':coop_duration.install()
        d=RUN/stage;u=rows(d/'updates.csv')
        cfg=read(d/'effective_config.json')
        for k in ('features','ppo','initial','optimizer','seed','repeat','horizon','condition','mode','rollout','source'):
            assert cfg[k]==read(RUN/'warm1/effective_config.json')[k]
        assert len(u)==40 and len(rows(d/'steps.csv'))==int(u[-1]['steps'])==20480
        assert len(list((d/'checkpoints').glob('*.pt')))==10
        for p in sorted((d/'checkpoints').glob('*.pt')):
            q=tr.load_local(p)
            hashes.append(dict(path=p.relative_to(RUN).as_posix(),sha=sha(p),**digest(q)))
        figures(stage,u)
        for r in ROLES:
            o=dict(stage=stage,role=r)
            for k in ['actor_parameter_change','critic_parameter_change','entropy','approx_kl','policy_loss','value_loss']:
                f=r+'_'+k
                values=np.array([float(j[f]) for j in u])
                assert np.isfinite(values).all()
                if k.endswith('change'):assert min(values)>0
                o.update({k+'_min':min(values),k+'_mean':values.mean(),k+'_max':max(values),k+'_last':values[-1]})
            for j in range(6):o['last_action'+str(j)]=float(u[-1][r+'_a'+str(j)])
            opts.append(o)
        scores.append(collect(d,True))
        for p in sorted((d/'validation').rglob('summary.json')):scores.append(collect(p.parent))
    for p in sorted((RUN/'test').rglob('summary.json')):evals.append(collect(p.parent))
    assert len(scores)==36 and len(evals)>=5
    csvout(P/'training_validation.csv',scores)
    csvout(P/'test.csv',evals);csvout(P/'checkpoints.csv',hashes);csvout(P/'ppo.csv',opts)
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    for j,(k,label,c) in enumerate(zip(['operated','peak490','ride','board','success'],['Button contact','Lift y >= 490*','Ride','Attributed board','Assistance'],['#008080','#f99e4c','#9e4f9a','#38508d','#172a43'])):
        bars=ax.bar(np.arange(len(evals))+(j-2)*.168,[z[k] for z in evals],.155,label=label,color=c)
        ax.bar_label(bars,fontsize=9)
    ax.set_xticks(np.arange(len(evals)),[v['name'].replace('test/','').replace('/','\n') for v in evals])
    ax.set_title('Held-out local task   /   Episodes out of 30',loc='left',pad=36)
    ax.set_ylim(0,33);ax.legend(ncol=5,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
    ax.set_xlabel('* Recorded at decision boundaries. Other events checked every physics frame.')
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(P/'independent.png',dpi=155);plt.close(fig)
if __name__=='__main__':finish()

