"""Independent CSV, lineage, step-balance and policy diagnostics for the mixed run."""
from mixed_train import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DIA=M/'analysis'
def annotate(d):
    g=read(d/'summary.json')
    v=rows(d/'episodes.csv');x=rows(d/'actions.csv')
    assert len(v)==g['n'] and len(x)==g['steps']
    assert [int(i['seed']) for i in v]==list(range(g['first_seed'],g['first_seed']+len(v)))
    assert all(int(i['variant'])==j%3 for j,i in enumerate(v))
    assert metrics(v)=={key:g[key] for key in metrics(v)}
    assert all(float(i['rf'])==float(i['rw']) for i in x)
    assert sum(int(i['early_exit']) for i in v)==g['early_exit']
    b={key:val for key,val in g.items() if key!='weights'}
    b['mean_success_steps']=avg([q for q in v if int(q['skill'])],'steps')
    b['left_after_top']=sum(int(q['top']) and int(q['safe']) for q in v)
    for p in 'fw':
        for i in range(6):
            b[p+'a'+str(i)]=sum(int(row[p+'a'])==i for row in x)
            b[p+'p'+str(i)]=avg(x,p+'p'+str(i)) if g['policy']!='random' else None
        b[p+'jump']=round(sum(int(row[p+'a'])>=3 for row in x)/len(x),6)
        b[p+'H']=avg(x,p+'H') if g['policy']!='random' else None
    return b
def state_probe(q,label):
    data=[]
    for phase,obs in read(M/'native/probe_obs.json').items():
        ex=expand_obs(obs)
        v=measure(q,ex)
        # Include both original normalized values and their exact duplicate transforms.
        x=torch.tensor(ex[W],requires_grad=True)
        d=q.models[W].distribution(x)
        grad=torch.autograd.grad(d.probs[3:].sum(),x)[0]
        v.update(grad_local_y=float(grad[120]),grad_local_vy=float(grad[121]),
            grad_per_px=float(grad[37]/928+grad[120]/48),
            grad_per_speed=float(grad[39]/512+grad[121]/64))
        data.append(dict(label=label,phase=phase,y=v['device_30.y']*928,vy=v['device_30.vy']*512,**v))
    return data
def savefig(fig,p):
    fig.tight_layout(pad=1.6)
    with (DIA/p).open('xb') as f:fig.savefig(f,format='png',dpi=145,bbox_inches='tight')
    plt.close(fig)
colors=['#007E7D','#DC7F11','#315492']
def curves(val,upd):
    fig,axs=plt.subplots(2,2,figsize=(12,7))
    for ax,(field,label) in zip(axs.flat,[('skill','Complete skill'),('top','Reached top while riding'),('early_exit','Lost ride before top'),('share','Cumulative share of training steps')]):
        for k,col in zip(ST,colors):
            if k==0 and field in ('top','early_exit'):continue
            if field=='share':
                xs=[int(x['update']) for x in upd]
                ys=[100*int(x['s'+str(k)])/int(x['steps']) for x in upd]
                ax.axhline(WEIGHT[k]*10,lw=.8,ls=':',color=col)
            else:
                b=[x for x in val if x['stage']==k and x['policy']=='sample']
                xs=[x['update'] for x in b];ys=[100*x[field]/x['n'] for x in b]
            ax.plot(xs,ys,'o-',color=col,label='Stage '+str(k),ms=3)
        ax.set(xlabel='PPO update',ylabel='%',title=label,ylim=(-4,104 if field!='share' else 60))
        ax.grid(axis='y',alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('Mixed curriculum    /    frozen stochastic validation   (n = 9 per stage)',fontweight='bold')
    savefig(fig,'training_curves.png')
    fig,axs=plt.subplots(3,2,figsize=(11,9))
    for ax,key in zip(axs.flat,['entropy','approx_kl','policy_loss','value_loss','actor_parameter_change','critic_parameter_change']):
        for r,c in zip(ROLES,['#B94C27','#2C689B']):
            ax.plot([int(x['update']) for x in upd],[float(x[r+'_'+key]) for x in upd],color=c,label=r)
        ax.set(title=key.replace('_',' ').title(),xlabel='PPO update');ax.legend();ax.grid(alpha=.2)
    savefig(fig,'optimizer.png')
def train_audit():
    DIA.mkdir(exist_ok=True)
    protect()
    h=read(TR/'training_summary.json')
    assert h['steps']==20480 and h['updates']==40
    u=rows(TR/'updates.csv');a=rows(TR/'episodes.csv');x=rows(TR/'steps.csv');sc=rows(TR/'schedule.csv')
    assert len(x)==sum(int(e['steps']) for e in a)+(h['partial']['steps'] if h['partial'] else 0)==20480
    assert len(u)==40 and len(sc)==len(a)+int(bool(h['partial']))
    counts=Counter();by=Counter()
    for i,z in enumerate(x,1):
        k=float(z['stage']);e=int(z['episode'])
        assert i==int(z['joint_step']) and int(z['update'])==(i-1)//512+1
        assert float(z['rf'])==float(z['rw']) and int(z['frames'])==8
        assert abs(float(z['rf'])-sum(float(z[j]) for j in [*CAP2,'cost','death_cost','timeout_cost']))<1e-6
        assert float(z['board'])==float(z['descent'])==0
        if k==0:assert float(z['rise'])==float(z['top'])==0
        if int(z['step'])==1:
            assert k==plan(counts) and int(sc[e-1]['first'])==i
        assert float(sc[e-1]['stage'])==k and int(sc[e-1]['variant'])==int(z['variant'])
        counts[k]+=1
        for key in CAP2:by[e,key]+=float(z[key])
    for i,row in enumerate(a,1):
        for key in CAP2:
            assert abs(by[i,key]-float(row['credit_'+key]))<1e-5
            assert by[i,key]+(float(row['init_rise']) if key=='rise' else 0)<=CAP2[key]+1e-5
    assert h['by_stage']=={str(k):counts[k] for k in ST}
    assert all(float(t[r+'_'+net+'_parameter_change'])>0 and float(t[r+'_'+net+'_new_input_norm'])>0 for t in u for r in ROLES for net in ['actor','critic'])
    hashes=[];probe=[];val=[];init=[];hist=[]
    for name in PROTO_M['candidates']:
        for k in ST:
            for pol in ('sample','max'):init.append(dict(model=name,**annotate(M/'initial'/name/f's{k}'/pol)))
    for i in range(41):
        p=TR/'checkpoints'/f'u{i:02d}.pt'
        q=restore_m(i)
        hashes.append(dict(update=i,steps=i*512,sha256=sha(p),**digest(q)))
        if i%5==0:
            probe+=state_probe(q,'U%02d'%i)
            if i==0:
                assert digest(q)==read(M/'initial.json')['selected']['weights']
                continue
            d=TR/'validation'/f'u{i:02d}'
            v=read(d/'decision.json');assert rank(v['stages'])==v['rank']
            hist.append(v)
            for k in ST:
                for pol in ('sample','max'):
                    assert v['stages'][str(k)][pol]['weights']==digest(q)
                    val.append(dict(update=i,**annotate(d/f's{k}'/pol)))
    assert max(hist,key=lambda v:v['rank'])['update']==read(M/'locked.json')['checkpoint']==h['best']
    b=[];st=[]
    for k in ST:
        y=[i for i in a if float(i['stage'])==k]
        st.append(dict(stage=k,joint_steps=counts[k],percent=100*counts[k]/20480,**metrics(y)))
        for thru in range(5,41,5):
            xx=[i for i in x if float(i['stage'])==k and thru-5<int(i['update'])<=thru]
            row=dict(stage=k,through=thru,steps=len(xx))
            for key in [*CAP2,'cost','timeout_cost','death_cost','rf','rw']:row[key]=sum(float(i[key]) for i in xx)
            for r in 'fw':
                for key in ['H','V',*['p'+str(j) for j in range(6)]]:row[r+key]=avg(xx,r+key)
            b.append(row)
    for name,z in [('initial',init),('validation',val),('probes',probe),('reward_blocks',b),('stages',st),('checkpoints',hashes)]:csvout(DIA/(name+'.csv'),z)
    curves(val,u)
    print('audit passed',h['best'],counts,len(a),flush=True)
def test_audit():
    lock=read(M/'locked.json')
    assert read(M/'test_complete.json')['unchanged']
    data=[];sub=[]
    for k in (*ST,2,3,4):
        for pol in ('sample','max','random'):
            d=M/'test'/f's{k}'/pol
            g=annotate(d)
            assert g['n']==30 and g['first_seed']==TEST
            assert read(d/'summary.json')['weights']==(None if pol=='random' else lock['weights'])
            data.append(g)
            for j in range(3):
                a=[x for x in rows(d/'episodes.csv') if int(x['variant'])==j]
                assert len(a)==10
                sub.append(dict(stage=k,policy=pol,variant=j,**metrics(a)))
            print(k,pol,'top skill early safe',g['top'],g['skill'],g['early_exit'],g['safe'])
    csvout(DIA/'independent.csv',data);csvout(DIA/'by_reset.csv',sub)
    fig,axs=plt.subplots(1,2,figsize=(12,4.6))
    for ax,key,labels in [(axs[0],'skill',(*ST,2,3,4)),(axs[1],'top',(.5,1))]:
        for i,(pol,col) in enumerate(zip(('random','sample','max'),['#93A1AF','#00867A','#384F94'])):
            group=[row[key] for row in data if row['policy']==pol and row['stage'] in labels]
            bars=ax.bar(np.arange(len(labels))+.25*(i-1),group,.24,color=col,label=dict(sample='Sampled',max='Argmax',random='Uniform')[pol])
            ax.bar_label(bars,padding=2,fontsize=9)
        ax.set_xticks(np.arange(len(labels)),[str(i) for i in labels])
        ax.set_ylim(0,36);ax.set(xlabel='Stage',ylabel='Episodes / 30',title='Complete skill' if key=='skill' else 'Reached top while riding')
        ax.legend(ncols=3,fontsize=8);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Independent evaluation   /   U%02d   /   held-out seeds 112026–112055'%lock['checkpoint'],fontweight='bold')
    savefig(fig,'test.png')
if __name__=='__main__':
    if sys.argv[1]=='train':train_audit()
    else:test_audit()

