"""Audit trajectories, verify budgets, and apply the fixed validation ordering."""
from evaluate_pure_ippo import read
from train_pure_ippo import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def avg(a,k):
    v=[float(x[k]) for x in a if x[k]!='']
    return round(mean(v),4) if v else None
def total(a,k):return sum(int(x[k]) for x in a)
def csvout(p,a):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def metrics(d):
    v=read(d/'evaluation_summary.json')
    ep=rows(d/'episodes.csv')
    x=rows(d/'actions.csv')
    n=30 if v['test'] else 20
    first=42026 if v['test'] else 12026
    assert len(ep)==n and [int(y['seed']) for y in ep]==list(range(first,first+n))
    assert v['steps']==len(x)==total(ep,'steps') and v['frames']==total(x,'frames')
    m=dict(name=d.relative_to(ROOT).as_posix(),mode=v['mode'],policy=v['policy'],n=n,steps=len(x),frames=v['frames'],init_frames=v['init_frames'])
    for k in ['fireboy','watergirl','both','death','timeout','win','contacts','operations','assists','fgoo','wgoo']:
        m[k]=total(ep,k)
        assert v[k]==m[k]
    m['op_episodes']=sum(int(y['operations'])>0 for y in ep)
    m['phases']=len({y['phase'] for y in ep if int(y['both'])})
    m['phases_detail']=str(Counter(y['phase'] for y in ep if int(y['both'])))
    for k in 'fw':
        for key in ['reach','bank','ceiling']:m[k+key]=total(ep,k+key)
        for key in ['max','jump_x','jump_vx','land_step']:m[k+key]=avg(ep,k+key)
        m[k+'jumps']=sum(bool(y[k+'jump_x']) for y in ep)
        m[k+'H']=avg(x,k+'H')
        m[k+'wall']=round(mean(float(y[k+'x'])<50 and abs(float(y[k+'vx']))<1 for y in x),4)
        m[k+'right']=round(mean(float(y[k+'2'])+float(y[k+'5']) for y in x),4)
        m[k+'rj']=avg(x,k+'5')
        m[k+'p5span']=round(max(float(y[k+'5']) for y in x)-min(float(y[k+'5']) for y in x),4)
    m['reasons']=str(v['reasons'])
    return m

def train_audit(stage):
    d=ROOT/stage
    a=rows(d/'episodes.csv');x=rows(d/'steps.csv');u=rows(d/'updates.csv')
    assert len(u)==40 and len(x)==20480
    z=read(d/'training_summary.json')
    assert total(x,'frames')==z['frames'] and total(a,'steps')+(z['partial'] or {}).get('steps',0)==20480
    for i,row in enumerate(u):
        assert all(float(row[r+'_'+k+'_parameter_change'])>0 for r in ROLES for k in ('actor','critic'))
        assert abs(sum(float(y['reward']) for y in x[i*512:i*512+512])-float(row['reward']))<1e-6
    for p in sorted((d/'checkpoints').glob('*.pt')):
        assert sha(p)==read(p.with_suffix('.json'))['sha256']
        _,ck=IndependentPPO.load(p)
        assert ck['run_config']['pure_rl'] and ck['run_config']['sources']==sources()
        assert all(bool(o['state'])==bool(ck['steps']) for o in ck['optimizers'].values())
    for label,fields in [('optimizer_diagnostics',['policy_loss','value_loss','approx_kl','grad_norm','actor_parameter_change','critic_parameter_change']),('training_curves',['entropy','a5','fmax wmax','fireboy watergirl both','death timeout','reward'])]:
        fig,axs=plt.subplots(3,2,figsize=(11,8),layout='constrained')
        for ax,field in zip(axs.flat,fields):
            if ' ' in field:
                for key in field.split():
                    ax.plot(range(1,len(a)+1),[avg(a[max(0,i-29):i+1],key) for i in range(len(a))],label=key)
                ax.set_title('30-episode rolling mean')
            elif field=='reward':
                ax.plot(range(1,41),[float(y[field]) for y in u],label='shared return')
                ax.set_title('Sum per 512 decisions')
            else:
                for r,c in zip(ROLES,['#c44024','#007bad']):
                    ax.plot(range(1,41),[float(y[r+'_'+field]) for y in u],label=r,color=c)
                ax.set_title(field+' per update')
            ax.legend(fontsize=8);ax.grid(alpha=.2)
        fig.suptitle(stage+'  /  from-scratch IPPO  /  seed 2026')
        fig.savefig(d/(label+'.png'),dpi=150)
        plt.close(fig)
    print(stage,len(a),[(k,avg(a,k)) for k in ('fmax','wmax','fbank','wbank','fjump_vx','wjump_vx')])
def study(stage):
    train_audit(stage)
    val=[metrics(p.parent) for p in sorted((ROOT/stage/'validation').glob('*/*/evaluation_summary.json'))]
    assert len(val)==12
    csvout(ROOT/stage/'validation.csv',val)
    for v in val:print(v['name'],*[v[k] for k in ('fireboy','watergirl','both','fbank','wbank','fmax','wmax','fwall','wwall','death')])
def score(a):
    s=[v for v in a if v['policy']=='sample']
    o=next(v for v in s if v['mode']=='origin')
    return (sum(v['both'] for v in s),sum(v['fireboy']+v['watergirl'] for v in s),o['both'],o['fireboy']+o['watergirl'],sum(v['phases'] for v in s),sum(v['both'] for v in a if v['policy']=='max'),sum(v['fmax']+v['wmax']-500*(v['fwall']+v['wwall']) for v in s),-sum(v['death'] for v in s))
def lock():
    rank={}
    for stage in ['pilot1','pilot2']:
        for u in ['u20','u40']:
            a=[metrics(p.parent) for p in (ROOT/stage/'validation'/u).glob('*/evaluation_summary.json')]
            assert len(a)==6
            rank[f'{stage}/checkpoints/{u}.pt']=score(a)
    best=max(rank,key=rank.get)
    print(rank,best)
    save(AUD/'locked.json',dict(checkpoint=best,sha256=sha(ROOT/best),ranking=rank,seeds=[42026,42055]))
if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:study(sys.argv[1])

