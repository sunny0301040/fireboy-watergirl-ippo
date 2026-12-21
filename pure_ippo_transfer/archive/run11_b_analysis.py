"""Independent post-run audit. No model updates or changes to criteria."""
from wait8_analysis import data,read,emit,sha,plt,mean,Counter,defaultdict,Path,math
import sys
R=Path('experiments/pure_ippo_from_scratch/20261221_run11_s2039_b')
T=R/'train'
E=R/'test'
A=R/'analysis'
def group(a,ks):
    groups=defaultdict(list)
    for r in a:groups[tuple(r[k] for k in ks)].append(r)
    return groups
def total(g,k):return sum(int(x[k]) for x in g)
def outcomes(a,keys):
    out=[]
    for key,g in group(a,keys).items():
        out.append(dict(zip(keys,key),n=len(g),**{k:total(g,k) for k in ('steps','death','timeout','win','fireboy','watergirl','both','fbank2','wbank2','both2','fupper','wupper','fgoo','wgoo','assists_strict','operations')},
            fmax_mean=mean(float(x['fmax']) for x in g),wmax_mean=mean(float(x['wmax']) for x in g),fmax_best=max(float(x['fmax']) for x in g),wmax_best=max(float(x['wmax']) for x in g),fdeath=sum('fireboy' in x['reason'] for x in g),wdeath=sum('watergirl' in x['reason'] for x in g)))
    return out
def checksteps(a):
    for x in a:
        for k,o in [('f','w'),('w','f')]:
            z=float(x['common'])+float(x[k+'progress'])+.2*float(x[o+'progress'])
            assert abs(float(x['r'+k])-z)<1e-6 and float(x[k+'progress'])>=0
def train():
    lock=read(R/'locked.json');cfg=read(R/'protocol.json')
    u=lock['last'];summ=read(T/'summary.json')
    eps=data(T/'episodes.csv');up=data(T/'updates.csv');s=data(T/'steps.csv')
    assert len(up)==u and len(s)==u*cfg['rollout']==total(eps,'steps')+(summ['partial']['steps'] if summ['partial'] else 0)
    assert all(int(t['joint_step'])==i for i,t in enumerate(s,1))
    assert Counter(x['mode'] for x in s)==summ['counts']
    assert all(int(x['reset_frames'])==0 for x in eps if x['mode'] in ('full','origin'))
    checksteps(s)
    ck=[]
    for i in range(u+1):
        p=T/'checkpoints'/f'u{i:03d}.pt'
        meta=read(p.with_suffix('.json'))
        h=sha(p);assert meta['base_exact'] and meta['sha256']==h
        ck.append(dict(update=i,sha256=h,selected=int(i==lock['checkpoint']),**meta['norms']))
    assert lock['sha']==ck[lock['checkpoint']]['sha256']
    for t in up:
        assert all(float(t[k+'_'+r+'_parameter_change'])>0 for k in ('fireboy','watergirl') for r in ('actor','critic'))
    v=[];op=[]
    for entry in summ['validation']:
        d=T/'validation'/('u%03d'%entry['update'])
        g=data(d/'episodes.csv')
        v.extend(dict(update=entry['update'],**x) for x in outcomes(g,['mode','policy']))
        for r in data(d/'actions.csv'):
            if r['step']=='1' and r['mode']=='origin' and r['policy']=='max':
                op.append(dict(update=entry['update'],**{k:r[k] for k in ['fa','wa','fV','wV','fH','wH']+[p+str(l) for p in ('fp','wp') for l in range(6)]}))
    A.mkdir(exist_ok=True)
    for name,out in [('checkpoints',ck),('training',outcomes(eps,['mode'])),('validation',v),('openings',op)]:
        emit(A/(name+'.csv'),out)
    fig,axs=plt.subplots(2,2,figsize=(11,6.3),layout='constrained')
    for k,col in zip(('f','w'),('#bc421f','#0a718b')):
        r='fireboy' if k=='f' else 'watergirl'
        vals=[e for e in eps if e['mode'] in ('origin','full')]
        axs[0,0].scatter([int(e['episode']) for e in vals],[float(e[k+'max']) for e in vals],s=14,alpha=.7,label=r,c=col)
        axs[0,0].set_title('Max displacement from spawn (px)')
        axs[0,0].set_xlabel('Training episode')
        axs[0,1].plot([int(b['update']) for b in op],[100*(float(b[k+'p2'])+float(b[k+'p5'])) for b in op],label=r,c=col,marker='o')
        axs[0,1].set_title('Spawn: opening right or right+jump (%)')
        for ax,metric in zip(axs[1],['entropy','approx_kl']):
            ax.plot(range(1,u+1),[float(x[r+'_'+metric]) for x in up],label=r,color=col)
            ax.set_title(metric.replace('_',' ').title())
    for ax in axs.flat:
        if ax!=axs[0,0]:ax.set_xlabel('PPO update')
        ax.grid(alpha=.17);ax.legend(fontsize=8)
    fig.savefig(A/'training.png',dpi=145)
    print('verified',u,len(eps),len(s),len(ck),'selected',lock['checkpoint'])
def test():
    g=data(E/'episodes.csv');a=data(E/'steps.csv');b=data(E/'lift.csv')
    assert read(E/'audit.json')['unchanged'] and len(a)==total(g,'steps')
    checksteps(a)
    assert all(int(r['reset_frames'])==0 and r['mode']=='full' for r in g)
    for k,x in group(g,['seed','policy']).items():
        assert [r['model'] for r in x]==['run10','run11']
    emit(A/'full.csv',outcomes(g,['model','policy']))
    emit(A/'lift.csv',[dict(model=m,stage=k,policy=p,n=len(x),skill=total(x,'skill'),wait=total(x,'wait_ok'),early=total(x,'early')) for (m,k,p),x in group(b,['model','stage','policy']).items()])
    table=[]
    for (m,k,p),x in group(b,['model','stage','policy']).items():
        if m=='run10':continue
        old={v['seed']:v for v in b if v['model']=='run10' and v['stage']==k and v['policy']==p}
        for v in x:
            t=old[v['seed']]
            table.append(dict(stage=k,policy=p,seed=v['seed'],prior=t['skill'],current=v['skill'],same=int(t['skill']==v['skill']),same_release=int(t['first_off']==v['first_off'])))
    emit(A/'paired_lift.csv',table)
    print('verified',len(g),'full',len(b),'local','paired agreement',total(table,'same'),len(table))
if __name__=='__main__':test() if 'test' in sys.argv else train()
