"""Read-only measurements of the locked training run. No model training or control."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
import csv,json,hashlib,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path('experiments/pure_ippo_from_scratch/20261220_wait8_s2036')
T=D/'train'
def data(p):
    with p.open(encoding='utf-8-sig',newline='') as file:return list(csv.DictReader(file))
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def emit(p,tab):
    with p.open('x',encoding='utf8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(tab[0]))
        writer.writeheader()
        writer.writerows(tab)
def starts(a):
    a=[v for v in a if v['step']=='1']
    if not a:return dict(n=0,held=0,hold_p=None,**{k:None for k in cols})
    return dict(n=len(a),held=sum(int(v['b22']) for v in a),hold_p=mean(float(v['fp0'])+float(v['fp2']) for v in a),**{k:mean(float(v[k]) for v in a) for k in cols})
cols=[r+'p'+str(i) for r in 'fw' for i in range(6)]+['fV','wV','fH','wH']
def run():
    lock=read(D/'locked.json')
    n=lock['last']
    steps=data(T/'steps.csv')
    eps=data(T/'episodes.csv')
    up=data(T/'updates.csv')
    assert len(up)==n and len(steps)==n*512 and all(i==int(x['joint_step']) for i,x in enumerate(steps,1))
    assert all(i==int(x['episode']) for i,x in enumerate(eps,1))
    checkpoints=[]
    for i in range(n+1):
        p=T/'checkpoints'/f'u{i:03d}.pt'
        h=sha(p)
        assert h==read(p.with_suffix('.json'))['sha256']
        checkpoints.append(dict(update=i,steps=512*i,sha256=h,selected=int(i==lock['checkpoint'])))
    assert checkpoints[lock['checkpoint']]['sha256']==lock['sha']
    for u in up:
        for r in ('fireboy','watergirl'):
            assert all(float(u[r+'_'+k+'_parameter_change'])>0 for k in ('actor','critic'))
    cost='descent board rise top exit land cost death_cost timeout_cost exit_penalty wait_penalty failed_wait_cost'.split()
    by=defaultdict(list)
    for v in steps:
        by[v['episode']].append(v)
        assert float(v['rf'])==float(v['rw']) and abs(float(v['rf'])-sum(float(v[k]) for k in cost))<1e-6
        assert (float(v['failed_wait_cost'])==-1.)==bool(int(v['cut']) and float(v['death_cost'])==float(v['timeout_cost'])==0)
    assert all(sum(int(v['cut']) for v in g)<=1 for g in by.values())
    for e in eps:
        g=by[e['episode']]
        assert len(g)==int(e['steps']) and int(g[-1]['cut'])==int(bool(int(e['early'])) and e['stage'] in ['1.1','1.2','1.25','1.5','2'])
    out=D/'analysis'
    out.mkdir()
    emit(out/'checkpoints.csv',checkpoints)
    train=[]
    for stage in ['0','0.5','1','1.1','1.2','1.25','1.5','2']:
        a=[e for e in eps if e['stage']==stage]
        g=[v for v in steps if v['stage']==stage]
        ties=sum(bool(e['first_off']) and e['first_off']==e['first_supported'] for e in a)
        train.append(dict(stage=stage,steps=len(g),n=len(a),ties=ties,**{k:sum(int(e[k]) for e in a) for k in 'early wait_ok ride board top safe skill timeout death'.split()},
            **{'sum_'+k:round(sum(float(v[k]) for v in g),5) for k in cost}))
    emit(out/'by_stage.csv',train)
    startrows=[dict(update=i,stage=stage,**starts([v for v in steps if int(v['update'])==i and v['stage']==stage])) for i in range(1,n+1) for stage in ('1','1.1','1.2','1.25','1.5','2')]
    emit(out/'openings.csv',startrows)
    vals=[dict(update=v['update'],stage=stage,**starts(data(T/'validation'/('u%03d'%int(v['update']))/('s'+stage)/'sample/actions.csv'))) for v in data(T/'progress.csv') for stage in ('1','1.1','1.2','1.25','1.5','2')]
    emit(out/'validation_openings.csv',vals)
    boards=[]
    for e in eps:
        if e['stage'] not in ('1.1','1.2','1.25','1.5','2') or not int(e['board']):continue
        g=by[e['episode']]
        j=next(i for i,v in enumerate(g) if float(v['board'])>0)
        boards.append(dict(**{k:e[k] for k in 'episode update stage variant first_off first_supported ride_frames overlap wait_ok top skill'.split()},
            board_step=j+1,water_at_board=g[j]['wa'],water_next=g[j+1]['wa'] if j+1<len(g) else None,
            still_supported_next=int(g[j+1]['ride']) * int(g[j+1]['support']) if j+1<len(g) else None))
    # An off tick after boarding need not mean the policy saw contact before its decision.
    timing=[]
    for e in eps:
        if e['stage'] not in ('1.1','1.2','2') or e['wait_ok']!='1':continue
        g=by[e['episode']]
        before=(int(e['first_off'])-1)//8
        timing.append(dict(episode=e['episode'],update=e['update'],stage=e['stage'],variant=e['variant'],support=e['first_supported'],off=e['first_off'],decision_frame=before*8,
            saw_ride_before_off_step=int(g[before]['ride_before']),off_step_fa=g[before]['fa'],skill=e['skill'],top=e['top'],safe=e['safe']))
    if timing:emit(out/'release_timing.csv',timing)
    if boards:emit(out/'boards.csv',boards)
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    a=[x for x in startrows if x['stage']=='1.1' and x['n']]
    for k,name,c in [('hold_p','Fireboy keeps button','#bd4529'),('wp2','Watergirl moves right','#057f9d'),('wp5','Watergirl jumps right','#6d60a1')]:
        axs[0,0].plot([x['update'] for x in a],[100*x[k] for x in a],'o-',label=name,color=c)
    axs[0,0].set_title('Short wait first decision probability (%)')
    for r,c in [('fireboy','#bd4529'),('watergirl','#057f9d')]:
        for ax,k,title in [(axs[0,1],'entropy','Training action entropy'),(axs[1,0],'approx_kl','Approximate KL')]:
            ax.plot(range(1,n+1),[float(x[r+'_'+k]) for x in up],'o-',color=c,label=r.title())
            ax.set_title(title)
    for k,c in [('1.1','#bd4529'),('1.2','#6d60a1'),('2','#057f9d')]:
        b=[e for e in eps if e['stage']==k]
        g=Counter(e['update'] for e in b)
        y=[100*sum(int(e['early']) for e in b if int(e['update'])==i)/g[str(i)] if g[str(i)] else math.nan for i in range(1,n+1)]
        axs[1,1].plot(range(1,n+1),y,'o-',color=c,label={'1.1':'Short','1.2':'Medium','2':'S2'}[k])
    axs[1,1].set_title('Early release per completed episode (%)')
    for ax in axs.flat:
        ax.grid(alpha=.18)
        ax.legend(fontsize=8)
        ax.set_xlabel('PPO update')
    fig.savefig(out/'training_curves.png',dpi=160)
    print('verified',n,'updates',len(steps),'steps',len(eps),'complete episodes, board events',len(boards))
if __name__=='__main__':run()
