"""Precommitted independent evaluation. One native Chrome session, no PPO."""
from wait9b_train import *
from collections import defaultdict
E9=D9/'test'
def plan9():
    groups=[]
    def add(label,stage,models,pol,first,n):
        groups.append(dict(label=label,stage=stage,models=models,policy=pol,first=first,n=n))
    def pair(k,n=3,first=0):
        add('primary',k,['wait8','wait9'],'sample',first,n)
    for k in (2,0,.5,1,1.1,1.2):
        add('primary',k,['wait8','wait9'],'max',0,3)
    for i in range(0,12,3):
        add('primary',2,['wait8','temp_only','wait9'],'sample',i,3)
        if i==0:add('primary',2,['random'],'random',0,6)
        if i<6:
            for k in (1,1.1,1.2,0,.5):pair(k,3,i)
    for i in range(12,30,3):add('primary',2,['wait8','temp_only','wait9'],'sample',i,3)
    # Same ground seeds as primary, full 64 decisions even when a failed wait would normally cut the trial.
    for i in range(0,9,3):add('uncut',2,['wait9'],'sample',i,3)
    for i in range(0,9,3):add('arrival','paired',['early','late'],'sample',i,3)
    for k in (1.25,1.5):
        add('transfer',k,['wait9'],'max',0,3)
        add('transfer',k,['wait9'],'sample',0,6)
    for i in (6,9):
        for k in (1,1.1,1.2,0,.5):pair(k,3,i)
    for i in range(9,30,3):add('arrival','paired',['early','late'],'sample',i,3)
    for i in range(9,30,3):add('uncut',2,['wait9'],'sample',i,3)
    return groups
@torch.no_grad()
def case(s,q,label,model,k,pol,m,j,log,frame,num):
    seed(m)
    if label=='arrival':
        v,tk=(1,10) if model=='early' else (0,2)
        ep=S2aEpisode(s,1.5,v,m,ticks=tk)
    elif label=='uncut':ep=S2aEpisode(s,2,j,m)
    else:ep=begin7(s,k,j,m)
    key=dict(experiment=label,model=model,policy=pol,seed=m,case_id=num)
    g=[];tick=0
    while True:
        x=view9(ep) if model!='wait8' else observe8(ep)
        h=stats(q,x) if q else None
        a=q.act(x,deterministic=(pol=='max'))[0] if q else tuple(map(int,ep.e.action_space.sample()))
        row,re,end=step9(ep,a,num,h)
        row.setdefault('cut',0);row.setdefault('failed_wait_cost',0.)
        if not h:
            for r in 'fw':
                for i in range(6):row[r+'p'+str(i)]=1/6
                row[r+'V']=None;row[r+'H']=math.log(6)
        log.add(dict(**key,**row));g.append(row)
        if k==2 or label=='arrival':
            for f in ep.frames:
                tick+=1
                frame.add(dict(case_id=num,t=tick,step=len(g),fa=a[0],wa=a[1],b22=f['b22'],fx=f[F]['x'],wx=f[W]['x'],wy=f[W]['y'],wvy=f[W]['vy'],lift=f['lift'],support=f[W]['support'],mounted=int(supported(f))))
        if end:break
    data=result9(ep,g)
    return dict(**key,**data,hold_p=g[0]['fp0']+g[0]['fp2'],cut=sum(z['cut'] for z in g),steps_w_jump=sum(z['jump_action'] for z in g),saw_wait=int(bool(data['wait_ok'] and data['seen_at_release'])))
@torch.no_grad()
def test9():
    start=time.time()
    lock=read(D9/'locked.json')
    assert lock['test']==TEST9 and sha(pick9(lock['checkpoint']))==lock['sha']
    q=load9(lock['checkpoint']);cold=load9(0);base=w8.restore_3(3)
    assert digest(q)==lock['weights'] and digest(base)==read(w8.D/'locked.json')['weights']
    assert not any(audit9(base,cold).values())
    models=dict(wait8=base,wait9=q,temp_only=cold,random=None,early=q,late=q)
    before=[digest(x) for x in (base,cold,q)]
    groups=plan9()
    E9.mkdir()
    save(E9/'plan.json',dict(source=sha('wait9b_test.py'),lock=lock,groups=groups,test=TEST9,arrival=213026,deadline=TEST_END,
        procedure='Budget stop on complete groups. All policies frozen. Max cycles every variant once. Ground paired assessment: actual Wait8 reference, same weights with temperature only, trained Wait9. Uncut revisits matched seeds without termination for pre-contact release.'))
    logs=[Log(E9/(n+'.csv')) for n in ('episodes','actions','frames','batches')]
    ep,act,frames,batch=logs
    count=0;last=0;secs=[]
    with long_session() as s,frozen(q),frozen(cold),frozen(base):
        assert s.b.version==read(D9/'protocol.json')['chrome']
        for num,b in enumerate(groups,1):
            length=b['n']*len(b['models'])
            reserve=length*(max(10,np.mean(secs[-30:])*1.3) if secs else 14)+25
            if time.time()+reserve>TEST_END or (D9/'PAUSE').exists():break
            t0=time.time()
            results=[]
            for i in range(b['first'],b['first']+b['n']):
                m=(213026 if b['label']=='arrival' else TEST9)+i
                for model in b['models']:
                    ts=time.time()
                    r=case(s,models[model],b['label'],model,b['stage'],b['policy'],m,i%3,act,frames,count+1)
                    assert not r['strict_assist'] and not r['v2_assist']
                    ep.add(dict(batch=num,**r));results.append(r)
                    count+=1;secs.append(time.time()-ts)
            last=num
            batch.add(dict(batch=num,label=b['label'],k=b['stage'],policy=b['policy'],count=count,seconds=time.time()-t0))
            print('test',num,b['label'],b['stage'],b['policy'],count,'launch,board,wait,skill by model',
                {a:[sum(x[k] for x in results if x['model']==a) for k in ('ground_launch','board','wait_ok','skill')] for a in b['models']},flush=True)
    for log in logs:log.file.close()
    assert before==[digest(x) for x in (base,cold,q)]
    save(E9/'audit.json',dict(unchanged=True,weights=before,episodes=count,batches=last,elapsed=time.time()-start,locked=lock))
    print('evaluation done',count,last,flush=True)
if __name__=='__main__':test9()
