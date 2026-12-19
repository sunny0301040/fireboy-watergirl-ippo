from adaptive_browser import *
from verify_adaptive_lift import COOP,controls,baseline
import shutil
@torch.no_grad()
def resume(s,q,base,m,policy='sample',test=False):
    d=base/(m+'_'+policy)
    if (d/'summary.json').exists():return
    if not d.exists():return evaluate(s,q,base,m,policy,test)
    a=rows(d/'episodes.csv')
    old=rows(d/'actions.csv')
    assert [int(r['seed']) for r in a]==list(range(62026,62026+len(a)))
    assert total(a,'steps')==len(old) and total(a,'frames')==total(old,'frames')
    backup=OUT/('pause_'+m+'_'+str(len(a)))
    if not backup.exists():shutil.copytree(d,backup)
    tot=Counter()
    for k in 'fw':
        tot[k+'rightjump']=sum(y[k+'action']=='5' for y in old)
        for key in ['release','bank_retry','hold_frames','ground','retry']:tot[k+key]=total(old,k+key)
    for b in a:
        for key in ['steps','frames','init_frames','fireboy','watergirl','both','death','timeout','win','contacts','operations','assists','fgoo','wgoo','fbank','wbank']:b[key]=int(b[key])
        for key in ['fjump_x','wjump_x','fjump_vx','wjump_vx']:b[key]=float(b[key]) if b[key] else None
    class Append:
        def __init__(self,p,keys):
            self.f=p.open('a',encoding='utf8',newline='')
            self.w=csv.DictWriter(self.f,fieldnames=keys)
        def add(self,row):
            self.w.writerow(row);self.f.flush()
    eps=Append(d/'episodes.csv',list(a[0]));x=Append(d/'actions.csv',list(old[0]))
    print('resuming',m,len(a)+1)
    for i in range(len(a),30):
        n=(62026 if test else 12026)+i
        seed(n)
        ep=start(s,m,i+1,n)
        state=features(ep)
        while True:
            act=q.act(ep.obs,deterministic=policy=='max')[0] if q else ep.e.action_space.sample()
            z=trace(ep,act)
            for r,k in zip(ROLES,'fw'):
                prob=q.models[r].distribution(torch.from_numpy(ep.obs[r])).probs.numpy() if q else np.ones(6)/6
                z.update({k+str(j):float(v) for j,v in enumerate(prob)})
                if ep.e.steps==0:state.update({k+'p'+str(j):float(v) for j,v in enumerate(prob)})
                tot[k+'rightjump']+=int(act[ROLES.index(r)]==5)
            _,end,t=ep.step(act)
            attach(z,ep)
            x.add(dict(seed=n,**z,**t))
            for k in 'fw':
                for key in ['release','bank_retry','hold_frames','ground','retry']:tot[k+key]+=t[k+key]
            if end:break
        eps.add(dict(**ep.row,**state));a.append(ep.row)
    v=summarise(a)
    for k in 'fw':
        for key in ['jump_vx','jump_x']:v[k+key]=avg([b for b in a if b[k+key]!=None],k+key)
        v[k+'bank']=total(a,k+'bank')
    save(d/'summary.json',dict(model=base.name,policy=policy,mode=m,**v,**tot))
    print(base.name,m,policy,*[v[k] for k in ['fireboy','watergirl','both','death','timeout']],flush=True)
    return v

if __name__=='__main__':
    fixed=read(OUT/'lock.json');label=fixed['label']
    assert sha(T/'checkpoints'/(label+'.pt'))==fixed['sha']
    q=restore(label)
    with long_session() as s:
        with frozen(q):
            for m in ['pool',*SPEC,'early','origin']:
                for pol in (['sample','max'] if m in ('pool','early','origin') else ['sample']):
                    resume(s,q,OUT/'test'/label,m,pol,True)
        COOP.mkdir()
        controls(s)
        baseline(s)

