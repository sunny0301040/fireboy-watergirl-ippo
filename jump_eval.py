from jump_train import *
@torch.no_grad()
def evaluate(e,label,q,m,policy,test):
    d=D/('test' if test else 'validation')/label/(m+'_'+policy)
    d.mkdir(parents=True)
    eps,x=[Log(d/(n+'.csv')) for n in ('episodes','actions')]
    a=[];maxerr=0.
    for i in range(30 if test else 20):
        n=(52026 if test else 12026)+i
        seed(n)
        ep=e.start(m,i+1,i%3 if m=='pool' else 0,n)
        while True:
            obs={r:v[:q.obs_dim] for r,v in ep.obs.items()} if q else None
            act=q.act(obs,deterministic=policy=='max')[0] if q else ep.e.action_space.sample()
            z=trace(ep,act)
            for r,k in zip(ROLES,'fw'):
                if q:
                    model=q.models[r]
                    v=torch.from_numpy(obs[r])
                    prob=model.distribution(v).probs.numpy()
                    if q.obs_dim>108:
                        ablated=v.clone();ablated[108:]=0
                        z[k+'diff']=float(abs(prob-model.distribution(ablated).probs.numpy()).sum()/2)
                else:prob=np.ones(6)/6
                z.update({k+str(j):float(v) for j,v in enumerate(prob)})
            _,end,t=ep.step(act)
            attach(z,ep)
            x.add(dict(seed=n,**z,**t))
            if end:break
        eps.add(ep.row);a.append(ep.row)
    v=summarise(a)
    save(d/'evaluation_summary.json',dict(argv=sys.argv,policy=policy,model=label,test=test,mode=m,**v))
    print(label,m,policy,*[v[k] for k in ['fireboy','watergirl','both','death','timeout','win']],flush=True)
def batch(stage):
    test=stage=='test'
    if stage=='base':
        old,q=migrate()
        models={'random':None,'pilot2':old,'migrated':q}
    elif test:
        lock=read(D/'lock.json')
        path=D/lock['path']
        assert sha(path)==lock['sha']
        models={'selected':load(path),'random':None}
    else:models={stage+'u'+str(u):load(D/stage/'checkpoints'/f'u{u}.pt') for u in (20,40)}
    for label,q in models.items():
        if q:
            for model in q.models.values():model.eval().requires_grad_(False)
        with session() as e:
            for m in (['pool','early','origin','full'] if test else ['pool','early','origin']):
                for policy in (['max','sample'] if q else ['random']):
                    evaluate(e,label,q,m,policy,test)
def rank(label):
    def get(m,pol='sample'):return read(D/'validation'/label/(m+'_'+pol)/'evaluation_summary.json')
    def n(m):return get(m)['fireboy']+get(m)['watergirl']
    return [int(get('pool','max')['both']>=16 and get('pool')['both']>=9),get('origin')['both'],get('origin','max')['both'],get('early')['both'],get('early','max')['both'],n('origin'),n('early'),get('pool')['both'],-get('origin')['death']]
def lock():
    choices={'migrated':'round1/checkpoints/u00.pt'}
    for stage in ['round1','round2']:
        if (D/stage/'training_summary.json').exists():
            for u in (20,40):choices[stage+'u'+str(u)]=stage+'/checkpoints/u'+str(u)+'.pt'
    scores={k:rank(k) for k in choices}
    best=max(scores,key=scores.get)
    print(scores,best)
    p=choices[best]
    save(D/'lock.json',dict(path=p,sha=sha(D/p),scores=scores))
if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:batch(sys.argv[1])

