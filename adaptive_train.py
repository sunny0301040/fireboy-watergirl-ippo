from adaptive_eval import *
from contextlib import contextmanager
T=OUT/'train'
PLAN=OUT/'protocol.json'
def fingerprints():
    return {**version(),**{k:sha(k) for k in ('adaptive_env.py','adaptive_eval.py','adaptive_train.py')}}
@contextmanager
def frozen(q):
    py=random.getstate();npst=np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        for net in q.models.values():net.eval()
        try:yield
        finally:
            for net in q.models.values():net.train()
            random.setstate(py);np.random.set_state(npst)
def summary(base,m):return read(base/(m+'_sample')/'summary.json')
def choose():
    def score(l):
        b=OUT/'diagnosis'/l
        return [summary(b,'pool')['both'],read(b/'pool_max/summary.json')['both'],summary(b,'early')['both'],summary(b,'origin')['both'],sum(summary(b,'origin')[r] for r in ROLES)]
    return max(('A','B'),key=score)
def train():
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()==BASE
    assert choose()=='A'
    plan=read(PLAN);levels=plan['levels']
    assert len(list((OUT/'diagnosis').glob('*/*/summary.json')))==48
    seed(2026);rng=random.Random(2026)
    q=candidates()['A']
    d=T;d.mkdir()
    cfg=dict(base=BASE,argv=sys.argv,pure_rl=True,seed=2026,source=str(OLD),hash=sha(OLD),sources=fingerprints(),schema='jump116_clock1200_v1',features=q.feature_names,ppo=asdict(CFG),reward=REWARD,rollout=512,repeat=8,plan=plan,custom=SPEC,phases=PHASES,limits=LIMIT)
    save(d/'effective_config.json',cfg)
    checkpoint(q,d,0,cfg)
    eps,steps,updates,gates=[Log(d/(n+'.csv')) for n in ('episodes','steps','updates','gates')]
    ep=None;a=[];frames=0
    level=1;passed=bad=0;reason='budget'
    with session() as s:
        for u in range(1,41):
            buf={r:Rollout(512,116) for r in ROLES}
            group=[];agg=Counter()
            for j in range(512):
                if ep is None:
                    slot=rng.choices([0,1,2],plan['mix'])[0]
                    if slot==0:m='pool' if level==1 or rng.random()<.7 else rng.choice(levels[1:level])
                    else:m=levels[min(level+slot-1,len(levels)-1)]
                    i=len(a)+1
                    ep=start(s,m,rng.randrange(3)+1 if m=='pool' else i)
                    ep.row['episode']=i
                obs=ep.obs
                acts,logs,val=q.act(obs)
                z=trace(ep,acts)
                reward,end,t=ep.step(acts)
                attach(z,ep)
                steps.add(dict(update=u,**z,**t))
                frames+=t['frames']
                for k,v in t.items():
                    if k!='reason':agg[k]+=v
                nv=q.values(ep.obs) if not end else dict.fromkeys(ROLES,0.)
                for i,r in enumerate(ROLES):buf[r].add(obs[r],acts[i],logs[r],val[r],reward,nv[r],end,False)
                if end:
                    eps.add(ep.row);group.append(ep.row);a.append(ep.row);ep=None
            stats=q.update(buf)
            for r in ROLES:
                for k,v in stats[r].items():
                    assert np.isfinite(v)
                    agg[r+'_'+k]=v
                for k in ['actor','critic']:assert stats[r][k+'_parameter_change']>0
                for j in range(6):agg[r+'_a'+str(j)]=float(np.mean(buf[r].actions==j))
            updates.add(dict(update=u,level=level,steps=u*512,**agg,**{'complete_'+k:v for k,v in summarise(group).items()}))
            print('update',u,frames,len(a),sum(y['both'] for y in a),flush=True)
            if u%5:continue
            checkpoint(q,d,u,cfg)
            target=levels[level]
            base=OUT/'validation'/f'u{u:02d}'
            with frozen(q), session() as valenv:
                vs={m:evaluate(valenv,q,base,m) for m in dict.fromkeys(['pool',target,'fartherF','flightF'])}
            p=vs['pool']['both'];c=vs[target]['both']
            bad=bad+1 if p<10 else 0
            passed=passed+1 if min(p,c)>=12 else 0
            action='hold'
            if bad>=2:reason=action='stop_retention'
            elif passed>=2 and level<len(levels)-1:
                level+=1;action='promote'
            gates.add(dict(u=u,target=target,pool=p,current=c,passed=passed,bad=bad,action=action))
            print('gate',u,target,p,c,action,flush=True)
            if action=='promote':passed=0
            if bad>=2:break
    save(d/'training_summary.json',dict(steps=u*512,frames=frames,updates=u,completed=summarise(a),partial=ep.row if ep else None,reason=reason))
def rank(base):
    p,f,g=[summary(base,m)['both'] for m in ('pool','fartherF','flightF')]
    return [int(p>=12),min(f,g),f+g,p]
def lock():
    z=read(T/'training_summary.json')
    scores={'u00':rank(OUT/'diagnosis/A')}
    for u in range(5,z['updates']+1,5):
        k=f'u{u:02d}';scores[k]=rank(OUT/'validation'/k)
    label=max(scores,key=scores.get)
    p=T/'checkpoints'/(label+'.pt')
    print(scores,label)
    save(OUT/'lock.json',dict(scores=scores,label=label,sha=sha(p)))
def restore(label):
    p=T/'checkpoints'/(label+'.pt')
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,ck=IndependentPPO.load(p)
    assert ck['run_config']['sources']==fingerprints() and ck['run_config']['hash']==HASH
    return q
def assess():
    fixed=read(OUT/'lock.json')
    label=fixed['label']
    assert sha(T/'checkpoints'/(label+'.pt'))==fixed['sha']
    last="u%02d"%read(T/'training_summary.json')['updates']
    for name in dict.fromkeys([label,last]):
        if name=='u00':continue
        q=restore(name)
        with frozen(q),session() as s:
            for m in ['pool',*SPEC,'early','origin']:
                for pol in (['sample','max'] if m in ('pool','early','origin') else ['sample']):
                    base=OUT/'validation'/name
                    if not (base/(m+'_'+pol)/'summary.json').exists():evaluate(s,q,base,m,pol)
    q=restore(label)
    with frozen(q),session() as s:
        for m in ['pool',*SPEC,'early','origin']:
            for pol in (['sample','max'] if m in ('pool','early','origin') else ['sample']):
                evaluate(s,q,OUT/'test'/label,m,pol,True)
if __name__=='__main__':
    {'train':train,'lock':lock,'assess':assess}[sys.argv[1]]()

