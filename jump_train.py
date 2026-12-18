from jump_env import *
def version():
    return {**sources(),**{k:sha(k) for k in ['jump_env.py','jump_train.py','jump_eval.py']}}
def checkpoint(q,d,u,cfg):
    p=d/'checkpoints'/f'u{u:02d}.pt'
    q.save(p,steps=u*512,updates=u,run_config=cfg)
    save(p.with_suffix('.json'),dict(sha256=sha(p)))
    with torch.random.fork_rng(devices=[]):
        b,_=IndependentPPO.load(p)
        for r in ROLES:
            assert all(torch.equal(t,b.models[r].state_dict()[k]) for k,t in q.models[r].state_dict().items())
def load(p):
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,c=IndependentPPO.load(p)
    assert c['run_config']['sources']==version() and c['run_config']['pure_rl']
    return q
def train(stage):
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()==BASE
    assert read(D/'pass.json')['source']==HASH and len(rows(D/'reset_verified.csv'))==180
    assert stage in ['round1','round2']
    plan=read(D/('protocol.json' if stage=='round1' else 'second.json'))
    seed(2026);rng=random.Random(2026)
    old,q=migrate()
    path=OLD
    if stage=='round2':
        path=D/plan['start']
        assert path.parent==D/'round1/checkpoints' and (D/'round1/training_summary.json').exists()
        q=load(path)
    d=D/stage;d.mkdir()
    cfg=dict(base=BASE,argv=sys.argv,pure_rl=True,seed=2026,source=str(path),hash=sha(path),sources=version(),schema='jump116_clock1200_v1',features=q.feature_names,ppo=asdict(CFG),reward=REWARD,rollout=512,repeat=8,plan=plan,custom=STARTS,phases=PHASES,limits={**LIMIT,**{m:32 if m=='near' else 64 for m in STARTS}})
    save(d/'effective_config.json',cfg)
    checkpoint(q,d,0,cfg)
    eps,steps,updates=[Log(d/(n+'.csv')) for n in ('episodes','steps','updates')]
    ep=None;a=[];frames=0
    with session() as s:
        for u in range(1,41):
            buf={r:Rollout(512,116) for r in ROLES}
            group=[];agg=Counter()
            for j in range(512):
                if ep is None:
                    cat=rng.choices(['pool','early','origin'],plan['curriculum'])[0]
                    m=rng.choice({'pool':['pool','pool','pool','near','near'],'early':['early','approach','running','air'],'origin':['origin']}[cat])
                    ep=s.start(m,len(a)+1,rng.randrange(3) if m=='pool' else 0)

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
                for k in ['actor','critic']:
                    norm=float(getattr(q.models[r],k)[0].weight[:,108:].detach().norm())
                    assert norm>0 and stats[r][k+'_parameter_change']>0
                    agg[r+'_'+k+'_new_norm']=norm
                for j in range(6):agg[r+'_a'+str(j)]=float(np.mean(buf[r].actions==j))
            updates.add(dict(update=u,steps=u*512,**agg,**{'complete_'+k:v for k,v in summarise(group).items()}))
            if u==1 or u%5==0:checkpoint(q,d,u,cfg)
            print(stage,u,frames,len(a),Counter(x['mode'] for x in a if x['both']),flush=True)
    save(d/'training_summary.json',dict(steps=20480,frames=frames,updates=40,completed=summarise(a),partial=ep.row if ep else None))
if __name__=='__main__':train(sys.argv[1])

