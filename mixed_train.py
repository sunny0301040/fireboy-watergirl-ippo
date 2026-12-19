"""Mixed curriculum. Each decision is a joint sample from one PPO pair."""
from mixed_eval import *
def sources_m():
    return {**exit_sources(),**{p:sha(p) for p in ['mixed_env.py','mixed_eval.py','mixed_train.py']}}
def restore_m(u):
    p=TR/'checkpoints'/f'u{u:02d}.pt'
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,c=IndependentPPO.load(p)
    assert c['run_config']['pure_rl'] and c['run_config']['sources']==sources_m()
    assert c['steps']==u*512 and c['updates']==u and q.obs_dim==122
    return q
def validate_train(s,q,d,u):
    h=digest(q)
    before=torch.get_rng_state()
    g=validation(s,q,d,VAL)
    assert digest(q)==h and torch.equal(before,torch.get_rng_state())
    result=dict(update=u,rank=rank(g),stages=g)
    save(d/'decision.json',result)
    return result
def fit_m():
    protect()
    assert not TR.exists()
    assert read(M/'protocol.json')==json.loads(json.dumps(PROTO_M))
    assert 'OK' in (M/'tests.log').read_text(encoding='utf-8')
    pick=read(M/'initial.json')['selected']
    q=make(pick['label'])
    assert digest(q)==pick['weights']
    TR.mkdir()
    cfg=dict(seed=2026,base=BASE,pure_rl=True,initial=pick,features=q.feature_names,optimizer='new independent Adam',sources=sources_m(),settings=read(M/'protocol.json'),torch=str(torch.__version__))
    with long_session() as s:
        cfg['chrome']=s.b.version
        save(TR/'effective_config.json',cfg)
        checkpoint(q,TR,0,cfg)
        eps,steps,updates,progress,advlog,choices=[Log(TR/(n+'.csv')) for n in ('episodes','steps','updates','progress','advantages','schedule')]
        seed(2026);rng=random.Random(2026);counts=Counter()
        ep=val=best=None;hist=[];trained=[]
        for u in range(1,41):
            buf={r:Rollout(512,122) for r in ROLES}
            assert not np.shares_memory(buf[F].rewards,buf[W].rewards)
            group=[];agg=Counter()
            for j in range(512):
                idx=(u-1)*512+j+1
                assert sum(counts.values())==idx-1
                if ep is None:
                    k=plan(counts)
                    var=rng.randrange(3)
                    choices.add(dict(episode=len(trained)+1,first=idx,stage=k,variant=var,**{'need'+str(l):round((idx-1)*WEIGHT[l]/10-counts[l],2) for l in ST}))
                    ep=begin(s,k,var);credit=Counter()
                ob=expand_obs(ep.obs)
                with torch.no_grad():info=stats(q,ob)
                act,lp,v=q.act(ob)
                z,re,end=take_m(ep,act,len(trained)+1,info)
                counts[k]+=1
                steps.add(dict(update=u,joint_step=idx,**z))
                nv=dict.fromkeys(ROLES,0.) if end else q.values(expand_obs(ep.obs))
                roll(buf,ob,act,lp,v,re,nv,end)
                credit.update({'credit_'+key:z[key] for key in CAP2})
                agg.update({key:z[key] for key in [*CAP2,'cost','death_cost','timeout_cost','rf','rw']})
                if end:
                    row=dict(episode=len(trained)+1,update=u,**ep.result(),**credit)
                    trained.append(row);eps.add(row);group.append(row)
                    ep=None
            for r,b in buf.items():
                assert b.size==512
                av,ret=compute_gae(b.rewards,b.values,b.next_values,b.terminated,b.truncated,PPO.gamma,PPO.gae_lambda)
                assert np.isfinite(av).all()
                advlog.add(dict(update=u,agent=r,mean=float(av.mean()),sd=float(av.std()),min=float(av.min()),max=float(av.max()),value=float(b.values.mean()),target=float(ret.mean())))
            info=q.update(buf)
            for r in ROLES:
                for key,x in info[r].items():
                    assert np.isfinite(x);agg[r+'_'+key]=x
                for key in ('actor','critic'):
                    assert info[r][key+'_parameter_change']>0
                    w=getattr(q.models[r],key)[0].weight.detach()[:,120:]
                    agg[r+'_'+key+'_new_input_norm']=float(w.norm())
                    assert agg[r+'_'+key+'_new_input_norm']>0
                for j in range(6):agg[r+'_a'+str(j)]=float(np.mean(buf[r].actions==j))
            updates.add(dict(update=u,steps=u*512,**{'s'+str(l):counts[l] for l in ST},**agg,**{'complete_'+key:v for key,v in metrics(group).items()}))
            checkpoint(q,TR,u,cfg)
            print('update',u,'counts',dict(counts),'episodes',len(trained),'top',total(group,'top'),'skills',[sum(x['skill'] for x in group if x['stage']==l) for l in ST],flush=True)
            if u%5:continue
            # The training page stays frozen. The second page shares one browser and runs serially.
            if val is None:
                val=copy.copy(s)
                val.open()
            d=TR/'validation'/f'u{u:02d}'
            g=validate_train(val,q,d,u)
            hist.append(g)
            if best is None or g['rank']>best['rank']:best=g
            line=dict(update=u,best=best['update'])
            for l in ST:
                key=str(l)
                line['steps'+key]=counts[l]
                for pol in ('sample','max'):
                    for item in ['skill','safe','top','early_exit','released']:
                        line[pol+'_'+item+key]=g['stages'][key][pol][item]
            progress.add(line)
            print('validation',u,g['rank'],'best',best['update'],flush=True)
        p=TR/'checkpoints'/('u%02d.pt'%best['update'])
        assert sum(counts.values())==20480
        assert total(trained,'steps')+(ep.e.steps if ep else 0)==20480
        result=dict(steps=20480,updates=40,by_stage={str(k):counts[k] for k in ST},completed=metrics(trained),partial=ep.result() if ep else None,validations=hist,best=best['update'],sha=sha(p))
        save(TR/'training_summary.json',result)
        lock=dict(checkpoint=best['update'],sha=sha(p),weights=digest(restore_m(best['update'])),test=PROTO_M['test'],rank=best['rank'])
        save(M/'locked.json',lock)
        print('locked',lock,flush=True)
def independent():
    lock=read(M/'locked.json')
    q=restore_m(lock['checkpoint'])
    assert digest(q)==lock['weights']
    assert lock['test']==[112026,112055] and lock['sha']==sha(TR/'checkpoints'/('u%02d.pt'%lock['checkpoint']))
    out=[]
    with long_session() as s:
        for k in (*ST,2,3,4):
            for pol in ('sample','max','random'):
                g=evaluate_m(s,None if pol=='random' else q,M/'test',k,pol,30,TEST)
                out.append(g)
    assert sum(i['n'] for i in out)==540 and digest(q)==lock['weights']
    save(M/'test_complete.json',dict(unchanged=True,results=out))
    print('completed 540',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='train':fit_m()
    elif sys.argv[1]!='test':raise ValueError()
    independent()

