"""One independent pair. No actions except PPO samples enter the two buffers."""
from exit_eval import *
import time,copy
from ippo_core import compute_gae
DEST=Z/'train'
def exit_sources():
    return {**sources_b(),**{p:sha(p) for p in ['exit_diagnose.py','exit_env.py','exit_eval.py','exit_train.py']}}
def restore_exit(u):
    p=DEST/'checkpoints'/f'u{u:02d}.pt'
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,c=IndependentPPO.load(p)
    assert c['run_config']['pure_rl'] and c['run_config']['sources']==exit_sources() and c['steps']==u*512 and c['updates']==u
    return q
def candidate(g):
    v=g['stages'];k=g['current'];s=v[k]['sample']
    return [v[4]['sample']['strict_assist'] if 4 in v else 0,k,s['skill'],v[0]['sample']['skill']+v[1]['sample']['skill'],v[1]['sample']['top'],v[k]['max']['skill'],-g['update']]
def fit():
    protect_safe()
    assert read(PLAN2)==json.loads(json.dumps(SETTINGS))
    chosen=read(Z/'selected_initial.json')['selected']
    q=build(chosen['label'])
    assert digest(q)==chosen['weights']
    DEST.mkdir()
    initp=None if chosen['label']=='fresh' else TRAIN/'checkpoints'/(chosen['label']+'.pt')
    cfg=dict(seed=2026,base=BASE,initial=chosen,source=str(initp) if initp else 'random',parent_sha=sha(initp) if initp else None,features=q.feature_names,pure_rl=True,optimizer='fresh Adam',settings=read(PLAN2),sources=exit_sources(),torch=str(torch.__version__))
    with long_session() as s:
        cfg['chrome']=s.b.version
        save(DEST/'effective_config.json',cfg)
        checkpoint(q,DEST,0,cfg)
        eps,steps,updates,progress,advlog=[Log(DEST/(n+'.csv')) for n in ('episodes','steps','updates','progress','advantages')]
        seed(2026);rng=random.Random(2026)
        ep=val=best=None;hist=[];trained=[]
        stage=streak=stall=0
        for u in range(1,41):
            buf={r:Rollout(512,120) for r in ROLES}
            assert not np.shares_memory(buf[F].rewards,buf[W].rewards)
            group=[];agg=Counter()
            for j in range(512):
                if ep is None:
                    k=stage if not stage or rng.random()<.75 else rng.randrange(stage)
                    ep=begin_exit(s,k,rng.randrange(3))
                    credit=Counter()
                obs=ep.obs
                with torch.no_grad():info=stats(q,obs)
                act,lp,v=q.act(obs)
                z,re,end=take(ep,act,len(trained)+1,info)
                steps.add(dict(update=u,joint_step=(u-1)*512+j+1,**z))
                nv=dict.fromkeys(ROLES,0.) if end else q.values(ep.obs)
                roll(buf,obs,act,lp,v,re,nv,end)
                for key in CAP2:credit['credit_'+key]+=z[key]
                for key in [*CAP2,'cost','death_cost','timeout_cost','rf','rw']:agg[key]+=z[key]
                if end:
                    row=dict(episode=len(trained)+1,update=u,**ep.result(),**credit)
                    trained.append(row);eps.add(row);group.append(row)
                    ep=None
            for r,b in buf.items():
                av,ret=compute_gae(b.rewards,b.values,b.next_values,b.terminated,b.truncated,PPO.gamma,PPO.gae_lambda)
                assert np.isfinite(av).all()
                advlog.add(dict(update=u,agent=r,mean=float(av.mean()),sd=float(av.std()),min=float(av.min()),max=float(av.max()),value=float(b.values.mean()),target=float(ret.mean())))
            info=q.update(buf)
            for r in ROLES:
                for key,x in info[r].items():
                    assert np.isfinite(x);agg[r+'_'+key]=x
                for key in ('actor','critic'):assert info[r][key+'_parameter_change']>0
                for j in range(6):agg[r+'_a'+str(j)]=float(np.mean(buf[r].actions==j))
            updates.add(dict(update=u,steps=u*512,current=stage,**agg,**{'complete_'+k:v for k,v in summarize(group).items()}))
            checkpoint(q,DEST,u,cfg)
            print('update',u,'S',stage,'episodes',len(trained),'rollout',len(group),'skills',total(group,'skill'),'top',total(group,'top'),flush=True)
            if (Z/'pause_requested').exists():
                print('paused after',u,flush=True)
                while (Z/'pause_requested').exists():time.sleep(2)
            if u%5:continue
            # Preserve the partially completed episode on the first page.
            if val is None:val=copy.copy(s);val.open()
            d=DEST/'validation'/f'u{u:02d}'
            copies=digest(q)
            sets={k:pair(val,q,d,k,12,92026) for k in sorted({0,1,stage})}
            assert digest(q)==copies
            g=dict(update=u,current=stage,stages=sets)
            g['rank']=candidate(g);hist.append(g)
            if best is None or g['rank']>best['rank']:best=g;stall=0
            else:stall+=1
            active=sets[stage]['sample']
            streak=streak+1 if active['skill']>=9 else 0
            up=stage<4 and streak>=2
            measure=['skill','top','board','operated','operated'][stage]
            stop=stall>=4 or (len(hist)>=3 and all(y['current']==stage and y['stages'][stage]['sample'][measure]==0 for y in hist[-3:]))
            diag='-'
            if stall>=2 or stop:
                diag=['shelf success not improving','ride lost' if active['top']<6 else 'exit after top','incomplete boarding or release','check switch contacts','incomplete transfer'][stage]
                print('review',diag,active['early'],active['released'],active['top'],active['skill'],flush=True)
            progress.add(dict(update=u,current=stage,s0=sets[0]['sample']['skill'],s1_top=sets[1]['sample']['top'],s1_success=sets[1]['sample']['skill'],success=active['skill'],streak=streak,stalled=stall,advance=up,stop=stop and not up,best=best['update'],diagnosis=diag))
            save(d/'decision.json',g)
            print('validation',u,'current',stage,'streak',streak,'best',best['update'],'advance',up,flush=True)
            if up:stage+=1;streak=stall=0
            elif stop:break
        p=DEST/'checkpoints'/('u%02d.pt'%best['update'])
        result=dict(steps=u*512,updates=u,by_stage=dict(Counter(v['stage'] for v in trained)),completed=summarize(trained),partial=ep.result() if ep else None,gates=hist,best=best['update'],sha=sha(p))
        save(DEST/'training_summary.json',result)
        print('finished',u,best['update'],sha(p),flush=True)
def lock_exit():
    g=read(DEST/'training_summary.json')
    q=restore_exit(g['best'])
    with long_session() as s:
        pair4=[check_policy(s,net,Z/'transfer',4,pol,12,92026) for net,pol in [(q,'sample'),(None,'random')]]
    a,b=[v['strict_assist'] for v in pair4]
    save(Z/'locked.json',dict(checkpoint=g['best'],sha=g['sha'],weights=digest(q),sample=a,random=b,needs_audit=a>=2 and a>b,test=SETTINGS['test']))
    print('stage4',a,b)
if __name__=='__main__':
    if sys.argv[1]=='train':fit()
    lock_exit()

