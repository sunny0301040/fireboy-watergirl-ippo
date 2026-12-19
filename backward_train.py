"""Adaptive backward training. One browser, no expert actions or behavior cloning."""
from backward_eval import *
from backward_physics import protect_old
import copy
TRAIN=NEW/'train'
def sources_b():
    return {**code(),**{p:sha(p) for p in ['backward_assist.py','backward_env.py','backward_eval.py','backward_train.py','backward_physics.py','adaptive_train.py']}}
def restore_b(u):
    p=TRAIN/'checkpoints'/f'u{u:02d}.pt'
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,c=IndependentPPO.load(p)
    assert c['run_config']['pure_rl'] and c['run_config']['sources']==sources_b()
    return q
def train():
    protect_old()
    init=read(NEW/'init_selection.json')
    selected=init['selected']
    q=model(selected['label'])
    assert digest(q)==selected['weights']
    assert read(PROT)==json.loads(json.dumps(PROTO))
    TRAIN.mkdir()
    cfg=dict(pure_rl=True,sources=sources_b(),initial=init,base=BASE,optimizer='fresh Adam',settings=read(PROT),features=q.feature_names,python=sys.version,torch=str(torch.__version__))
    with long_session() as s:
        cfg['chrome']=s.b.version
        save(TRAIN/'effective_config.json',cfg)
        checkpoint(q,TRAIN,0,cfg)
        eps,actions,updates,decisions=[Log(TRAIN/(n+'.csv')) for n in ('episodes','steps','updates','progress')]
        phase=1;streak=stale=0
        best=None;ep=None;val=None
        a=[];gates=[];rng=random.Random(2026);seed(2026)
        for u in range(1,41):
            buf={r:Rollout(512,120) for r in ROLES}
            assert not np.shares_memory(buf[F].rewards,buf[W].rewards)
            group=[];acc=Counter()
            for j in range(512):
                if ep is None:
                    k=phase if phase==1 or rng.random()<.75 else rng.randrange(1,phase)
                    ep=lesson(s,k)
                    c=Counter()
                obs=ep.obs
                act,lp,v=q.act(obs)
                z,re,end=step(ep,act,len(a)+1)
                actions.add(dict(update=u,**z))
                assert re[F]==re[W]
                for key in CAP:c['credit_'+key]+=z[key]
                for key in [*CAP,'cost','death_cost','timeout_cost','rf','rw']:acc[key]+=z[key]
                nv=dict.fromkeys(ROLES,0.) if end else q.values(ep.obs)
                roll(buf,obs,act,lp,v,re,nv,end)
                if end:
                    row=dict(episode=len(a)+1,update=u,**ep.result(),**c)
                    eps.add(row);a.append(row);group.append(row);ep=None
            stats=q.update(buf)
            for r in ROLES:
                for k,x in stats[r].items():
                    assert np.isfinite(x);acc[r+'_'+k]=x
                for k in ('actor','critic'):assert stats[r][k+'_parameter_change']>0
                for j in range(6):acc[r+'_a'+str(j)]=float(np.mean(buf[r].actions==j))
            updates.add(dict(update=u,steps=u*512,stage=phase,**acc,**{'complete_'+k:v for k,v in totals(group).items()}))
            checkpoint(q,TRAIN,u,cfg)
            print('train',u,phase,len(a),*[total(a,k) for k in ['released','top','safe','skill','strict_assist']],flush=True)
            if u%5:continue
            # If a rollout split an episode, preserve the frozen page, and validate
            # on a second page in the same browser. No actions run concurrently.
            if ep is not None and val is None:
                val=copy.copy(s);val.open()
            ctx=val if val else s
            d=TRAIN/'validation'/f'u{u:02d}'
            sample,maximum=[evaluate_set(ctx,q,d,phase,pol,n,32026) for pol,n in [('sample',10),('max',3)]]
            rank=[phase]+score(sample,maximum)
            gate=dict(update=u,stage=phase,rank=rank,sample=sample,maximum=maximum)
            gates.append(gate)
            if best is None or rank>best['rank']:best=gate;stale=0
            else:stale+=1
            streak=streak+1 if sample['skill']>=7 else 0
            promote=streak>=2 and phase<4
            stop=stale>=4 or (len(gates)>=3 and all(g['stage']==phase and g['sample']['rise']==0 for g in gates[-3:]))
            diag='progress'
            if stale>=2 or stop:
                diag=('no on-board release' if not sample['released'] else 'lost contact before top' if not sample['top'] else 'unsafe exit' if not sample['skill'] else 'skill not stable')
                print('plateau',stale,diag,sample['hold'],sample['ride_frames'],maximum['skill'],flush=True)
            decisions.add(dict(update=u,stage=phase,skill=sample['skill'],max_skill=maximum['skill'],streak=streak,stale=stale,best=best['update'],promote=promote,stop=stop and not promote,diagnosis=diag))
            if promote:
                phase+=1;streak=stale=0
            elif stop:break
        p=TRAIN/'checkpoints'/('u%02d.pt'%best['update'])
        save(TRAIN/'training_summary.json',dict(steps=u*512,updates=u,completed=totals(a),partial_steps=ep.e.steps if ep else 0,gates=gates,best=best['update'],sha=sha(p)))
        print('locked candidate',best['update'],sha(p))
def transfer():
    cfg=read(TRAIN/'training_summary.json')
    q=restore_b(cfg['best'])
    d=NEW/'transfer'
    with long_session() as s:
        m=evaluate_set(s,q,d,4,'sample',10,32026)
        b=evaluate_set(s,None,d,4,'random',10,32026)
    eligible=m['strict_assist']>=2 and m['strict_assist']>b['strict_assist']
    save(NEW/'gate.json',dict(candidate=cfg['best'],sha=cfg['sha'],review_required=eligible,success=m['strict_assist'],random=b['strict_assist'],test_seeds=PROTO['test']))
    print('review_required',eligible,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='train':train()
    transfer()

