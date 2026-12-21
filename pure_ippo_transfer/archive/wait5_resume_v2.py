"""Continue Wait5 after the visible demo. No training samples from state reconstruction."""
from wait5_train import *

class Append:
    def __init__(self,path,backup):
        shutil.copyfile(path,backup/path.name)
        with path.open(encoding='utf8',newline='') as f:fields=next(csv.reader(f))
        self.file=path.open('a',encoding='utf8',newline='')
        self.writer=csv.DictWriter(self.file,fieldnames=fields)
    def add(self,row):
        assert set(row)==set(self.writer.fieldnames)
        self.writer.writerow(row)
        self.file.flush()

@torch.no_grad()
def recover(s,u,st,history):
    # U007 generated transitions 4095-4096. Only reconstruct unclosed episode in Chrome;
    # match the saved probabilities and physics before resuming. No buffer exists here.
    old=restore_3(u-1)
    snap=torch.load(DT/'checkpoints'/f'u{u-1:03d}.pt',map_location='cpu',weights_only=True)
    tail=history[-st['partial']['steps']:]
    assert len(tail)==2 and tail[0]['step']=='1' and int(tail[-1]['episode'])==st['episodes']+1
    ep=start5(s,st['partial']['stage'],st['partial']['variant'])
    credit=Counter()
    deltas={}
    with frozen(old):
        torch.set_rng_state(snap['torch_rng'])
        # Advance the sample stream without executing any old transitions.
        for _ in range(2*(512-len(tail))):torch.multinomial(torch.ones(1,6),1)
        for row in tail:
            ob=expand_obs(ep.obs)
            act=old.act(ob)[0]
            assert act==(int(row['fa']),int(row['wa'])),(act,row['fa'],row['wa'])
            z,re,end=take_m(ep,act,int(row['episode']),stats(old,ob))
            assert not end
            for name,val in z.items():
                diff=abs(float(row[name])-float(val))
                tol=.005 if name in ('fV','wV') else .0005 if name.startswith(('fp','wp')) or name in ('fH','wH') else 1e-5
                if diff:deltas[name]=max(deltas.get(name,0.),diff)
                assert diff<tol,(name,row[name],val)
            credit.update({'credit_'+key:z[key] for key in CAP2})
            for name in ('exit_penalty','wait_penalty','failed_wait_cost'):credit[name]+=z[name]
        assert ep.result()==st['partial']
    return ep,credit,deltas

def resume():
    assert (D/'PAUSE').is_file() and not (D/'locked.json').exists()
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    cfg=read(DT/'effective_config.json')
    assert cfg['head']==subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()
    u=8
    cp=DT/'checkpoints/u008.pt'
    assert sha(cp)=='ccbb17c84d896a56d37bbf3c74da3aec00aed86ebf5f7f48068dfc7a4feb5ee8'
    st=read(cp.with_name('u008_state.json'))
    q=restore_3(u)
    snap=torch.load(cp,map_location='cpu',weights_only=True)
    assert digest(q)==read(D/'watch_u008_1220_004203/summary.json')['model_hashes']
    assert asdict(q.cfg)==snap['ppo_config'] and all(q.optimizers[r].state for r in ROLES)
    history=rows(DT/'steps.csv')
    trained=rows(DT/'episodes.csv')
    assert len(history)==u*512==snap['steps'] and len(trained)==st['episodes'] and len(rows(DT/'updates.csv'))==u
    counts=Counter({k:st['counts'][str(k)] for k in STG})
    assert counts==Counter(float(r['stage']) for r in history)
    rng=random.Random(2033)
    rstate=st['curriculum_rng']
    rng.setstate((rstate[0],tuple(rstate[1]),rstate[2]))
    hist=[read(DT/'validation/u005/decision.json')]
    best=hist[0]
    val=None
    durations=[]
    spent=cp.stat().st_mtime-(datetime.datetime.fromisoformat(cfg['deadline']).timestamp()-9000)
    assert 4300<spent<4600
    spent+=time.time()-Path('wait5_resume_u008.log').stat().st_ctime+8
    t0=time.time()-spent
    deadline=datetime.datetime.fromtimestamp(t0+9000).astimezone()
    print('U008 verified',counts,'seconds remaining',round(9000-spent),flush=True)
    with long_session() as s:
        assert s.b.version==cfg['chrome']
        ep,credit,deltas=recover(s,u,st,history)
        k=ep.stage
        print('reconstructed 2 decisions and 16 physical frames via U007, no PPO data reused',flush=True)
        print('nonzero differences',deltas,flush=True)
        backup=D/'paused_u008'
        backup.mkdir()
        cfg['resume']=dict(path=str(cp),sha=sha(cp),max_deltas=deltas,source=sha('wait5_resume_v2.py'),spent=spent,deadline=deadline.isoformat(),
            replay='Regenerated two actions from frozen U007 and U007 RNG in native Chrome, actions identical, physics within 1e-5, network deltas recorded. U008 continues from 4097.')
        shutil.copyfile('wait5_resume_v2.py',D/'source/wait5_resume_v2.py')
        save(backup/'resume.json',cfg['resume'])
        eps,steps,updates,progress,advlog,choices=[Append(DT/(n+'.csv'),backup) for n in ('episodes','steps','updates','progress','advantages','schedule')]
        (D/'PAUSE').rename(backup/'PAUSE')
        torch.set_rng_state(snap['torch_rng'])
        random.setstate(snap['python_rng'])
        np.random.seed(2033)
        print('resuming from joint step 4097',deadline,flush=True)
        def validate(u):
            nonlocal val,best
            if val is None:
                val=copy.copy(s);val.open()
            g=validate_3(val,q,DT/'validation'/f'u{u:03d}',u)
            hist.append(g)
            if best is None or g['rank']>best['rank']:best=g
            line=dict(update=u,p_keep=g['p_keep'],best=best['update'],minutes=round((time.time()-t0)/60,2))
            for l in STG:
                key=str(l);line['steps'+key]=counts[l]
                for pol in ('sample','max'):
                    for item in ['skill','safe','top','early_exit','released','ride','wait_ok','early']:
                        line[pol+'_'+item+key]=g['stages'][key][pol][item]
            progress.add(line)
            print('validation',u,g['rank'],'best',best['update'],flush=True)
        reason='budget'
        while u<MAX3:
            if (D/'PAUSE').exists():
                print('Paused at',u,flush=True)
                return
            need=(max(durations[-5:]) if durations else 650)*1.15+420
            if datetime.datetime.now().astimezone()+datetime.timedelta(seconds=need)>deadline:
                reason='deadline reserve';print('deadline reached before update',u+1,flush=True);break
            u+=1;ts=time.time()
            buf={r:Rollout(512,122) for r in ROLES}
            group=[];agg=Counter()
            for j in range(512):
                idx=(u-1)*512+j+1
                assert sum(counts.values())==idx-1
                if ep is None:
                    k=plan_3(counts);var=rng.randrange(3)
                    choices.add(dict(episode=len(trained)+1,first=idx,stage=k,variant=var,**{'need'+str(l):round((idx-1)*WEIGHT_3[l]/10-counts[l],2) for l in STG}))
                    ep=start5(s,k,var)
                    credit=Counter()
                ob=expand_obs(ep.obs)
                with torch.no_grad():info=stats(q,ob)
                act,lp,v=q.act(ob)
                z,re,end=take_m(ep,act,len(trained)+1,info)
                counts[k]+=1
                steps.add(dict(update=u,joint_step=idx,**z))
                nv=dict.fromkeys(ROLES,0.) if end else q.values(expand_obs(ep.obs))
                roll(buf,ob,act,lp,v,re,nv,end)
                credit.update({'credit_'+key:z[key] for key in CAP2})
                credit['exit_penalty']+=z['exit_penalty'];credit['wait_penalty']+=z['wait_penalty']
                credit['failed_wait_cost']+=z['failed_wait_cost']
                agg.update({key:z[key] for key in [*CAP2,'failed_wait_cost','exit_penalty','wait_penalty','cost','death_cost','timeout_cost','rf','rw']})
                if end:
                    row=dict(episode=len(trained)+1,update=u,**ep.result(),**credit)
                    trained.append(row);eps.add(row);group.append(row)
                    ep=None
            for r,b in buf.items():
                assert b.size==512
                av,ret=compute_gae(b.rewards,b.values,b.next_values,b.terminated,b.truncated,PPO_W.gamma,PPO_W.gae_lambda)
                assert np.isfinite(av).all()
                advlog.add(dict(update=u,agent=r,mean=float(av.mean()),sd=float(av.std()),min=float(av.min()),max=float(av.max()),value=float(b.values.mean()),target=float(ret.mean())))
            assert q.cfg.entropy_coef==PPO_W.entropy_coef
            info=q.update(buf)
            for r in ROLES:
                for key,x in info[r].items():
                    assert np.isfinite(x);agg[r+'_'+key]=x
                for j in range(6):agg[r+'_a'+str(j)]=float(np.mean(buf[r].actions==j))
            assert all(info[r][k+'_parameter_change']>0 for r in ROLES for k in ('actor','critic'))
            updates.add(dict(update=u,steps=u*512,**{'s'+str(l):counts[l] for l in STG},**agg,**{'complete_'+key:v for key,v in metrics(group).items()}))
            ckpt_3(q,u,cfg)
            save(DT/'checkpoints'/f'u{u:03d}_state.json',dict(counts={str(k):counts[k] for k in STG},curriculum_rng=rng.getstate(),episodes=len(trained),partial=ep.result() if ep else None))
            durations.append(time.time()-ts)
            def cnt(l,key):return sum(x[key] for x in group if x['stage']==l)
            print('update',u,'counts',dict(counts),'episodes',len(trained),'skills',[cnt(l,'skill') for l in STG],
                'S2a wait_ok',cnt(1.5,'wait_ok'),'early',cnt(1.5,'early'),'S2 wait_ok',cnt(2,'wait_ok'),'ride',cnt(2,'ride'),'sec',round(durations[-1]),flush=True)
            if (D/'PAUSE').exists():
                print('Paused at',u,flush=True)
                return
            if u%5==0:
                validate(u)
                if u>=10:
                    last=hist[-2:]
                    if all(h['rank'][0]>=7 and h['rank'][4]>=7 for h in last):
                        reason='validation target';break
                    if all(h['rank'][1]==0 and h['rank'][0]==0 for h in last) and last[1]['p_keep']<=last[0]['p_keep']+.005:
                        reason='stagnation';break
        if u and (not hist or hist[-1]['update']!=u):validate(u)
        n=sum(counts.values())
        assert n==u*512 and total(trained,'steps')+(ep.e.steps if ep else 0)==n
        p=DT/'checkpoints'/f'u{best["update"]:03d}.pt'
        result=dict(stop=reason,steps=n,updates=u,by_stage={str(k):counts[k] for k in STG},completed=metrics(trained),partial=ep.result() if ep else None,
            validations=hist,best=best['update'],sha=sha(p),minutes=round((time.time()-t0)/60,1))
        save(DT/'training_summary.json',result)
        b=restore_3(best['update'])
        lock=dict(checkpoint=best['update'],last=u,sha=sha(p),weights=digest(b),test=[TEST3,TEST3+29],rank=best['rank'])
        save(D/'locked.json',lock)
        print('locked',lock,flush=True)

if __name__=='__main__':resume()
