"""Wait8: zero-expanded inputs trained by independent PPO, frozen original weights.
All extra channels are simultaneous physical observations. No action, phase, future, or target signal.
"""
import wait8_select as select8
from wait8_select import *
from pathlib import Path
import math
V=198026
TEST3=202026
MAX3=5
MORE=[f'button22_{b}_water_supported30_{h}_{suffix}' for b in (0,1) for h in (0,1)
      for suffix in ('active','relative_x','relative_y','vx','vy')]
WIDTH=122+len(MORE)
GAIN=8.
def observe8(ep):
    z=ep.lastz
    orig=expand_obs(ep.obs)
    a=z[W]
    group=2*int(bool(z['b22']))+int(bool(supported(z)))
    # Native coordinates and velocity. Height is from platform centre. Same measurements for both roles.
    dx=float(a['x'])-float(orig[W][36])*1248
    dy=float(a['y'])-float(z['lift'])
    extra=np.zeros((4,5),dtype='f')
    extra[group]=GAIN*np.array([1,math.tanh(dx/96),math.tanh(dy/96),math.tanh(a['vx']/200),math.tanh(a['vy']/200)],dtype='f')
    out={r:np.concatenate((v,extra.ravel())) for r,v in orig.items()}
    assert all(np.isfinite(x).all() and len(x)==WIDTH for x in out.values())
    return out
def mask(q):
    def hook(g):return torch.cat((torch.zeros_like(g[:,:122]),g[:,122:]),dim=1)
    for r in ROLES:
        for name,p in q.models[r].named_parameters():
            p.requires_grad_(name in ('actor.0.weight','critic.0.weight'))
            if p.requires_grad:p.register_hook(hook)
    return q
def migrate(old):
    assert old.obs_dim==122 and old.feature_names[36:38]==['device_30.x','device_30.y']
    q=IndependentPPO(WIDTH,old.feature_names+MORE,PPO_W)
    for r in ROLES:
        sd=old.models[r].state_dict()
        for key in ('actor.0.weight','critic.0.weight'):
            sd[key]=torch.nn.functional.pad(sd[key],(0,len(MORE)))
        q.models[r].load_state_dict(sd,strict=True)
    assert all(not q.optimizers[r].state for r in ROLES)
    assert len({id(x) for r in ROLES for x in [q.optimizers[r],q.models[r].actor,q.models[r].critic]})==6
    return mask(q)
def check_backbone(old,q):
    norms={}
    for r in ROLES:
        p=old.models[r].state_dict()
        for name,t in q.models[r].state_dict().items():
            if name in ('actor.0.weight','critic.0.weight'):
                norms[r+'_'+name.split('.')[0]]=float(t[:,122:].norm())
                t=t[:,:122]
            assert torch.equal(p[name],t),(r,name)
    return norms
def sources_3():
    return {**w7.sources_3(),**{p:sha(p) for p in ['wait8_select.py','wait8_train.py']}}
def get_intact(name):
    sel=read(D/'selection/chosen.json')
    assert name==sel['label'] and sel['eligible']
    q,src=get8(name)
    assert src['sha']==sel['sha']
    return q,src
def take8(ep,a,i,info):
    z=ep.lastz
    pre=dict(w_supported_before=int(supported(z)),button_before=int(bool(z['b22'])),w_vx_before=z[W]['vx'],w_vy_before=z[W]['vy'])
    row,r,end=take7(ep,a,i,info)
    row.update(pre)
    return row,r,end
@torch.no_grad()
def equivalence(s,q,old):
    out=D/'physics'
    out.mkdir()
    log=Log(out/'equivalence.csv')
    sample=[]
    for k in ALL:
        for j in range(3):
            ep=begin7(s,k,j,196026+j)
            obs=observe8(ep);base=expand_obs(ep.obs)
            z=ep.lastz
            assert bool(base[W][118])==bool(z[W]['ride']) and bool(base[W][108])==bool(z[W]['support'])
            assert abs(float(base[W][37])*928-float(z['lift']))<.01
            assert abs(float(base[W][0])*1248-z[W]['x'])<.01
            assert abs(float(base[W][1])*928-z[W]['y'])<.01
            assert not ep.tracker.events and not ep.tracker.arrived and not ep.tracker.done()
            if k in (1,1.1,1.2,1.25,1.5,2):
                assert z['b22'] and (bool(supported(z))==(k==1))
            sample.append(obs)
            for r in ROLES:
                x,y=torch.tensor(base[r]),torch.tensor(obs[r])
                assert torch.equal(x,y[:122])
                ox=old.models[r];ny=q.models[r]
                av=ox.actor(x);bv=ny.actor(y)
                dif=float((av-bv).abs().max())
                dv=float((ox.value(x)-ny.value(y)).abs().max())
                assert dif<=1e-5 and dv<=1e-5,(dif,dv)
                probs=bv.softmax(0)
                log.add(dict(stage=k,variant=j,role=r,fx=z[F]['x'],wx=z[W]['x'],wy=z[W]['y'],b22=z['b22'],supported=int(supported(z)),logit_error=dif,value_error=dv,p_keep=float(probs[0]+probs[2]),p_right=float(probs[2])))
    log.file.close()
    save(out/'real_states.json',[{r:x[r].tolist() for r in ROLES} for x in sample])
    assert not any(check_backbone(old,q).values())
    print('24 native states: verified equivalent logits/values and zero columns',flush=True)
def spec(init):
    return dict(w7.specification(init),seed=2036,validation=[V,V+8],test=[TEST3,TEST3+29],challenge=[203026,203055],
        new_features=MORE,obs_dim=WIDTH,scaling='One active block for real (b22, W supported on lift30); 8 * (1,tanh(dx/96),tanh(dy/96),tanh(vx/200),tanh(vy/200)). Height from platform centre.',
        optimizer='Two fresh Adam instances. Only the new 20 input columns of each actor and critic train. Inherited weights identical at each update. No anchor loss.',
        prior='Wait7 1/617 complete short and medium. Paired early and late first releases matched 30/30. Retention remained strong. Screen on 63 waits and 36 retention episodes per model.',
        hypothesis='Real contact-conditioned inputs can separate waiting from already riding, without erasing the original weights. Joint exploration from whole checkpoint screening. Wait7 reward and reset/step distribution held fixed.',
        training_budget='5 x 512 maximum, no smoke PPO. 150 min with final validation reserve. No ABC. Validation 0/3/5, final if time-limited.',
        tests='30 sample/max/random x 8 plus matched initial sample x 8. Early/late, interrupted W input decisions 1-4 and partner swap with fixed seeds after lock. No selection using test.',
        risk='Input additions can alter old behaviour despite intact weights. Guard retention and measure any regressions separately.')
@torch.no_grad()
def assess8(s,q,d,k,pol,n,first,factory=begin7,stepper=take8):
    # evaluate_c with S2a resets (frozen policy, no updates). Reward penalties do not affect evaluation metrics.
    path=d/f's{k}'/pol
    h=digest(q) if q else None
    if (path/'summary.json').exists():
        g=read(path/'summary.json')
        assert g['weights']==h and g['first_seed']==first and g['n']==n
        return g
    path.mkdir(parents=True)
    actions=Log(path/'actions.csv');eps=Log(path/'episodes.csv')
    a=[]
    assert (q is None)==(pol=='random')
    with frozen(q) if q else nullcontext():
        for i in range(n):
            m=first+i;seed(m);ep=factory(s,k,i%3,m);c=Counter()
            while True:
                ob=observe8(ep)
                stat=stats(q,ob) if q else None
                act=q.act(ob,deterministic=pol=='max')[0] if q else tuple(map(int,ep.e.action_space.sample()))
                z,r,end=stepper(ep,act,i+1,stat)
                actions.add(dict(seed=m,**z))
                c.update({'credit_'+key:z[key] for key in CAP2})
                if end:break
            a.append(dict(seed=m,episode=i+1,**ep.result(),**c))
            eps.add(a[-1])
    actions.file.close();eps.file.close()
    assert q is None or h==digest(q)
    g=dict(stage=k,policy=pol,first_seed=first,weights=h,**metrics(a))
    save(path/'summary.json',g)
    print(path.relative_to(D),'n top safe skill wait_ok early_release',n,g['top'],g['safe'],g['skill'],g['wait_ok'],g['early'],flush=True)
    return g


def validate_3(s,q,d,u):
    h=digest(q);before=torch.get_rng_state()
    g={str(k):{pol:assess8(s,q,d,k,pol,n,V) for pol,n in [('sample',9),('max',3)]} for k in ALL}
    assert digest(q)==h and torch.equal(before,torch.get_rng_state())
    old=[g[str(k)]['sample']['skill'] for k in (0,.5,1)]
    det=[g[str(k)]['max']['skill'] for k in (0,.5,1)]
    def stat(keys,name):return sum(g[str(k)]['sample'][name] for k in keys)
    x=(1.1,1.2)
    rank=[int(min(old)>=7 and min(det)>=2),stat((2,),'skill'),stat(x,'skill'),stat(x,'wait_ok'),
          stat((1.25,1.5),'skill'),min(old),sum(old),sum(det)]
    acts=[a for k in x for a in rows(d/f's{k}/sample/actions.csv') if a['step']=='1']
    hold=float(np.mean([float(a['fp0'])+float(a['fp2']) for a in acts]))
    result=dict(update=u,rank=rank,stages=g,p_keep=hold)
    save(d/'decision.json',result)
    return result

def restore_3(u):
    p=DT/'checkpoints'/f'u{u:03d}.pt'
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,c=IndependentPPO.load(p)
    assert c['run_config']['pure_rl'] and c['run_config']['sources']==sources_3() and c['updates']==u and q.obs_dim==WIDTH and q.feature_names[122:]==MORE
    q.cfg=PPO_W
    return q
def ckpt_3(q,u,cfg):
    p=DT/'checkpoints'/f'u{u:03d}.pt'
    q.save(p,steps=u*512,updates=u,run_config=cfg)
    save(p.with_suffix('.json'),dict(sha256=sha(p)))
def fit_3(deadline):
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert not DT.exists() and not (D/'protocol.json').exists()
    assert read(D/'selection/plan.json')['source']==sha('wait8_select.py')
    old,init=get_intact(read(D/'selection/chosen.json')['label'])
    q=migrate(old)
    PROTO_3=spec(init)
    DT.mkdir()
    (D/'source').mkdir()
    for f in sources_3():
        if Path(f).is_file():shutil.copyfile(f,D/'source'/Path(f).name)
    save(D/'protocol.json',PROTO_3)
    cfg=dict(seed=2036,head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),pure_rl=True,
        initial=init,migrated=digest(q),features=q.feature_names,
        optimizer=PROTO_3['optimizer'],sources=sources_3(),settings=PROTO_3,
        deadline=deadline.isoformat(),torch=str(torch.__version__))
    t0=time.time()
    with long_session() as s:
        cfg['chrome']=s.b.version
        equivalence(s,q,old)
        save(DT/'effective_config.json',cfg)
        ckpt_3(q,0,cfg)
        eps,steps,updates,progress,advlog,choices=[Log(DT/(n+'.csv')) for n in ('episodes','steps','updates','progress','advantages','schedule')]
        seed(2036);rng=random.Random(2036);counts=Counter()
        ep=val=best=None;hist=[];trained=[];durations=[];u=0
        def validate(u):
            nonlocal val,best
            if val is None:
                val=copy.copy(s);val.open()
            g=validate_3(val,q,DT/'validation'/f'u{u:03d}',u)
            hist.append(g)
            if u and (best is None or g['rank']>best['rank']):best=g
            line=dict(update=u,p_keep=g['p_keep'],best=best['update'] if best else 0,minutes=round((time.time()-t0)/60,2))
            for l in ALL:
                key=str(l);line['steps'+key]=counts[l]
                for pol in ('sample','max'):
                    for item in ['skill','safe','top','early_exit','released','ride','wait_ok','early']:
                        line[pol+'_'+item+key]=g['stages'][key][pol][item]
            progress.add(line)
            print('validation',u,g['rank'],'best',line['best'],flush=True)
        validate(0)
        reason='budget'
        while u<MAX3:
            if (D/'PAUSE').exists():
                print('Paused at',u,flush=True)
                return
            need=(max(durations[-5:]) if durations else 1000)*1.1+765
            if datetime.datetime.now().astimezone()+datetime.timedelta(seconds=need)>deadline:
                reason='deadline reserve';print('deadline reached before update',u+1,flush=True);break
            u+=1;ts=time.time()
            buf={r:Rollout(512,WIDTH) for r in ROLES}
            group=[];agg=Counter()
            for j in range(512):
                idx=(u-1)*512+j+1
                assert sum(counts.values())==idx-1
                if ep is None:
                    k=schedule(counts);var=rng.randrange(3)
                    choices.add(dict(episode=len(trained)+1,first=idx,stage=k,variant=var,**{'need'+str(l):round(target_count(idx-1,l)-counts[l],2) for l in STG}))
                    ep=begin7(s,k,var)
                    credit=Counter()
                ob=observe8(ep)
                with torch.no_grad():info=stats(q,ob)
                act,lp,v=q.act(ob)
                z,re,end=take8(ep,act,len(trained)+1,info)
                counts[k]+=1
                steps.add(dict(update=u,joint_step=idx,**z))
                nv=dict.fromkeys(ROLES,0.) if end else q.values(observe8(ep))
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
            norms=check_backbone(old,q)
            assert min(norms.values())>0
            save(DT/'checkpoints'/f'u{u:03d}_audit.json',dict(backbone_identical=True,norms=norms))
            ckpt_3(q,u,cfg)
            save(DT/'checkpoints'/f'u{u:03d}_state.json',dict(counts={str(k):counts[k] for k in STG},curriculum_rng=rng.getstate(),episodes=len(trained),partial=ep.result() if ep else None))
            durations.append(time.time()-ts)
            def cnt(l,key):return sum(x[key] for x in group if x['stage']==l)
            print('update',u,'counts',dict(counts),'episodes',len(trained),'skills',[cnt(l,'skill') for l in STG],
                'wait short medium',cnt(1.1,'wait_ok'),cnt(1.2,'wait_ok'),'S2 wait_ok',cnt(2,'wait_ok'),'ride',cnt(2,'ride'),'sec',round(durations[-1]),flush=True)
            if (D/'PAUSE').exists():
                print('Paused at',u,flush=True)
                return
            if u in (3,5):
                validate(u)
                if hist[-1]['rank'][5]<=5 or any(hist[-1]['stages'][k]['max']['skill']==0 for k in ['0','0.5','1']):
                    reason='retention guard';break
                if u==3 and not hist[-1]['rank'][3] and not any(e['wait_ok'] for e in trained if e['stage'] in TIMES) and hist[-1]['p_keep']<=hist[0]['p_keep']+.005:
                    reason='no training wait, no validation wait, hold stagnation';break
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

if __name__=='__main__':
    fit_3(datetime.datetime.now().astimezone()+datetime.timedelta(minutes=150))
