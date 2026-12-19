"""Standard independent PPO. No imported policies, demonstrations, or options."""
from dataclasses import asdict
from pure_ippo_env import *
from ippo_core import IndependentPPO,PPOConfig,Rollout
from workflow_utils import environment_fingerprint
import subprocess,numpy as np,torch

torch.set_num_threads(1)
CFG=PPOConfig(gamma=.999,entropy_coef=.04)
def seed(n):
    torch.manual_seed(n);np.random.seed(n);random.seed(n)
def sources():
    return {k:sha(k) for k in ['pure_ippo_env.py','pure_contacts.js','train_pure_ippo.py','evaluate_pure_ippo.py','ippo_core.py','workflow_utils.py',*environment_fingerprint()]}
def summarise(a):
    return dict(n=len(a),**{k:sum(v[k] for v in a) for k in ('fireboy','watergirl','both','steps','frames','death','timeout','win','contacts','operations','assists','fgoo','wgoo','init_frames')},reasons=dict(Counter(v['reason'] for v in a)))
def trace(ep,act):
    z=dict(episode=ep.row['episode'],mode=ep.mode,phase=ep.row['phase'],step=ep.e.steps+1)
    for k,r,v in zip('fw',ROLES,act):
        z[k+'action']=int(v)
        z.update({k+n:t for n,t in zip(('x','y','vx','vy'),ep.xy[r])})
    return z
def attach(z,ep):
    for k,r in zip('fw',ROLES):
        z[k+'end_x'],z[k+'end_y']=ep.xy[r][:2]
        z[k+'bank']=ep.row[k+'bank']
        z[k+'hit']=ep.row[r]
def train(stage):
    assert stage in ('pilot1','pilot2')
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()==BASE
    assert (ROOT/'baseline/origin_random/evaluation_summary.json').exists()
    if stage=='pilot2':assert (AUD/'stage2.json').exists()
    d=ROOT/stage
    d.mkdir()
    seed(2026)
    rng=random.Random(2026)
    with browser() as e:
        install(e)
        names=e.encoder.names
        q=IndependentPPO(len(names),names,CFG)
        assert not any(o.state for o in q.optimizers.values())
        config=dict(base=BASE,argv=sys.argv,seed=2026,sources=sources(),pure_rl=True,init='random',bc=False,anchor=False,options=False,
            observation='forest01_clock1200_v1',features=names,stage=stage,repeat=8,limits=LIMIT,phases=PHASES,ppo=asdict(CFG),rollout=512,
            curriculum='uniform local' if stage=='pilot2' else 'original',reward=REWARD,frames_per_second=60,torch=str(torch.__version__),chrome=e.page.context.browser.version)
        save(d/'effective_config.json',config)
        def checkpoint(u):
            p=d/'checkpoints'/f'u{u:02d}.pt'
            q.save(p,steps=u*512,updates=u,run_config=config)
            digest=sha(p)
            with torch.random.fork_rng(devices=[]):
                restored,data=IndependentPPO.load(p)
            assert data['steps']==512*u and data['updates']==u
            evidence={}
            for r in ROLES:
                assert all(torch.equal(t,restored.models[r].state_dict()[k]) for k,t in q.models[r].state_dict().items())
                evidence[r]=hashlib.sha256(b''.join(t.numpy().tobytes() for t in q.models[r].state_dict().values())).hexdigest()
            save(p.with_suffix('.json'),dict(sha256=digest,models=evidence))
            if not u and stage=='pilot2':
                assert evidence==json.loads((ROOT/'pilot1/checkpoints/u00.json').read_text())['models']
        checkpoint(0)
        eps,steps,updates=[Log(d/(k+'.csv')) for k in ('episodes','steps','updates')]
        ep=None
        finished=[]
        frames=0
        for u in range(1,41):
            buf={r:Rollout(512,len(names)) for r in ROLES}
            agg=Counter();group=[]
            for j in range(512):
                if ep is None:
                    m='origin' if stage=='pilot1' else 'pool'
                    ep=Episode(e,m,len(finished)+1,rng.randrange(len(PHASES[m])))
                obs=ep.obs
                acts,logs,val=q.act(obs)
                z=trace(ep,acts)
                reward,end,detail=ep.step(acts)
                attach(z,ep)
                steps.add(dict(update=u,**z,**detail))
                for k,v in detail.items():
                    if k!='reason':agg[k]+=v
                frames+=detail['frames']
                nv=q.values(ep.obs) if not end else dict.fromkeys(ROLES,0.)
                for i,r in enumerate(ROLES):
                    # Scored deadline is terminal for this finite task. Rollout cuts bootstrap.
                    buf[r].add(obs[r],acts[i],logs[r],val[r],reward,nv[r],end,False)
                if end:
                    eps.add(ep.row);finished.append(ep.row);group.append(ep.row)
                    ep=None
            stats=q.update(buf)
            for r in ROLES:
                assert all(np.isfinite(v) for v in stats[r].values())
                assert stats[r]['actor_parameter_change']>0 and stats[r]['critic_parameter_change']>0
                for k,v in stats[r].items():agg[r+'_'+k]=v
                for i in range(6):agg[r+'_a'+str(i)]=float(np.mean(buf[r].actions==i))
            results=summarise(group)
            updates.add(dict(update=u,steps=u*512,**agg,**{'complete_'+k:v for k,v in results.items()}))
            if u%5==0 or u==1:checkpoint(u)
            print(stage,u,len(group),*[results[k] for k in ('fireboy','watergirl','both','death','timeout')],flush=True)
        save(d/'training_summary.json',dict(steps=20480,frames=frames,updates=40,completed=summarise(finished),partial=ep.row if ep else None,final=str(d/'checkpoints/u40.pt')))
if __name__=='__main__':train(sys.argv[1])

