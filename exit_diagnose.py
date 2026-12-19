"""No PPO updates. Re-measure frozen U35 in the original Stage 1."""
from backward_train import *
from ippo_core import compute_gae
Z=NEW.parent/'20261218_exit_s2026'
def protect_safe():
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()==BASE
    a={str(p):sha(p) for root in ['checkpoints','demonstrations','experiments','reports'] for p in Path(root).rglob('*') if p.is_file() and Z not in p.parents and p.name!='pure_ippo_safe_exit_curriculum.md' and '__pycache__' not in p.parts}
    if (Z/'before.json').exists():assert read(Z/'before.json')==a
    else:save(Z/'before.json',a)
    print('protected',len(a))
    for u in [10,35,40]:
        p=TRAIN/'checkpoints'/f'u{u:02d}.pt'
        assert sha(p)==rows(NEW/'analysis/checkpoints.csv')[u]['sha256']
        restore_b(u)
    assert read(TRAIN/'effective_config.json')['initial']['selected']['weights']==digest(model('warm1'))
    print('Pure lineage verified')
def stats(q,obs):
    row={}
    for r,k in zip(ROLES,'fw'):
        a=q.models[r];x=torch.as_tensor(obs[r],dtype=torch.float32)
        d=a.distribution(x)
        row[k+'V']=a.value(x).item()
        row[k+'H']=d.entropy().item()
        row.update({k+'p'+str(i):v for i,v in enumerate(d.probs.tolist())})
    return row
@torch.no_grad()
def diagnose():
    protect_safe()
    q=restore_b(35)
    save(Z/'git_initial.json',dict(head=BASE,status=subprocess.check_output(['git','status','-sb','-uall']).decode(),assist=sha('backward_assist.py'),strict=sha('adaptive_lift.py')))
    data=[];eps=[]
    with long_session() as s,frozen(q):
        for i in range(8):
            n=90026+i;seed(n)
            ep=lesson(s,1,n);a=[]
            while True:
                m=stats(q,ep.obs)
                for r,k in zip(ROLES,'fw'):
                    for j,key in enumerate(q.feature_names):
                        if key.startswith(('device_30.','device_22.','partner.','self.')) or key in NAMES+['support','jump_last_tick']:m[k+'_'+key]=float(ep.obs[r][j])
                h=ep.lastz
                assert np.isclose(m['w_device_30.y']*928,h['lift'],atol=.001)
                assert m['f_partner_ride30']==h[W]['ride'] and m['w_partner_button22']==(h[F]['button']==22)
                assert m['w_device_22.state']==h['b22']
                pre='after' if ep.tracker.top_at else 'before'
                act=q.act(ep.obs,deterministic=i>=6)[0]
                z,re,end=step(ep,act,i+1)
                a.append(dict(seed=n,policy='max' if i>=6 else 'sample',phase=pre,**m,**z))
                if end:break
            for k in 'fw':
                v=[b[k+'V'] for b in a];r=[b['rf'] for b in a]
                adv,_=compute_gae(r,v,v[1:]+[0.],[False]*(len(a)-1)+[True],[False]*len(a),PPO.gamma,PPO.gae_lambda)
                for b,x in zip(a,adv):b[k+'adv']=float(x)
            eps.append(dict(seed=n,**ep.result()))
            print('diagnosis',n,ep.result()['top'],ep.result()['skill'],sum(b['rf'] for b in a))
            data+=a
    assert all(np.isfinite(r[k]) for r in data for k in ('wadv','wV','wH','fadv','fV','fH'))
    csvout(Z/'u35_diagnosis.csv',data);csvout(Z/'u35_episodes.csv',eps)
    out=[]
    for pol in ['sample','max']:
        for x in ['before','after']:
            b=[r for r in data if r['phase']==x and r['policy']==pol]
            if not b:continue
            out.append(dict(policy=pol,phase=x,n=len(b),**{k:avg(b,k) for k in ['wp'+str(j) for j in range(6)]+['wH','wV','wadv','fH','fV','fadv','w_device_30.vy']},adv_sd=float(np.std([v['wadv'] for v in b])),jumps=sum(r['wa']>=3 for r in b)))
            print(out[-1])
    csvout(Z/'u35_stats.csv',out)
if __name__=='__main__':diagnose()

