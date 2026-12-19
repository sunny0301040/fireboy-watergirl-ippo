"""Isolated controls. This module is never imported by the training runner."""
from mixed_env import *
from exit_reach import extra
def controls():
    M.mkdir(exist_ok=True)
    if not (M/'before.json').exists():
        save(M/'git_start.json',dict(status=subprocess.check_output(['git','status','-sb','-uall']).decode(),head=BASE))
    protect()
    d=M/'native';d.mkdir(exist_ok=True)
    models={name:initial(name) for name in ('e10','e15','b35')}
    h={k:digest(v) for k,v in models.items()}
    a=[];probes=[];ref={};obs={}
    with long_session() as s:
        print('chrome',s.b.version,flush=True)
        for mode in ('standard','repeat'):
            for k in (1,.5,0,2,3,4):
                for j in (range(3) if mode=='repeat' else [0]):
                    st=time.time()
                    ep=begin(s,k,j,106026+j)
                    t=ep.tracker;z=ep.lastz
                    traj=Log(d/f'{mode}_s{k}v{j}.csv')
                    if k==.5:csvout(d/f'{mode}_prefix{j}.csv',[dict(**v) for v in ep.prefix])
                    cfg=dict(mode=mode,k=k,j=j,lift=z['lift'],wx=z[W]['x'],wy=z[W]['y'],wvy=z[W]['vy'],fx=z[F]['x'],ride=z[W]['ride'],b22=z['b22'],**{'pre_'+p:v for p,v in ep.init_credit.items()})
                    acts=extra(1,0)[ASC[j]//8:] if k==.5 else extra(k,j)
                    c=Counter();points=[]
                    for l,act in enumerate(acts):
                        if mode=='standard' and k==1 and l in (0,4,9,14,18):
                            phase={0:'bottom',4:'starting',9:'middle',14:'near',18:'top'}[l]
                            assert supported(ep.lastz)
                            obs[phase]={r:ep.obs[r].tolist() for r in ROLES}
                            for key,q in models.items():
                                v=measure(q,ep.obs)
                                assert abs(v['device_30.y']*928-ep.lastz['lift'])<.001 and v['self_ride30']==1
                                probes.append(dict(label=key,phase=phase,y=ep.lastz['lift'],vy=v['device_30.vy']*512,**v))
                        r,end,p=ep.play(act)
                        c.update(p)
                        for v in ep.frames:
                            traj.add(dict(step=l+1,**v))
                            points.append([v['lift'],v['b22'],v['b20']]+[v[r][f] for r in ROLES for f in ('x','y','vx','vy','ride','support','button')])
                        if end:break
                    out=ep.result()
                    cfg.update(**out,**{'paid_'+key:c[key] for key in CAP2},seconds=round(time.time()-st,2))
                    a.append(cfg);print(mode,k,j,cfg['lift'],cfg['skill'],cfg['steps'],cfg['paid_rise'],cfg['seconds'],flush=True)
                    assert out['skill'] and all(c[key]+ep.init_credit[key]<=CAP2[key]+1e-5 for key in CAP2)
                    if k==.5:assert out['top'] and not out['released'] and abs(c['rise']+cfg['pre_rise']-1.35)<1e-5
                    if mode=='standard':ref[k]=points
                    elif j==0:np.testing.assert_allclose(points,ref[k],atol=.001)
            if mode=='standard':
                csvout(d/'probes.csv',probes);save(d/'probe_obs.json',obs)
    assert h=={k:digest(v) for k,v in models.items()}
    csvout(d/'controls.csv',a)
    save(d/'pass.json',dict(n=len(a),repeat_equivalent=True,weights=h))
if __name__=='__main__':controls()

