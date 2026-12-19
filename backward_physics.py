"""Physical tests only. No action labels or optimizer steps."""
from coop_train import *
from verify_adaptive_lift import AFTER
NEW=RUN.parent/'20261217_backward_s2026'
def protect_old():
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()==BASE
    a={str(p):sha(p) for root in ['reports','experiments','checkpoints','demonstrations'] for p in Path(root).rglob('*') if p.is_file() and NEW not in p.parents and p.name!='pure_ippo_backward_cooperation.md' and '__pycache__' not in p.parts}
    if (NEW/'before.json').exists():assert read(NEW/'before.json')==a
    else:save(NEW/'before.json',a)
    print('protected',len(a))
    for label in ['warm1','warm2']:
        a=read(RUN/label/'effective_config.json')
        assert a['pure_rl'] and a['source']=='random'
        for k,h in a['sources'].items():assert sha(k)==h
        for f in ['updates.csv','steps.csv','episodes.csv']:
            assert sha(RUN/label/f)==read(RUN/'manifest.json')[(RUN/label/f).as_posix()]
        print(label,len(rows(RUN/label/'steps.csv')),len(rows(RUN/label/'updates.csv')))
def physics(s,name,a,repeat=8):
    s.env.action_repeat=8
    ep=new_episode(s,'closer','A',12026)
    ep.e.action_repeat=repeat
    ep.e.max_steps=ep.e._episode_step_limit=512//repeat
    log=Log(NEW/'physics'/(name+'.csv'))
    t=0;y=400
    for j,act in enumerate(a):
        _,end,_=ep.transition(act)
        for v in ep.frames:
            t+=1
            log.add(dict(t=t,step=j+1,fire=act[0],water=act[1],speed=(v['lift']-y)*60,lift=v['lift'],b22=v['b22'],b20=v['b20'],f=v[F],w=v[W]))
            y=v['lift']
        if name.endswith('recorded'):
            assert abs(y-float(audit[j]['lift']))<.001
        if name.startswith('normal') and t in [8,112,176,208,248]:
            print(name,t,ep.xy,ep.obs[F][[ep.e.encoder.names.index('device_30.'+k) for k in ['y','vy']]],y)
        if end:break
    z=ep.row()
    print(name,z['steps'],z['ride_frames'],z['safe'],z['events'])
    return dict(case=name,repeat=repeat,**z)
if __name__=='__main__':
    protect_old()
    (NEW/'physics').mkdir()
    save(NEW/'git_before.json',dict(status=subprocess.check_output(['git','status','-sb','-uall']).decode(),base=BASE))
    scores=[]
    with long_session() as s:
        for i in [169,307]:
            audit=[v for v in rows(RUN/'warm2/steps.csv') if int(v['episode'])==i]
            seq=[(int(v['faction']),int(v['waction'])) for v in audit]
            for name,a in [('recorded',seq),('block',[(0,w) for _,w in seq]),('delay',[(f,seq[j-8][1] if j>=8 else 0) for j,(f,w) in enumerate(seq)])]:
                scores.append(physics(s,str(i)+'_'+name,a))
        seq=[(2,0)]+[(0,0)]*13+[(0,5)]*4+AFTER[26:]
        for repeat in [8,4]:
            a=[v for v in seq for _ in range(8//repeat)]
            scores.append(physics(s,'normal'+str(repeat),a,repeat))
            # Same first release command, stop moving the helper after one decision.
            scores.append(physics(s,'pulse'+str(repeat),[(0,w) if j>23*(8//repeat) else (f,w) for j,(f,w) in enumerate(a)],repeat))
        for name,a in [('block',[(0,w) for f,w in seq]),('hold',[(f if j<23 else 0,w) for j,(f,w) in enumerate(seq)]),('delay',[(f,seq[j-8][1] if j>=8 else 0) for j,(f,w) in enumerate(seq)])]:
            scores.append(physics(s,name,a))
    csvout(NEW/'physics/summary.csv',scores)

