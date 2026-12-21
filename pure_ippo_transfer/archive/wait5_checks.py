"""Native controls outside PPO. No rollouts or updates."""
from wait5_env import *
import json
def check():
    assert charge(1,1,0)==charge(0,0,0)==charge(1,0,1)==0
    q=load_source()
    h=digest(q)
    print('verified R080',h,flush=True)
    D.mkdir(exist_ok=True)
    path=D/'controls'
    path.mkdir()
    log=Log(path/'native.csv')
    kept={}
    with long_session() as s:
        print('Chrome',s.b.version,flush=True)
        def case(k,var,tag,actions):
            ep=start5(s,k,var,45)
            score=0.
            for i,a in enumerate(actions):
                r,end,p=ep.play(a)
                score+=r[F]
                log.add(dict(stage=k,variant=var,case=tag,t=i+1,fa=a[0],wa=a[1],b22=ep.lastz['b22'],lift=ep.lastz['lift'],
                    support=int(supported(ep.lastz)),first_board=ep.tracker.board_time,off=ep.tracker.off_tick,**p,rf=r[F],rw=r[W],end=int(end)))
                if end:break
            res=ep.result()
            print(k,var,tag,round(score,4),res['first_supported'],res['first_off'],res['wait_ok'],res['timeout'],flush=True)
            return res,score,p
        for k in (1.5,2):
            z,score,p=case(k,0,'early',[(4,0)])
            assert p['cut']==1 and z['early'] and not z['wait_ok'] and abs(score+1.608)<1e-6
            z,score,p=case(k,2,'no_board',[(0,0)]*64)
            assert z['timeout'] and not z['wait_ok'] and not p['cut'] and abs(score+1.512)<1e-6
            z,score,p=case(k,0,'board_then_release',[(0,5)]*4+[(0,0)]*4+[(1,0)]*4+[(0,0)]*12)
            assert z['wait_ok'] and not p['cut'] and score>0
        for v in range(3):
            kept[v]=[]
            for f in range(6):
                z,score,p=case(1.5,v,'opening',[(f,0)])
                if z['first_off'] is None:kept[v].append(f)
        for k in (0,0.5,1):
            z,score,p=case(k,0,'old_task',[(4,0)])
            assert not p['failed_wait_cost'] and not p['cut']
        assert h==digest(q)
        log.file.close()
        print('first-step hold actions',kept,flush=True)
        save(path/'verified.json',dict(kept=kept,chrome=s.b.version,src=HASH80,env=sha('wait5_env.py'),test=sha('wait5_checks.py'),csv=sha(path/'native.csv')))
if __name__=='__main__':check()
