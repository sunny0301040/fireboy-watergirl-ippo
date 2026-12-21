"""Exploratory test ONLY. Identical S2 starts, delay Watergirl's inputs with no physics edits.
Neither agent is optimized. Fireboy always gets the true state and acts freely.
"""
from wait9b_train import *
@torch.no_grad()
def probe():
    lock=read(D9/'locked.json')
    q=load9(lock['checkpoint']);h=digest(q)
    assert h==lock['weights'] and read(D9/'test/audit.json')['unchanged']
    out=D9/'delay_followup'
    out.mkdir()
    delays=[0,1,2,4,8]
    save(out/'protocol.json',dict(source=sha('wait9b_followup.py'),model=lock,delays=delays,variants=[0,1,2],
        msg='Exploratory diagnostic AFTER lock. Max actions. External removal of W inputs during first d decisions. No early release cutoff. Full 64-step limit, no physics changes, no PPO, no credit for successful intervention.'))
    e=Log(out/'episodes.csv');act=Log(out/'actions.csv');frames=Log(out/'frames.csv')
    expected=[r for r in rows(D9/'test/episodes.csv') if r['experiment']=='primary' and r['stage']=='2' and r['model']=='wait9' and r['policy']=='max']
    starts={};base={};all_rows=[]
    with long_session() as s,frozen(q):
        for d in delays:
            if (D9/'PAUSE').exists():break
            for j in (0,1,2):
                m=214026+j;seed(m)
                ep=S2aEpisode(s,2,j,m)
                obs=view9(ep)
                if d==0:starts[j]=obs
                for r in ROLES:assert np.allclose(starts[j][r],obs[r],atol=1e-4)
                g=[];tick=0;key=dict(delay=d,condition=j,seed=m)
                while True:
                    ob=view9(ep);req=q.act(ob,deterministic=True)[0]
                    mute=len(g)<d
                    a=(req[0],0 if mute else req[1])
                    z,re,end=step9(ep,a,len(all_rows)+1,stats(q,ob))
                    act.add(dict(**key,requested_wa=req[1],muted=int(mute),**z));g.append(z)
                    for f in ep.frames:
                        tick+=1;frames.add(dict(**key,tick=tick,button=f['b22'],on=int(supported(f)),fx=f[F]['x'],wx=f[W]['x'],wy=f[W]['y'],lift=f['lift']))
                    if end:break
                value=result9(ep,g)
                if d==0:
                    base[j]=value
                    assert (value['first_off'],value['skill'])==(int(expected[j]['first_off']),int(expected[j]['skill']))
                def delta(k):
                    a,b=base[j][k],value[k]
                    return b-a if a is not None and b is not None else None
                val=dict(**key,**value,support_delta=delta('first_supported'),release_delta=delta('first_off'))
                all_rows.append(val);e.add(val)
                print('delay variant support off saw success',d,j,value['first_supported'],value['first_off'],value['seen_at_release'],value['skill'],flush=True)
    for f in (e,act,frames):f.file.close()
    assert digest(q)==h
    save(out/'audit.json',dict(count=len(all_rows),frozen=True,weights=h))
if __name__=='__main__':probe()
