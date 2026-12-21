"""Chrome physical counterfactuals only, no PPO or demonstrations."""
import wait8_train as w8
from wait8_train import *
ROOT9=Path('experiments/pure_ippo_from_scratch/20261220_wait9_s2037')
def probe():
    q=w8.restore_3(3)
    assert digest(q)==read(w8.D/'locked.json')['weights']
    d=ROOT9/'physics'
    d.mkdir(parents=True)
    a=Log(d/'frames.csv');b=Log(d/'trials.csv')
    t0=time.time()
    with long_session() as s:
        for v in range(3):
            for delay,launch in [(0,5),(2,5),(3,5),(3,2)]:
                ep=S2aEpisode(s,2,v,207026+v)
                z=ep.lastz
                assert z[W]['support'] and not z[W]['ride'] and z['b22'] and not ep.tracker.trip
                with torch.no_grad():h=stats(q,observe8(ep))
                key=dict(variant=v,delay=delay,launch=launch)
                tick=0
                for j in range(6):
                    _,end,_=ep.play((4 if j==delay else 0,launch if not j else 2))
                    for f in ep.frames:
                        tick+=1
                        a.add(dict(**key,t=tick,x=f[W]['x'],y=f[W]['y'],vy=f[W]['vy'],support=f[W]['support'],platform=int(supported(f)),lift=f['lift'],button=f['b22']))
                    if end:break
                r=ep.result()
                val=dict(**key,x=z[W]['x'],y=z[W]['y'],jump_p=sum(h['wp'+str(i)] for i in (3,4,5)),hold_p=h['fp0']+h['fp2'],**{k:r[k] for k in ('first_supported','first_off','board','wait_ok','overlap','death')})
                b.add(val);print(val,round(time.time()-t0),flush=True)
        a.file.close();b.file.close()
        save(d/'done.json',dict(chrome=s.b.version,src=sha('wait9_probe.py'),trials=sha(d/'trials.csv'),frames=sha(d/'frames.csv'),seconds=time.time()-t0))
if __name__=='__main__':probe()
