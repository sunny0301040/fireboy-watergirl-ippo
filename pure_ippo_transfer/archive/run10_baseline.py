"""Run10: Wait9 input bridge for original spawn and native pool resets."""
import wait9b_train as prev9
from wait9b_train import *
from pure_ippo_env import LEFT, Route
from types import SimpleNamespace
R10=Path('experiments/pure_ippo_from_scratch/20261220_run10_s2038')
def bridge(ep):
    if not ep.e.steps:
        z=ep.e.page.evaluate("""()=>{const dev=i=>__firewaterLiveReader.bindings.find(x=>x.entity.id===i).object;
        const out={lift:dev(30).body.y,b22:dev(22).state,b20:dev(20).state};
        for(const [i,r] of [[1,'fireboy'],[2,'watergirl']]){
          const p=__firewaterLiveReader.state['pers'+i];out[r]=jread(p);out[r].button=0;out[r].ride=false;
          for(let e=p.body.data.GetContactList();e;e=e.next){
           if(!e.contact.IsTouching()||!e.contact.IsEnabled())continue;
           if([dev(30).body.data,dev(22).button.body.data,dev(20).button.body.data].includes(e.other))throw Error('Unexpected mechanism at reset');
          }
        }return out}""")
        for r in ROLES:
            x,y,vx,vy=ep.xy[r]
            z[r].update(x=x,y=y,vx=vx,vy=vy)
        assert not z['b22'] and not z['b20'] and abs(z['lift']-400)<.02
    else:z=ep.e.page.evaluate('()=>__fwEnv.trace.at(-1)')
    obs={r:np.append(ep.obs[r],[z[r]['button']==22,z[o]['button']==22,z[r]['ride'],z[o]['ride']]).astype('f') for r,o in [(F,W),(W,F)]}
    assert all(len(o)==120 for o in obs.values())
    ep.lastz=z
    return view9(SimpleNamespace(lastz=z,obs=obs))
@torch.no_grad()
def baseline():
    q=load9(7);h=digest(q)
    assert read(D9/'locked.json')['weights']==h
    d=R10/'baseline';d.mkdir(parents=True)
    b=Log(d/'episodes.csv');a=Log(d/'steps.csv')
    with long_session() as s,frozen(q):
        for i,(mode,pol) in enumerate([('full','max'),('full','sample'),('pool','max'),('pool','sample'),('early','max'),('early','sample')]):
            m=217026+i;seed(m);ep=start(s,mode,i+1,m)
            while True:
                ob=bridge(ep);act=q.act(ob,deterministic=pol=='max')[0]
                z=dict(mode=mode,policy=pol,seed=m,step=ep.e.steps+1,fa=act[0],wa=act[1],**stats(q,ob))
                for r,k in zip(ROLES,'fw'):
                    z.update({k+key:ep.lastz[r][key] for key in ('x','y','vx','vy','support','keys')})
                a.add(z)
                _,end,_=ep.step(act)
                if end:break
            b.add(dict(policy=pol,**ep.row))
            print(mode,pol,ep.row['steps'],ep.row['reason'],ep.row['fmax'],ep.row['wmax'],ep.row['both'],flush=True)
        a.file.close();b.file.close()
        assert h==digest(q)
        save(d/'audit.json',dict(chrome=s.b.version,source=sha('run10_baseline.py'),weights=h,unchanged=True))
if __name__=='__main__':baseline()
