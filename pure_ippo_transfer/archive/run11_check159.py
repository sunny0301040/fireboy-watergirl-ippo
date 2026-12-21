import csv
from run11_train import *
@torch.no_grad()
def check():
    q=load10(16);d=R10/'train'/'validation'/'u016'
    h=digest(q);assert h==read(R10/'locked.json')['weights']
    with open(d/'actions.csv',encoding='utf8') as f:ref=[r for r in csv.DictReader(f) if r['policy']=='max' and r['mode']=='origin']
    with long_session() as s,frozen(q):
        assert s.b.version=='159.0.8154.112'
        env=Run10(s,'origin',1,218026);err=0.
        for i,v in enumerate(ref):
            act=q.act(env.ob,deterministic=True)[0]
            row,_,end=env.take(act,stats(q,env.ob))
            err=max(err,max(abs(float(row[k])-float(v[k])) for k in ['fx','fy','fvx','fvy','wx','wy','wvx','wvy']))
            assert int(v['fa'])==act[0] and int(v['wa'])==act[1] and err<.05,(i,err)
            assert end==(i+1==len(ref))
        assert len(ref)>40
        print('original replay',len(ref),err,flush=True)
        starts=[]
        for j in range(1,10):
            t=Run11(s,'launch',j,227126,(j-1)//3)
            starts.append(dict(index=j,xy=t.ep.xy,air=t.air))
            print('launch',j,t.ep.xy,flush=True)
        assert digest(q)==h
        save(Path('run11_compat159.json'),dict(original=read(R10/'protocol.json')['chrome'],current=s.b.version,matched=len(ref),max_abs=err,starts=starts,unchanged=True,weights=h))
if __name__=='__main__':check()
