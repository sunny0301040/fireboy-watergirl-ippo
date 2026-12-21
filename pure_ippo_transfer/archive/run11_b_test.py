"""Locked Run11 evaluation. One instance of real Chrome, no optimizer calls."""
from run11_b import *
@torch.no_grad()
def test11():
    t0=time.time()
    lock=read(R11/'locked.json')
    q=load11(lock['checkpoint']);base=load10(16)
    assert lock['test']==HELD and digest(q)==lock['weights']
    assert digest(base)==read(R10/'locked.json')['weights']
    old=digest(base),digest(q)
    d=R11/'test';d.mkdir()
    save(d/'plan.json',dict(test_file=sha('run11_b_test.py'),locked=lock,primary='full origin 1200, no reset actions, max once and 30 matched samples starting 232026; Run10 U016 vs Run11. Additional S2 max all 3 and 12 sample. Capped at 38 minutes; complete pairs only.',lift_seed=233026))
    acts,eps,lifts=[Log(d/(n+'.csv')) for n in ['steps','episodes','lift']]
    n=0;lt=[];ep=[]
    with long_session() as s,frozen(q),frozen(base):
        assert s.b.version==read(R11/'protocol.json')['chrome']
        def pair(i,policy):
            nonlocal n
            for model,agent in [('run10',base),('run11',q)]:
                n+=1
                r=case11(s,agent,'full',n,HELD+i,policy,acts,prior=model=='run10')
                assert r['reset_frames']==0
                row=dict(model=model,**r);ep.append(row);eps.add(row)
                print(n,model,policy,HELD+i,r['steps'],r['reason'],'dx',round(r['fmax']),round(r['wmax']),'strict',r['both'],'bank',r['both2'],'upper',r['fupper'],r['wupper'],flush=True)
        def retention(k,i,pol):
            for model,agent in [('run10',base),('run11',q)]:
                seed(233026+i);ep0=begin7(s,k,i%3,233026+i);g=[]
                while True:
                    orig=view9(ep0)
                    ob=features10(orig,ep0.lastz) if model=='run10' else features11(orig,ep0.lastz)
                    act=agent.act(ob,deterministic=pol=='max')[0]
                    z,_,end=step9(ep0,act,1,stats(agent,ob));g.append(z)
                    if end:break
                row=dict(model=model,seed=233026+i,policy=pol,**result9(ep0,g));lt.append(row);lifts.add(row)
        pair(0,'max')
        for i in range(3):retention(2,i,'max')
        for i in range(30):
            if time.time()-t0>2100 or (R11/'PAUSE').exists():break
            pair(i,'sample')
        for i in range(12):
            if time.time()-t0>2200 or (R11/'PAUSE').exists():break
            retention(2,i,'sample')
        for k in [0,.5,1,1.1,1.2]:
            if time.time()-t0>2220 or (R11/'PAUSE').exists():break
            for j in range(3):retention(k,j,'max')
    for f in (acts,eps,lifts):f.file.close()
    assert old==(digest(base),digest(q))
    save(d/'audit.json',dict(unchanged=True,weights=old,minutes=(time.time()-t0)/60,full=len(ep),s2=sum(r['stage']==2 for r in lt),local=len(lt),wins=sum(r['win'] for r in ep)))
    print('frozen tests complete',len(ep),len(lt),flush=True)
if __name__=='__main__':test11()
