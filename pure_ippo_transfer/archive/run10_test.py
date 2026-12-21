"""Locked Run10 evaluation. One instance of real Chrome, no optimizer calls."""
from run10_train import *
@torch.no_grad()
def test10():
    t0=time.time()
    lock=read(R10/'locked.json')
    q=load10(lock['checkpoint']);base=load9(7)
    assert lock['test']==HELD and digest(q)==lock['weights']
    assert digest(base)==read(D9/'locked.json')['weights']
    old=digest(base),digest(q)
    d=R10/'test';d.mkdir()
    save(d/'plan.json',dict(test_file=sha('run10_test.py'),locked=lock,primary='full origin 1200, no reset actions, max once and 30 matched samples starting 222026; Wait9 U007 vs Run10. Additional S2 max all 3 and 12 sample. Capped at 38 minutes; complete pairs only.',lift_seed=223026))
    acts,eps,lifts=[Log(d/(n+'.csv')) for n in ['steps','episodes','lift']]
    n=0;lt=[];ep=[]
    with long_session() as s,frozen(q),frozen(base):
        assert s.b.version==read(R10/'protocol.json')['chrome']
        def pair(i,policy):
            nonlocal n
            for model,agent in [('wait9',base),('run10',q)]:
                n+=1
                r=run_case(s,agent,'full',n,HELD+i,policy,acts,prior=model=='wait9')
                assert r['reset_frames']==0
                row=dict(model=model,**r);ep.append(row);eps.add(row)
                print(n,model,policy,HELD+i,r['steps'],r['reason'],'dx',round(r['fmax']),round(r['wmax']),'strict',r['both'],'bank',r['both2'],'upper',r['fupper'],r['wupper'],flush=True)
        def retention(k,i,pol):
            for model,agent in [('wait9',base),('run10',q)]:
                seed(223026+i);ep0=begin7(s,k,i%3,223026+i);g=[]
                while True:
                    orig=view9(ep0)
                    ob=orig if model=='wait9' else features10(orig,ep0.lastz)
                    act=agent.act(ob,deterministic=pol=='max')[0]
                    z,_,end=step9(ep0,act,1,stats(agent,ob));g.append(z)
                    if end:break
                row=dict(model=model,seed=223026+i,policy=pol,**result9(ep0,g));lt.append(row);lifts.add(row)
        pair(0,'max')
        for i in range(3):retention(2,i,'max')
        for i in range(30):
            if time.time()-t0>2100 or (R10/'PAUSE').exists():break
            pair(i,'sample')
        for i in range(12):
            if time.time()-t0>2200 or (R10/'PAUSE').exists():break
            retention(2,i,'sample')
        for k in [0,.5,1,1.1,1.2]:
            if time.time()-t0>2220 or (R10/'PAUSE').exists():break
            for j in range(3):retention(k,j,'max')
    for f in (acts,eps,lifts):f.file.close()
    assert old==(digest(base),digest(q))
    save(d/'audit.json',dict(unchanged=True,weights=old,minutes=(time.time()-t0)/60,full=len(ep),s2=sum(r['stage']==2 for r in lt),local=len(lt),wins=sum(r['win'] for r in ep)))
    print('frozen tests complete',len(ep),len(lt),flush=True)
if __name__=='__main__':test10()
