"""Fixed five-stage test and paired controls; no updates or reselection."""
from exit_train import *
def run():
    lock=read(Z/'locked.json');u=lock['checkpoint']
    assert lock['sha']==sha(DEST/'checkpoints'/f'u{u:02d}.pt')
    q=restore_exit(u)
    assert lock['weights']==digest(q)
    d=Z/'test'
    spec=dict(lock=lock,script=sha('exit_test.py'),stages=[0,1,2,3,4],policies=['sample','max','random'],interventions=['block','delay'],N=30,paired='S2 all variants for each stochastic seed, reuse the primary row for its variant.')
    first=lock['test'][0]
    assert first==102026
    if not (Z/'test_spec.json').exists():save(Z/'test_spec.json',spec)
    else:assert read(Z/'test_spec.json')==spec
    with long_session() as s:
        for k in spec['stages']:
            for pol in spec['policies']:
                check_policy(s,q if pol!='random' else None,d,k,pol,30,first)
        for kind in spec['interventions']:
            for pol in spec['policies']:
                check_policy(s,q if pol!='random' else None,d,4,pol,30,first,kind)
        # Paired time-of-departure experiment. Keep separate from the primary test.
        paired=Z/'paired';paired.mkdir(exist_ok=True)
        out=Log(paired/'episodes.csv');trace=Log(paired/'actions.csv')
        with torch.no_grad(),frozen(q):
            for i in range(30):
                for j in range(3):
                    if i%3==j:continue
                    n=first+i;seed(n)
                    ep=begin_exit(s,2,j,n);c=Counter()
                    while True:
                        act=q.act(ep.obs)[0]
                        z,re,end=take(ep,act,i+1)
                        trace.add(dict(seed=n,**z))
                        for key in CAP2:c['credit_'+key]+=z[key]
                        if end:break
                    out.add(dict(seed=n,episode=i+1,**ep.result(),**c))
                if i%5==4:print('paired seeds',i+1,flush=True)
    assert digest(q)==lock['weights']
    save(Z/'test_complete.json',dict(unchanged=True,weights=digest(q),normal=450,controls=180,extra_paired=60))
if __name__=='__main__':run()

