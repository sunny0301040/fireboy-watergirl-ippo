from jump_env import *
seed(2026)
old,q=migrate()
mx=0.
log=Log(D/'reset_verified.csv')
with session() as s,torch.no_grad():
 e=s.env
 assert e.encoder.names==old.feature_names
 for m in ['origin','pool','early',*STARTS]:
    for phase in range(3 if m=='pool' else 1):
        for i in range(20):
            ep=s.start(m,i,phase);e=s.env
            if not i:print(m,phase,ep.xy,ep.state)
            assert not e.steps and not ep.row['total']
            for r in ROLES:
                x=torch.tensor(ep.obs[r])
                assert x[107]==1 and not x[-6:].any()
                for key in ('actor','critic'):
                    err=float((getattr(old.models[r],key)(x[:108])-getattr(q.models[r],key)(x)).abs().max())
                    mx=max(err,mx)
                    assert err<1e-5
            log.add(dict(mode=m,phase=phase,i=i,state=str(ep.state),xy=str(ep.xy),err=mx))
print('PASS',mx)
save(D/'pass.json',dict(err=mx,source=HASH))

