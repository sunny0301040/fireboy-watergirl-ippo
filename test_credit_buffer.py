from coop_train import *
for cond in 'ABC':
 for helper,rider in [(F,W),(W,F)]:
    re,b=allocate(cond,dict(common=5.),[dict(helper=helper,rider=rider)])
    buf={r:Rollout(1,120) for r in ROLES}
    zero=dict.fromkeys(ROLES,0.)
    roll(buf,dict.fromkeys(ROLES,np.zeros(120)),(2,4),zero,zero,re,zero,True)
    assert buf[helper].rewards[0]=={'A':5,'B':6,'C':7}[cond]
    assert buf[rider].rewards[0]=={'A':5,'B':6,'C':5}[cond]
    print(cond,helper,buf[helper].rewards[0],buf[rider].rewards[0])

