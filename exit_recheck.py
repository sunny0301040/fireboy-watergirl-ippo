"""Reobserve selected, already-scored episodes with the frozen model and record physics. No resampling or selection."""
from exit_train import *
@torch.no_grad()
def capture():
    lock=read(Z/'locked.json')
    q=restore_exit(lock['checkpoint'])
    assert digest(q)==lock['weights']
    out=Z/'recheck';out.mkdir()
    report=[]
    with long_session() as s,frozen(q):
        for k in (0,1,2,4):
            d=Z/'test'/f's{k}'/'sample'
            a=rows(d/'episodes.csv');logs=rows(d/'actions.csv')
            if k==1:cases=[v for v in a if int(v['mechanical']) or int(v['skill'])]
            elif k==0:cases=[next(v for v in a if int(v['skill'])),next(v for v in a if not int(v['skill']))]
            elif k==2:cases=[next(v for v in a if int(v['ride']))]
            else:cases=[next((v for v in a if int(v['skill'])),a[0])]
            for v in cases:
                n=int(v['seed']);seed(n)
                ep=begin_exit(s,k,int(v['variant']),n)
                t=ep.tracker
                src=[x for x in logs if int(x['seed'])==n]
                log=Log(out/f's{k}_{n}.csv')
                alt=AssistV2()
                if k>0:alt=copy.deepcopy(t.alt)
                i=0;sw=[];first=True;matched=True;prev=False
                for item in src:
                    a=q.act(ep.obs)[0]
                    matched &= a==(int(item['fa']),int(item['wa']))
                    _,end,c=ep.play(a)
                    matched &= abs(float(item['lift'])-ep.lastz['lift'])<.001
                    for h in ep.frames:
                        i+=1;bef=alt.release;alt.observe(h)
                        if h['b20'] and not prev:sw.append(i)
                        prev=h['b20']
                        w=h[W]
                        log.add(dict(tick=i,fa=a[0],wa=a[1],step=ep.e.steps,lift=h['lift'],b22=h['b22'],b20=h['b20'],fire=h[F],water=w,ride=int(supported(h)),v2_release=alt.release,previous_release=bef,v2_carry=alt.carried,safe=alt.safe))
                    if end:break
                r=ep.result()
                matched &= len(src)==ep.e.steps and int(v['skill'])==r['skill'] and int(v['mechanical'])==r['mechanical']
                report.append(dict(seed=n,matched=matched,b20_starts=str(sw),**r))
                print(k,n,matched,r['skill'],r['mechanical'],sw,flush=True)
    assert digest(q)==lock['weights']
    csvout(out/'summary.csv',report)
if __name__=='__main__':capture()

