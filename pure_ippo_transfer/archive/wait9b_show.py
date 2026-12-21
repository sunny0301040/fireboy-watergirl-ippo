"""Real Wait9 S2 replay using the frozen policy. Test actions used only for checking."""
from wait9b_train import *
from backward_watch import PACE,SimpleNamespace,URL,open_forest_level,wait_level_ready,FirewaterEnv,setup,sync_playwright
import sys
@torch.no_grad()
def run():
    show='show' in sys.argv
    lock=read(D9/'locked.json')
    q=load9(lock['checkpoint'])
    assert digest(q)==lock['weights']
    out=D9/'replay'/datetime.datetime.now().strftime('%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    picks=[e for e in rows(D9/'test/episodes.csv') if e['experiment']=='primary' and e['stage']=='2' and e['model']=='wait9' and e['policy']=='max']
    assert len(picks)==3
    if show:
        j=int(sys.argv[2]) if len(sys.argv)>2 else 0
        assert 0<=j<3
        picks=[picks[j]]
    with sync_playwright() as pw,frozen(q):
        b=pw.chromium.launch(channel='chrome',headless=not show,args=['--start-maximized'] if show else [])
        p=b.new_page(viewport={'width':1280,'height':720})
        p.goto(URL,wait_until='domcontentloaded',timeout=180000)
        p.wait_for_function("()=>window.Phaser?.GAMES?.find(Boolean)?.state?.current==='menu'",timeout=720000)
        open_forest_level(p);wait_level_ready(p,timeout=180000)
        env=FirewaterEnv(p,max_steps=1200,action_repeat=8);setup(env)
        s=SimpleNamespace(env=env);cases=[]
        for case0 in picks:
            j=int(case0['variant']);m=int(case0['seed']);seed(m)
            ep=begin7(s,2,j,m)
            if show:
                p.bring_to_front();p.evaluate(PACE)
                def title(msg):p.evaluate('s=>document.getElementById("pilotStatus").textContent=s',f'Wait9 ｜ S2 地面起點 {j} ｜ '+msg)
                for i in range(5,0,-1):
                    title(f'{i} 秒後開始');p.wait_for_timeout(1000)
                title('凍結 IPPO ｜ 兩名角色自主操作')
            buf=[]
            while True:
                ob=view9(ep);act=q.act(ob,deterministic=True)[0]
                row,re,end=step9(ep,act,1,stats(q,ob));buf.append(row)
                if end:break
            result=result9(ep,buf)
            # Only after autonomous completion, compare with the historical test.
            expected=[e for e in rows(D9/'test/actions.csv') if e['case_id']==case0['case_id']]
            ok=len(expected)==len(buf) and all(all(abs(float(z[k])-float(v[k]))<1e-3 for k in ('fx','fy','wx','wy','fa','wa','lift','rf','b22')) for z,v in zip(expected,buf))
            ok=ok and all(str(result[k] if result[k] is not None else '')==case0[k] for k in ('first_off','first_supported','top_tick','stable_tick','skill','wait_ok'))
            print(j,m,ok,result['skill'],flush=True)
            cases.append(dict(variant=j,seed=m,matched=ok,result=result,actions=buf))
            if show:
                title(('局部成功' if result['skill'] else '未完成')+(' ｜ 重現一致' if ok else ' ｜ 與原局有差異'))
                p.wait_for_timeout(7000)
        b.close()
    assert digest(q)==lock['weights']
    save(out/'replay.json',dict(checkpoint=lock,visible=show,unchanged=True,cases=cases))
    assert all(v['matched'] for v in cases)
    print(out,flush=True)
if __name__=='__main__':run()
