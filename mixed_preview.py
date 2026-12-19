"""User-requested one-off live demonstration of the previous validated Stage 1 example."""
from mixed_replay import *
def preview():
    q=restore_exit(15)
    h=digest(q)
    assert h==read(Z/'locked.json')['weights']
    m=102048
    out=M/'preview_u15';out.mkdir()
    with sync_playwright() as pw,torch.no_grad(),frozen(q):
        b=pw.chromium.launch(channel='chrome',headless=False,args=['--start-maximized'])
        p=b.new_page(viewport={'width':1280,'height':720})
        p.goto(URL,wait_until='domcontentloaded',timeout=180000)
        p.wait_for_function("()=>window.Phaser?.GAMES?.find(Boolean)?.state?.current==='menu'",timeout=720000)
        open_forest_level(p);wait_level_ready(p,timeout=180000)
        env=FirewaterEnv(p,max_steps=1200,action_repeat=8);setup(env)
        seed(m)
        ep=begin_exit(SimpleNamespace(env=env),1,1,m)
        p.bring_to_front();p.evaluate(PACE)
        def show(msg):p.evaluate('msg=>document.getElementById("pilotStatus").textContent=msg',msg)
        for i in range(8,0,-1):
            show(f'Safe Exit U15 ｜ Stage 1 ｜ {i} 秒後開始');p.wait_for_timeout(1000)
        show('Safe Exit U15 ｜ 雙人自主操作 ｜ 1×')
        a=[];start_time=time.perf_counter()
        while True:
            act=q.act(ep.obs)[0]
            z,r,end=take(ep,act,1)
            a.append(z)
            if end:break
        elapsed=time.perf_counter()-start_time
        v=ep.result()
        show('展示結束 ｜ '+('隨台到頂並安全離台' if v['skill'] else '未完成局部任務'))
        assert h==digest(q)
        csvout(out/'live.csv',a)
        save(out/'summary.json',dict(model='exit U15',weights=h,seed=m,purpose='previous success demonstration only',wall=elapsed,updates=0,unchanged=True,**v))
        print(v,elapsed,flush=True)
        p.wait_for_timeout(7000)
        b.close()
if __name__=='__main__':preview()

