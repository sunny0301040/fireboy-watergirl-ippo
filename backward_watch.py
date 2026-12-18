"""One visible real-time episode with a frozen copy of the paused actor pair."""
from backward_train import *
from types import SimpleNamespace
from playwright.sync_api import sync_playwright
from adaptive_browser import URL,open_forest_level,wait_level_ready,FirewaterEnv,setup
import time
# The only change during display is the wall-clock scheduling of existing 1/60 s ticks.
PACE="""() => {
 const w=__fwEnv, advance=w.advance;
 let start=null, ticks=0;
 w.advance=async n=>{
   if(start===null)start=performance.now();
   const trace=[],f=[],a=[];
   let z,secs=0,frames=0,logic=0;
   for(let i=0;i<n;i++){
     const target=start+ticks*1000/60;
     const ms=target-performance.now();
     if(ms>2)await new Promise(r=>setTimeout(r,ms-1));
     z=advance(1);ticks++;
     trace.push(...w.trace);f.push(...z.fireboy_frames);a.push(...z.watergirl_frames);
     frames+=z.physics_frames;secs+=z.physics_seconds;logic+=z.logic_ticks;
     if(z.ending)break;
   }
   w.trace=trace;
   return {...z,fireboy_frames:f,watergirl_frames:a,physics_frames:frames,physics_seconds:secs,logic_ticks:logic};
 };
 const h=document.createElement('div'); h.id='pilotStatus';
 h.style.cssText='position:fixed;left:50%;transform:translateX(-50%);top:4px;pointer-events:none;background:#101926e8;color:white;font:bold 18px sans-serif;z-index:2147483647;padding:6px 16px;border-radius:8px;white-space:nowrap';
 document.body.appendChild(h);
}"""
def show():
    paused=read(NEW/'pause_worker.json')
    cp=Path(paused['checkpoint']+'.pt')
    assert sha(cp)==paused['sha'] and len(rows(TRAIN/'steps.csv'))==paused['steps']==2048
    assert rows(TRAIN/'episodes.csv')[-1]['stage']=='1'
    q=restore_b(4);before=digest(q)
    d=NEW/'demo_u04'
    with sync_playwright() as pw,torch.no_grad(),frozen(q):
        b=pw.chromium.launch(channel='chrome',headless=False,args=['--start-maximized'])
        p=b.new_page(viewport={'width':1280,'height':720})
        p.goto(URL,wait_until='domcontentloaded',timeout=180000)
        p.wait_for_function("()=>window.Phaser?.GAMES?.find(Boolean)?.state?.current==='menu'",timeout=720000)
        open_forest_level(p);wait_level_ready(p,timeout=180000)
        env=FirewaterEnv(p,max_steps=1200,action_repeat=8)
        setup(env);s=SimpleNamespace(env=env)
        seed(2026)
        ep=Lesson(s,1,2026)
        assert ep.tracker.was_board and ep.tracker.was_held and ep.tracker.start==176
        print('initial positions',ep.xy)
        for i,r in enumerate(ROLES):
            baseline=read(NEW/'reset_obs.json')['states']['1'][i+3]
            print('diff',r,[(q.feature_names[j],float(x),float(y)) for j,(x,y) in enumerate(zip(ep.obs[r],baseline)) if abs(x-y)>1e-5])
            required=[j for j,name in enumerate(q.feature_names) if not name.startswith('device_32.')]
            np.testing.assert_allclose(ep.obs[r][required],np.array(baseline)[required],atol=1e-5,rtol=1e-5)
        d.mkdir()
        a=Log(d/'actions.csv');t=Log(d/'physical.csv')
        p.bring_to_front()
        p.evaluate(PACE)
        def status(msg):p.evaluate('msg=>document.getElementById("pilotStatus").textContent=msg',msg)
        print('ready',b.version,before,flush=True)
        for i in range(8,0,-1):
            status(f'IPPO  U04   ｜   Stage 1   ｜   {i} 秒後開始')
            p.wait_for_timeout(1000)
        status('IPPO  U04   ｜   Stage 1   ｜   雙人自主操作中')
        start_time=time.perf_counter()
        frames=[]
        while True:
            req=q.act(ep.obs,deterministic=False)[0]
            z,re,end=step(ep,req,1)
            a.add(z)
            for v in ep.frames:frames.append(dict(tick=len(frames)+1,step=z['step'],**v))
            if end:break
        elapsed=time.perf_counter()-start_time
        g=ep.result()
        assert len(frames)==g['frames'] and digest(q)==before and sha(cp)==paused['sha']
        assert len(rows(TRAIN/'steps.csv'))==2048
        for v in frames:t.add(v)
        out=dict(seed=2026,policy='sample',headless=False,stage_result=g,wall_seconds=elapsed,game_seconds=len(frames)/60,version=b.version,checkpoint=paused,models=before,unchanged=True,ppo_updates=0)
        save(d/'summary.json',out)
        print(out,flush=True)
        status('展示結束   ｜   '+('局部任務成功' if g['skill'] else '時間到，未完成局部任務' if g['timeout'] else '角色死亡')+'   ｜   訓練已暫停')
        p.wait_for_timeout(9000)
        b.close()
if __name__=='__main__':show()

