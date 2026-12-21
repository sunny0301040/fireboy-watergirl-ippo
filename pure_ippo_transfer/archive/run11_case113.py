"""Post-hoc episode 113 diagnostic. No action playback, training, or checkpoint selection.
Reuse the training RNG prefix once, but keep U013 frozen across the rollout boundary.
"""
from run11_b import *
from backward_watch import PACE,SimpleNamespace,URL,open_forest_level,wait_level_ready,FirewaterEnv,setup,sync_playwright
import sys,csv
@torch.no_grad()
def run(show):
    u=13;cp=path11(u);q=load11(u);before=digest(q)
    # Training episode 113 began at joint step 3498. No other episode is searched.
    rng=torch.load(cp,map_location='cpu',weights_only=True)['torch_rng']
    offset=3498-1-u*N
    assert offset==169
    d=R11/'case113'
    if not show:
        d.mkdir();actions=Log(d/'steps.csv');phys=Log(d/'physics.csv')
    pred=[];milestones={};tick=0
    with sync_playwright() as pw,frozen(q):
        b=pw.chromium.launch(channel='chrome',headless=not show,args=['--start-maximized'] if show else [])
        assert b.version==read(R11/'protocol.json')['chrome']
        p=b.new_page(viewport={'width':1280,'height':720})
        p.goto(URL,wait_until='domcontentloaded',timeout=180000)
        p.wait_for_function("()=>window.Phaser?.GAMES?.find(Boolean)?.state?.current==='menu'",timeout=720000)
        open_forest_level(p);wait_level_ready(p,timeout=180000)
        env=FirewaterEnv(p,max_steps=1200,action_repeat=8);setup(env)
        ep=Run11(SimpleNamespace(env=env),'full',113,320112)
        assert ep.ep.row['init_frames']==0
        if show:
            p.bring_to_front();p.evaluate(PACE)
            def label(msg):p.evaluate('t=>document.getElementById("pilotStatus").textContent=t',msg)
            for n in range(5,0,-1):
                label(f'Run11 U013 ｜ 原始出生點 ｜ 訓練案例再抽樣 ｜ {n} 秒後開始')
                p.wait_for_timeout(1000)
            label('兩個凍結的 PPO 自主決策 ｜ 指定訓練亂數，非獨立測試')
        torch.set_rng_state(rng)
        for _ in range(2*offset):torch.multinomial(torch.ones(1,6),1)
        while True:
            ob=ep.ob;a=q.act(ob)[0]
            row,_,end=ep.take(a,stats(q,ob));pred.append(row)
            for k in ('fbank2','wbank2','fupper','wupper'):
                if row[k] and k not in milestones:
                    milestones[k]=row['step'];print(k,row['step'],flush=True)
            if not show:
                actions.add(row)
                for z in p.evaluate('()=>__fwEnv.trace'):
                    tick+=1
                    phys.add(dict(frame=tick,step=row['step'],**{k+t:z[r][t] for k,r in zip('fw',ROLES) for t in ('x','y','vx','vy','keys','support','ground','alive')}))
            if end:break
        g=ep.result();assert before==digest(q)
        if show:
            label('已通關' if g['win'] else '本局結束 ｜ 雙人右岸落地 '+str(g['both2'])+' ｜ 未通關')
            p.wait_for_timeout(5500)
        b.close()
    if not show:
        actions.file.close();phys.file.close()
        assert tick==g['frames']
        # Only after the episode has ended, compare the original trace.
        with (TR11/'steps.csv').open() as f:old=[x for x in csv.DictReader(f) if x['episode']=='113']
        assert len(old)==599
        log=Log(d/'training_partial.csv')
        for x in old:log.add(x)
        log.file.close()
        ref=old[:N-offset]
        assert len(ref)==87
        same=sum(all(int(x[k])==v[k] for k in ('fa','wa')) for x,v in zip(ref,pred))
        delta=max(abs(float(x[k])-v[k]) for x,v in zip(ref,pred) for k in ('fx','fy','wx','wy'))
        out=dict(sha=sha(cp),unchanged=True,checkpoint=u,weights=before,offset=offset,reference_steps=len(ref),same_actions=same,position_delta=delta,events=milestones,result=g,
            note='post-hoc training RNG, frozen after step 87 as well, do not add to held-out statistics')
        save(d/'audit.json',out);print(out,flush=True)
if __name__=='__main__':run('--show' in sys.argv)
