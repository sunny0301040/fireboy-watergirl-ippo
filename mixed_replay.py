"""Recompute every action from frozen logits. Never play stored actions."""
from mixed_train import *
from backward_watch import PACE,SimpleNamespace,URL,open_forest_level,wait_level_ready,FirewaterEnv,setup,sync_playwright
@torch.no_grad()
def verify(s,q,d,k,pol,row,out=None):
    m=int(row['seed']);seed(m)
    ep=begin(s,k,int(row['variant']),m)
    expected=[v for v in rows(d/'actions.csv') if int(v['seed'])==m]
    if out:
        log=Log(out/(d.parent.parent.name+f'_s{k}_{pol}_{m}.csv'))
    else:
        p=ep.e.page;p.bring_to_front();p.evaluate(PACE)
        def show(msg):p.evaluate('msg=>document.getElementById("pilotStatus").textContent=msg',msg)
        for i in (3,2,1):
            show(f'Stage {k} ｜ Pure IPPO ｜ {i} 秒後開始');p.wait_for_timeout(1000)
        show(f'Stage {k} ｜ Pure IPPO ｜ 兩名角色自主操作')
    match=True;tick=0
    while True:
        act=q.act(expand_obs(ep.obs),deterministic=pol=='max')[0]
        _,end,_=ep.play(act)
        if len(expected)<ep.e.steps:match=False
        else:
            z=expected[ep.e.steps-1]
            match &= act==(int(z['fa']),int(z['wa'])) and abs(float(z['lift'])-ep.lastz['lift'])<.001
        if out:
            for v in ep.frames:
                tick+=1;log.add(dict(step=ep.e.steps,tick=tick,fa=act[0],wa=act[1],**v))
        if end:break
    result=ep.result()
    match &= len(expected)==ep.e.steps and all(result[i]==int(row[i]) for i in ['top','safe','skill','early_exit'])
    if not out:
        show('展示結束 ｜ '+('局部成功' if result['skill'] else '局部未完成'))
        p.wait_for_timeout(5000)
    return dict(seed=m,policy=pol,match=match,**result)
def candidates():
    for root,u in [(M/'test',read(M/'locked.json')['checkpoint'])]+[(TR/'validation'/f'u{i:02d}',i) for i in range(5,41,5)]:
        for pol in ('sample','max'):
            d=root/'s1'/pol
            for row in rows(d/'episodes.csv'):
                if int(row['skill']):yield u,d,pol,row
def audit_replay():
    out=M/'replay';out.mkdir()
    report=[];commands=[];cases=[]
    u=read(M/'locked.json')['checkpoint']
    for k in (*ST,2,3,4):
        d=M/'test'/f's{k}'/'sample'
        a=rows(d/'episodes.csv')
        for target_score in (1,0):
            row=next((v for v in a if int(v['skill'])==target_score),None)
            if row:cases.append((u,k,d,'sample',row))
    found=set()
    for i,d,pol,row in candidates():
        if i not in found:
            found.add(i)
            if (i,1,d,pol,row) not in cases:cases.append((i,1,d,pol,row))
    with long_session() as s:
        for i,k,d,pol,row in cases:
            q=restore_m(i);h=digest(q)
            with frozen(q):v=verify(s,q,d,k,pol,row,out)
            assert digest(q)==h
            report.append(dict(update=i,source=d.as_posix(),**v))
            print(i,k,v['seed'],v['match'],v['skill'],flush=True)
            if v['skill'] and k==1 and v['match']:
                commands.append(f".\\.venv\\Scripts\\python.exe mixed_replay.py show {i} {pol} {v['seed']}")
    csvout(out/'summary.csv',report)
    if commands:
        with (out/'demo.txt').open('x') as f:f.write('\n'.join(commands)+'\n')
def show_episode(i,pol,m):
    lock=read(M/'locked.json')
    root=M/'test' if TEST<=m<TEST+30 else TR/'validation'/f'u{i:02d}'
    if root==M/'test':assert i==lock['checkpoint']
    d=root/'s1'/pol
    row=next(v for v in rows(d/'episodes.csv') if int(v['seed'])==m and int(v['skill']))
    q=restore_m(i);h=digest(q)
    assert h==read(d/'summary.json')['weights']
    with sync_playwright() as pw,frozen(q):
        b=pw.chromium.launch(channel='chrome',headless=False,args=['--start-maximized'])
        p=b.new_page(viewport={'width':1280,'height':720})
        p.goto(URL,wait_until='domcontentloaded',timeout=180000)
        p.wait_for_function("()=>window.Phaser?.GAMES?.find(Boolean)?.state?.current==='menu'",timeout=720000)
        open_forest_level(p);wait_level_ready(p,timeout=180000)
        env=FirewaterEnv(p,max_steps=1200,action_repeat=8);setup(env)
        print(verify(SimpleNamespace(env=env),q,d,1,pol,row))
        assert h==digest(q)
        b.close()
if __name__=='__main__':
    if len(sys.argv)==1:audit_replay()
    elif sys.argv[1]=='show':show_episode(int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))

