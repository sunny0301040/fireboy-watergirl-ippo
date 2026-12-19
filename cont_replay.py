"""Recompute every action of selected continuation test episodes from frozen logits.

Never plays stored actions. `show` opens a visible Chrome window for a test episode
that was verified to match. Writes only under C/replay (exclusive create)."""
from cont_train import *
import mixed_replay as MR
def cases():
    lock=read(C/'locked.json');u=lock['checkpoint']
    for k in (*ST,2,3,4):
        d=C/'test'/f's{k}'/'sample'
        a=rows(d/'episodes.csv')
        for score in (1,0):
            row=next((v for v in a if int(v['skill'])==score),None)
            if row:yield u,k,d,'sample',row
    # second distinct S1 success, to check that success is not tied to one seed
    a=[v for v in rows(C/'test'/'s1'/'sample'/'episodes.csv') if int(v['skill'])]
    if len(a)>1:yield u,1,C/'test'/'s1'/'sample','sample',a[1]
def audit():
    out=C/'replay';out.mkdir()
    report=[];commands=[]
    with long_session() as s:
        for u,k,d,pol,row in cases():
            q=restore_c(u);h=digest(q)
            with frozen(q):v=MR.verify(s,q,d,k,pol,row,out)
            assert digest(q)==h
            report.append(dict(update=u,source=d.as_posix(),**v))
            print(u,k,v['seed'],v['match'],v['skill'],flush=True)
            if v['skill'] and v['match']:
                commands.append(f".\\.venv\\Scripts\\python.exe cont_replay.py show {k} {v['seed']}")
    csvout(out/'summary.csv',report)
    with (out/'demo.txt').open('x') as f:f.write('\n'.join(commands)+'\n')
def show(k,m):
    lock=read(C/'locked.json')
    d=C/'test'/f's{k}'/'sample'
    row=next(v for v in rows(d/'episodes.csv') if int(v['seed'])==m)
    q=restore_c(lock['checkpoint']);h=digest(q)
    assert h==read(d/'summary.json')['weights']==lock['weights']
    with MR.sync_playwright() as pw,frozen(q):
        b=pw.chromium.launch(channel='chrome',headless=False,args=['--start-maximized'])
        p=b.new_page(viewport={'width':1280,'height':720})
        p.goto(MR.URL,wait_until='domcontentloaded',timeout=180000)
        p.wait_for_function("()=>window.Phaser?.GAMES?.find(Boolean)?.state?.current==='menu'",timeout=720000)
        MR.open_forest_level(p);MR.wait_level_ready(p,timeout=180000)
        env=MR.FirewaterEnv(p,max_steps=1200,action_repeat=8);MR.setup(env)
        print(MR.verify(MR.SimpleNamespace(env=env),q,d,k,'sample',row))
        assert h==digest(q)
        b.close()
if __name__=='__main__':
    if len(sys.argv)==1:audit()
    elif sys.argv[1]=='show':show(float(sys.argv[2]) if '.' in sys.argv[2] else int(sys.argv[2]),int(sys.argv[3]))
