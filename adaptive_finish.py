from adaptive_browser import *
from concurrent.futures import ThreadPoolExecutor
def gate(q,base,target):
    with frozen(q):
        for m in dict.fromkeys(['pool',target,'fartherF','flightF']):
            evaluate(validation,q,base,m)
def prepare():
    global valctx,validation
    valctx=long_session()
    validation=valctx.__enter__()
def finish():
    valctx.__exit__(None,None,None)
def train_remaining(pool):
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()==BASE
    plan=read(PLAN);levels=plan['levels']
    seed(2026);rng=random.Random(2026)
    p=T/'checkpoints/u10.pt'
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,ck=IndependentPPO.load(p,restore_rng=True)
    cfg=ck['run_config']
    assert cfg['sources']==fingerprints() and ck['steps']==5120 and ck['updates']==10
    prev=rows(T/'episodes.csv')+rows(T/'episodes_part2.csv')
    assert total(prev,'steps')==5115 and len(rows(T/'steps_part2.csv'))==2560 and len(rows(T/'updates_part2.csv'))==5
    for r in prev+[rows(T/'steps_part2.csv')[-1]]:
        m=rng.choices([0,1,2],plan['mix'])[0]
        assert levels[m]==r['mode']
        if m==0:assert rng.randrange(3)==int(r['phase'])
    cfg['restart']=dict(source=sha('adaptive_finish.py'),browser=sha('adaptive_browser.py'),resume=sha(p))
    d=T
    save(d/'restart.json',cfg['restart'])
    eps,steps,updates,gates=[Log(d/(n+'_part3.csv')) for n in ('episodes','steps','updates','gates')]
    ep=None;frames=total(prev,'frames')+40
    a=[{k:(int(v) if k in ['fireboy','watergirl','both','steps','frames','death','timeout','win','contacts','operations','assists','fgoo','wgoo','init_frames'] else v) for k,v in row.items()} for row in prev]
    level=1;passed=1;bad=0;reason='budget'
    with long_session() as s:
        for u in range(10,41):
            if u>10:
                buf={r:Rollout(512,116) for r in ROLES}
                group=[];agg=Counter()
                for j in range(512):
                    if ep is None:
                        slot=rng.choices([0,1,2],plan['mix'])[0]
                        if slot==0:m='pool' if level==1 or rng.random()<.7 else rng.choice(levels[1:level])
                        else:m=levels[min(level+slot-1,len(levels)-1)]
                        i=len(a)+2
                        ep=start(s,m,rng.randrange(3)+1 if m=='pool' else i)
                        ep.row['episode']=i
                    obs=ep.obs
                    acts,logs,val=q.act(obs)
                    z=trace(ep,acts)
                    reward,end,t=ep.step(acts)
                    attach(z,ep)
                    steps.add(dict(update=u,**z,**t))
                    frames+=t['frames']
                    for k,v in t.items():
                        if k!='reason':agg[k]+=v
                    nv=q.values(ep.obs) if not end else dict.fromkeys(ROLES,0.)
                    for i,r in enumerate(ROLES):buf[r].add(obs[r],acts[i],logs[r],val[r],reward,nv[r],end,False)
                    if end:
                        eps.add(ep.row);group.append(ep.row);a.append(ep.row);ep=None
                stats=q.update(buf)
                for r in ROLES:
                    for k,v in stats[r].items():
                        assert np.isfinite(v)
                        agg[r+'_'+k]=v
                    for k in ['actor','critic']:assert stats[r][k+'_parameter_change']>0
                    for j in range(6):agg[r+'_a'+str(j)]=float(np.mean(buf[r].actions==j))
                updates.add(dict(update=u,level=level,steps=u*512,**agg,**{'complete_'+k:v for k,v in summarise(group).items()}))
                print('update',u,frames,len(a),sum(y['both'] for y in a),flush=True)
                if u%5:continue
                checkpoint(q,d,u,cfg)
            target=levels[level]
            base=OUT/'validation'/f'u{u:02d}'
            if u>10:pool.submit(gate,q,base,target).result()
            vs={m:summary(base,m) for m in ['pool',target,'fartherF','flightF']}
            p=vs['pool']['both'];c=vs[target]['both']
            bad=bad+1 if p<10 else 0
            passed=passed+1 if min(p,c)>=12 else 0
            action='hold'
            if bad>=2:reason=action='stop_retention'
            elif passed>=2 and level<len(levels)-1:
                level+=1;action='promote'
            gates.add(dict(u=u,target=target,pool=p,current=c,passed=passed,bad=bad,action=action))
            print('gate',u,target,p,c,action,flush=True)
            if action=='promote':passed=0
            if bad>=2:break
    save(d/'training_summary.json',dict(steps=u*512,frames=frames,updates=u,interrupted=dict(episode=432,steps=5,frames=40),completed=summarise(a),partial=ep.row if ep else None,reason=reason))


def final_eval():
    s=validation

    fixed=read(OUT/'lock.json')
    label=fixed['label']
    assert sha(T/'checkpoints'/(label+'.pt'))==fixed['sha']
    last="u%02d"%read(T/'training_summary.json')['updates']
    for name in dict.fromkeys([label,last]):
        if name=='u00':continue
        q=restore(name)
        with frozen(q):
            for m in ['pool',*SPEC,'early','origin']:
                for pol in (['sample','max'] if m in ('pool','early','origin') else ['sample']):
                    base=OUT/'validation'/name
                    if not (base/(m+'_'+pol)/'summary.json').exists():evaluate(s,q,base,m,pol)
    q=restore(label)
    with frozen(q):
        for m in ['pool',*SPEC,'early','origin']:
            for pol in (['sample','max'] if m in ('pool','early','origin') else ['sample']):
                evaluate(s,q,OUT/'test'/label,m,pol,True)

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(prepare).result()
        try:
            train_remaining(pool)
            lock()
            pool.submit(final_eval).result()
        finally:pool.submit(finish).result()

