from adaptive_train import *
def train():
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'feature/pure-ippo-from-scratch'
    assert subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()==BASE
    assert choose()=='A'
    plan=read(PLAN);levels=plan['levels']
    assert len(list((OUT/'diagnosis').glob('*/*/summary.json')))==48
    seed(2026);rng=random.Random(2026)
    p=T/'checkpoints/u05.pt'
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    q,ck=IndependentPPO.load(p,restore_rng=True)
    cfg=ck['run_config']
    assert cfg['sources']==fingerprints() and ck['steps']==2560 and ck['updates']==5
    prev=rows(T/'episodes.csv')
    assert total(prev,'steps')==2560==len(rows(T/'steps.csv')) and len(rows(T/'updates.csv'))==5
    for r in prev:
        m=rng.choices([0,1,2],plan['mix'])[0]
        assert levels[m]==r['mode']
        if m==0:assert rng.randrange(3)==int(r['phase'])
    cfg['recovery']=dict(source=sha('adaptive_continue.py'),resume=sha(p))
    d=T
    save(d/'recovery.json',cfg['recovery'])
    eps,steps,updates,gates=[Log(d/(n+'_part2.csv')) for n in ('episodes','steps','updates','gates')]
    ep=None;frames=total(prev,'frames')
    a=[{k:(int(v) if k in ['fireboy','watergirl','both','steps','frames','death','timeout','win','contacts','operations','assists','fgoo','wgoo','init_frames'] else v) for k,v in row.items()} for row in prev]
    level=1;passed=bad=0;reason='budget'
    with session() as s:
        for u in range(5,41):
            if u>5:
                buf={r:Rollout(512,116) for r in ROLES}
                group=[];agg=Counter()
                for j in range(512):
                    if ep is None:
                        slot=rng.choices([0,1,2],plan['mix'])[0]
                        if slot==0:m='pool' if level==1 or rng.random()<.7 else rng.choice(levels[1:level])
                        else:m=levels[min(level+slot-1,len(levels)-1)]
                        i=len(a)+1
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
            subprocess.run([sys.executable,'adaptive_continue.py','gate',str(u),target],check=True)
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
    save(d/'training_summary.json',dict(steps=u*512,frames=frames,updates=u,completed=summarise(a),partial=ep.row if ep else None,reason=reason))

if __name__=='__main__':
    if sys.argv[1]=='gate':
        label=f'u{int(sys.argv[2]):02d}'
        q=restore(label)
        with frozen(q),session() as s:
            for m in dict.fromkeys(['pool',sys.argv[3],'fartherF','flightF']):
                evaluate(s,q,OUT/'validation'/label,m)
    else:train()

