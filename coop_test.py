"""Select within warmup on validation only, require a separate audit before ABC."""
from coop_train import *
import coop_train as tr
import coop_duration
import ast

def rank(stage):
    d=RUN/stage
    cfg=read(d/'effective_config.json')
    assert cfg['initial']==read(RUN/'warm1/effective_config.json')['initial']
    results=[]
    g=read(d/'training_summary.json')
    assert g['steps']==20480 and len(g['validation'])==8
    rand=read(d/'validation/random/summary.json')['success']
    for l in g['validation']:
        u=l['update'];label=f'u{u:02d}'
        sub=d/'validation'/label
        a,b=l['sample'],l['maximum']
        for k,z in [('sample',a),('max',b)]:
            m=rows(sub/k/'episodes.csv')
            assert summary(m)=={i:z[i] for i in summary(m)}
            assert len(m)==(10 if k=='sample' else 3)
            assert len(set(y['seed'] for y in m))==len(m)
            for e in m:
                assert int(e['success'])==sum(target(ev) for ev in ast.literal_eval(e['events']))
        lower=sum(float(z['lower']) for z in rows(sub/'sample/actions.csv'))
        key=[a['success'],b['success'],a['top'],a['released'],a['board'],a['ride'],lower,-u]
        p=d/'checkpoints'/(label+'.pt')
        assert sha(p)==read(p.with_suffix('.json'))['sha256']
        results.append(dict(stage=stage,update=u,path=p.relative_to(RUN).as_posix(),sha=sha(p),rank=key,random=rand,success=a['success'],mode=cfg['mode']))
    return max(results,key=lambda z:z['rank']),results

def lock():
    assert not (RUN/'test').exists()
    a,b=rank('warm1'),rank('warm2')
    print('selected',a[0],b[0])
    if any(z['success']>=2 and z['success']>z['random'] for z in [a[0],b[0]]):
        raise RuntimeError('Validation threshold reached. Audit before ABC.')
    save(RUN/'gate.json',{'pass':False,'audit':False,'reason':'Frozen success criterion not reached. No ABC.','validation':a[1]+b[1]})
    save(RUN/'locked.json',dict(models=[a[0],b[0]],seeds=[72026,72055],policies=['sample','max'],random='uniform',script=sha('coop_test.py')))

def test():
    lock=read(RUN/'locked.json')
    assert sha('coop_test.py')==lock['script']
    d=RUN/'test'
    with long_session() as s:
        for item in [None]+lock['models']:
            if not item:
                evaluate(s,None,d,'random','closer',test=True)
                continue
            stage=item['stage']
            if stage=='warm2':coop_duration.install()
            p=RUN/item['path']
            assert sha(p)==item['sha']
            q=tr.load_local(p)
            start_hash=digest(q)
            with frozen(q):
                for policy in lock['policies']:
                    result=evaluate(s,q,d/stage,policy,item['mode'],test=True)
                    if result['success']:
                        for check in ('block','delay'):
                            evaluate(s,q,d/stage,policy,item['mode'],test=True,control=check)
            assert digest(q)==start_hash
            save(d/stage/'frozen.json',dict(weights=start_hash,unchanged=True,source=item))
if __name__=='__main__':
    if sys.argv[1]=='preview':print(rank('warm1')[0])
    elif sys.argv[1]=='run':lock();test()

