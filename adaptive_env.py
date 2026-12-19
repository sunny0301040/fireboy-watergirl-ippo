from jump_train import *
from audit_pure_ippo import csvout,total,avg
OUT=Path('experiments/pure_ippo_from_scratch/20261217_adaptive_s2026')
B=D/'round1/checkpoints/u20.pt'
BH='a93c0b552b9c7583fd5ea0990db0a50d01c6aa47afec83dbfd305528b80bef2c'
def candidates():
    assert sha(B)==BH
    old,q=migrate()
    b=load(B)
    assert q.feature_names==b.feature_names
    return {'A':q,'B':b}
def audit():
    files={str(p):sha(p) for parent in [ROOT,D,Path('reports'),Path('checkpoints'),Path('demonstrations'),*Path('experiments').glob('pure_rl*')] for p in parent.rglob('*') if p.is_file() and p.name!='pure_ippo_adaptive_curriculum.md'}
    if (OUT/'before.json').exists():assert read(OUT/'before.json')==files
    else:save(OUT/'before.json',files)
    print('protected',len(files))
    for p in [ROOT/'pilot2',D/'round1',D/'round2']:
        cfg=read(p/'effective_config.json')
        assert cfg['pure_rl'] and cfg['seed']==2026 and cfg['reward']==REWARD
        assert len(rows(p/'updates.csv'))==40 and len(rows(p/'steps.csv'))==20480
        for path in (p/'checkpoints').glob('*.pt'):assert sha(path)==read(path.with_suffix('.json'))['sha256']
    for m in ['pool','near']:
        a=[r for r in rows(D/'round1/episodes.csv') if r['mode']==m]
        print(m,len(a),total(a,'both'))
    for candidate in ['pilot2','migrated','round1u20']:
        for v in sorted((D/'validation'/candidate).glob('*/evaluation_summary.json')):
            ep=rows(v.parent/'episodes.csv')
            assert [int(y['seed']) for y in ep]==list(range(12026,12046)) and total(ep,'both')==read(v)['both']
            print(candidate,v.parent.name,total(ep,'fireboy'),total(ep,'watergirl'),total(ep,'both'))
    candidates()
if __name__=='__main__':audit()

