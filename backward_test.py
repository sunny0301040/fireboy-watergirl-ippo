"""Evaluate one pre-locked candidate with held-out seeds. No optimization."""
from backward_train import *
def run():
    gate=read(NEW/'gate.json')
    assert not gate['review_required'], 'audit eligibility before testing'
    u=gate['candidate']
    assert sha(TRAIN/'checkpoints'/f'u{u:02d}.pt')==gate['sha']
    q=restore_b(u)
    d=NEW/'test'
    lock=dict(**gate,weights=digest(q),test_code=sha('backward_test.py'),n=30,stages=[1,2,3,4],policies=['random','sample','max'],interventions=['block','delay'])
    if not (NEW/'test_lock.json').exists():save(NEW/'test_lock.json',lock)
    else:assert read(NEW/'test_lock.json')==lock
    with long_session() as s:
        for k in lock['stages']:
            for pol in lock['policies']:
                evaluate_set(s,None if pol=='random' else q,d,k,pol,30,82026)
        for kind in lock['interventions']:
            for pol in ('sample','random'):
                evaluate_set(s,q if pol=='sample' else None,d,4,pol,30,82026,kind)
    assert lock['weights']==digest(q)
    save(NEW/'frozen_test.json',dict(weights=digest(q),unchanged=True))
if __name__=='__main__':run()

