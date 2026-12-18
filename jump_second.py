import jump_train as t
from dataclasses import replace
if __name__=='__main__':
    plan=t.read(t.D/'second.json')
    t.CFG=replace(t.CFG,learning_rate=plan['lr'])
    load=t.load
    def restore(path):
        q=load(path)
        assert not any(o.state for o in q.optimizers.values())
        q.cfg=t.CFG
        for o in q.optimizers.values():
            for group in o.param_groups:group['lr']=t.CFG.learning_rate
        t.save(t.D/'second_source.json',dict(source=t.sha('jump_second.py'),plan=t.sha(t.D/'second.json')))
        return q
    t.load=restore
    t.train('round2')

