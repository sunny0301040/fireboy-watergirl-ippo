"""Mechanism controls, never imported by training or evaluation."""
from pure_ippo_env import *
from firewater_env import STAIR_APPROACH_ACTIONS
def expand(text):
    for word in text.split():
        a,_,n=word.partition('*')
        for _ in range(int(n or 1)):yield tuple(map(int,a))
if __name__=='__main__':
    prefix='41 44*5 11*2 14*3 44*3 41*3 11*3 44*6 11*8 10*2 00*6 44*4 00*5 55*5 22'
    after='02 05*2 02*4 22*3 02*13 05*3 00*5 10*4 00*14 04*4 00*6'
    extra='01*3 00*4 20*4 50*2 20*18 50*4 00*4 50*4 00*3 02*3 00*15 40*4 00*6'
    with browser() as e:
        install(e)
        for name in ['mutual','blocked']:
            ep=Episode(e,'full',1)
            log=Log(AUD/(name+'.csv'))
            acts=list(zip(*STAIR_APPROACH_ACTIONS))+list(expand(prefix))
            acts+=list(expand(after+' '+extra)) if name=='mutual' else [(0,w) for f,w in expand(after)]
            for i,a in enumerate(acts):
                _,end,_=ep.step(tuple(map(int,a)))
                for v in e.page.evaluate('()=>__fwEnv.trace'):
                    log.add(dict(step=i+1,frame=v['frame'],lift=v['lift'],b20=v['b20'],b22=v['b22'],ops=ep.row['operations'],assists=ep.row['assists'],fire=str(v[F]),water=str(v[W])))
                if end:break
            print(name,ep.row,ep.used)
            save(AUD/(name+'.json'),ep.row)

