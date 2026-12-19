"""物理驗收專用，禁止由訓練器匯入。"""
from pure_ippo_env import *
from firewater_env import STAIR_APPROACH_ACTIONS
def check():
    with browser() as e:
        install(e)
        print(e.encoder.size)
        for rep in (() if 'goo' in sys.argv else (8,4)):
            e.action_repeat=rep
            for name in ('forward','late','release','fire','water','controls'):
                ep=Episode(e,'origin',0)
                for j in range(96):
                    def a(n):
                        jump=n+(rep if name=='late' else 0)
                        return 2 if j*rep<jump else 5 if j*rep==jump else 0 if name=='release' else 2
                    acts={'fire':(2,0),'water':(0,2),'controls':(j%6,j%6)}.get(name,(a(168),a(120)))
                    _,end,_=ep.step(acts)
                    if end or j*rep>=232 and name not in ('fire','water'):break
                print(name,rep,ep.row,ep.xy)
                if name=='forward':assert ep.row['both'] and ep.row['fceiling'] and ep.row['wceiling']
                if name in ('fire','water'):assert ep.row['death'] and name in ep.row['reason']
        e.action_repeat=8
        for role in ROLES:
            ep=Episode(e,'full',1)
            for act in zip(*STAIR_APPROACH_ACTIONS):
                _,end,_=ep.step(tuple(map(int,act)))
                assert not end
            if role==W:
                ep.step((0,1))
            for j in range(40):
                action=4 if j<2 else 1
                _,end,_=ep.step((action,0) if role==F else (0,action))
                print(role,j,ep.xy[role])
                if end:break
            print(ep.row)
            assert ep.row['death'] and role in ep.row['reason'] and 768<=ep.xy[role][0]<=928 and 660<ep.xy[role][1]<700
def resets():
    with browser() as e:
        install(e)
        log=Log(AUD/'resets.csv')
        for m in ('pool','early'):
            for index in range(len(PHASES[m])):
                for i in range(20):
                    ep=Episode(e,m,i,index)
                    assert not any(t.hit for t in ep.routes.values())
                    assert ep.row['total']==0 and e.observation_space.contains(ep.obs)
                    log.add(dict(mode=m,phase=index,i=i,init=ep.row['init_frames'],start=str(ep.xy)))
                    print(m,index,i,ep.xy)
if __name__=='__main__':
    (resets if 'resets' in sys.argv else check)()

