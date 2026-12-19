"""Diagnostic keyboard controls only, no policy loading or training."""
from pure_ippo_env import *
if __name__=='__main__':
    with browser() as e:
        install(e)
        log=Log(AUD/'release.csv')
        for i,(f,w) in enumerate([(0,0),(0,15),(21,0),(21,15),(22,15),(21,14)]):
            ep=Episode(e,'origin',i)
            for j in range(1,97):
                _,end,_=ep.step((2 if j==f else 5,2 if j==w else 5))
                log.add(dict(case=i,f_release=f,w_release=w,j=j,F=str(ep.xy[F]),W=str(ep.xy[W]),**ep.row))
                if end:break
            print(f,w,ep.row)

