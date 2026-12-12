"""Normal-start audit: pool crossings, deaths (cause, place, time, whether own pool was already crossed), goo results.

Usage: python evaluate_normal.py CHECKPOINT EPISODES SEED OUT.json
"""
import sys,json,torch
from ippo_core import IndependentPPO
from workflow_utils import game_environment,reset_episode
from features import REWARD_V5,ROLES
ck,n,seed,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
torch.manual_seed(seed);rows=[]
with game_environment(max_steps=1200,action_repeat=8,on_error=lambda e,d:None,headless=True,reward_condition=REWARD_V5) as env:
    pair,_=IndependentPPO.load(ck)
    for i in range(n):
        obs,_=reset_episode(env,seed=seed+i);trail={r:[] for r in ROLES};cross={r:None for r in ROLES};t=0;goo={r:[0,0] for r in ROLES};act={r:False for r in ROLES}
        while True:
            a=pair.act(obs)[0]
            for k,r in enumerate(ROLES):
                b=env._last_live['actors'][r]['body'];trail[r].append([round(b['position']['x']),round(b['position']['y']),round(b['velocity']['x']),a[k]])
            obs,_,term,trunc,info=env.step(a);t+=1
            for r,f in zip(ROLES,('fireboy_water_crossed','watergirl_lava_crossed')):
                if cross[r] is None and info.get(f):cross[r]=t
                p=info['snapshot']['actors'][r]['body']['position']
                if not act[r] and 640<p['y']<700 and 930<p['x']<1060:act[r]=True;goo[r][0]+=1
                elif act[r] and p['y']<672 and p['x']<760:act[r]=False;goo[r][1]+=1
                elif act[r] and (p['x']>1100 or p['y']>705):act[r]=False;goo[r][0]-=1
            if term or trunc:break
        dead=[r for r in ROLES if term and (info['snapshot']['actors'][r].get('alive') is not True or info['snapshot']['actors'][r].get('is_dead'))]
        row={'steps':t,'dead':dead,'cross':cross,'goo':goo,'flags':[k for k in info if 'cross' in k] if i==0 else None}
        for r in dead:
            p=info['snapshot']['actors'][r]['body']['position'];row['where']=[round(p['x']),round(p['y'])];row['trail']=trail[r][-30:]
            row['cause']='goo' if p['y']<720 else 'own_pool_side'
        rows.append(row);print(i,{k:v for k,v in row.items() if k!='trail'},flush=True)
json.dump(rows,open(out,'w'))
