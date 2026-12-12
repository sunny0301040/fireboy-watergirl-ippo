"""Per normal-start episode: did each role reach the corridor right of the green goo, and land left of it?

Usage: python evaluate_goo.py CHECKPOINT EPISODES

Survival alone is misleading: a policy that never walks to the goo rarely dies. Seeds 13026+i, sampled
policies (torch seed 13026), full 1200-step episodes.
"""
import sys,torch;sys.path.insert(0,'.')
from ippo_core import IndependentPPO
from workflow_utils import game_environment,reset_episode
from features import REWARD_V5,ROLES
torch.manual_seed(13026);n=int(sys.argv[2]);tot={r:[0,0] for r in ROLES};died=0
with game_environment(max_steps=1200,action_repeat=8,on_error=lambda e,d:None,headless=True,reward_condition=REWARD_V5) as env:
    pair,_=IndependentPPO.load(sys.argv[1])
    for i in range(n):
        obs,_=reset_episode(env,seed=13026+i);reach={r:False for r in ROLES};cross=dict(reach)
        while True:
            obs,_,term,trunc,info=env.step(pair.act(obs)[0])
            for r in ROLES:
                p=info['snapshot']['actors'][r]['body']['position']
                if 640<p['y']<700 and 930<p['x']<1060:reach[r]=True
                if reach[r] and p['y']<672 and p['x']<760:cross[r]=True
            if term or trunc:break
        died+=bool(term)
        for r in ROLES:tot[r][0]+=reach[r];tot[r][1]+=cross[r]
        print(i,'died' if term else 'truncated','reach',reach,'cross',cross,flush=True)
print('TOTAL episodes',n,'died',died,'[reached corridor, crossed goo]',tot)
