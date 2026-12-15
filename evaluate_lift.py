"""Evaluate a checkpoint from the lift practice starts of both lift demonstrations.

Usage: python evaluate_lift.py CHECKPOINT [EPISODES_PER_START] OUTPUT.json

An episode counts as lifted when lever 25 was on, is back off, and the rider stands at y < 470 above
platform 33 (x < 200). Policies are sampled (torch seed 13026); each start allows at most 400 steps.
"""
import sys,json,torch
sys.path.insert(0,'.')
from ippo_core import IndependentPPO
from workflow_utils import game_environment, reset_episode
from lift_demonstrations import practice_starts, load_demo
from features import REWARD_V5, ExitRoute
route=ExitRoute(json.load(open('parsed_level/level_map.json',encoding='utf-8')))
ckpt=sys.argv[1];per=int(sys.argv[2]) if len(sys.argv)>2 else 5
torch.manual_seed(13026)
demos=['demonstrations/lift_fireboy_operator.json','demonstrations/lift_watergirl_operator.json']
rows=[]
with game_environment(max_steps=2000,action_repeat=8,on_error=lambda e,d:None,headless=True,reward_condition=REWARD_V5) as env:
    pair,_=IndependentPPO.load(ckpt) if ckpt!='random' else (None,None)
    for d in demos:
        demo=load_demo(d)
        for s in practice_starts([d]):
            for k in range(per):
                obs,_=reset_episode(env,start_actions=(s['fireboy'],s['watergirl']))
                lever_on=False;lifted=False;miny={'fireboy':1e9,'watergirl':1e9};end='truncated';steps=0
                while True:
                    a=pair.act(obs)[0] if pair else tuple(env.action_space.sample()) if hasattr(env.action_space,'sample') else (0,0)
                    obs,r,term,trunc,info=env.step(a);steps+=1
                    snap=info['snapshot'];dev={x['id']:x['raw_state'] for x in snap['devices']}
                    lever_on|=dev[25]==1
                    for role in miny: miny[role]=min(miny[role],snap['actors'][role]['body']['position']['y'])
                    devices={x['id']:x for x in snap['devices']};rider=snap['actors'][demo['rider']]
                    stand=route.standing_y(rider,devices)
                    if lever_on and dev[25]==0 and stand is not None and rider['body']['position']['y']<470 and rider['body']['position']['x']<200: lifted=True
                    if term or trunc:
                        dead=[k for k in miny if snap['actors'][k].get('alive') is not True or snap['actors'][k].get('is_dead')]
                        end=('died:'+'+'.join(dead)) if term and not info.get('success') else ('success' if term else 'truncated');break
                rows.append({'operator':demo['operator'],'start_step':s['steps'],'lever_on_seen':lever_on,'lifted':lifted,'end':end,'min_y':{k:round(v) for k,v in miny.items()},
                    'steps':steps,'last':{k:[round(snap['actors'][k]['body']['position'][q]) for q in ('x','y')] for k in miny}})
                print(rows[-1],flush=True)
summary={}
for r in rows:
    key=f"{r['operator']}_operator@{r['start_step']}";g=summary.setdefault(key,{'episodes':0,'lifted':0,'lever_on_seen':0,'died':0})
    g['episodes']+=1;g['lifted']+=r['lifted'];g['lever_on_seen']+=r['lever_on_seen'];g['died']+=r['end'].startswith('died')
print(json.dumps(summary,indent=1))
json.dump({'checkpoint':ckpt,'rows':rows,'summary':summary},open(sys.argv[3],'w',encoding='utf-8'),indent=1)
