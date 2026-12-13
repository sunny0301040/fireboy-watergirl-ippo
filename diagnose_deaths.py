"""Record where and near which liquid each role dies.

Usage: python diagnose_deaths.py CHECKPOINT normal|mid EPISODES OUTPUT.json
normal starts from the original start (seeds 13026+i); mid cycles through
demonstrations/lift_practice_starts.json. Policies are sampled (torch seed 13026).
"""
import sys,json,torch,collections
sys.path.insert(0,'.')
from ippo_core import IndependentPPO
from workflow_utils import game_environment, reset_episode, load_explored_starts
from features import REWARD_V5, ObservationEncoder, ray_distance
L=json.load(open('parsed_level/level_map.json',encoding='utf-8'));enc=ObservationEncoder(L)
def hazard_at(x,y):
    out=[]
    for k,ps in enc.hazards.items():
        for p in ps:
            xs=[q['x'] for q in p];ys=[q['y'] for q in p]
            if min(xs)-16<=x<=max(xs)+16 and min(ys)-40<=y<=max(ys)+8: out.append(k)
    return sorted(set(out))
ckpt,mode,n,out=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]
torch.manual_seed(13026)
starts=load_explored_starts('demonstrations/lift_practice_starts.json') if mode=='mid' else None
rows=[]
with game_environment(max_steps=1200,action_repeat=8,on_error=lambda e,d:None,headless=True,reward_condition=REWARD_V5) as env:
    pair,_=IndependentPPO.load(ckpt)
    for i in range(n):
        if starts: obs,_=reset_episode(env,start_actions=starts[i%len(starts)])
        else: obs,_=reset_episode(env,seed=13026+i)
        trail=collections.deque(maxlen=6);steps=0
        while True:
            a=pair.act(obs)[0]
            obs,r,term,trunc,info=env.step(a);steps+=1
            snap=info['snapshot']
            trail.append({k:(round(snap['actors'][k]['body']['position']['x']),round(snap['actors'][k]['body']['position']['y']),a[i2]) for i2,k in enumerate(('fireboy','watergirl'))})
            if term or trunc: break
        row={'episode':i,'steps':steps,'end':'truncated' if trunc else ('success' if info.get('success') else 'died')}
        if row['end']=='died':
            dead=[k for k in ('fireboy','watergirl') if snap['actors'][k].get('alive') is not True or snap['actors'][k].get('is_dead')]
            row['dead']=dead
            row['where']={k:trail[-1][k] for k in dead}
            row['hazard']={k:hazard_at(*trail[-1][k][:2]) for k in dead}
            row['trail']=[{k:t[k] for k in dead} for t in trail]
        rows.append(row);print(json.dumps(row),flush=True)
json.dump(rows,open(out,'w',encoding='utf-8'),indent=1)
