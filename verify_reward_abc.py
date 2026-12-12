"""Native keyboard-only Chrome validation, separate from policy training."""
import json
from features import ABC, ROLES, TeamReward
from firewater_env import STAIR_APPROACH_ACTIONS
from workflow_utils import game_environment, new_directory, save_json_new, environment_fingerprint

PREFIX = '41 44*5 11*2 14*3 44*3 41*3 11*3 44*6 11*8 10*2 00*6 44*4 00*5 55*5 22'
FIRE = '02 05*2 02*4 22*3 02*13 05*3 00*5 10*4 00*14 04*4 00*6'
SWAP = '20 50*2 20*4 22*3 20*31 50*3 00*5 01*4 00*14 40*4 00*6'
MUTUAL = '01*3 00*4 20*4 50*2 20*18 50*4 00*4 50*4 00*3 02*3 00*15 40*4 00*6'
SIGNALS = '01*3 00*4 20*5 00*5'


def expand(text):
    for token in text.split():
        pair, _, count = token.partition('*')
        for _ in range(int(count or 1)):
            yield tuple(map(int, pair))


def check(env, out, case, suffix):
    _, reset = env.reset(seed=2026)
    scores = {c: TeamReward(c, level=env.level) for c in ABC}
    for m in scores.values():
        m.reset(reset['snapshot'])
    actions = [tuple(map(int,p)) for p in zip(*STAIR_APPROACH_ACTIONS)] + list(expand(PREFIX))
    if case == 'control':
        actions.extend((0,b) for a,b in expand(FIRE))
    else:
        actions.extend(expand(suffix))
    report = dict(events=[], missing=0, attempts=0, upper_only=0, overlap=0, max_y=0,
                  rides=0, steps=0, physics_frames=0, spawn=reset['snapshot']['actors'])
    rider = 'fireboy' if case=='swap' else 'watergirl'
    with (out/(case+'.jsonl')).open('x') as log:
        for step, action in enumerate(actions,1):
            _,base,end,timeout,info = env.step(action)
            frames = info['assist_frames']
            row = dict(step=step, action=action, assist_frames=frames, base=base, scores={})
            for c,m in scores.items():
                r,d = m.evaluate(info['snapshot'],terminated=end,success=info['success'],
                    assist_frames=frames,physics_frames=info['physics_frames'])
                assert r==base and d['assist_events']==info['assist_events']
                row['scores'][c]={k:d[k] for k in ('agent_rewards','assist_bonus','reward_parts')}
            assert row['scores']['reward_b']['agent_rewards']==info['agent_rewards']
            for k in ('assist_events','missing_assist_frames','assist_attempts'):
                row[k]=info[k]
            print(json.dumps(row),file=log,flush=True)
            report['steps']=step
            report['missing']+=info['missing_assist_frames']
            report['attempts']+=info['assist_attempts']
            report['physics_frames']+=info['physics_frames']
            for f in frames:
                if not f:
                    continue
                report['max_y']=max(report['max_y'],f['y'])
                report['rides']+=int(f[rider]['riding'])
                report['upper_only']+=int(f['upper'] and not f['lower'] and f['watergirl']['upper'])
                report['overlap']+=int(f['upper'] and f['lower'] and f['watergirl']['upper'] and f['fireboy']['lower'])
                report['last']=f
            for ev in row['assist_events']:
                report['events'].append(dict(event=ev,base=base,scores=row['scores']))
            if end or timeout:
                report['early_end']=True
                break
    expected = 2 if case=='mutual' else int(case!='control')
    events = report['events']
    last = report['last'][rider]
    passed = not report['missing'] and not report.get('early_end') and len(events)==expected
    if expected:
        passed &= last['ground'] and 312<=last['y']<=322 and last['alive']
        for index,item in enumerate(events):
            target = 'fireboy' if index else rider
            passed &= item['event']['beneficiary']==target and item['event']['button']==(20 if index else 22)
            passed &= item['event']['helper']!=target and item['event']['platform']==30
            passed &= report['last'][target]['ground'] and 312<=report['last'][target]['y']<=322
            for c,bonus in zip(ABC,[(0,0),(1,1),(0,2) if target=='fireboy' else (2,0)]):
                passed &= tuple(item['scores'][c]['agent_rewards'][r] for r in ROLES)==tuple(item['base']+v for v in bonus)
        if case=='fire':
            passed &= bool(report['upper_only'] and report['overlap'] and all(i['event']['step']<=176 for i in events))
    else:
        passed &= report['max_y']<402 and not report['rides'] and last['y']>400
    report['passed']=passed
    save_json_new(out/(case+'.json'), report)
    print(case,passed,report['missing'],report['attempts'],[i['event'] for i in events],last,flush=True)
    return passed


if __name__=='__main__':
    out=new_directory('env_check_abc')
    print(out,flush=True)
    with game_environment(max_steps=600,action_repeat=8,headless=True,reward_condition='reward_b',
            on_error=lambda e,d:save_json_new(out/'error.json',dict(error=str(e),diagnostic=d))) as env:
        save_json_new(out/'config.json',dict(url=env.page.url,chrome=env.page.context.browser.version,
            level=env.level['level_path'],action_repeat=8,dt=1/60,randomness='browser unseeded',
            condition='reward_b',rescore=ABC,environment=environment_fingerprint()))
        results=[check(env,out,name,path) for name,path in (
            ('fire',FIRE+' '+SIGNALS),('control',''),('swap',SWAP),('mutual',FIRE+' '+MUTUAL))]
        raise SystemExit(0 if all(results) else 1)
