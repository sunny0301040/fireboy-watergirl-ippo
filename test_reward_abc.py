import unittest
import json
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stderr
from io import StringIO
from features import TeamReward, REWARD_CONDITIONS, ROLES, ABC
from ippo_core import Rollout
from evaluate_ippo import aggregate
from workflow_utils import EpisodeRewards, episode_progress
from train_ippo import store_transition, main

LEVEL = json.loads(Path('parsed_level/level_map.json').read_text(encoding='utf-8-sig'))
S = dict(gems=[], devices=[], actors={r:dict(alive=True,body=dict(position=dict(x=96,y=860))) for r in ROLES})


def trip(helper='fireboy', start=0, button='lower'):
    rider = ROLES[1-ROLES.index(helper)]
    frames = []
    for i in range(198):
        on = 1 <= i <= 98
        y = 400 + min(i, 96, max(0,194-i))
        f = dict(frame=i+start, upper=0, lower=0, lift=int(on), y=y)
        f[button] = int(on)
        f['lower_depth']=f['upper_depth']=0
        f[button+'_depth']=15*int(on)
        for r in ROLES:
            f[r] = dict(x=1150,y=y-49,vy=0,alive=True,upper=False,lower=False,
                        riding=r==rider and 97<=i<=194,ground=False)
        f[helper][button] = on
        if i>=195:
            f[rider].update(x=1050,y=317,ground=True)
        frames.append(f)
    return frames


def model(c='reward_c'):
    m = TeamReward(c, level=LEVEL)
    m.reset(S)
    return m


def run(m, frames, failed=False):
    return m.evaluate(S, terminated=failed, success=False, assist_frames=frames)[1]


class Tests(unittest.TestCase):
    def test_base(self):
        for c in (*ABC, 'shared_task_reward_v1'):
            m=model(c)
            m.reset(dict(gems=[dict(id=1,present_in_active_root=True)]))
            state=dict(gems=[],devices=[dict(id=22,raw_state=1)])
            for end,win,value in [(False,False,.395),(False,False,-.005),(True,True,19.995),(True,False,-20.005)]:
                self.assertAlmostEqual(m.evaluate(state,terminated=end,success=win)[0],value)

    def test_split(self):
        for h in ROLES:
            for c,extra in zip(ABC,[(0,0),(1,1),(2,0) if h==ROLES[0] else (0,2)]):
                info=run(model(c),trip(h))
                self.assertEqual(tuple(info['assist_bonus'].values()),extra)
                self.assertEqual(info['assist_events'][0]['helper'],h)
                self.assertEqual(info['base_reward'],-.005)

    def test_reset_duplicate_mutual(self):
        m=model()
        for i,h in enumerate([ROLES[0],ROLES[0],ROLES[1]]):
            self.assertEqual(len(run(m,trip(h,i*198))['assist_events']),int(i!=1))
        m.reset(S)
        self.assertTrue(run(m,trip())['assist_events'])
        m.reset(S)
        run(m,trip()[:100])
        m.reset(S)
        self.assertFalse(run(m,trip()[100:])['assist_events'])

    def test_across_steps(self):
        m=model()
        self.assertFalse(run(m,trip()[:102])['assist_events'])
        self.assertEqual(run(m,trip()[102:])['assist_events'][0]['step'],2)

    def test_upper(self):
        self.assertEqual(run(model(),trip(button='upper'))['assist_events'][0]['button'],20)

    def test_invalid(self):
        for key,i,r,v in [('lower',1,'fireboy',False),('upper',40,'watergirl',True),
                ('riding',120,'watergirl',False),('alive',150,'fireboy',False),
                ('alive',194,'watergirl',False),('lower',1,'watergirl',True),
                ('riding',97,'watergirl',None)]:
            f=trip()
            f[i][r][key]=v
            self.assertFalse(run(model(),f)['assist_events'])
        for last in (50,100,160,195):
            self.assertFalse(run(model(),trip()[:last])['assist_events'])
        self.assertFalse(run(model(),trip(),True)['assist_events'])

    def test_compression(self):
        f=trip()
        for i in range(2,20):
            f[i]['fireboy']['lower']=False
        self.assertTrue(run(model(),f)['assist_events'])
        f[10]['lower_depth']=0
        self.assertFalse(run(model(),f)['assist_events'])
        f=trip()
        f[90]['fireboy']['lower']=False
        self.assertFalse(run(model(),f)['assist_events'])

    def test_gaps(self):
        for replace in (True,False):
            f=trip()
            if replace: f[120]=None
            else: del f[120]
            info=run(model(),f)
            self.assertEqual(info['missing_assist_frames'],1)
            self.assertFalse(info['assist_events'])

    def test_buffers(self):
        b={r:Rollout(1,1) for r in ROLES}
        z=dict.fromkeys(ROLES,0)
        store_transition(b,z,(0,0),z,z,run(model(),trip()),z,False,False)
        for r,v in zip(ROLES,(1.995,-.005)):
            self.assertAlmostEqual(b[r].rewards[0],v)

    def test_legacy(self):
        for i,c in enumerate(REWARD_CONDITIONS[3:]):
            m=model(c)
            info=run(m,trip())
            self.assertEqual(info['reward_parts']['step'],-.001 if i else -.005)
            self.assertEqual('progress' in info['reward_parts'],i>=1)
            self.assertEqual('fireboy_water_crossing' in info['reward_parts'],i>=2)
            self.assertEqual('watergirl_lava_crossing' in info['reward_parts'],i>=3)
            self.assertFalse(info['assist_events'])

    def test_pure(self):
        for flag in ['--resume','--init-weights-from','--pool-demo-episodes','--pool-practice-steps',
                     '--stair-start-prob','--explore-archive','--explore-start-prob']:
            with patch('sys.argv',['train','--reward-condition','reward_a',flag,'1']), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    main()

    def test_no_partner_ride(self):
        f=trip()
        for item in f:
            item['fireboy']['riding']=item['watergirl']['riding']
            item['watergirl']['riding']=False
        self.assertEqual(run(model(),f)['assist_events'],[])

    def test_no_assist_for_pools(self):
        def jump(pool):
            return [dict(alive=True,body=dict(position=dict(x=x,y=y),velocity=dict(y=0)))
                    for x,y in [(pool.left-30,860),(pool.left+50,790),(pool.right+20,860)]]
        for c in (*ABC,*REWARD_CONDITIONS[3:7]):
            m=model(c)
            base,info=m.evaluate(S,terminated=False,success=False,fireboy_frames=jump(m.water_crossing),
                                 watergirl_frames=jump(m.lava_crossing),assist_frames=trip()[:3])
            self.assertTrue(info['both_pools_crossed'])
            self.assertFalse(info['assist_events'])
            self.assertEqual(sum(info['assist_bonus'].values()),0)
            if c in ABC:
                self.assertEqual(base,-.005)
            if c==REWARD_CONDITIONS[6]:
                self.assertAlmostEqual(base,5.999)

    def test_episode_metrics(self):
        rows=[]
        for frames in (trip(),trip()[:20]):
            ledger=EpisodeRewards()
            info=run(model(),frames)
            ledger.add(info)
            info['success']=None
            rows.append(dict(success=0,truncated=1,physics_seconds=1,episode_steps=1,
                             team_return=-.005,gems_collected=0,switches_activated=1,
                             **episode_progress(info),**ledger.row(info)))
        stats=aggregate(rows)
        self.assertEqual(stats['assist_count'],1)
        self.assertEqual(stats['assist_success_rate'],.5)
        self.assertEqual(stats['assisted_episode_rate'],.5)
        self.assertAlmostEqual(stats['average_agent_returns']['fireboy'],.995)
        self.assertAlmostEqual(stats['average_agent_returns']['watergirl'],-.005)

    def test_spring_requires_physical_return(self):
        for depth,expected in [(12,1),(15,0),(16,0),(None,0)]:
            f=trip()
            f[98]['fireboy']['lower']=False
            f[98]['lower_depth']=depth
            self.assertEqual(len(run(model(),f)['assist_events']),expected)
