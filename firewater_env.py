"""Joint browser environment for two separate policies sharing one transition."""
from __future__ import annotations
import json
from numbers import Integral
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from features import FOREST_LEVEL_PATH, TeamReward, ROLES, REWARD_V1, make_encoder

HERE=Path(__file__).resolve().parent
KEYS=(('ArrowLeft','ArrowRight','ArrowUp'),('a','d','w'))
ACTION_KEYS=((),(0,),(1,),(2,),(0,2),(1,2))
POOL_PRACTICE_MAX_STEPS=48
# 168 frames of ordinary right input reach the takeoff approach at x≈792.
POOL_APPROACH_FRAME_BATCHES=(120,48)
STAIR_PRACTICE_MAX_STEPS=400
# Recorded V5 joint actions (fireboy, watergirl) at action_repeat=8: both roles cross their pools and
# stand on the top of the right-hand stairs (x≈1200, y≈764.5). Replay is deterministic.
STAIR_APPROACH_ACTIONS=('222222222222222222222555555552542555455555222225255554555552',
                        '222222222220000222255555552252555520052222525550555525552220')


class FirewaterEnv(gym.Env):
    metadata={'render_modes':['human']}

    def __init__(self,page,*,level_path=HERE/'parsed_level'/'level_map.json',action_repeat=8,max_steps=600,dt=1/60,reward_condition=REWARD_V1,observation='forest01'):
        super().__init__()
        if not 1<=action_repeat<=120 or max_steps<1:raise ValueError('Invalid episode configuration.')
        self.page=page;self.render_mode='human';self.action_repeat=action_repeat;self.max_steps=max_steps
        self.dt=dt;self.observation=observation;self.reward_condition=reward_condition
        self.action_space=spaces.MultiDiscrete([6,6])
        self.load_level(page,level_path)
        self.observation_space=spaces.Dict({role:spaces.Box(-1.,1.,shape=(self.encoder.size,),dtype=np.float32) for role in ROLES})
        self.steps=0;self.episode_physics_frames=0;self.episode_physics_seconds=0.
        self.start_mode='normal'
        # 'page' delivers the key events inside the game page (one round trip a step); 'keyboard' sends them
        # through the browser keyboard, as before. Both give the same transitions (test_fast_step.py).
        self.input_mode='page'
        self._episode_step_limit=max_steps

    def load_level(self,page,level_path):
        """Install the driver on a page that shows the level captured at level_path (also after a level switch)."""
        self.page=page;self.level_path=str(level_path)
        self.level=json.loads(Path(level_path).read_text(encoding='utf-8-sig'))
        encoder=make_encoder(self.level,self.observation)
        if getattr(self,'encoder',None) is not None and encoder.names!=self.encoder.names:
            raise ValueError('The new level changes the observation layout; use the ego observation for several levels.')
        previous=getattr(self,'rewards',None)
        self.encoder=encoder;self.rewards=TeamReward(self.reward_condition, level=self.level)
        if previous is not None:self.rewards.death_penalty=previous.death_penalty
        driver=(HERE/'controlled_driver.js').read_text(encoding='utf-8')
        reader=(HERE/'firewater_state_reader.js').read_text(encoding='utf-8')
        manifest={k:self.level[k] for k in ('level_path','map','entities','liquids')}
        installed=page.evaluate(driver,{'level':manifest,'reader_source':reader,'dt':self.dt})
        self._last_live=installed['snapshot'];self._first_reset=True;self._needs_reset=True

    def _release(self,suppress=False):
        failures=[]
        for group in KEYS:
            for key in group:
                try:self.page.keyboard.up(key)
                except Exception as error:failures.append(str(error))
        self._release_errors=failures
        if failures and not suppress:raise RuntimeError('Could not release keyboard: '+failures[0])

    def _observations(self,snapshot):
        remaining=max(0.,1-self.steps/self.max_steps)
        obs={role:self.encoder.encode(snapshot,role,remaining) for role in ROLES}
        if not self.observation_space.contains(obs):raise RuntimeError('Observation space validation failed.')
        return obs

    def _approach_water_pool(self):
        if self.level['level_path']!=FOREST_LEVEL_PATH:
            raise ValueError('Pool practice is calibrated for forest_01.')
        try:
            self.page.keyboard.down(KEYS[0][1])
            for frames in POOL_APPROACH_FRAME_BATCHES:
                move=self.page.evaluate('(n) => window.__fwEnv.advance(n)',frames)
                snapshot=move['snapshot']
                if (move['ending'] or move['physics_frames']!=frames or
                        snapshot.get('error') or snapshot.get('game_state')!='level'):
                    raise RuntimeError('Fireboy did not finish the pool practice approach.')
        finally:
            self._release(suppress=True)
        if self._release_errors:
            raise RuntimeError('Could not release keyboard: '+self._release_errors[0])
        fireboy=snapshot['actors']['fireboy']
        body=fireboy['body']
        position,velocity=body['position'],body['velocity']
        if (fireboy['alive'] is not True or fireboy['is_dead'] is True or
                not 770<=position['x']<=825 or not 850<=position['y']<=872 or velocity['x']<220):
            raise RuntimeError(f'Unexpected pool practice start: {position}, velocity={velocity}.')
        return snapshot

    def _replay_start(self,joint_actions,label):
        """Replay recorded (fireboy, watergirl) action strings through step() so rewards see the path."""
        if self.level['level_path']!=FOREST_LEVEL_PATH or self.action_repeat!=8:
            raise ValueError(f'{label} starts are recorded for forest_01 with action_repeat=8.')
        fireboy,watergirl=joint_actions
        if len(fireboy)!=len(watergirl) or not fireboy:raise ValueError(f'Invalid {label} start actions.')
        self._episode_step_limit=len(fireboy)+1
        self.steps=0;self.episode_physics_frames=0;self.episode_physics_seconds=0.
        for actions in zip(fireboy,watergirl):
            _,_,terminated,truncated,info=self.step(tuple(int(a) for a in actions))
            if terminated or truncated:raise RuntimeError(f'The {label} start replay ended the episode.')
        for role in ROLES:
            actor=info['snapshot']['actors'][role]
            if actor['alive'] is not True or actor['is_dead'] is True:raise RuntimeError(f'{role} is not alive at the {label} start.')
        return info

    def _approach_stairs(self):
        info=self._replay_start(STAIR_APPROACH_ACTIONS,'stair')
        snapshot=info['snapshot']
        for role in ROLES:
            actor=snapshot['actors'][role];position=actor['body']['position']
            if actor['alive'] is not True or not 1150<=position['x']<=1216 or not 750<=position['y']<=780:
                raise RuntimeError(f'Unexpected stair practice start for {role}: {position}.')
        if not info['both_pools_crossed']:raise RuntimeError('The stair approach did not register both pool crossings.')
        return snapshot

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if seed is not None:self.action_space.seed(seed)
        self._needs_reset=True
        self._release()
        # About 5% of Retries under 16 games leave a second body at a gem (ambiguous binding) or miss a gem, and further
        # Retries keep it; a fresh load of the level clears it, so reload the page once or twice before giving up.
        for attempt in range(3):
            if self._first_reset:
                snapshot=self.page.evaluate('() => window.__fwEnv.freeze()');self._first_reset=False
            else:
                self.page.evaluate('() => window.__fwEnv.beginReset()')
                self.page.wait_for_function('() => window.__fwEnv.error || window.__fwEnv.ready()',timeout=30000)
                snapshot=self.page.evaluate('() => window.__fwEnv.freeze()')
            if snapshot.get('error') or snapshot.get('game_state')!='level':raise RuntimeError('Reset did not produce a valid level snapshot.')
            expected={e['id'] for e in self.level['entities'] if e['type']=='diamond'}
            try:
                self.rewards.reset(snapshot)
                if self.rewards.initial_gems!=expected:raise RuntimeError('Reset is missing initial gems; start a fresh episode of the level.')
                break
            except (ValueError,RuntimeError) as error:
                if attempt==2 or not getattr(self,'level_file',None) or not ('Ambiguous gem binding' in str(error) or 'missing initial gems' in str(error)):raise
                self.reset_reloads=getattr(self,'reset_reloads',0)+1
                from workflow_utils import switch_level
                level_file=self.level_file;self.level_file=None;switch_level(self,level_file)
        near_water=bool(options and options.get('start_near_water'))
        on_stairs=bool(options and options.get('start_on_stairs'))
        explored=options.get('start_actions') if options else None
        if near_water+on_stairs+bool(explored)>1:raise ValueError('Choose one practice start.')
        self.start_mode='near_water' if near_water else 'stairs' if on_stairs else 'explored' if explored else 'normal'
        if near_water:
            snapshot=self._approach_water_pool()
            self.rewards.reset(snapshot)
        elif on_stairs:
            self._needs_reset=False
            snapshot=self._approach_stairs()
        elif explored:
            self._needs_reset=False
            snapshot=self._replay_start(explored,'explored')['snapshot']
        self._episode_step_limit=(min(self.max_steps,POOL_PRACTICE_MAX_STEPS) if near_water else
            min(self.max_steps,STAIR_PRACTICE_MAX_STEPS) if on_stairs or explored else self.max_steps)
        self._last_live=snapshot;self.steps=0;self.episode_physics_frames=0;self.episode_physics_seconds=0.
        self._needs_reset=False
        return self._observations(snapshot),{'snapshot':snapshot,'driver':self.page.evaluate('() => window.__fwEnv.status()'),
            'start_mode':self.start_mode,
            'seed_scope':'Python action sampling only; browser game randomness is not seeded.'}

    def step(self,actions):
        if self._needs_reset:raise RuntimeError('Call reset() before the next step.')
        if len(actions)!=2 or any(not isinstance(a,Integral) or isinstance(a,bool) or not 0<=a<6 for a in actions):
            raise ValueError('Expected two integer actions in [0,5], ordered fireboy, watergirl.')
        page_input=self.input_mode=='page'
        if not page_input:
            before=self.page.evaluate('() => window.__fwEnv.status()')
            if before['mode']!='frozen' or before['game_state']!='level':raise RuntimeError('Environment is not ready for an action.')
        try:
            if page_input:
                keys=[group[index] for group,action in zip(KEYS,actions) for index in ACTION_KEYS[int(action)]]
                result=self.page.evaluate('([keys,n]) => window.__fwEnv.act(keys,n)',[keys,self.action_repeat])
                before={'physics_frames':result['before_physics_frames']}
            else:
                self._release()
                for group,action in zip(KEYS,actions):
                    for index in ACTION_KEYS[int(action)]:self.page.keyboard.down(group[index])
                result=self.page.evaluate('(n) => window.__fwEnv.advance(n)',self.action_repeat)
            if result['ending']:
                self.page.wait_for_function("() => window.__fwEnv.error || Phaser.GAMES.find(Boolean).state.current === 'endGame'",timeout=8000)
                final=self.page.evaluate('() => window.__fwEnv.freeze()')
                status=self.page.evaluate('() => window.__fwEnv.status()')
            else:final=result['snapshot'];status=result['status']
            # Ending animations must not silently add extra physical transitions.
            if status['physics_frames']-before['physics_frames']!=result['physics_frames']:
                raise RuntimeError('Physics advanced while waiting for a terminal animation.')
            if final.get('error') or final['game_state'] not in ('level','endGame'):
                raise RuntimeError('Unexpected game scene or unreadable state.')
            terminated=final['game_state']=='endGame'
            success=final.get('success')
            if terminated and success not in (True,False):raise RuntimeError('Terminal success flag is missing.')
            if not terminated and result['physics_frames']!=self.action_repeat:
                raise RuntimeError('Incomplete physics action repeat.')
            live=result.get('last_live') or self._last_live
            self.steps+=1;self.episode_physics_frames+=result['physics_frames'];self.episode_physics_seconds+=result['physics_seconds']
            reward,reward_info=self.rewards.evaluate(live,terminated=terminated,success=success,
                fireboy_frames=result['fireboy_frames'],watergirl_frames=result['watergirl_frames'])
            practice_complete=self.start_mode=='near_water' and reward_info['fireboy_water_crossed']
            truncated=not terminated and (self.steps>=self._episode_step_limit or practice_complete)
            obs=self._observations(live)
            self._last_live=live;self._needs_reset=terminated or truncated
            info={**reward_info,'start_mode':self.start_mode,'pool_practice_complete':practice_complete,
                'success':success if terminated else None,'physics_frames':result['physics_frames'],
                'physics_seconds':result['physics_seconds'],'episode_physics_frames':self.episode_physics_frames,
                'episode_physics_seconds':self.episode_physics_seconds,'episode_steps':self.steps,
                'snapshot':live,'terminal_state':final if terminated else None,'driver':status,
                'observation_source':'last_valid_level_snapshot' if terminated else 'current_level_snapshot'}
        except BaseException:
            self._needs_reset=True
            raise
        finally:
            if page_input:self._release_errors=[]
            else:self._release(suppress=True)
        if self._release_errors:
            self._needs_reset=True
            raise RuntimeError('Could not release keyboard: '+self._release_errors[0])
        return obs,float(reward),bool(terminated),bool(truncated),info

    def close(self):
        self._release(suppress=True)
        try:self.page.evaluate('() => window.__fwEnv?.detach()')
        except Exception:pass

    def render(self):return None
