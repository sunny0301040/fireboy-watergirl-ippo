"""Per-role enabling credit for ego_obs_v2.train_levels (still pure IPPO), as a controlled comparison.

The credit is frontier_ippo/enabling.py's EnablingCredit, unchanged: the role that switched on a lever/pusher ->
platform group (cooperation.py's operator) earns +2 when its partner then enters the group's platform area (once per
group and episode), +0.05 a step while the partner stays there with the group on (at most +1 per group), and -2 when
the episode ends in a death within 30 steps of its premature release; positive credit is capped at +6 per role and
episode. Only the operator's own reward changes; the team reward (V8 here) stays shared and unchanged.

train_levels.py gives both roles the same reward: a game worker sends env.step's reward and the trainer adds it to
both roles' rollouts. Without changing those files:
- install_workers() (at module top level, so vector_env's spawned workers run it too) wraps
  workflow_utils.game_environment so every game's step also runs an EnablingCredit for the episode. The credit starts
  on the episode's first step from the snapshot the episode starts from (env.steps is 0 after a reset and after a
  near-door or scattered start), and that snapshot is never paid. The step returns its reward as RoleReward: the same
  float, so the episode return and every log still read the team reward, carrying the step's bonus per role and, on the
  episode's last step, the episode's credit fields.
- install_trainer(enabled) makes train_levels' rollouts EnablingRollout, which keep each transition's bonus pair, and
  wraps IndependentPPO.update: with enabled, each role's own bonus is added to that role's rewards before GAE. Without
  it the bonus is computed and logged but never added, so the control run takes the same code path and trains on the
  team reward alone. config.json (hence every checkpoint's run_config) records the setting under 'enabling', and
  enabling.csv in the run directory lists every finished episode's credit fields.
Each role keeps its own actor, critic and optimizer, each critic sees only its own role's observation, and no
demonstrations are used.
"""
from __future__ import annotations

import csv
import hashlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import ippo_core

ROOT = Path(__file__).resolve().parents[1]
ROLES = ('fireboy', 'watergirl')
LOG_FIELDS = ('episode', 'worker', 'level', 'success', 'episode_steps', 'start', 'enable_fireboy', 'enable_watergirl',
              'enable_assists', 'enable_holds', 'enable_failures')
STATE = {'enabled': None, 'log': None, 'stream': None, 'episodes': 0}


class RoleReward(float):
    """The team reward as a float, with the step's enabling bonus per role and, on an episode's last step, its fields."""

    def __new__(cls, value, bonus, fields=None):
        self = super().__new__(cls, value)
        self.bonus = dict(bonus);self.fields = fields
        return self

    def __reduce__(self):
        return RoleReward, (float(self), self.bonus, self.fields)


def attach(env):
    """Wrap one game's step with an EnablingCredit per episode."""
    from frontier_ippo.enabling import EnablingCredit
    if getattr(env, '_enabling_attached', False):return env
    base_step = env.step;env.enabling_credit = None

    def step(actions):
        if env.steps == 0 or env.enabling_credit is None:
            env.enabling_credit = EnablingCredit(env.level, env._last_live)
        credit = env.enabling_credit
        obs, reward, terminated, truncated, info = base_step(actions)
        bonus = credit.step(env._last_live, death=bool(terminated and info.get('success') is not True))
        return obs, RoleReward(reward, bonus, credit.fields() if terminated or truncated else None), terminated, truncated, info

    env.step = step;env._enabling_attached = True
    return env


def install_workers():
    import workflow_utils
    original = workflow_utils.game_environment
    if getattr(original, 'enabling', False):return

    @contextmanager
    def game_environment(**kwargs):
        with original(**kwargs) as env:
            yield attach(env)

    game_environment.enabling = True
    workflow_utils.game_environment = game_environment


class EnablingRollout(ippo_core.Rollout):
    """A rollout that also keeps each transition's enabling bonus pair (fireboy, watergirl)."""

    def __init__(self, capacity, obs_dim):
        super().__init__(capacity, obs_dim)
        self.bonus = np.zeros((capacity, 2), dtype=np.float32)

    def add(self, observation, action, log_prob, value, reward, next_value, terminated, truncated):
        i = self.size
        super().add(observation, action, log_prob, value, reward, next_value, terminated, truncated)
        bonus = getattr(reward, 'bonus', None)
        if bonus:self.bonus[i] = (bonus['fireboy'], bonus['watergirl'])

    @classmethod
    def concatenate(cls, parts):
        result = super().concatenate(parts);i = 0
        for part in parts:
            if part.size:result.bonus[i:i + part.size] = part.bonus[:part.size];i += part.size
        return result


def add_bonus(rollouts):
    """Add each role's own bonus to its rewards (what install_trainer(True) does before every update)."""
    for k, role in enumerate(ROLES):
        rollout = rollouts[role]
        rollout.rewards[:rollout.size] += rollout.bonus[:rollout.size, k]


def fingerprint():
    files = ('ego_obs_v2/enabling.py', 'ego_obs_v2/train_enabling.py', 'frontier_ippo/enabling.py', 'cooperation.py')
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}


def _log(worker, episode, fields):
    if STATE['log'] is None:return
    STATE['log'].writerow({'episode': STATE['episodes'], 'worker': worker, 'level': episode.get('level') or '',
                           'success': int(bool(episode.get('success'))), 'episode_steps': episode.get('steps'),
                           'start': episode.get('start') or '', **fields})
    STATE['stream'].flush();STATE['episodes'] += 1
    if fields['enable_assists'] or fields['enable_failures']:
        print(f"Enabling credit ({Path(episode.get('level') or '').stem}): fireboy {fields['enable_fireboy']:+.2f}, "
              f"watergirl {fields['enable_watergirl']:+.2f}, assists {fields['enable_assists']}, failures {fields['enable_failures']}"
              f"{'' if STATE['enabled'] else ' (logged only, not added)'}", flush=True)


def install_trainer(enabled):
    import train_levels as base
    import vector_env
    from frontier_ippo import enabling as credit
    STATE['enabled'] = bool(enabled)
    base.Rollout = EnablingRollout
    cls = base.IndependentPPO;update = cls.update

    def update_with_bonus(self, rollouts, anchors=None, anchor_coef=0.):
        if STATE['enabled']:add_bonus(rollouts)
        return update(self, rollouts, anchors, anchor_coef)

    cls.update = update_with_bonus
    finished = vector_env.GameWorkers.finished

    def finished_logged(self, waiting):
        done = finished(self, waiting)
        for i, result in done:
            fields = getattr(result.get('reward'), 'fields', None)
            if result.get('episode') and fields:_log(i, result['episode'], fields)
        return done

    vector_env.GameWorkers.finished = finished_logged
    save = base.save_json_new

    def save_config(path, data):
        if Path(path).name == 'config.json':
            data['enabling'] = {'credit_added': STATE['enabled'], 'credit': 'frontier_ippo/enabling.py EnablingCredit',
                                'assist': credit.ASSIST, 'hold': credit.HOLD, 'hold_cap': credit.HOLD_CAP,
                                'failure': credit.FAILURE, 'cap': credit.CAP, 'trainer': 'ego_obs_v2.train_enabling',
                                'sha256': fingerprint()}
            stream = (Path(path).parent / 'enabling.csv').open('x', encoding='utf-8-sig', newline='')
            STATE['stream'] = stream;STATE['log'] = csv.DictWriter(stream, fieldnames=LOG_FIELDS);STATE['log'].writeheader()
        return save(path, data)

    base.save_json_new = save_config
