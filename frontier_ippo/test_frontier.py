"""Unit tests for the frontier trainer that need no browser: python -m unittest frontier_ippo.test_frontier"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from features import ROLES
from ippo_core import IndependentPPO, PPOConfig, Rollout
from workflow_utils import HERE
from .archive import CAP, Archive, score
from .cells import CellCoder, largest_difference
from .games import decode, encode, fractions
from .ppo import update

MIXED = HERE/'ippo_levels_run_mixed_20261219_1119'/'checkpoints'/'step_001827904_u02381_final.pt'
BC = HERE/'ippo_levels_run_20261218_073525_477484'/'checkpoints'/'step_000960000_u01250_periodic.pt'
LEVEL = HERE/'parsed_level'/'levels'/'forest_07.json'
FOREST_16 = HERE/'parsed_level'/'levels'/'forest_16.json'


def report(level, actions, cells):
    return dict(level=level, actions=actions, cells=cells, success=0)


class ArchiveTest(unittest.TestCase):
    def test_shorter_route_replaces_and_resets_failures(self):
        archive = Archive()
        archive.add(report('L', 'abcdef', [['k', 6, .5, .5]]), 'train')
        archive.record_start(dict(level='L', key='k', outcome='ended'))
        self.assertEqual(archive.cells['L']['k']['failed'], 1)
        archive.add(report('L', 'xyz', [['k', 3, .5, .5]]), 'train')
        cell = archive.cells['L']['k']
        self.assertEqual((cell['actions'], cell['failed'], cell['seen']), ('xyz', 0, 2))
        archive.add(report('L', 'longer', [['k', 6, .5, .5]]), 'train')
        self.assertEqual(archive.cells['L']['k']['actions'], 'xyz')

    def test_failed_cells_leave_the_pools(self):
        archive = Archive()
        archive.add(report('L', 'aaaa', [['good', 2, .6, .6], ['bad', 4, .9, .9]]), 'train')
        for _ in range(2):
            archive.record_start(dict(level='L', key='bad', outcome='unsafe'))
        self.assertEqual([c['key'] for c in archive.train_pool('L')], ['good'])
        self.assertEqual([c['key'] for c in archive.explore_pool('L')], ['good'])

    def test_pool_order_threshold_and_weights(self):
        archive = Archive()
        archive.add(report('L', 'a' * 10, [['near', 1, .01, .01], ['mid', 5, .4, .2], ['far', 9, .8, .7]]), 'train')
        pool = archive.train_pool('L')
        self.assertEqual([c['key'] for c in pool], ['far', 'mid'])
        archive.record_start(dict(level='L', key='far', outcome='match'))
        self.assertAlmostEqual(archive.train_pool('L')[0]['weight'], 1 / math.sqrt(2))
        self.assertAlmostEqual(score(archive.cells['L']['far']), .75 + .35)

    def test_cap_keeps_highest_scores(self):
        archive = Archive()
        cells = [[f'k{i}', 1, i / (CAP + 10), i / (CAP + 10)] for i in range(CAP + 10)]
        archive.add(report('L', 'a', cells), 'train')
        self.assertEqual(len(archive.cells['L']), CAP)
        self.assertNotIn('k0', archive.cells['L'])
        self.assertIn(f'k{CAP + 9}', archive.cells['L'])

    def test_save_and_load(self):
        archive = Archive()
        archive.add(report('L', 'abc', [['k', 2, .3, .4]]), 'explore')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'archive.json'
            archive.save(path)
            loaded = Archive.load(path)
        self.assertEqual(loaded.cells, archive.cells)
        self.assertEqual(loaded.found, 1)


class EncodingTest(unittest.TestCase):
    def test_joint_actions_round_trip(self):
        actions = [(a, b) for a in range(6) for b in range(6)]
        text = encode(actions)
        self.assertEqual(len(text), 36)
        self.assertEqual(decode(text), actions)

    def test_fractions(self):
        frame = type('Frame', (), {'distance': (5., math.inf)})()
        self.assertEqual(fractions((10., 8.), frame), [.5, 0.])
        frame.distance = (20., 0.)
        self.assertEqual(fractions((10., 8.), frame), [0., 1.])


def fake_rollout(n, obs_dim, seed):
    rng = np.random.default_rng(seed)
    rollout = Rollout(n, obs_dim)
    for i in range(n):
        rollout.add(rng.normal(size=obs_dim).astype(np.float32), int(rng.integers(6)), -1.79, 0., float(rng.normal()) * 5,
                    0., False, i == n - 1)
    return rollout


class PPOTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.pair = IndependentPPO(8, [f'f{i}' for i in range(8)], PPOConfig(gamma=.997, minibatch_size=32, epochs=2))

    def test_critic_only_keeps_the_policy(self):
        actor = {r: copy.deepcopy(self.pair.models[r].actor.state_dict()) for r in ROLES}
        rollouts = {r: fake_rollout(64, 8, i) for i, r in enumerate(ROLES)}
        metrics = update(self.pair, rollouts, critic_only=True)
        for role in ROLES:
            self.assertEqual(metrics[role]['phase'], 'critic')
            self.assertEqual(metrics[role]['actor_parameter_change'], 0.)
            self.assertGreater(metrics[role]['critic_parameter_change'], 0.)
            for key, value in actor[role].items():
                self.assertTrue(torch.equal(value, self.pair.models[role].actor.state_dict()[key]))

    def test_full_update_changes_both(self):
        rollouts = {r: fake_rollout(64, 8, i) for i, r in enumerate(ROLES)}
        metrics = update(self.pair, rollouts)
        for role in ROLES:
            self.assertEqual(metrics[role]['phase'], 'ppo')
            self.assertGreater(metrics[role]['actor_parameter_change'], 0.)
            self.assertGreater(metrics[role]['critic_parameter_change'], 0.)
            self.assertTrue(math.isfinite(metrics[role]['explained_variance']))


@unittest.skipUnless(LEVEL.exists(), 'captured forest_07 map not present')
class CellTest(unittest.TestCase):
    def setUp(self):
        self.level = json.loads(LEVEL.read_text(encoding='utf-8'))
        self.coder = CellCoder(self.level)
        actor = lambda x, y: dict(alive=True, is_dead=False, body=dict(position=dict(x=x, y=y), velocity=dict(x=0., y=0.)))
        devices = [dict(id=e['id'], type=e['type'], raw_state=0, body=dict(position=dict(e['authored_center']), angle_rad=0.))
                   for e in self.level['entities'] if e.get('layer') == 'Objects' and e.get('authored_center')]
        self.snapshot = dict(actors=dict(fireboy=actor(100., 200.), watergirl=actor(300., 200.)), devices=devices)

    def test_key_uses_coarse_positions_and_switch_states(self):
        key = self.coder.key(self.snapshot)
        moved = copy.deepcopy(self.snapshot)
        moved['actors']['fireboy']['body']['position']['x'] += 10.  # same 64 px column
        self.assertEqual(self.coder.key(moved), key)
        moved['actors']['fireboy']['body']['position']['x'] += 64.
        self.assertNotEqual(self.coder.key(moved), key)
        if self.coder.state_ids:
            switched = copy.deepcopy(self.snapshot)
            next(d for d in switched['devices'] if d['id'] == self.coder.state_ids[0])['raw_state'] = 1
            self.assertNotEqual(self.coder.key(switched), key)

    def test_dead_role_is_not_startable(self):
        dead = copy.deepcopy(self.snapshot)
        dead['actors']['watergirl']['alive'] = False
        self.assertFalse(self.coder.startable(dead))

    def test_largest_difference(self):
        self.assertEqual(largest_difference([1., None, 3.], [1., None, 3.5]), .5)
        self.assertEqual(largest_difference([1., None], [1., 2.]), math.inf)
        self.assertEqual(largest_difference([1.], [1., 2.]), math.inf)


class FakeConnection:
    def __init__(self, messages):
        self.messages = list(messages)

    def poll(self):
        return bool(self.messages)

    def recv(self):
        return self.messages.pop(0)


class ExplorerQueueTest(unittest.TestCase):
    def test_reports_are_kept_between_drains_and_a_fatal_explorer_is_dropped(self):
        from .games import FrontierGames
        games = object.__new__(FrontierGames)  # no processes: only the explorer pipes matter here
        good = FakeConnection([('cells', {'n': 1}), ('cells', {'n': 2})])
        bad = FakeConnection([('cells', {'n': 3}), ('fatal', 'trace'), ('cells', {'n': 4})])
        games.explorers, games.explorer_errors, games.explorer_queue = [good, bad], [], []
        games._drain()  # what finished() does during a rollout
        good.messages.append(('cells', {'n': 5}))
        self.assertEqual([r['n'] for r in games.explorer_reports()], [1, 2, 3, 5])
        self.assertEqual(games.explorer_errors, [1])
        self.assertEqual(games.explorer_reports(), [])


ENABLING_LEVEL = {'entities': [
    {'id': 1, 'layer': 'Objects', 'type': 'lever', 'properties': {'group': 'g'}},
    {'id': 2, 'layer': 'Objects', 'type': 'platform', 'properties': {'group': 'g'},
     'collision_reference_pose': {'position': {'x': 500, 'y': 300}}},
    {'id': 3, 'type': 'door', 'role': 'fireboy', 'goal_anchor': {'x': 0, 'y': 0}},
    {'id': 4, 'type': 'door', 'role': 'watergirl', 'goal_anchor': {'x': 900, 'y': 0}},
]}


def scene(fire, water, on):
    """Fireboy and Watergirl positions and whether the lever's group is on (lever at (100, 300), platform at (500, 300))."""
    return {'actors': {'fireboy': {'alive': True, 'body': {'position': {'x': fire[0], 'y': fire[1]}}},
                       'watergirl': {'alive': True, 'body': {'position': {'x': water[0], 'y': water[1]}}}},
            'devices': [{'id': 1, 'anchor_position': {'x': 100, 'y': 300}},
                        {'id': 2, 'raw_state': int(on), 'body': {'position': {'x': 500, 'y': 300}}}]}


class EnablingTest(unittest.TestCase):
    def test_operator_is_paid_for_assist_and_hold_and_charged_for_a_fatal_release(self):
        from .enabling import ASSIST, FAILURE, HOLD_CAP, EnablingCredit
        credit = EnablingCredit(ENABLING_LEVEL, scene((100, 300), (800, 300), False))
        self.assertEqual(credit.step(scene((100, 300), (800, 300), True)), {'fireboy': 0., 'watergirl': 0.})
        self.assertEqual(credit.step(scene((100, 300), (500, 300), True)), {'fireboy': ASSIST, 'watergirl': 0.})
        for _ in range(40):
            credit.step(scene((100, 300), (500, 300), True))
        self.assertAlmostEqual(credit.total['fireboy'], ASSIST + HOLD_CAP)
        credit.step(scene((100, 300), (500, 300), False))  # released while Watergirl is on the platform
        self.assertEqual(credit.step(scene((100, 300), (500, 300), False), death=True)['fireboy'], FAILURE)
        self.assertEqual(credit.fields()['enable_watergirl'], 0.)
        self.assertEqual((credit.counts['assists'], credit.counts['failures']), (1, 1))

    def test_self_use_and_restored_assists_are_not_paid(self):
        from .enabling import EnablingCredit
        credit = EnablingCredit(ENABLING_LEVEL, scene((100, 300), (800, 300), False))
        credit.step(scene((100, 300), (800, 300), True))
        for _ in range(5):  # the operator itself walks onto its platform: not an assist
            self.assertEqual(credit.step(scene((500, 300), (800, 300), True)), {'fireboy': 0., 'watergirl': 0.})
        # A restored start with the group on and the partner already on the platform: nothing for the start itself,
        # only the hold that follows.
        credit = EnablingCredit(ENABLING_LEVEL, scene((100, 300), (500, 300), True))
        bonus = credit.step(scene((100, 300), (500, 300), True))
        self.assertEqual(credit.counts['assists'], 0)
        self.assertGreater(bonus['fireboy'], 0.)
        self.assertLess(bonus['fireboy'], .1)

    def test_cap_and_one_assist_per_group(self):
        from .enabling import CAP, EnablingCredit
        credit = EnablingCredit(ENABLING_LEVEL, scene((100, 300), (800, 300), False))
        for _ in range(4):  # switch on, Watergirl enters, leaves, group switched off and on again after a pause
            credit.step(scene((100, 300), (800, 300), True))
            credit.step(scene((100, 300), (500, 300), True))
            credit.step(scene((100, 300), (800, 300), True))
            for _ in range(40):
                credit.step(scene((100, 300), (800, 300), False))
        self.assertEqual(credit.counts['assists'], 1)
        self.assertLessEqual(credit.total['fireboy'], CAP)


class FakePair:
    def act(self, obs):
        return [0, 0], dict.fromkeys(ROLES, 0.), dict.fromkeys(ROLES, 0.)

    def values(self, obs):
        return dict.fromkeys(ROLES, 0.)


class FakeGames:
    size = 2

    def __init__(self, results):
        self.observations = [{role: np.zeros(2, dtype=np.float32) for role in ROLES}]
        self.results = list(results)

    def send(self, i, actions):
        pass

    def finished(self, waiting):
        return [(waiting[0], self.results.pop(0))]


class EnablingWiringTest(unittest.TestCase):
    def test_bonus_goes_into_its_own_role_only(self):
        from .collect import collect
        step = dict(final_obs=None, obs=None, reward=1., terminated=False, truncated=False, episode=None)
        games = FakeGames([dict(step, bonus={'fireboy': 2., 'watergirl': 0.}), dict(step, terminated=True)])
        rollouts = collect(FakePair(), games, 2, .1, lambda *_: None)
        np.testing.assert_allclose(np.asarray(rollouts['fireboy'].rewards), [.3, .1], rtol=1e-6)
        np.testing.assert_allclose(np.asarray(rollouts['watergirl'].rewards), [.1, .1], rtol=1e-6)

    def play(self, cfg):
        """Three steps of a FrontierGame over the base game's step: the group goes on with Fireboy at the lever,
        Watergirl enters the platform, then the episode ends in a death with the group still on."""
        from types import SimpleNamespace
        from unittest import mock
        from team_ippo.games import Game
        from .games import FrontierGame
        scenes = [scene((100, 300), (800, 300), True), scene((100, 300), (500, 300), True), scene((100, 300), (500, 300), True)]

        def base_step(game, actions):
            game.env._last_live = scenes.pop(0)
            end = not scenes
            episode = dict(level='forest_x', reason='death', success=0, team_return=1.) if end else None
            return dict(final_obs=None, obs=None, reward=0., terminated=end, truncated=False, episode=episode)

        with tempfile.TemporaryDirectory() as tmp:
            game = FrontierGame(None, Path(tmp), cfg)
            game.env = SimpleNamespace(level=ENABLING_LEVEL, _last_live=scene((100, 300), (800, 300), False))
            game.enabling = game._credit(game.env._last_live)
            game.coder = SimpleNamespace(startable=lambda snapshot: False)
            game.level, game.start = 'forest_x', dict(start='spawn', start_steps=0, start_key='', start_outcome='')
            with mock.patch.object(Game, 'step', base_step):
                return [game.step((0, 0)) for _ in range(3)]

    def test_game_adds_the_bonus_and_the_episode_fields(self):
        from .enabling import ASSIST, FIELDS, HOLD
        results = self.play(dict(enabling=True))
        self.assertEqual([r['bonus']['fireboy'] for r in results], [0., ASSIST, HOLD])
        self.assertEqual([r['bonus']['watergirl'] for r in results], [0., 0., 0.])
        episode = results[-1]['episode']
        self.assertEqual({k: episode[k] for k in FIELDS}, dict(enable_fireboy=ASSIST + HOLD, enable_watergirl=0.,
                                                               enable_assists=1, enable_holds=1, enable_failures=0))
        self.assertEqual(episode['team_return'], 1.)  # the team reward is not changed

    def test_without_the_flag_nothing_changes(self):
        results = self.play({})
        self.assertFalse(any('bonus' in r for r in results))
        self.assertFalse(any(k.startswith('enable_') for k in results[-1]['episode']))


class PlanTest(unittest.TestCase):
    def test_arm_choice(self):
        from .plan import arm_score, cleared
        result = {'per_level': {
            'forest_16': {'enabling/sample': dict(episodes=4, wins=2, mean_joint_progress=.5),
                          'control/sample': dict(episodes=4, wins=1, mean_joint_progress=.6)},
            'forest_20': {'enabling/sample': dict(episodes=4, wins=0, mean_joint_progress=.2),
                          'control/sample': dict(episodes=4, wins=3, mean_joint_progress=.4)}}}
        targets = ['forest_16', 'forest_20']
        self.assertEqual(cleared(result, 'enabling', targets), ['forest_16'])
        self.assertEqual(arm_score(result, 'enabling', targets), [1, 2, .7])
        self.assertEqual(arm_score(result, 'control', targets), [1, 4, 1.])

    def test_a_batch_stopped_at_the_budget_counts_as_finished(self):
        from .plan import cap_batch, reached
        self.assertEqual(reached({'status': 'complete', 'latest_checkpoint': 'a'}, 100), 'a')
        self.assertEqual(reached({'status': 'stopped', 'steps_added': 120, 'latest_checkpoint': 'b'}, 100), 'b')
        self.assertIsNone(reached({'status': 'stopped', 'steps_added': 60, 'latest_checkpoint': 'c'}, 100))
        self.assertEqual(reached({'status': 'stopped', 'steps_added': 60, 'latest_checkpoint': 'd'}, 100, before=50), 'd')
        self.assertIsNone(reached({'status': 'running', 'steps_added': 500}, 100))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'training_summary.json').write_text(json.dumps({'status': 'running', 'steps_added': 90}))
            self.assertFalse(cap_batch(path, 100))
            (path/'training_summary.json').write_text(json.dumps({'status': 'running', 'steps_added': 100}))
            self.assertTrue(cap_batch(path, 100))
            self.assertTrue((path/'STOP').exists())
            self.assertFalse(cap_batch(path, 100))  # asked once
        self.assertFalse(cap_batch(path, 100))  # the directory is gone

    def test_forest_16_is_left_out(self):
        from . import plan
        levels = (plan.A['targets'] + plan.REVIEW + plan.C_TARGETS + plan.B['targets'] + plan.VALIDATION
                  + plan.COOP_LEVELS + [plan.SMOKE_ENABLING_LEVEL])
        self.assertNotIn('forest_16', levels)


def tiny_grid():
    """A 3 x 3 LevelGrid: the middle tile is closed, its upper-left neighbour (behind a wall corner) is 4 tiles from the
    door, and the right column is 257-259 tiles away along the real route."""
    from level_navigation import LevelGrid
    grid = object.__new__(LevelGrid)
    grid.tile, grid.rows, grid.cols = 32., 3, 3
    d = np.array([[4., math.inf, 257.], [math.inf, math.inf, 258.], [math.inf, math.inf, 259.]])
    grid.distance = {'fireboy': d, 'watergirl': d.copy()}
    grid.doors = {role: {'x': 1e4, 'y': 1e4} for role in ROLES}
    return grid


def tiles(fire, water, alive=(True, True)):
    """A snapshot with each role's foot point in the given (row, column) tile of tiny_grid."""
    actor = lambda tile, ok: {'alive': ok, 'is_dead': not ok,
                              'body': {'position': {'x': tile[1] * 32. + 16., 'y': tile[0] * 32.}}}
    return {'actors': {'fireboy': actor(fire, alive[0]), 'watergirl': actor(water, alive[1])}, 'devices': []}


class NoWallTest(unittest.TestCase):
    def test_a_closed_tile_never_reads_closer_than_the_last_ordinary_tile(self):
        from .nowall import NoWall
        reader = NoWall(tiny_grid())
        readings = []
        for fire in [(2, 2), (1, 2), (1, 1), (0, 2)]:
            frame, plain = reader.frame(tiles(fire, (2, 2)))
            readings.append((plain.distance[0], frame.distance[0]))
        self.assertEqual(readings, [(259., 259.), (258., 258.), (5., 258.), (257., 257.)])
        self.assertEqual(reader.counts, {'capped': [1, 0], 'leaks': [1, 0]})

    def test_farther_readings_dead_roles_and_a_closed_first_tile_pass_through(self):
        from .nowall import NoWall
        reader = NoWall(tiny_grid())
        reader.frame(tiles((0, 0), (2, 2)))  # an ordinary tile 4 tiles from the door
        frame, plain = reader.frame(tiles((1, 1), (2, 2), alive=(True, False)))
        self.assertEqual(frame.distance[0], 5.)  # farther than the last ordinary tile: read as it is
        self.assertEqual((frame.distance[1], plain.distance[1]), (math.inf, math.inf))
        self.assertEqual(reader.counts['capped'], [0, 0])
        self.assertEqual(NoWall(tiny_grid()).frame(tiles((1, 1), (2, 2)))[0].distance[0], 5.)  # nothing better to go on

    def test_never_closer_than_door_distance(self):
        from .nowall import NoWall
        reader = NoWall(tiny_grid())
        rng = np.random.default_rng(0)
        for _ in range(200):
            fire, water = [tuple(int(v) for v in rng.integers(3, size=2)) for _ in range(2)]
            frame, plain = reader.frame(tiles(fire, water))
            self.assertTrue(all(a >= b for a, b in zip(frame.distance, plain.distance)))


@unittest.skipUnless(FOREST_16.exists(), 'captured forest_16 map not present')
class NoWallForest16Test(unittest.TestCase):
    def test_the_shaft_jump_next_to_the_spawn_is_caught(self):
        """Fireboy's positions in episode 0 of the forest_16 probe: spawn, the shaft, the jump, the landing."""
        from level_navigation import LevelGrid
        from .nowall import NoWall
        grid = LevelGrid(json.loads(FOREST_16.read_text(encoding='utf-8')))
        actor = lambda x, y: {'alive': True, 'is_dead': False, 'body': {'position': {'x': x, 'y': y}}}
        reader = NoWall(grid)
        readings = []
        for x, y in [(1082., 860.55), (1022., 803.), (1003., 775.5), (998., 770.6), (991., 783.)]:
            frame, plain = reader.frame({'actors': {'fireboy': actor(x, y), 'watergirl': actor(1088., 732.55)}})
            readings.append((plain.distance[0], frame.distance[0]))
        self.assertEqual(readings, [(263., 263.), (259., 259.), (5., 259.), (5., 259.), (257., 257.)])
        self.assertEqual(reader.counts['leaks'], [2, 0])


class FakeEnv:
    """Plays (fireboy tile, watergirl tile) pairs on tiny_grid; the first is the spawn, the last ends the episode by time."""

    def __init__(self, path):
        self.encoder = SimpleNamespace(grid=tiny_grid())
        self.rewards = SimpleNamespace(activated=set())
        self.path = list(path)
        self._last_live = tiles(*self.path.pop(0))
        self.level = {}

    def step(self, actions):
        self._last_live = tiles(*self.path.pop(0))
        info = dict(snapshot=self._last_live, success=False, new_gem_ids=[], new_switch_ids=[], gems_collected=0)
        return None, 0., False, not self.path, info


def play_path(path, cfg):
    """A FrontierGame over FakeEnv, set up as Game.reset and FrontierGame.reset would; returns every step's result."""
    from team_ippo.reward import Frame, Progress
    from .games import FrontierGame
    with tempfile.TemporaryDirectory() as tmp:
        game = FrontierGame(None, Path(tmp), dict(stall_steps=400, **cfg))
        game.env = FakeEnv(path)
        game.level, game.started = 'forest_x', time.monotonic()
        game.coder = SimpleNamespace(startable=lambda snapshot: False)
        game.start = dict(start='spawn', start_steps=0, start_key='', start_outcome='')
        game.spawn = Frame.read(game.env.encoder.grid, game.env._last_live)
        game.progress = Progress(game.spawn)
        game._track(game.env._last_live)
        results = []
        while not results or not results[-1]['episode']:
            results.append(game.step((0, 0)))
    return results


class NoWallGameTest(unittest.TestCase):
    OPEN = [((2, 2), (2, 2)), ((1, 2), (2, 2)), ((0, 2), (1, 2)), ((1, 2), (0, 2))]
    LEAK = [((2, 2), (2, 2)), ((1, 2), (2, 2)), ((1, 1), (2, 2)), ((1, 2), (2, 2))]

    def test_on_ordinary_tiles_the_no_wall_step_is_the_base_step(self):
        plain, walled = play_path(self.OPEN, {}), play_path(self.OPEN, dict(nowall=True))
        self.assertEqual([r['reward'] for r in plain], [r['reward'] for r in walled])
        a, b = plain[-1]['episode'], walled[-1]['episode']
        for key in a:
            if key != 'wall_seconds':
                self.assertEqual(a[key], b[key], key)
        self.assertEqual((b['nowall_progress'], b['nowall_joint_progress']), (a['progress'], a['joint_progress']))
        self.assertEqual((b['nowall_capped_fireboy'], b['nowall_leaks_fireboy']), (0, 0))
        self.assertFalse(any(k.startswith('nowall_') for k in a))

    def test_a_reading_through_a_wall_pays_only_without_the_flag(self):
        plain, walled = play_path(self.LEAK, {}), play_path(self.LEAK, dict(nowall=True))
        self.assertGreater(plain[1]['reward'], 3.)  # the jump into the closed tile: route 4 x (1 - 5/259) at once
        self.assertLess(walled[1]['reward'], .01)
        a, b = plain[-1]['episode'], walled[-1]['episode']
        self.assertAlmostEqual(b['progress'], a['progress'])  # door_distance's progress, recorded as before
        self.assertLess(b['nowall_progress'], .01)
        self.assertLess(b['route'], a['route'])
        self.assertEqual((b['nowall_leaks_fireboy'], b['nowall_leaks_watergirl']), (1, 0))


def restored_game(prefix, live, cfg):
    """FrontierGame.restore over FakeEnv: the spawn, a replayed prefix (fast_step), then the live steps to the end."""
    from unittest import mock
    from team_ippo.reward import Frame, Progress
    from . import games
    from .games import FrontierGame, encode
    replayed = list(prefix)

    def fake_reset(game, level):  # what Game.reset and FrontierGame.reset set up
        game.env = FakeEnv([((2, 2), (2, 2))] + list(live))
        game.env.rewards.reset = lambda snapshot: None
        game.env._observations = lambda snapshot: 'obs'
        game.level, game.started = level, time.monotonic()
        game.spawn = Frame.read(game.env.encoder.grid, game.env._last_live)
        game.progress = Progress(game.spawn)
        game.trace, game.visits, game.offset, game.enabling = [], {}, 0., None
        game._track(game.env._last_live)

    with tempfile.TemporaryDirectory() as tmp:
        game = FrontierGame(None, Path(tmp), dict(stall_steps=400, **cfg))
        game.coder = SimpleNamespace(startable=lambda snapshot: True, key=lambda snapshot: 'k')
        with mock.patch.object(FrontierGame, 'reset', fake_reset), \
                mock.patch.object(games, 'fast_step', lambda env, joint: (tiles(*replayed.pop(0)), False, False)):
            _, outcome = game.restore('forest_x', dict(key='k', actions=encode([(0, 0)] * len(prefix))), 100)
        best = list(game.progress.best)
        results = []
        while not results or not results[-1]['episode']:
            results.append(game.step((0, 0)))
    return outcome, best, results


class NoWallRestoreTest(unittest.TestCase):
    PREFIX = [((1, 2), (2, 2)), ((1, 1), (2, 2))]  # the replay ends with Fireboy in the closed tile (reads 5)
    LIVE = [((1, 2), (2, 2)), ((0, 2), (2, 2))]

    def test_a_start_restored_in_a_closed_tile_keeps_the_route_reward(self):
        outcome, best, results = restored_game(self.PREFIX, self.LIVE, dict(nowall=True))
        self.assertEqual(outcome, 'match')
        self.assertAlmostEqual(best[0], 1 - 258 / 259)  # capped by the last ordinary tile of the replayed route
        episode = results[-1]['episode']
        self.assertEqual((episode['nowall_capped_fireboy'], episode['nowall_leaks_fireboy']), (0, 0))  # replay excluded
        self.assertAlmostEqual(episode['progress'], (1 - 5 / 259) / 2)  # door_distance's reading, as recorded before
        self.assertGreater(sum(r['reward'] for r in results), 0.)  # 258 -> 257 still pays
        _, plain_best, plain_results = restored_game(self.PREFIX, self.LIVE, {})
        self.assertAlmostEqual(plain_best[0], 1 - 5 / 259)
        self.assertLess(sum(r['reward'] for r in plain_results), 0.)  # only the time cost: the route went at the restore


class NoWallPlanTest(unittest.TestCase):
    DONE_A = {'A_finish': {'final': 'a.pt', 'archive': 'a_archive.json'}, 'demo_control': {'finished': 'x'}}

    def train_commands(self, steps):
        """plan.main() on a status file with these steps done and every run failing at once: the training commands."""
        import sys
        from unittest import mock
        from . import plan
        calls = []

        def fake_run(cmd, log_path):
            calls.append([str(c) for c in cmd])
            return 1

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'plan_status.json').write_text(json.dumps(dict(steps=steps, review=list(plan.REVIEW))))
            argv = ['plan', '--out', tmp, '--skip-smoke', '--skip-baseline']
            with mock.patch.object(plan, 'run', fake_run), mock.patch.object(sys, 'argv', argv):
                with self.assertRaises(SystemExit):
                    plan.main()
            if not steps:
                with mock.patch.object(plan, 'run', fake_run):
                    with self.assertRaises(SystemExit):
                        plan.smoke_enabling(Path(tmp), Path(tmp)/'smoke.log')
        return [c for c in calls if 'frontier_ippo.train' in c]

    def test_only_c_and_b_train_with_the_no_wall_reward(self):
        *a, smoke = self.train_commands({})
        self.assertEqual(len(a), 2)  # A and its resume attempt
        self.assertTrue(all('--no-wall' not in c for c in a))
        self.assertTrue('--no-wall' in smoke and '--enabling' in smoke)  # the smoke test checks C's settings
        c = self.train_commands(dict(self.DONE_A))
        self.assertTrue(c and all('--no-wall' in cmd and '--enabling' in cmd for cmd in c))  # C_enabling runs first
        b = self.train_commands(dict(self.DONE_A, C_selection={'final': 'c.pt', 'archive': 'c_archive.json', 'extra': []}))
        self.assertTrue(b and all('--no-wall' in cmd and '--enabling' not in cmd for cmd in b))


class NoWallLineageTest(unittest.TestCase):
    def test_the_no_wall_reward_continues_the_pure_lineage(self):
        from features import egocentric_names
        from team_ippo.train import PURE_SHA
        from .nowall import NAME
        from .train import check_lineage
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fake.pt'
            path.write_bytes(b'not the pure checkpoint itself')
            data = dict(feature_names=egocentric_names(),
                        run_config=dict(pure_origin_sha256=PURE_SHA, reward_condition=NAME, observation='ego'))
            self.assertEqual(len(check_lineage(path, data)), 64)
            data['run_config']['reward_condition'] = 'joint_progress_v2'
            with self.assertRaises(SystemExit):
                check_lineage(path, data)


class EvaluateSummaryTest(unittest.TestCase):
    def test_no_wall_columns(self):
        from .evaluate import summarize
        base = dict(success=0, reason='timeout', progress=.5, joint_progress=.2)
        walls = dict(nowall_progress=.1, nowall_joint_progress=.05, nowall_capped_fireboy=1, nowall_capped_watergirl=0,
                     nowall_leaks_fireboy=1, nowall_leaks_watergirl=0)
        out = summarize([dict(base, **walls), dict(base, **dict(walls, nowall_leaks_fireboy=0, nowall_progress=.3))])
        self.assertEqual((out['mean_path_progress'], out['mean_nowall_path_progress']), (.5, .2))
        self.assertEqual((out['nowall_leak_steps'], out['episodes_with_nowall_leak']), (1, 1))
        self.assertNotIn('mean_nowall_path_progress', summarize([base]))


@unittest.skipUnless(MIXED.exists() and BC.exists(), 'local checkpoints not present')
class LineageTest(unittest.TestCase):
    def test_pure_mixed_is_accepted_and_bc_is_refused(self):
        from .train import check_lineage, resolve
        _, data = IndependentPPO.load(MIXED)
        self.assertEqual(len(check_lineage(MIXED, data)), 64)
        _, data = IndependentPPO.load(BC)
        with self.assertRaises(SystemExit):
            check_lineage(BC, data)
        sets = json.loads((HERE/'level_sets.json').read_text(encoding='utf-8'))
        self.assertEqual(resolve(['forest_03'], sets['train']), ['forest/levels/forest_03.json'])
        with self.assertRaises(SystemExit):
            resolve(['forest_05'], sets['train'])


if __name__ == '__main__':
    unittest.main()
