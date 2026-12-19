"""Fixed step budgets for each training map, with isolated browser caches."""
from __future__ import annotations

import multiprocessing as mp
import time
import traceback

from team_ippo.games import browser_game
from vector_env import GameWorkers
from .doors import DoorScore


def transitions(game):
    """Use the same transition code in parallel and sequential environments."""
    def reset(level):
        game.cfg['stall_steps'] = 400
        obs = game.reset(level)
        doors = DoorScore(game.env._last_live['doors'])
        return obs, doors

    command, data = yield
    while True:
        if command == 'close':
            return
        if command == 'reset':
            level, variant, left = data
            obs, score = reset(level)
            command, data = yield 'ready', (game.env.encoder.names, obs)
            continue
        if command != 'step' or left <= 0:
            raise RuntimeError('Invalid rollout command')
        if game.progress.joint >= .8:
            game.cfg['stall_steps'] = 0
        result = game.step(data)
        left -= 1
        row = result['episode']
        score.observe(game.env._last_live['doors'], success=bool(row and row['success']),
                      death=bool(row and row['reason'] == 'death'))
        if not left and row is None:
            # Include partial transitions in PPO but exclude them from completed-game rates.
            p = game.progress
            result['truncated'] = True
            result['episode'] = dict(level=level, episode_steps=p.steps, team_return=sum(p.total.values()),
                success=0, reason='block_cut', gems_collected=None, switches_activated=None,
                wall_seconds=time.monotonic()-game.started, progress=sum(p.best)/2,
                joint_progress=p.joint, error='', **p.total)
        score.replace(result, game.progress.total['doors'], variant)
        if row and left:
            result['obs'], score = reset(level)
        command, data = yield 'step', result


def _play(conn, cache, cfg):
    try:
        with browser_game(cache, cfg) as game:
            runner = transitions(game)
            next(runner)
            while True:
                msg = conn.recv()
                if msg[0] == 'close':
                    return
                conn.send(runner.send(msg))
    except (KeyboardInterrupt, EOFError, BrokenPipeError):
        return
    except Exception:
        conn.send(('fatal', traceback.format_exc()))


class Workers(GameWorkers):
    def __init__(self, cfg, cache):
        ctx = mp.get_context('spawn')
        self.connections, self.processes, self.observations = [], [], []
        self.errors = 0
        try:
            for i in range(cfg['envs']):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_play, args=(child, cache/str(i), cfg), daemon=True)
                proc.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(proc)
        except BaseException:
            self.close()
            raise

    def start_block(self, levels, variant, length, features):
        if len(levels) != len(self.connections):
            raise ValueError('Expected one level per environment')
        self.observations.clear()
        for conn, level in zip(self.connections, levels):
            conn.send(('reset', (level, variant, length)))
        for i in range(len(levels)):
            names, obs = self._receive(i, 'ready')
            if names != features:
                raise ValueError('Unexpected observation layout')
            self.observations.append(obs)


class SingleBrowser:
    """Keep the same logical rollout streams in separate pages, loaded one at a time."""
    def __init__(self, cfg, cache):
        from playwright.sync_api import sync_playwright
        from team_ippo.games import Game
        self.pw = sync_playwright().start()
        self.browser = None
        self.connections, self.observations = [], []
        self.pending = {}
        try:
            self.browser = self.pw.chromium.launch(channel='chrome', headless=True)
            context = self.browser.new_context(viewport={'width': 1280, 'height': 720})
            for i in range(cfg['envs']):
                runner = transitions(Game(context.new_page(), cache/str(i), dict(cfg)))
                next(runner)
                self.connections.append(runner)
        except BaseException:
            self.close()
            raise

    def start_block(self, levels, variant, length, features):
        self.observations.clear()
        for i, (runner, level) in enumerate(zip(self.connections, levels, strict=True)):
            kind, (names, obs) = runner.send(('reset', (level, variant, length)))
            if kind != 'ready' or names != features:
                raise ValueError('Unexpected observation layout')
            self.observations.append(obs)
            print('Ready', i, level, flush=True)

    def send(self, i, actions):
        self.pending[i] = self.connections[i].send(('step', actions))

    def _receive(self, i, expected):
        kind, result = self.pending.pop(i)
        if kind != expected:
            raise ValueError('Unexpected response')
        return result

    def close(self):
        try:
            if self.browser:
                self.browser.close()
        finally:
            self.pw.stop()
