"""Play native games with a private map cache for every browser process."""
from __future__ import annotations

import json
import multiprocessing as mp
import random
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from features import REWARD_V8
from firewater_env import FirewaterEnv
from vector_env import GameWorkers
from workflow_utils import HERE, URL, open_forest_level, wait_level_ready
from .reward import Frame, Progress


class Game:
    def __init__(self, page, cache, cfg):
        self.page, self.cache, self.cfg = page, cache, cfg
        cache.mkdir(parents=True, exist_ok=True)
        self.env = self.level = None

    def reset(self, level):
        if self.level != level:
            if self.env is not None:
                self.env.close()
            self.page.goto(URL, wait_until='domcontentloaded')
            open_forest_level(self.page, level)
            wait_level_ready(self.page)
            data = self.page.evaluate((HERE/'level_capture.js').read_text(encoding='utf-8'))
            if data['level_path'] != 'data/' + level:
                raise ValueError('Unexpected level loaded')
            path = self.cache / Path(level).name
            path.write_text(json.dumps(data), encoding='utf-8')
            # V8 supplies the existing event detector only. Its scalar reward is discarded.
            self.env = FirewaterEnv(self.page, level_path=path, max_steps=self.cfg['max_steps'],
                                    action_repeat=self.cfg['action_repeat'], reward_condition=REWARD_V8,
                                    observation='ego')
            self.level = level
        obs, info = self.env.reset()
        self.progress = Progress(Frame.read(self.env.encoder.grid, info['snapshot']))
        self.started = time.monotonic()
        return obs

    def step(self, actions):
        obs, _, terminal, truncated, info = self.env.step(actions)
        snapshot = info['snapshot']
        frame = Frame.read(self.env.encoder.grid, snapshot)
        win = terminal and info['success'] is True
        p = self.progress
        reward = p.advance(frame, success=win, death=terminal and not win,
                           new_gems=len(info['new_gem_ids']), devices=snapshot['devices'],
                           new_ids=info['new_switch_ids'])
        episode = None
        if terminal or truncated or p.stalled(self.cfg['stall_steps']):
            reason = 'win' if win else 'death' if terminal else 'timeout' if truncated else 'stall'
            truncated = not terminal
            episode = dict(level=self.level, episode_steps=p.steps, team_return=sum(p.total.values()),
                           success=int(win), reason=reason, gems_collected=info['gems_collected'],
                           switches_activated=len(self.env.rewards.activated), wall_seconds=time.monotonic()-self.started,
                           progress=sum(p.best)/2, joint_progress=p.joint, error='', **p.total)
        return dict(final_obs=obs, obs=obs, reward=reward, terminated=terminal,
                    truncated=truncated, episode=episode)


@contextmanager
def browser_game(cache, cfg):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True)
        try:
            yield Game(browser.new_page(viewport={'width': 1280, 'height': 720}), cache, cfg)
        finally:
            browser.close()


def _play(conn, index, cfg, weights, cache):
    rng = random.Random(cfg['seed'] * 1000 + index + cfg['start_steps'])

    def draw():
        return rng.choices(cfg['levels'], weights=list(weights))[0]

    ready = False
    failures = 0
    error = None
    while True:
        try:
            with browser_game(cache, cfg) as game:
                obs = game.reset(draw())
                if not ready:
                    conn.send(('ready', (game.env.encoder.names, obs)))
                    ready = True
                else:
                    # The browser failed while a transition was outstanding. Cut GAE here.
                    conn.send(('step', dict(final_obs=previous, obs=obs, reward=0., terminated=False,
                                            truncated=True, episode={'error': error})))
                count = 0
                while True:
                    command, actions = conn.recv()
                    if command == 'close':
                        return
                    previous = obs
                    result = game.step(actions)
                    if result['episode']:
                        count += 1
                        switch = count >= cfg['level_switch_every']
                        result['obs'] = game.reset(draw() if switch else game.level)
                        if switch:
                            count = 0
                    obs = result['obs']
                    conn.send(('step', result))
                    failures = 0
        except (KeyboardInterrupt, EOFError, BrokenPipeError):
            return
        except Exception:
            error = traceback.format_exc()
            failures += 1
            if failures >= 3:
                conn.send(('fatal', error))
                return


class TeamGames(GameWorkers):
    """Reuse the repository's async pipe protocol, with a separate worker entry point."""
    def __init__(self, cfg, cache, initial_weights):
        ctx = mp.get_context('spawn')
        self.connections, self.processes, self.observations = [], [], []
        self.levels = cfg['levels']
        self.weights = ctx.Array('d', initial_weights, lock=False)
        self.errors = 0
        try:
            for i in range(cfg['envs']):
                parent, child = ctx.Pipe()
                process = ctx.Process(target=_play, args=(child, i, cfg, self.weights, cache/str(i)), daemon=True)
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
            for i in range(cfg['envs']):
                names, obs = self._receive(i, 'ready')
                if i and names != self.names:
                    raise ValueError('Workers have different encoders')
                self.names, self.size = names, len(names)
                self.observations.append(obs)
        except BaseException:
            self.close()
            raise
