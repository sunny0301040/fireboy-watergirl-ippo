"""Browser games that can begin an episode from an archived state, plus Go-Explore explorer processes.

A training worker plays like team_ippo.games (private map cache, joint_progress_v1 reward, stall cutoff) and, when the
trainer has sent start cells for the level, begins a share of its episodes by replaying a cell's joint action string
from a fresh episode. After the replay the reward state is rebuilt so that only progress beyond the restored state pays;
distances still count from the spawn, so progress values stay comparable between starts. Every episode reports the
startable cells it visited, with the shortest action prefix that reached each, so the archive grows from the policy's
own play. Explorer processes take archived cells, replay them and continue with sticky random actions, as
go_explore.py does on forest_01; they add cells but no PPO data.

With cfg['enabling'] every episode (from the spawn or a restored cell) gets an EnablingCredit (enabling.py) that sees
each step's snapshot; its per-role bonus is returned as result['bonus'] for collect.py to add to that role's own reward,
and its totals are added to the episode row. Without it nothing changes.

With cfg['nowall'] the reward, the archive's cell progress and the stall cutoff read nowall.NoWall's distance instead of
LevelGrid.door_distance; the observation is unchanged. team_ippo.games.Game.step reads the distance inline, so that
step is written out again here (_base_step) rather than changed; the episode row keeps progress and joint_progress as
door_distance measures them (a second Progress) and adds nowall.FIELDS. Without cfg['nowall'] the base step runs as is.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import random
import time
import traceback

from go_explore import fast_step
from team_ippo.games import Game, browser_game
from team_ippo.reward import Frame, Progress
from vector_env import GameWorkers
from .cells import CellCoder
from .enabling import EnablingCredit
from .nowall import NoWall

JOINT = '0123456789abcdefghijklmnopqrstuvwxyz'  # one character per joint action: 6 * fireboy + watergirl
_DECODE = {c: divmod(i, 6) for i, c in enumerate(JOINT)}
DOOMED_STEPS = 6  # states this many steps or fewer before a death are not archived
EXPLORE_ROUNDS_PER_LEVEL = 10


def encode(actions):
    return ''.join(JOINT[6 * int(a) + int(b)] for a, b in actions)


def decode(text):
    return [_DECODE[c] for c in text]


def fractions(start, frame):
    """Each role's covered share of its spawn walking distance to its door (0 at spawn, 1 at the door)."""
    out = []
    for origin, distance in zip(start, frame.distance):
        valid = math.isfinite(origin) and math.isfinite(distance)
        out.append(max(0., min(1., 1. - distance / max(1., origin))) if valid else 0.)
    return out


class FrontierGame(Game):
    """team_ippo.games.Game with archived starts and a record of the visited cells."""

    def __init__(self, page, cache, cfg):
        super().__init__(page, cache, cfg)
        self.coder = None
        self.coder_level = None
        self.trace, self.visits, self.offset = [], {}, 0.
        self.start = {}
        self.enabling = None
        self.nowall = self.plain = self.frame = None

    def _credit(self, snapshot):
        return EnablingCredit(self.env.level, snapshot) if self.cfg.get('enabling') else None

    def _track(self, snapshot):
        """With cfg['nowall'], begin the episode's NoWall reader at the spawn snapshot, and a Progress that reads
        door_distance for the row's progress and joint_progress. The reward's own Progress (from Game.reset) starts
        from the same distances: a first reading is never capped."""
        self.nowall = self.plain = self.frame = None
        if self.cfg.get('nowall'):
            self.nowall = NoWall(self.env.encoder.grid)
            self.nowall.frame(snapshot)
            self.plain = Progress(self.spawn)

    def reset(self, level):
        obs = super().reset(level)
        if self.coder_level != self.level:
            self.coder, self.coder_level = CellCoder(self.env.level), self.level
        self.spawn = Frame.read(self.env.encoder.grid, self.env._last_live)
        self.trace, self.visits, self.offset = [], {}, 0.
        self.start = dict(start='spawn', start_steps=0, start_key='', start_outcome='')
        self.enabling = self._credit(self.env._last_live)
        self._track(self.env._last_live)
        return obs

    def replay(self, actions, watch=None):
        """Replay joint actions from the current state without encoding; return the last snapshot or None if it ended.
        watch, if given, sees every replayed snapshot (the NoWall reader follows the route this way)."""
        snapshot = self.env._last_live
        for joint in actions:
            snapshot, ended, _ = fast_step(self.env, joint)
            if ended:
                return None
            if watch:
                watch(snapshot)
        return snapshot

    def restore(self, level, cell, budget):
        """Begin an episode at an archived cell. Returns (obs, outcome); obs is None when the start failed."""
        self.reset(level)
        actions = decode(cell['actions'])
        snapshot = self.replay(actions, self.nowall.frame if self.nowall else None)
        if snapshot is None:
            return None, 'ended'
        if not self.coder.startable(snapshot):
            return None, 'unsafe'
        outcome = 'match' if self.coder.key(snapshot) == cell['key'] else 'mismatch'
        env = self.env
        env.rewards.reset(snapshot)  # gem and switch events now count from the restored state
        env._last_live = snapshot
        env.steps = len(actions)  # the time feature matches an episode that played the prefix itself
        env._episode_step_limit = len(actions) + budget
        env.episode_physics_frames, env.episode_physics_seconds = 0, 0.
        if self.nowall:
            frame, plain = self.nowall.frame(snapshot)
            self.nowall.clear_counts()  # the replayed prefix is not this episode's play
            self.plain = Progress(self.spawn)
            self.plain.advance(plain)
            self.plain.steps = self.plain.last_gain = 0
        else:
            frame = Frame.read(env.encoder.grid, snapshot)
        progress = Progress(self.spawn)
        progress.advance(frame)  # credit the replayed part once, outside the episode
        progress.steps = progress.last_gain = 0
        self.progress = progress
        self.offset = sum(progress.total.values())
        self.trace, self.visits = list(actions), {}
        self.started = time.monotonic()
        self.start = dict(start='archive', start_steps=len(actions), start_key=cell['key'], start_outcome=outcome)
        self.enabling = self._credit(snapshot)  # the replayed prefix earns no enabling credit
        return env._observations(snapshot), outcome

    def _base_step(self, actions):
        """team_ippo.games.Game.step; with cfg['nowall'] the same step with the reward's Progress fed NoWall frames and
        self.plain fed door_distance frames."""
        if self.nowall is None:
            return super().step(actions)
        obs, _, terminal, truncated, info = self.env.step(actions)
        snapshot = info['snapshot']
        frame, plain = self.nowall.frame(snapshot)
        self.frame = frame
        win = terminal and info['success'] is True
        events = dict(success=win, death=terminal and not win, new_gems=len(info['new_gem_ids']),
                      devices=snapshot['devices'], new_ids=info['new_switch_ids'])
        p = self.progress
        reward = p.advance(frame, **events)
        self.plain.advance(plain, **events)
        episode = None
        if terminal or truncated or p.stalled(self.cfg['stall_steps']):
            reason = 'win' if win else 'death' if terminal else 'timeout' if truncated else 'stall'
            truncated = not terminal
            episode = dict(level=self.level, episode_steps=p.steps, team_return=sum(p.total.values()),
                           success=int(win), reason=reason, gems_collected=info['gems_collected'],
                           switches_activated=len(self.env.rewards.activated), wall_seconds=time.monotonic()-self.started,
                           progress=sum(self.plain.best)/2, joint_progress=self.plain.joint, error='', **p.total,
                           **self.nowall.fields(p))
        return dict(final_obs=obs, obs=obs, reward=reward, terminated=terminal,
                    truncated=truncated, episode=episode)

    def step(self, actions):
        result = self._base_step(actions)
        if self.enabling:
            ended = result['episode']
            result['bonus'] = self.enabling.step(self.env._last_live,
                                                 death=bool(result['terminated'] and ended and not ended['success']))
        self.trace.append((int(actions[0]), int(actions[1])))
        if not result['terminated']:
            snapshot = self.env._last_live
            if self.coder.startable(snapshot):
                key = self.coder.key(snapshot)
                if key not in self.visits:
                    frame = self.frame if self.nowall else Frame.read(self.env.encoder.grid, snapshot)
                    self.visits[key] = (len(self.trace), fractions(self.spawn.distance, frame))
        episode = result['episode']
        if episode:
            episode['team_return'] -= self.offset
            episode.update(self.start)
            if self.enabling:
                episode.update(self.enabling.fields())
            limit = len(self.trace) - (DOOMED_STEPS if episode['reason'] == 'death' else 0)
            result['report'] = dict(level=self.level, actions=encode(self.trace), success=episode['success'],
                                    cells=[[k, i, round(f[0], 4), round(f[1], 4)] for k, (i, f) in self.visits.items() if i <= limit])
        return result


def _play(conn, index, cfg, weights, cache):
    """Training worker: the team_ippo.games protocol plus ('starts', pools) messages and archived starts."""
    rng = random.Random(cfg['seed'] * 1000 + index + cfg['start_steps'])
    pools = {}

    def draw():
        return rng.choices(cfg['levels'], weights=list(weights))[0]

    def begin(game, level):
        entry = pools.get(level)
        if entry and entry['cells'] and rng.random() < entry['share']:
            cell = rng.choices(entry['cells'], weights=[c['weight'] for c in entry['cells']])[0]
            try:
                obs, outcome = game.restore(level, cell, cfg['start_budget'])
            except Exception:
                # Fall back to a spawn start so the finished episode's last transition is still delivered; if the
                # browser itself broke, the reset below raises and the worker restarts it.
                obs, outcome = None, 'error'
            restart = dict(level=level, key=cell['key'], outcome=outcome, replay_steps=len(cell['actions']))
            return (obs if obs is not None else game.reset(level)), restart
        return game.reset(level), None

    ready = False
    failures = 0
    error = None
    previous = None
    while True:
        try:
            with browser_game(cache, cfg) as raw:
                game = FrontierGame(raw.page, raw.cache, raw.cfg)
                obs, restart = begin(game, draw())
                if not ready:
                    conn.send(('ready', (game.env.encoder.names, obs)))
                    ready = True
                else:
                    # The browser failed while a transition was outstanding. Cut GAE here.
                    conn.send(('step', dict(final_obs=previous, obs=obs, reward=0., terminated=False, truncated=True,
                                            episode={'error': error}, restart=restart)))
                count = 0
                while True:
                    command, data = conn.recv()
                    if command == 'close':
                        return
                    if command == 'starts':
                        pools = data
                        continue
                    previous = obs
                    result = game.step(data)
                    result['restart'] = None
                    if result['episode']:
                        count += 1
                        switch = count >= cfg['level_switch_every']
                        result['obs'], result['restart'] = begin(game, draw() if switch else game.level)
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


def _explore(conn, index, cfg, cache):
    """Explorer: replay an archived cell, then take sticky random actions and report the new startable cells."""
    rng = random.Random(cfg['seed'] * 7919 + index + cfg['start_steps'])
    pools, explored = {}, {}
    level, rounds = None, 0
    failures = 0
    while True:
        try:
            with browser_game(cache, cfg) as raw:
                game = FrontierGame(raw.page, raw.cache, raw.cfg)
                while True:
                    while conn.poll():
                        command, data = conn.recv()
                        if command == 'close':
                            return
                        if command == 'starts':
                            pools = data
                    levels = sorted(name for name, cells in pools.items() if cells is not None)
                    if not levels:
                        time.sleep(1.)
                        continue
                    if level not in levels or rounds >= EXPLORE_ROUNDS_PER_LEVEL:
                        level, rounds = rng.choice(levels), 0  # a level switch reloads the page, so stay a while
                    rounds += 1
                    cells = pools[level]
                    cell = None
                    if cells:
                        weight = [c['weight'] / math.sqrt(explored.get((level, c['key']), 0) + 1) for c in cells]
                        cell = rng.choices(cells, weights=weight)[0]
                        explored[(level, cell['key'])] = explored.get((level, cell['key']), 0) + 1
                    began = time.monotonic()
                    game.reset(level)
                    actions = decode(cell['actions']) if cell else []
                    snapshot = game.replay(actions, game.nowall.frame if game.nowall else None)
                    report = dict(level=level, origin=cell['key'] if cell else '', replay_steps=len(actions), explore_steps=0,
                                  success=0, cells=[], actions='', ended_in_replay=snapshot is None)
                    if snapshot is not None:
                        visits, held, left, died = {}, [0, 0], [0, 0], False
                        # Explore longer from deep cells so replaying the prefix stays at most ~4x the exploring.
                        for _ in range(max(cfg['explore_steps'], len(actions) // 4)):
                            for i in range(2):
                                if left[i] == 0:
                                    held[i], left[i] = rng.randrange(6), rng.randint(1, 6)
                                left[i] -= 1
                            actions.append(tuple(held))
                            snapshot, ended, success = fast_step(game.env, tuple(held))
                            report['explore_steps'] += 1
                            if ended:
                                report['success'] = int(success)
                                died = not success
                                break
                            if not game.coder.safe(snapshot):
                                died = True
                                break
                            frame = game.nowall.frame(snapshot)[0] if game.nowall else None  # every step: it follows the route
                            if game.coder.standing(snapshot):
                                key = game.coder.key(snapshot)
                                if key not in visits:
                                    if frame is None:
                                        frame = Frame.read(game.env.encoder.grid, snapshot)
                                    visits[key] = (len(actions), fractions(game.spawn.distance, frame))
                        limit = len(actions) - (DOOMED_STEPS if died else 0)
                        report['cells'] = [[k, i, round(f[0], 4), round(f[1], 4)] for k, (i, f) in visits.items() if i <= limit]
                        report['actions'] = encode(actions)
                    report['seconds'] = time.monotonic() - began
                    conn.send(('cells', report))
                    failures = 0
        except (KeyboardInterrupt, EOFError, BrokenPipeError):
            return
        except Exception:
            failures += 1
            if failures >= 3:
                try:
                    conn.send(('fatal', traceback.format_exc()))
                except Exception:
                    pass
                return


class FrontierGames(GameWorkers):
    """Training workers (the team_ippo pipe protocol) and optional explorers, each with a private map cache."""

    def __init__(self, cfg, cache, initial_weights):
        ctx = mp.get_context('spawn')
        self.connections, self.processes, self.observations = [], [], []
        self.explorers, self.explorer_processes, self.explorer_errors, self.explorer_queue = [], [], [], []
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
            for i in range(cfg['explorers']):
                parent, child = ctx.Pipe()
                process = ctx.Process(target=_explore, args=(child, i, cfg, cache/f'explore{i}'), daemon=True)
                process.start()
                child.close()
                self.explorers.append(parent)
                self.explorer_processes.append(process)
            for i in range(cfg['envs']):
                names, obs = self._receive(i, 'ready')
                if i and names != self.names:
                    raise ValueError('Workers have different encoders')
                self.names, self.size = names, len(names)
                self.observations.append(obs)
        except BaseException:
            self.close()
            raise

    def broadcast(self, train_pools, explore_pools):
        """Send new start cells; call only between rollouts, when no step is outstanding."""
        for connection in self.connections:
            connection.send(('starts', train_pools))
        for i, connection in enumerate(self.explorers):
            if i not in self.explorer_errors:
                try:
                    connection.send(('starts', explore_pools))
                except (BrokenPipeError, EOFError, OSError):
                    self.explorer_errors.append(i)

    def finished(self, waiting):
        done = super().finished(waiting)
        self._drain()  # read explorer reports during rollouts: a full pipe (8 KB on Windows) would stall the explorer
        return done

    def _drain(self):
        for i, connection in enumerate(self.explorers):
            if i in self.explorer_errors:
                continue
            try:
                while connection.poll():
                    kind, data = connection.recv()
                    if kind == 'cells':
                        self.explorer_queue.append(data)
                    elif kind == 'fatal':
                        print('Explorer', i, 'stopped:\n', data, flush=True)
                        self.explorer_errors.append(i)
                        break
            except (BrokenPipeError, EOFError, OSError):
                self.explorer_errors.append(i)

    def explorer_reports(self):
        self._drain()
        reports, self.explorer_queue = self.explorer_queue, []
        return reports

    def close(self):
        for connection in self.connections + self.explorers:
            try:
                connection.send(('close', None))
            except Exception:
                pass
        for process in self.processes + self.explorer_processes:
            process.join(timeout=20)
            if process.is_alive():
                process.kill()
