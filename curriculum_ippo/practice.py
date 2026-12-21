"""Reward approaching and using equipment once, including detours away from the exit."""
import math
import multiprocessing as mp
import traceback

from finish_ippo.workers import Workers, transitions
from team_ippo.games import Game, browser_game
from team_ippo.reward import Frame, Progress

NAME = 'joint_mechanisms_v1'
FIELDS = ('approach', 'activation')


class PracticeProgress(Progress):
    def __init__(self, start, devices, switch_ids):
        super().__init__(start)
        self.targets = {d['id']: d['anchor_position'] for d in devices
                        if d['id'] in switch_ids and d.get('anchor_position')}
        self.best_near = {k: self.nearness(start, a) for k, a in self.targets.items()}
        self.total.update(dict.fromkeys(FIELDS, 0.))

    @staticmethod
    def nearness(frame, a):
        distance = min(math.hypot(x-a['x'], y-a['y']) for x, y in frame.positions)
        return max(0., min(1., (320.-distance)/288.))

    def advance(self, frame, *, success=False, death=False, **kw):
        gain = super().advance(frame, success=success, death=death, **kw)
        if success or death:
            return gain
        extra = 0.
        for key, a in self.targets.items():
            if key in self.seen:
                continue
            now = self.nearness(frame, a)
            if now > self.best_near[key]:
                extra += now - self.best_near[key]
                self.best_near[key] = now
        before = self.total['approach'] + self.total['activation']
        self.total['approach'] = min(2., self.total['approach'] + extra)
        self.total['activation'] = 1.5 * min(2, len(self.seen))
        bonus = self.total['approach'] + self.total['activation'] - before
        if bonus > .01:
            self.last_gain = self.steps
        return gain + bonus


class PracticeGame(Game):
    def reset(self, level):
        obs = super().reset(level)
        s = self.env._last_live
        self.progress = PracticeProgress(Frame.read(self.env.encoder.grid, s),
                                         s['devices'], self.env.rewards.initial_switch_state)
        return obs


def play(conn, cache, cfg):
    try:
        with browser_game(cache, cfg) as game:
            runner = transitions(PracticeGame(game.page, cache, cfg))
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


class PracticeWorkers(Workers):
    def __init__(self, cfg, cache):
        ctx = mp.get_context('spawn')
        self.connections, self.processes, self.observations = [], [], []
        self.errors = 0
        try:
            for i in range(cfg['envs']):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=play, args=(child, cache/str(i), cfg), daemon=True)
                proc.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(proc)
        except BaseException:
            self.close()
            raise
