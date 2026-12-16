"""Pure reward-based PPO options for the mechanisms, crate and exits of forest_01.

All rollouts use the normal start. The frozen, previously trained pool and
goo policies interact with the level until both actors have landed. New
options are learned from environmental outcomes only, one decision per
stage. Symmetric stages use a common team action. Asymmetric stages use
one action per role, with each policy getting feedback on its own progress
as well as team completion. No action labels or replayed game states.

Use --finish --resume <lift checkpoint> for the route through both doors.
For a completed policy, --evaluate <checkpoint> --native uses FirewaterEnv
from spawn. Only an endGame snapshot with success=true counts as a win.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from queue import Queue
import shutil
import time

import torch

from features import REWARD_V4, ROLES
from ippo_core import PPOConfig, update_policy
from train_goo_rl import World, alive, greedy, motion, restore as restore_goo
from train_pools import DRIVER, OptionPolicy, REPEAT
from workflow_utils import (CsvLog, StopRequest, environment_fingerprint, game_environment,
                            new_directory, open_forest_level, save_json_new)

ROOT = Path(__file__).resolve().parent
GOO = ROOT / 'checkpoints/shared/pure_rl_goo_step14304.pt'
SCHEMA = 'firewater.lift_options.v1'
PPO = PPOConfig(learning_rate=.16, epochs=12, minibatch_size=128, gamma=1.,
                gae_lambda=1., target_kl=.22, clip_range=.60, entropy_coef=.008)
HORIZON = 520

# Each head chooses any of the six native actions, optionally switching
# once after a duration. No manual action or action mask for any stage.
def options(durations=()):
    return [(a, 0, a) for a in range(6)] + [
        (a, n, b) for n in durations for a in range(6) for b in range(6) if a != b]


@dataclass(frozen=True)
class Stage:
    name: str
    limit: int
    batch: int
    heads: tuple
    hold: int = 1


SIMPLE = options()
STAGES = [
    Stage('lever', 30, 8, (SIMPLE,)),
    Stage('lower33', 14, 8, (SIMPLE,)),
    Stage('approach33', 10, 8, (SIMPLE,)),
    Stage('board33', 12, 8, (SIMPLE,)),
    Stage('line33', 9, 8, (SIMPLE,)),
    Stage('floor480', 14, 12, (options([1]),), 2),
    Stage('touch22', 10, 8, (SIMPLE,)),
    Stage('lower30', 25, 12, (SIMPLE, SIMPLE)),
    Stage('board30', 12, 16, (options([1]),)),
    Stage('ride30', 20, 12, (SIMPLE, SIMPLE), 2),
    Stage('touch20', 13, 12, (SIMPLE, SIMPLE)),
    Stage('return30', 19, 12, (SIMPLE, SIMPLE), 2),
    Stage('approach_back', 15, 8, (SIMPLE,)),
    Stage('board_back', 12, 16, (options([1]),)),
    Stage('ride_back', 30, 12, (SIMPLE, SIMPLE), 2),
    Stage('both352', 19, 16, (options([1]),), 3),
]
LIFT_COUNT = len(STAGES)
STAGES.extend([
    Stage('box', 48, 8, (SIMPLE,), 2),
    Stage('on_box', 15, 8, (SIMPLE,), 2),
    Stage('shelf224', 17, 16, (options([1]),)),
    Stage('runway', 10, 8, (SIMPLE,)),
    Stage('crest', 14, 16, (options([1]),)),
    Stage('hall', 34, 8, (SIMPLE,)),
    Stage('split', 10, 12, (SIMPLE, SIMPLE)),
    Stage('exit', 24, 8, (SIMPLE,)),
])


def near(x, target, width):
    return max(0., 1. - abs(x-target)/width)


def grounded(m, x1, x2, surface):
    x, y, vx, vy = m
    return x1 <= x <= x2 and abs(y - (surface-35.5)) < 3 and abs(vy) <= 30


def upper_floor(actor):
    return (grounded(actor, 195, 636, 352) or grounded(actor, 644, 859, 288)
            or grounded(actor, 933, 1079, 352))


def measure(name, m, dev):
    """Return the per-role milestone and shaping rewards from the live game."""
    lever, left, pad22, pad20, right = dev[:5]
    ok, progress = [], []
    for i, actor in enumerate(m):
        x, y, vx, vy = actor
        if name == 'lever':
            hit = lever == 1 and x < 285 and y < 620
            score = near(x, 255, 430) + lever
        elif name == 'lower33':
            hit = lever == 1 and left > 590 and 195 < x < 282 and abs(vx)<10 and y < 620
            score = near(x, 238, 140) + near(left, 592, 96)
        elif name == 'approach33':
            hit = lever == 1 and left > 590 and grounded(actor, 185, 221, 640)
            score = near(x, 203, 100) + near(y, 605, 70)
        elif name == 'board33':
            hit = lever == 1 and left > 586 and grounded(actor, 38, 151, left-14.08)
            score = near(x, 95, 210) + near(y, 542, 70) * (x < 180) + .4*(left > 586)
        elif name == 'line33':
            hit = grounded(actor, 37, 68, left-14.08) and abs(vx)<10
            score = near(x, 55, 110) + near(y, 542, 70)
        elif name == 'floor480':
            hit = grounded(actor, 187, 311, 480)
            score = near(x, 235, 195) + 2*near(y, 444, 105)
        elif name == 'touch22':
            hit = pad22 == 1 and 305 < x < 384 and y < 460
            score = near(x, 352, 145) + pad22
        elif name in ('lower30', 'board30'):
            if i == 0:
                hit = pad22 == 1 and 310 < x < 396 and right > 493 and abs(vx)<15 and y<455
                score = near(x, 352, 120) + pad22 + near(right, 496, 96)
            elif name == 'lower30':
                hit = grounded(actor, 987, 1034, 512)
                score = 2*near(x, 1010, 685) + near(y, 476, 60)
            else:
                hit = right > 493 and grounded(actor, 1098, 1210, right-14.08)
                score = near(x, 1152, 165) + 2*near(y, 446, 30)*near(x, 1100, 75)
        elif name == 'ride30':
            if i == 0:
                hit = pad22 == 0 and 440 < x < 1040 and 404 < y < 484
                score = near(x, 862, 550) + 1-pad22
            else:
                hit = right < 403 and grounded(actor, 1098, 1210, right-14.08)
                score = near(x, 1152, 150) + 2*near(y, 350, 120)
        elif name in ('touch20', 'return30'):
            if i == 0:
                hit = grounded(actor, 694, 946, 512) and abs(vx)<12
                score = near(x, 830, 235) + near(vx, 0, 270)
            else:
                hit = pad20 == 1 and 944 < x < 1040 and y < 326
                score = near(x, 992, 210) + near(y, 316, 70) + 2*pad20
                if name == 'return30':
                    hit = hit and right > 493 and abs(vx)<15
                    score += near(right, 496, 96)
        elif name in ('approach_back', 'board_back'):
            if i == 1:
                hit = pad22 == 0 and pad20 == 1 and right > 493 and upper_floor(actor)
                score = near(x, 992, 85) + pad20
            elif name == 'approach_back':
                hit = grounded(actor, 995, 1039, 512) and vx > 180
                score = near(x, 1018, 220) + near(y, 476, 50)
            else:
                hit = right > 493 and grounded(actor, 1098, 1210, right-14.08)
                score = near(x, 1152, 165) + 2*near(y, 446, 30)*near(x, 1100, 75)
        elif name == 'ride_back':
            if i == 0:
                hit = right < 403 and grounded(actor, 1160, 1210, right-14.08)
                score = near(x, 1200, 115) + 2*near(y, 350, 120)
            else:
                hit = pad20 == 0 and pad22 == 0 and x < 930 and upper_floor(actor)
                score = near(x, 665, 485) + 1-pad20
        elif name == 'both352':
            hit = upper_floor(actor)
            score = near(y, 316, 90) + min(1., (1200-x)/160)
        elif name == 'box':
            hit = dev[5]<237 and grounded(actor,250,288,352) and abs(vx)<12
            score = near(x,266,730)+near(dev[5],222,560)
        elif name == 'on_box':
            # A direct landing on the ledge can skip the intermediate box.
            hit = dev[5]<237 and (grounded(actor,dev[5]-26,dev[5]+26,dev[6]-28.32)
                                 or grounded(actor,38,183,224))
            score = near(x,dev[5],70)+near(y,258,75)
        elif name == 'shelf224':
            hit = grounded(actor,38,66,224) and abs(vx)<10
            score = near(x,48,172)+2*near(y,188,75)*(x<193)
        elif name == 'runway':
            hit = grounded(actor,120,154,224) and vx>180
            score = near(x,136,155)+near(y,188,75)
        elif name == 'crest':
            hit = grounded(actor,353,416,128)
            score = near(x,384,246)+near(y,92,99)
        elif name == 'hall':
            hit = grounded(actor,1018,1057,192) and vx>175
            score = 2*near(x,1038,710) + near(y,156,90)
        elif name == 'split':
            if i == 0:
                hit = grounded(actor,1028,1084,192) and abs(vx)<25
                score = 2*near(x,1056,80)+near(vx,0,300)
            else:
                hit = grounded(actor,1127,1167,192) and vx>150
                score = 2*near(x,1147,125)+near(y,156,90)
        elif name == 'exit':
            # Proximity only shapes the return. Level.play uses the game's
            # terminal flag for the actual outcome, including in evaluation.
            hit = False
            score = 2*near(x,(1056,1168)[i],92)+near(y,156,70)+near(vx,0,280)
        else:
            raise KeyError(name)
        ok.append(bool(hit))
        progress.append(score)
    return ok, progress


# Return only the two actors and the required device measurements. The
# physics engine, Retry, clock, and all key events belong to the real page.
FAST_STEP = """async joint => {
    const [actors, ended] = await poolStep(joint);
    const live = __fwEnv.lastLive;
    const devices = Object.fromEntries(live.devices.map(o => [o.id, o]));
    const final = ended ? __fwEnv.read() : null;
    if (ended && (final.game_state !== 'endGame' || typeof final.success !== 'boolean'))
        throw new Error('Missing terminal state');
    return [actors, ended, [devices[25].raw_state, devices[33].body.position.y,
        devices[22].raw_state, devices[20].raw_state, devices[30].body.position.y,
        devices[32].body.position.x, devices[32].body.position.y,
        live.doors.fire.current_fraction ?? 0, live.doors.water.current_fraction ?? 0],
        final];
}"""


def compact(m):
    return [[round(z, 3) for z in a] for a in m]


class Level:
    def __init__(self, env, base, native):
        self.env = env
        self.world = World(env, base['lower'], native)
        self.goo = base['goo']
        self.native = native

    def step(self, joint):
        if not self.native:
            return self.env.page.evaluate(FAST_STEP, joint)
        _, _, ended, truncated, info = self.env.step(tuple(joint))
        snap = info['snapshot']
        d = {e['id']: e for e in snap['devices']}
        devices = [d[25]['raw_state'], d[33]['body']['position']['y'], d[22]['raw_state'],
                   d[20]['raw_state'], d[30]['body']['position']['y'],
                   d[32]['body']['position']['x'], d[32]['body']['position']['y'],
                   snap['doors']['fire']['current_fraction'] or 0,
                   snap['doors']['water']['current_fraction'] or 0]
        return [snap['actors'][r] for r in ROLES], ended or truncated, devices, info['terminal_state']

    def play(self, picks):
        result = self.world.play(3, [self.goo, self.goo], trace=True)
        prefix = result['steps']
        if not (result['both'] and result['lower']):
            raise RuntimeError(f'Frozen approach failed at step {prefix}: {result}')
        trace, events = [], {}
        dead = False
        for stage, choices in zip(STAGES, picks):
            if len(stage.heads) != len(choices):
                raise ValueError('Incorrect policy head count')
            opts = [head[c] for head, c in zip(stage.heads, choices)]
            if stage.name == 'board30':
                # The operator keeps the hold option learned in lower30.
                opts = [previous[0], opts[0]]
            elif stage.name in ('approach_back', 'board_back', 'both352'):
                opts = [opts[0], previous[1]]
            elif len(opts) == 1:
                opts = opts*2
            previous = opts
            best = [0., 0.]
            streak = 0
            for age in range(stage.limit):
                joint = [a if age < length else b for a, length, b in opts]
                actors, ended, devices, terminal = self.step(joint)
                win = bool(ended and terminal and terminal['game_state']=='endGame'
                           and terminal['success'] is True)
                m = [motion(a) for a in actors]
                trace.append([prefix+len(trace)+1, stage.name, joint, compact(m),
                              [round(v, 3) for v in devices]])
                dead = not win and (terminal is not None or not all(map(alive, actors)))
                ok, shaped = measure(stage.name, m, devices)
                if stage.name == 'exit':
                    ok = [win, win]
                if dead:
                    ok = [False, False]
                best = [max(prev, value) for prev, value in zip(best, shaped)]
                streak = streak+1 if all(ok) else 0
                if ended or dead or streak >= stage.hold:
                    break
            if ended and win:
                events[stage.name] = trace[-1][0]
                break
            if ended or streak < stage.hold:
                break
            events[stage.name] = trace[-1][0]
        passed = len(events) == len(picks)
        scores = [b + 3*float(hit) + 4*passed - 2*dead - .012*(age+1)
                  for b, hit in zip(best, ok)]
        if len(stage.heads) == 1:
            scores = [sum(scores)/2]
        return dict(steps=prefix+len(trace), prefix=prefix, events=events,
                    both=int(passed), died=int(dead), success=bool(win), stage=stage.name, reached=ok,
                    terminal=terminal, prefix_trace=result['trace'],
                    scores=scores, choices=picks[-1], end=trace[-1][3], devices=trace[-1][4],
                    approach_digest=result['digest'], trace=trace)


def restart_after_win(env):
    """The victory menu has no Retry. Reopen the real level through the menus."""
    from firewater_env import FirewaterEnv

    page = env.page
    env.close()
    page.reload(wait_until='domcontentloaded', timeout=60000)
    open_forest_level(page)
    page.wait_for_function("""() => {
        const g = window.Phaser?.GAMES?.find(Boolean);
        return g?.state?.current === 'level' && g.state.getCurrentState().levelStarted &&
               !g.paused && !g.state.fading && g.physics.box2d.paused === false;
    }""", timeout=60000)
    return FirewaterEnv(page, max_steps=HORIZON, action_repeat=REPEAT, reward_condition=REWARD_V4)


@contextmanager
def workers(count, base, native=False):
    """One independent Chrome session per thread, preserve rollout order."""
    queue = Queue()

    def worker(ready):
        try:
            with game_environment(max_steps=HORIZON, action_repeat=REPEAT, on_error=print,
                                  headless=True, reward_condition=REWARD_V4) as env:
                level = Level(env, base, native)
                won = False
                ready.set_result(True)
                while (msg := queue.get()) is not None:
                    future, params = msg
                    try:
                        if won:
                            level = Level(restart_after_win(level.env), base, native)
                        row = level.play(params)
                        won = row['success']
                        future.set_result(row)
                    except Exception as e:
                        future.set_exception(e)
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            raise

    def batch(params):
        futures = []
        for p in params:
            f = Future()
            queue.put((f, p))
            futures.append(f)
        return [f.result() for f in futures]

    with ThreadPoolExecutor(max_workers=count) as pool:
        ready = [Future() for _ in range(count)]
        jobs = [pool.submit(worker, f) for f in ready]
        try:
            for r in ready:
                r.result()
            yield batch
        finally:
            for _ in jobs:
                queue.put(None)
            for j in jobs:
                j.result()


def initial():
    data, models = restore_goo(GOO)
    if (data['stage'] != 4 or data['config']['demonstration_actions'] or
            data['lower']['source']['config']['demonstration_actions'] or
            data['lower']['source']['config']['init_weights_from']):
        raise ValueError('Need complete, demonstration-free pool and goo policies')
    if data['config']['environment_fingerprint'] != environment_fingerprint():
        raise ValueError('Environment changed since goo training')
    base = dict(lower=data['lower']['policy'], goo=greedy(models),
                source=GOO.name, sha256=hashlib.sha256(GOO.read_bytes()).hexdigest(),
                previous_steps=data['config']['lower_steps']+data['stats']['steps'])
    return base, [], dict(steps=0, updates=0, episodes=0), 0


def new_heads(stage):
    heads = [OptionPolicy(len(a)) for a in stage.heads]
    for p in heads:
        p.optimizer = torch.optim.Adam(p.parameters(), lr=PPO.learning_rate, eps=1e-5)
    return heads


def save(path, cfg, base, models, stats, completed):
    with path.open('xb') as f:
        torch.save(dict(schema=SCHEMA, config=cfg, base=base, stats=stats, completed=completed,
                        stages=[asdict(s) for s in STAGES[:len(models)]],
                        torch_rng=torch.get_rng_state(),
                        policies=[[dict(model=p.state_dict(), optimizer=p.optimizer.state_dict())
                                   for p in heads] for heads in models]), f)


def restore(path):
    d = torch.load(path, map_location='cpu', weights_only=True)
    if d['schema'] != SCHEMA or d['config']['environment_fingerprint'] != environment_fingerprint():
        raise ValueError('Incompatible lift model or environment')
    models = []
    for i, saved in enumerate(d['policies']):
        if d['stages'][i] != asdict(STAGES[i]):
            raise ValueError('Incompatible stage '+STAGES[i].name)
        heads = new_heads(STAGES[i])
        for p, item in zip(heads, saved, strict=True):
            p.load_state_dict(item['model'])
            p.optimizer.load_state_dict(item['optimizer'])
        models.append(heads)
    torch.set_rng_state(d['torch_rng'])
    return d['base'], models, d['stats'], d['completed']


def train(args, folder, summary):
    base, models, stats, first = restore(args.resume) if args.resume else initial()
    stages = STAGES if args.finish or len(models)>LIFT_COUNT else STAGES[:LIFT_COUNT]
    if first == len(stages):
        first -= 1
    cfg = dict(seed=args.seed, resume=args.resume, method='pure RL, cooperative PPO options',
               last_rate=args.last_rate, rounds=args.rounds,
               source=base, ppo=asdict(PPO), start='normal', action_repeat=REPEAT,
               demonstration_actions=0, environment_fingerprint=environment_fingerprint(),
               stages=[asdict(s) for s in stages], workers=args.workers)
    save_json_new(folder/'effective_config.json', cfg)
    summary.update(training=stats, completed=first, stages={})
    fields = ('stage','round','steps','episodes','update','both','n','top','prob','check','entropy')
    with workers(args.workers, base) as batch, StopRequest() as stop, \
            CsvLog(folder/'updates.csv', fields) as log, (folder/'episodes.jsonl').open('x') as games:
        for idx in range(first, len(stages)):
            stage = STAGES[idx]
            if len(models) == idx:
                models.append(new_heads(stage))
            heads = models[idx]
            fixed = [greedy(h) for h in models[:idx]]
            n = stage.batch
            for rnd in range(1, args.rounds+1):
                picks = [p.sample_batch(n) for p in heads]
                params = [fixed+[list(c)] for c in zip(*picks)]
                rows = batch(params)
                # No action from this stage was executed on a prefix miss.
                # Log it separately and keep the pending on-policy draw.
                # Evaluation has no such retries, and counts every attempt.
                for attempt in range(4):
                    misses = [i for i,r in enumerate(rows) if r['stage'] != stage.name]
                    if not misses:
                        break
                    with (folder/'prefix_misses.jsonl').open('a') as out:
                        for i in misses:
                            out.write(json.dumps(rows[i])+'\n')
                    summary['prefix_misses'] = summary.get('prefix_misses',0)+len(misses)
                    if attempt == 3:
                        summary['status'] = 'stalled_prefix_'+stage.name
                        return
                    for i,retry in zip(misses,batch([params[i] for i in misses])):
                        rows[i] = retry
                for row in rows:
                    stats['steps'] += row['steps']
                    stats['episodes'] += 1
                    games.write(json.dumps(dict(round=rnd, **row))+'\n')
                games.flush()
                metrics = []
                for i, p in enumerate(heads):
                    scores = [row['scores'][i] for row in rows]
                    metrics.append(update_policy(p, p.optimizer, p.rollout(picks[i], scores), PPO, 'cpu'))
                stats['updates'] += 1
                top = greedy(heads)
                prob = [round(float(p.logits.softmax(0)[a]), 4) for p,a in zip(heads,top)]
                count = sum(r['both'] for r in rows)
                checked = None
                if rnd >= 2 and (count or len(heads)>1 or rnd % 3 == 0):
                    test = batch([fixed+[top]])[0]
                    save_json_new(folder/f'{stage.name}_check_{rnd:02d}.json', test)
                    checked = test['both']
                row = dict(zip(fields, (stage.name, rnd, stats['steps'], stats['episodes'], stats['updates'],
                                        count, n, top, prob, checked, [m['entropy'] for m in metrics]), strict=True))
                log.write(row)
                summary['stages'][stage.name] = row
                summary['completed'] = idx+int(bool(checked))
                path = folder/f"lift_{stats['updates']:03d}.pt"
                save(path, cfg, base, models, stats, summary['completed'])
                summary['latest_checkpoint'] = str(path)
                print(stage.name, rnd, count, '/', n, 'top', top, prob, 'verified', checked,
                      'steps', stats['steps'], flush=True)
                if stop.requested or (folder/'STOP').exists():
                    summary['status'] = 'stopped'
                    return
                if checked and (idx < len(stages)-1 or count >= args.last_rate*n):
                    break
                if rnd >= 3 and not any(r['both'] for r in rows) and len(heads)==1 and len(stage.heads[0])==6:
                    summary['status'] = 'stalled_'+stage.name
                    return
            else:
                summary['status'] = 'incomplete_'+stage.name
                return
    summary['status'] = 'complete'


def evaluate(args, folder):
    base, models, stats, completed = restore(args.evaluate)
    if completed < 1:
        raise ValueError('No completed stages')
    choices = [greedy(h) for h in models[:completed]]
    params = []
    for k in range(args.episodes):
        path = [c[:] for c in choices]
        if args.sample_last:
            gen = torch.Generator().manual_seed(args.seed+k)
            path[-1] = [int(torch.multinomial(p.logits.softmax(0),1,generator=gen).item())
                        for p in models[completed-1]]
        params.append(path)
    with workers(args.workers, base, args.native) as batch:
        rows = batch(params)
    with (folder/'episodes.jsonl').open('x') as f:
        for i,row in enumerate(rows):
            f.write(json.dumps(dict(seed=args.seed+i, **row))+'\n')
    summary = dict(checkpoint=args.evaluate, start='normal', native=args.native,
                   sample_last=args.sample_last, seed=args.seed, episodes=len(rows), training=stats,
                   completed=completed, choices=choices, deaths=sum(r['died'] for r in rows),
                   wins=sum(r['success'] for r in rows),
                   stages={s.name:sum(s.name in r['events'] for r in rows) for s in STAGES[:completed]},
                   both=sum(r['both'] for r in rows), unique_paths=len({str(r['trace']) for r in rows}))
    save_json_new(folder/'evaluation_summary.json', summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=2030)
    parser.add_argument('--rounds', type=int, default=9)
    parser.add_argument('--last-rate', type=float, default=.80,
                        help='Final-stage batch success fraction required in addition to a greedy pass.')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--finish', action='store_true', help='Continue beyond the two lifts.')
    src = parser.add_mutually_exclusive_group()
    src.add_argument('--resume')
    src.add_argument('--evaluate')
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--sample-last', action='store_true')
    parser.add_argument('--episodes', type=int, default=5)
    args = parser.parse_args()
    if not 0 <= args.last_rate <= 1:
        parser.error('Last rate must be between zero and one')
    if min(args.workers,args.rounds,args.episodes)<1:
        parser.error('Positive counts required')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    folder = new_directory('ippo_evaluation_lift' if args.evaluate else 'ippo_run_lift')
    print('Folder:', folder, flush=True)
    for src in (Path(__file__), DRIVER):
        shutil.copyfile(src,folder/src.name)
    if args.evaluate:
        evaluate(args,folder)
        return
    summary = {'status':'running'}
    before = time.perf_counter()
    try:
        train(args,folder,summary)
    except BaseException as exc:
        summary.update(status='error',error=repr(exc))
        raise
    finally:
        summary['seconds'] = time.perf_counter()-before
        save_json_new(folder/'training_summary.json',summary)
        print('Summary:',folder/'training_summary.json',flush=True)


if __name__ == '__main__':
    main()
