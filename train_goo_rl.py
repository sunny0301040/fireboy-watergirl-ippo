"""Train cooperative PPO options beyond the pure-RL lower pools in forest_01.

A frozen pool policy carries both characters from spawn to the stairs. On
the common upper route the roles share parameters but make separate choices.
Only outcomes of native game interactions feed the clipped-PPO updates.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import random
import shutil
import time

import torch

from features import ROLES, REWARD_V4, SafePoolCrossing
from ippo_core import PPOConfig, update_policy
from train_pools import DRIVER, REPEAT, OptionPolicy, actor_frames, load_options, selected, switch_x
from workflow_utils import (CsvLog, StopRequest, environment_fingerprint, game_environment,
                            new_directory, save_json_new)

SOURCE = Path(__file__).parent / 'checkpoints/shared/pure_rl_pools_step9693_options.pt'
SCHEMA = 'firewater.goo_options.v1'
STAGES = ('stairs', 'turn', 'bank', 'goo')
LIMITS = (15, 12, 9, 16)
HORIZON = 96
PPO = PPOConfig(learning_rate=.13, epochs=12, minibatch_size=256, gamma=1.,
                gae_lambda=1., target_kl=.20, clip_range=.55, entropy_coef=.01)
# Each option selects action(s) and a duration, with all six primitives
# available. The second primitive persists until an observed milestone.
def action_pairs(lengths):
    return [(a, length, b) for length in lengths for a in range(6) for b in range(6)]


ACTIONS = [action_pairs([1]), action_pairs([1, 2, 3]), [(a, 0, a) for a in range(6)],
           [(a, 0, a) for a in range(6)] + action_pairs([1, 2, 3])]
BATCH = (18, 18, 8, 18)


def motion(a):
    p = a['body']['position']
    v = a['body']['velocity']
    return p['x'], p['y'], v['x'], v['y']


def alive(a):
    return a['alive'] is True and not a['is_dead']


class Agent:
    """Per-role state for the option policy. All coordinates are map pixels."""
    def __init__(self, pool, goo, start, option, choices):
        self.pool = SafePoolCrossing(pool)
        self.initial = start
        self.switch = switch_x(self.pool, option // 6)
        self.after = option % 6
        self.left = goo['x']
        self.right = goo['x'] + goo['width']
        self.floor = goo['y'] - 35.5
        self.choices = choices
        self.phase = -1
        self.age = 0
        self.best = 0.
        self.air = False
        self.land = None
        self.history = {}
        self.expired = False

    def action(self, actor):
        if self.phase < 0:
            return self.initial if motion(actor)[0] < self.switch else self.after
        phase = min(self.phase, len(self.choices) - 1)
        a, duration, b = ACTIONS[phase][self.choices[phase]]
        return a if self.phase == phase and self.age < duration else b

    def observe(self, actor, frames, step):
        x, y, vx, vy = motion(actor)
        standing = abs(vy) <= SafePoolCrossing.LANDED_VERTICAL_SPEED
        if not alive(actor) or self.expired:
            self.expired = True
            return
        self.age += 1
        if self.phase == -1:
            self.pool.update(frames)
            reached = self.pool.crossed and x > 1090 and abs(vx) < 5 and standing and y > 845
            self.expired = self.age >= 40 and not reached
        elif self.phase == 0:
            reached = x > 1170 and 756 <= y <= 774 and standing and abs(vx) < 10
            self.best = max(self.best, min(1., (x - 1104) / 96) * .4 + min(1., (860 - y) / 96) * .4)
        elif self.phase == 1:
            reached = self.right < x < 1080 and y < 674
            self.best = max(self.best, .4 * min(1., (1200 - x) / 120) + .4 * min(1., (765 - y) / 96))
        elif self.phase == 2:
            reached = self.right < x < 1056 and abs(y - self.floor) < 4 and standing
            if reached:
                self.best = max(0., 1. - abs(x - (self.right + 80)) / 80)
        elif self.phase == 3:
            # Require takeoff from the observed right bank, passage over
            # the green liquid and a live, grounded landing on the left.
            if self.left <= x <= self.right and y < self.floor - 12:
                self.air = True
                self.best = max(self.best, (self.right - x) / (self.right - self.left))
            reached = self.air and x < self.left - 8 and abs(y - self.floor) < 4 and standing
            if reached:
                self.land = step
        else:
            return
        if reached:
            self.history[('base', *STAGES)[self.phase + 1]] = [step, *[round(v, 3) for v in (x, y, vx, vy)]]
            self.phase += 1
            self.age = 0
            if self.phase < len(self.choices):
                self.best = 0.
        elif self.phase >= 0 and self.age >= LIMITS[self.phase]:
            self.expired = True

    def score(self, stage):
        passed = self.phase > stage
        return 3. * passed + self.best - .005 * self.age

    def safe(self, actor, step):
        return bool(self.land and step >= self.land + 2 and alive(actor) and motion(actor)[0] < self.left - 8)


class World:
    def __init__(self, env, lower, native=False):
        self.env = env
        self.lower = lower
        self.native = native
        self.pools = {p['kind']: p['tile_extent'] for p in env.level['liquids']}
        if not native:
            env.page.evaluate(DRIVER.read_text(encoding='utf-8'))

    def play(self, stage, choices, trace=False):
        env = self.env
        starts, options = self.lower
        players = [Agent(self.pools[color], self.pools['green'], starts[i], options[i], choices[i])
                   for i, color in enumerate(('water', 'fire'))]
        if self.native:
            _, info = env.reset()
            actors = [info['snapshot']['actors'][role] for role in ROLES]
        else:
            actors = env.page.evaluate('poolReset()')
        if not all(map(alive, actors)):
            raise RuntimeError('Bad spawn')
        path = []
        digest = hashlib.sha256()
        for t in range(1, HORIZON + 1):
            joint = tuple(p.action(a) for p, a in zip(players, actors))
            digest.update(bytes(joint))
            if self.native:
                _, _, died, _, info = env.step(joint)
                actors = [info['snapshot']['actors'][role] for role in ROLES]
                for player, flag in zip(players, ('fireboy_water_crossed', 'watergirl_lava_crossed')):
                    player.pool.crossed = bool(info[flag])
                frames = ((), ())
            else:
                actors, died, *raw = env.page.evaluate('poolStep', joint)
                frames = [actor_frames(rows) for rows in raw]
            for p, a, f in zip(players, actors, frames):
                if p.phase <= stage:
                    p.observe(a, f, t)
            if trace:
                path.append([t, *joint, *[[round(v, 3) for v in motion(a)] for a in actors]])
            dead = died or not all(map(alive, actors))
            passed = [p.phase > stage for p in players]
            if stage == 3:
                passed = [p.safe(a, t) for p, a in zip(players, actors)]
            if dead or all(ok or p.expired for ok, p in zip(passed, players)):
                break
        result = {'steps': t, 'died': int(dead), 'both': int(all(passed) and not dead),
                  'lower': int(all(p.pool.crossed for p in players)), 'digest': digest.hexdigest()}
        for i, (role, p, a) in enumerate(zip(ROLES, players, actors)):
            result[role] = int(passed[i] and alive(a))
            result[role + '_score'] = p.score(stage) if stage < 3 else 3. * result[role] + p.best
            result[role + '_history'] = p.history
            result[role + '_end'] = [round(v, 2) for v in motion(a)]
        if trace:
            result['trace'] = path
        return result


def lower_policy():
    actors, state = load_options(SOURCE)
    if state['config']['demonstration_actions'] or state['config']['init_weights_from']:
        raise ValueError('Expected a from-scratch PPO lower-pool source')
    return selected(actors['approach'], actors['crossing']), state


def save(path, trainer, stage, models, base, stats):
    torch.save({'schema': SCHEMA, 'config': trainer, 'lower': base, 'stage': stage,
                'actions': ACTIONS, 'stats': stats.copy(), 'torch_rng': torch.get_rng_state(),
                'policies': [{'model': p.state_dict(), 'optimizer': p.optimizer.state_dict()} for p in models]}, path)


def restore(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data.get('schema') != SCHEMA or data['actions'] != ACTIONS:
        raise ValueError('Incompatible goo option checkpoint')
    models = [OptionPolicy(len(a)) for a in ACTIONS]
    for p, state in zip(models, data['policies'], strict=True):
        p.load_state_dict(state['model'])
        p.optimizer.load_state_dict(state['optimizer'])
    return data, models


def greedy(models):
    return [int(p.logits.argmax()) for p in models]


def train(args, folder, summary):
    models = [OptionPolicy(len(a)) for a in ACTIONS]
    for p in models:
        p.optimizer = torch.optim.Adam(p.parameters(), lr=PPO.learning_rate, eps=1e-5)
    if args.resume:
        data, models = restore(args.resume)
        base = data['lower']
        torch.set_rng_state(data['torch_rng'])
        stats = data['stats']
        first = min(3, data['stage'])
        parent = data['config']
    else:
        lower, state = lower_policy()
        base = {'policy': lower, 'source': state}
        stats = {'steps': 0, 'updates': 0, 'episodes': 0}
        first = 0
        parent = None
    cfg = {'seed': args.seed, 'method': 'pure RL, shared-parameter PPO options after frozen lower policies',
           'lower_checkpoint': str(SOURCE.name), 'lower_steps': base['source']['steps'],
           'lower_sha256': parent['lower_sha256'] if parent else hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
           'resume': args.resume, 'action_repeat': REPEAT, 'horizon': HORIZON, 'start': 'normal',
           'ppo': asdict(PPO), 'demonstration_actions': 0, 'batches': BATCH,
           'environment_fingerprint': environment_fingerprint()}
    save_json_new(folder / 'effective_config.json', cfg)
    summary['training'] = stats
    summary['stages'] = {}
    fields = ('stage', 'round', 'episodes', 'steps', 'update', 'fireboy', 'watergirl',
              'both', 'n', 'top', 'top_prob', 'entropy', 'hit_count', 'check')
    with game_environment(max_steps=HORIZON, headless=True, on_error=print, action_repeat=REPEAT,
                          reward_condition=REWARD_V4) as env, StopRequest() as stop, \
            CsvLog(folder / 'updates.csv', fields) as log, (folder / 'episodes.jsonl').open('x') as episodes:
        world = World(env, base['policy'])
        for stage in range(first, len(STAGES)):
            name = STAGES[stage]
            model = models[stage]
            successes = Counter()
            n = BATCH[stage]
            for rnd in range(1, args.rounds + 1):
                fixed = greedy(models)[:stage]
                picks = model.sample_batch(2 * n)
                scores = []
                counts = [0, 0, 0]
                for j in range(n):
                    pair = picks[2*j:2*j+2]
                    result = world.play(stage, [fixed + [c] for c in pair])
                    stats['steps'] += result['steps']
                    stats['episodes'] += 1
                    # A common team reward, with a partner-dependent baseline
                    # for each role to reduce credit-assignment variance.
                    local = [result[r + '_score'] for r in ROLES]
                    team = sum(local) + .25 * result['both']
                    scores.extend(team - .9 * local[1-i] for i in range(2))
                    for i, key in enumerate((*ROLES, 'both')):
                        counts[i] += result[key]
                        if i < 2 and result[key]:
                            successes[pair[i]] += 1
                    episodes.write(json.dumps({'stage': name, 'round': rnd, 'picks': pair,
                                               'team_return': team, **result}) + '\n')
                    episodes.flush()
                metrics = update_policy(model, model.optimizer, model.rollout(picks, scores), PPO, 'cpu')
                stats['updates'] += 1
                top = greedy(models)[stage]
                confidence = float(model.logits.softmax(0)[top])
                ready = successes[top] >= 3 and rnd >= 2 and (stage < 3 or counts[-1] >= .8*n)
                check = None
                if ready:
                    check = world.play(stage, [fixed + [top]] * 2, trace=True)
                    save_json_new(folder / f'{name}_check_{rnd:02d}.json', check)
                passed = bool(check and check['both'])
                row = dict(zip(fields, (name, rnd, stats['episodes'], stats['steps'], stats['updates'],
                                        *counts, n, top, round(confidence, 5), metrics['entropy'], successes[top],
                                        int(passed) if check is not None else None), strict=True))
                log.write(row)
                summary['stages'][name] = row
                path = folder / f"goo_{stats['updates']:03d}.pt"
                save(path, cfg, stage + int(passed), models, base, stats)
                summary['latest_checkpoint'] = str(path)
                print(name, rnd, 'F/W/both', counts, '/', n, 'steps', stats['steps'], 'mode', top,
                      round(confidence, 3), 'hits', successes[top], 'verified', passed, flush=True)
                if stop.requested or (folder / 'STOP').exists():
                    summary['status'] = 'stopped'
                    return
                if passed:
                    break
                if rnd >= 5 and not successes:
                    summary['status'] = 'no_success_' + name
                    return
            else:
                summary['status'] = 'incomplete_' + name
                return
    summary['status'] = 'complete'


def evaluate(path, folder, n, seed, native, stochastic):
    data, models = restore(path)
    if data['stage'] < 4:
        raise ValueError('Checkpoint has not completed all four stages')
    policy = greedy(models)
    prob = models[-1].logits.softmax(0)
    tag = ('native' if native else 'fast') + ('_sample' if stochastic else '_greedy')
    totals = dict.fromkeys(['lower', *ROLES, 'both', 'died'], 0)
    unique = set()
    options = set()
    with game_environment(max_steps=HORIZON, headless=True, on_error=print, action_repeat=REPEAT,
                          reward_condition=REWARD_V4) as env, (folder / (tag+'.jsonl')).open('x') as log:
        world = World(env, data['lower']['policy'], native)
        for i in range(n):
            choices = [policy.copy(), policy.copy()]
            if stochastic:
                gen = torch.Generator().manual_seed(seed+i)
                for c in choices:
                    c[-1] = int(torch.multinomial(prob, 1, generator=gen).item())
            row = world.play(3, choices, trace=i == 0)
            log.write(json.dumps({'seed': seed+i, 'choices': choices, **row}) + '\n')
            log.flush()
            unique.add(row['digest'])
            options.add(tuple(c[-1] for c in choices))
            for key in totals:
                totals[key] += row[key]
            if (i + 1) % 10 == 0:
                print(tag, i + 1, totals, flush=True)
    result = dict(totals, episodes=n, checkpoint=str(path), seed_start=seed, seed_end=seed+n-1,
                  unique_paths=len(unique), unique_choices=len(options), greedy_stages=3 if stochastic else 4,
                  original_env_step=native, start='normal', horizon=HORIZON)
    save_json_new(folder / (tag+'.json'), result)
    print(tag, result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=2029)
    parser.add_argument('--rounds', type=int, default=16)
    parser.add_argument('--episodes', type=int, default=100)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--resume')
    source.add_argument('--evaluate')
    parser.add_argument('--native', action='store_true', help='Use FirewaterEnv.step for standalone evaluation.')
    parser.add_argument('--greedy', action='store_true', help='Use modal choices for standalone evaluation.')
    args = parser.parse_args()
    if min(args.rounds, args.episodes) < 1:
        parser.error('Positive episode and round counts required')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    folder = new_directory('ippo_evaluation_goo' if args.evaluate else 'ippo_run_goo')
    print('Folder:', folder, flush=True)
    for source in (Path(__file__), DRIVER):
        shutil.copyfile(source, folder / source.name)
    if args.evaluate:
        evaluate(args.evaluate, folder, args.episodes, args.seed, args.native, not args.greedy)
        return
    summary = {'status': 'running'}
    started = time.perf_counter()
    try:
        train(args, folder, summary)
        if summary['status'] == 'complete':
            summary['validation'] = evaluate(summary['latest_checkpoint'], folder, args.episodes, 45000, False, True)
    except BaseException as exc:
        summary.update(status='error', error=str(exc))
        raise
    finally:
        summary['seconds'] = time.perf_counter() - started
        save_json_new(folder / 'training_summary.json', summary)
        print('Summary:', folder / 'training_summary.json', flush=True)


if __name__ == '__main__':
    main()
