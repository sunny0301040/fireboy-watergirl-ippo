"""Pure RL on forest_01. Learn temporally extended actions with independent PPO.

The first option learns a sustained approach. The second policy chooses a
switch location and a new action jointly. All six environment actions are
available in both stages. No labels, replay starts, rules for jumping, or
pretrained models. Every episode starts at the original spawn.

Run from the project root with python train_pools.py. The native PPO states
are saved separately from the exported per-step policy for evaluate_pools.py.
Use --resume <options checkpoint> to continue the crossing stage.
The training stop criterion uses the most recent 24 exploratory episodes.
Use evaluate_pools.py for the frozen model's actual crossing rate.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from queue import Queue
import random
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from features import REWARD_V4, ROLES, SafePoolCrossing
from ippo_core import IndependentPPO, PPOConfig, Rollout, update_policy
from workflow_utils import (CsvLog, StopRequest, environment_fingerprint,
                            game_environment, new_directory, save_json_new)

DRIVER = Path(__file__).with_name('pool_driver.js')
BINS = 8
REPEAT = 8
HORIZON = 44
APPROACH_STEPS = 12
TEMPERATURE = 0.10
CFG = PPOConfig(learning_rate=.075, epochs=9, minibatch_size=128,
                gamma=1., gae_lambda=1., target_kl=.09, clip_range=.3,
                entropy_coef=.01)


class OptionPolicy(nn.Module):
    """One decision per stage, with a learned baseline for its joint return."""

    def __init__(self, choices):
        super().__init__()
        self.actor = nn.Linear(1, choices, bias=False)
        self.critic = nn.Linear(1, 1, bias=False)
        nn.init.normal_(self.actor.weight, std=.005)
        nn.init.zeros_(self.critic.weight)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=CFG.learning_rate, eps=1e-5)

    def distribution(self, obs):
        return Categorical(logits=self.actor(obs))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    @property
    def logits(self):
        return self.actor.weight.detach().flatten()

    def sample_batch(self, n):
        # Stratified on-policy samples. Shuffle independently for the two
        # roles so one role's action does not predict the other's.
        cdf = self.logits.softmax(0).cumsum(0)
        cdf[-1] = 1.
        u = (torch.randperm(n) + torch.rand(n)) / n
        return torch.searchsorted(cdf, u).tolist()

    @torch.no_grad()
    def rollout(self, choices, rewards):
        logp = self.logits.log_softmax(0)
        buffer = Rollout(len(choices), 1)
        for action, reward in zip(choices, rewards):
            buffer.add([1.], action, float(logp[action]), self.critic.weight.item(),
                       reward, 0., True, False)
        return buffer


def option_policies():
    return {'approach': [OptionPolicy(6) for _ in ROLES],
            'crossing': [OptionPolicy(6 * BINS) for _ in ROLES]}


def load_options(path):
    """Load a crossing-stage checkpoint, including the original options_017.pt."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    if 'stages' not in state:
        raise ValueError('Expected a pool options checkpoint, not a per-step IPPO export.')
    cfg = state['config']
    if (cfg['switch_bins'], cfg['action_repeat'], cfg['max_steps']) != (BINS, REPEAT, HORIZON):
        raise ValueError('Incompatible switch bins, action repeat or pool horizon.')
    actors = option_policies()
    for name, policies in actors.items():
        for policy, saved in zip(policies, state['stages'][name], strict=True):
            policy.load_state_dict(saved['model'])
            policy.optimizer.load_state_dict(saved['optimizer'])
    if any(not policy.optimizer.state for policy in actors['crossing']):
        raise ValueError('Choose a checkpoint saved after the first crossing update.')
    return actors, state


def actor_frames(trace):
    for row in trace:
        if row is None:
            yield None
        else:
            alive, x, y, vy = row
            yield {'alive': alive, 'body': {'position': {'x': x, 'y': y}, 'velocity': {'y': vy}}}


def positions(actors):
    return [a['body']['position']['x'] for a in actors]


def switch_x(event, index):
    # Uniform candidate bins across the map's entire recognized approach.
    return event.left - (index + .5) * event.BANK_APPROACH_WIDTH / BINS


class PoolGame:
    def __init__(self, env):
        self.page = env.page
        pools = {p['kind']: p['tile_extent'] for p in env.level['liquids']}
        self.events = [SafePoolCrossing(pools[k]) for k in ('water', 'fire')]
        self.page.evaluate(DRIVER.read_text(encoding='utf-8'))
        self.schema = env.encoder.names, env.encoder.width, pools

    def play(self, approach, option=None):
        actors = self.page.evaluate('poolReset()')
        for event, actor in zip(self.events, actors):
            if not actor['alive'] or actor['is_dead']:
                raise RuntimeError('Invalid initial state')
            event.reset()
            event.update([actor])
        initial = x = positions(actors)
        stable = 0.
        farthest = [e.left for e in self.events]
        limit = APPROACH_STEPS if option is None else HORIZON
        for step in range(1, limit + 1):
            joint = list(approach)
            if option is not None:
                for i, choice in enumerate(option):
                    index, next_action = divmod(choice, 6)
                    if x[i] >= switch_x(self.events[i], index):
                        joint[i] = next_action
            actors, died, *traces = self.page.evaluate('poolStep', joint)
            old, x = x, positions(actors)
            for i, event in enumerate(self.events):
                if abs(actors[i]['body']['velocity']['y']) <= event.LANDED_VERTICAL_SPEED:
                    stable += x[i] - old[i]
                if not died:
                    event.update(actor_frames(traces[i]))
                if event.phase == 'over_water':
                    farthest[i] = max(farthest[i], min(x[i], event.right))
            if died or all(e.crossed for e in self.events):
                break
        crossed = [int(e.crossed) for e in self.events]
        # Both agents receive this same return. No reward depends on a key.
        if option is None:
            reward = (sum(x) - sum(initial) + 2 * stable) / 1000
        else:
            air = sum((p - e.left) / (e.right - e.left) for p, e in zip(farthest, self.events))
            reward = .35 * air + sum(crossed) + .5 * all(crossed) - .002 * step
        return (step, reward, *crossed, int(all(crossed)), int(died), *x)


@contextmanager
def games(count):
    """Keep each Playwright session and all its operations on one thread."""
    queue = Queue()

    def worker(ready):
        try:
            with game_environment(max_steps=HORIZON, action_repeat=REPEAT, on_error=print,
                                  headless=True, reward_condition=REWARD_V4) as env:
                game = PoolGame(env)
                ready.set_result(game.schema)
                while (task := queue.get()) is not None:
                    result, params = task
                    try:
                        result.set_result(game.play(*params))
                    except Exception as error:
                        result.set_exception(error)
        except BaseException as error:
            if not ready.done():
                ready.set_exception(error)
            raise

    def batch(params):
        pending = []
        for args in params:
            future = Future()
            queue.put((future, args))
            pending.append(future)
        return [future.result() for future in pending]

    with ThreadPoolExecutor(max_workers=count) as pool:
        ready = [Future() for _ in range(count)]
        jobs = [pool.submit(worker, f) for f in ready]
        try:
            schema = ready[0].result()
            if any(f.result() != schema for f in ready):
                raise RuntimeError('Workers opened different maps')
            yield schema, batch
        finally:
            for _ in jobs:
                queue.put(None)
            for job in jobs:
                job.result()


def selected(approach, crossing):
    start = [int(p.logits.argmax()) for p in approach]
    option = [int(p.logits.argmax()) for p in crossing]
    return start, option


@torch.no_grad()
def export(schema, approach, crossing):
    """Embed the learned options in a standard IPPO actor for per-step inference.

    Use the modal bin and condition the second action distribution on it.
    Two tanh layers give a smooth switch within a pixel of the learned bin.
    The ordinary evaluation path requires only the original self.x input.
    """
    names, width, pools = schema
    with torch.random.fork_rng(devices=[]):
        pair = IndependentPPO(len(names), names, PPOConfig(hidden_size=32))
    details = {}
    for i, (role, kind) in enumerate(zip(ROLES, ('water', 'fire'))):
        event = SafePoolCrossing(pools[kind])
        index = int(crossing[i].logits.argmax()) // 6
        location = switch_x(event, index)
        first = approach[i].logits / TEMPERATURE
        second = crossing[i].logits.view(BINS, 6)[index] / TEMPERATURE
        model = pair.models[role]
        for param in model.parameters():
            param.zero_()
        l1, _, l2, _, out = model.actor
        l1.weight[0, names.index('self.x')] = width
        l1.bias[0] = -location
        l2.weight[0, 0] = 6.
        out.bias.copy_((first + second) / 2)
        out.weight[:, 0].copy_((second - first) / (2 * np.tanh(6.)))
        test = torch.zeros(2, len(names))
        test[:, names.index('self.x')] = torch.tensor([location - 10., location + 10.]) / width
        torch.testing.assert_close(model.actor(test), torch.stack((first, second)), atol=1e-4, rtol=1e-5)
        details[role] = {'switch_x': location, 'approach_probs': first.softmax(0).tolist(),
                         'next_probs': second.softmax(0).tolist()}
    return pair, details


def train(args, folder, summary):
    steps = episodes = updates = 0
    if args.resume:
        actors, state = load_options(args.resume)
        if state['config']['ppo'] != asdict(CFG):
            raise ValueError('Use the same PPO configuration as the options checkpoint.')
        steps, updates = state['steps'], state['updates']
        torch.set_rng_state(state['rng'])
        summary.update(resume=str(args.resume), seed=state['config']['seed'],
                       steps_at_start=steps, updates_at_start=updates,
                       environment_matches_checkpoint=(
                           state['config']['environment_fingerprint'] == environment_fingerprint()))
    else:
        actors = option_policies()
    approach, crossing = actors['approach'], actors['crossing']
    cfg = {**vars(args), 'method': 'pure RL, independent PPO with options', 'ppo': asdict(CFG),
           'action_repeat': REPEAT, 'max_steps': HORIZON, 'start_mode': 'normal',
           'reward_condition': REWARD_V4, 'training_reward': 'custom shared option returns in PoolGame.play',
           'reward_note': 'V4 event definitions only. The numerical training rewards differ from V4.',
           'switch_bins': BINS, 'approach_steps': APPROACH_STEPS, 'export_temperature': TEMPERATURE,
           'environment_fingerprint': environment_fingerprint(), 'pool_demo_episodes': 0,
           'demonstration_actions': 0, 'init_weights_from': None, 'seed': summary['seed']}
    save_json_new(folder / 'effective_config.json', cfg)
    fields = ('episode', 'stage', 'update', 'fire_choice', 'water_choice', 'length', 'return',
              'fireboy', 'watergirl', 'both', 'died', 'x1', 'x2')
    summary['stages'] = {}
    with games(args.workers) as (schema, batch), CsvLog(folder / 'episodes.csv', fields) as log, StopRequest() as stop:
        for stage, policies in actors.items():
            early = stage == 'approach'
            if early and args.resume:
                continue  # Keep the already learned approach fixed.
            n = 12 if early else 24
            stage_steps = hits = 0
            for iteration in range(1, (7 if early else args.rounds) + 1):
                choices = [p.sample_batch(n) for p in policies]
                start, _ = selected(approach, crossing)
                pairs = list(zip(*choices))
                results = batch([(a, None) if early else (start, a) for a in pairs])
                updates += 1
                for actions, row in zip(pairs, results):
                    episodes += 1
                    log.write(dict(zip(fields, (episodes, stage, updates, *actions, *row))))
                    steps += row[0]
                    stage_steps += row[0]
                rewards = [r[1] for r in results]
                for policy, sampled in zip(policies, choices):
                    rollout = policy.rollout(sampled, rewards)
                    update_policy(policy, policy.optimizer, rollout, CFG, 'cpu')
                start, option = selected(approach, crossing)
                counts = np.sum([r[2:5] for r in results], axis=0).tolist()
                hits += counts[-1]
                confidence = [float(p.logits.softmax(0).max()) for p in policies]
                print(stage, iteration, 'steps', steps, 'F/W/both', counts, '/', n, 'top', start if early else option,
                      'prob', [round(v, 3) for v in confidence], flush=True)
                summary.update(env_steps=steps, episodes_completed=episodes, updates_completed=updates)
                summary['stages'][stage] = {'episodes': n * iteration, 'steps': stage_steps,
                                             'both': hits, 'last_counts': counts}
                state = {s: [{'model': p.state_dict(), 'optimizer': p.optimizer.state_dict()} for p in ps]
                         for s, ps in actors.items()}
                options_path = folder / f'options_{updates:03d}.pt'
                torch.save({'stages': state, 'config': cfg, 'steps': steps, 'updates': updates,
                            'rng': torch.get_rng_state()}, options_path)
                summary['options_checkpoint'] = str(options_path.resolve())
                if stop.requested or (folder / 'STOP').exists():
                    summary['status'] = 'stopped'
                    return
                if early and min(confidence) >= .88:
                    break
                if not early:
                    pair, details = export(schema, approach, crossing)
                    path = pair.save(folder / f'pure_rl_pools_step{steps}.pt', steps=steps, updates=updates,
                                     run_config={**cfg, 'options': details, 'export': 'actor only, fresh optimizer and zero critic'})
                    summary.update(latest_checkpoint=str(path.resolve()), options=details)
                    if counts[-1] >= .80 * n:
                        break
    summary['status'] = 'complete'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=int, default=18, help='Maximum additional crossing batches of 24 episodes.')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--seed', type=int, default=2028)
    source.add_argument('--resume', help='Restore pool options, Adam states, counters and Torch RNG. Skip approach training.')
    parser.add_argument('--workers', type=int, default=1, help='One headless Chrome instance per worker.')
    args = parser.parse_args()
    if min(args.rounds, args.workers) < 1:
        parser.error('Positive counts required')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    folder = new_directory('ippo_run_pools')
    for src in (Path(__file__), DRIVER):
        shutil.copyfile(src, folder / src.name)
    print('Run:', folder, flush=True)
    summary = {'status': 'running', 'seed': args.seed, 'method': 'pure RL, IPPO with options',
               'demonstration_episodes': 0, 'demonstration_actions': 0, 'start_mode': 'normal'}
    start = time.perf_counter()
    try:
        train(args, folder, summary)
    except BaseException as exc:
        summary.update(status='error', error=str(exc))
        raise
    finally:
        summary['elapsed_seconds'] = time.perf_counter() - start
        save_json_new(folder / 'training_summary.json', summary)
        print('Summary:', folder / 'training_summary.json', flush=True)


if __name__ == '__main__':
    main()
