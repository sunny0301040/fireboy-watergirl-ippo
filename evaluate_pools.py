"""How often each role crosses its own pool from the original start, over many short episodes.

Usage: python evaluate_pools.py CHECKPOINT [EPISODES] [OUT.json] [--options] [--seed SEED] [--trials FILE.csv]
Episodes stop once both roles crossed, someone died, or after 150 joint steps (44 for --options). Sixty full episodes
cannot tell a 95% crossing rate from an 88% one; a few hundred of these can.
With --seed, reseed the frozen policy independently for each trial. Without it,
retain the original continuous sampling stream. The browser itself is not seeded.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import sys

import torch

from features import REWARD_V5, ROLES
from ippo_core import IndependentPPO
from workflow_utils import CsvLog, game_environment, reset_episode

STEPS = 150


def evaluate_options(args):
    """Use the stage-two sampling protocol without stratification or export sharpening."""
    from train_pools import HORIZON, REPEAT, REWARD_V4, PoolGame, load_options

    policies, _ = load_options(args.checkpoint)
    approach = [int(p.logits.argmax()) for p in policies['approach']]
    probabilities = torch.stack([p.logits for p in policies['crossing']]).softmax(dim=1)
    seed = 35000 if args.seed is None else args.seed
    fields = ('seed', 'fire_choice', 'water_choice', 'steps', 'return', *ROLES, 'both', 'died', 'x1', 'x2')
    counts = dict.fromkeys((*ROLES, 'both', 'died'), 0)
    pairs = set()
    with (CsvLog(args.trials, fields) if args.trials else nullcontext()) as log, game_environment(
            max_steps=HORIZON, action_repeat=REPEAT, on_error=print, headless=True, reward_condition=REWARD_V4) as env:
        game = PoolGame(env)
        for number in range(args.episodes):
            generator = torch.Generator().manual_seed(seed + number)
            choices = torch.multinomial(probabilities, 1, generator=generator).flatten().tolist()
            pairs.add(tuple(choices))
            row = dict(zip(fields, (seed + number, *choices, *game.play(approach, choices)), strict=True))
            for key in counts:
                counts[key] += row[key]
            if log:
                log.write(row)
    return {'checkpoint': args.checkpoint, 'episodes': args.episodes, 'max_steps': HORIZON,
            'crossed': {role: counts[role] for role in ROLES}, 'both_crossed': counts['both'],
            'died_before_both_crossed': counts['died'], 'unique_option_pairs': len(pairs),
            'policy_seed_range': [seed, seed + args.episodes - 1], 'policy': 'sampled pool options'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('episodes', type=int, nargs='?', default=400)
    parser.add_argument('out', nargs='?')
    parser.add_argument('--options', action='store_true', help='Sample the original crossing policy after a greedy approach.')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--trials', help='Write a new per-episode CSV and report progress on stderr.')
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error('At least one episode is required.')
    result = evaluate_options(args) if args.options else evaluate_export(args)
    print(json.dumps(result))
    if args.out:
        with open(args.out, 'w', encoding='utf-8', newline='\n') as f:
            json.dump(result, f, indent=1)


def evaluate_export(args):
    checkpoint, episodes = args.checkpoint, args.episodes
    crossed = {role: 0 for role in ROLES}
    both = died = 0
    torch.manual_seed(3000)
    pair, _ = IndependentPPO.load(checkpoint)
    fields = ('episode', 'policy_seed', 'steps', *ROLES, 'both', 'died', 'actions_sha256')
    with (CsvLog(args.trials, fields) if args.trials else nullcontext()) as log, game_environment(
            max_steps=1200, action_repeat=8, on_error=lambda e, d: None, headless=True, reward_condition=REWARD_V5) as env:
        if pair.feature_names != env.encoder.names:
            raise ValueError('Checkpoint observation schema differs.')
        for number in range(episodes):
            seed = args.seed + number if args.seed is not None else None
            if seed is not None:
                torch.manual_seed(seed)
            observation, _ = reset_episode(env, seed=3000 + number if seed is None else seed)
            trajectory = hashlib.sha256()
            for _ in range(STEPS):
                actions = pair.act(observation)[0]
                trajectory.update(bytes(actions))
                observation, _, terminated, truncated, info = env.step(actions)
                done = [bool(info[f]) for f in ('fireboy_water_crossed', 'watergirl_lava_crossed')]
                if terminated or truncated or all(done):
                    break
            for role, value in zip(ROLES, done):
                crossed[role] += value
            both += all(done)
            died += bool(terminated) and not all(done)
            if log:
                log.write(dict(zip(fields, (number + 1, seed, info['episode_steps'], *map(int, done),
                                             int(all(done)), int(terminated and not all(done)), trajectory.hexdigest()))))
                if (number + 1) % 10 == 0:
                    print(f'{number + 1}/{episodes} trials | {crossed} | both {both} | deaths {died}',
                          file=sys.stderr, flush=True)
    result = {'checkpoint': checkpoint, 'episodes': episodes, 'max_steps': STEPS, 'crossed': crossed,
              'both_crossed': both, 'died_before_both_crossed': died}
    if args.seed is not None:
        result['policy_seed_range'] = [args.seed, args.seed + episodes - 1]
    return result


if __name__ == '__main__':
    main()
