"""Check that archived starts are exact on the given levels and measure what a replayed step costs.

Usage: python -m frontier_ippo.check_replay OUT_DIR LEVEL [LEVEL ...] [--steps 300] [--seed 7] [--no-fresh] [--retry-first]

For each level: play sticky random actions with full environment steps (as training does) and record every state;
keep the longest prefix that ends in a startable state; replay it with fast steps in the same browser and in a new
browser and compare every body position and switch state with the recorded run; restore it as an episode start and
take a few full steps from there. Writes OUT_DIR/replay_check.json.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from team_ippo.games import browser_game
from .cells import largest_difference, positions
from .games import DOOMED_STEPS, FrontierGame, encode

CFG = dict(max_steps=2000, action_repeat=8, stall_steps=0)


def level_file(name):
    return name if name.endswith('.json') else (f'tutorials/levels/{name}.json' if name == 'forest_01' else f'forest/levels/{name}.json')


def check(level, steps, seed, cache, fresh, retry_first):
    rng = random.Random(seed)
    row = dict(level=level)
    with browser_game(cache, CFG) as raw:
        game = FrontierGame(raw.page, raw.cache, raw.cfg)
        game.reset(level)
        if retry_first:
            game.reset(level)  # record after the game's own retry, as most training episodes start
        actions, records, held, left = [], [], [0, 0], [0, 0]
        began = time.perf_counter()
        ended_by = 'steps'
        for _ in range(steps):
            for i in range(2):
                if left[i] == 0:
                    held[i], left[i] = rng.randrange(6), rng.randint(1, 6)
                left[i] -= 1
            result = game.step(tuple(held))
            actions.append(tuple(held))
            snapshot = game.env._last_live
            records.append((positions(snapshot), game.coder.key(snapshot), game.coder.startable(snapshot)))
            if result['episode']:
                ended_by = result['episode']['reason']
                break
        row.update(full_steps=len(actions), full_step_ms=1000 * (time.perf_counter() - began) / max(1, len(actions)), ended_by=ended_by)
        last = len(actions) - (DOOMED_STEPS if ended_by == 'death' else 0)
        index = next((i for i in range(min(last, len(records)) - 1, -1, -1) if records[i][2]), None)
        if index is None:
            row['error'] = 'no startable state in the random run'
            return row
        prefix, (expected, key, _) = actions[:index + 1], records[index]
        row.update(prefix_steps=len(prefix), key=key)
        game.reset(level)
        began = time.perf_counter()
        snapshot = game.replay(prefix)
        row['fast_step_ms'] = 1000 * (time.perf_counter() - began) / len(prefix)
        row['same_browser_difference'] = None if snapshot is None else largest_difference(expected, positions(snapshot))
        obs, outcome = game.restore(level, dict(key=key, actions=encode(prefix)), 50)
        row['restore_outcome'] = outcome
        if obs is not None:
            after = [game.step((0, 0)) for _ in range(3)]
            row['steps_after_restore'] = game.env.steps - len(prefix)
            row['episode_after_restore'] = next((r['episode']['reason'] for r in after if r['episode']), None)
    if fresh:
        with browser_game(cache, CFG) as raw:
            game = FrontierGame(raw.page, raw.cache, raw.cfg)
            game.reset(level)
            snapshot = game.replay(prefix)
            row['fresh_browser_difference'] = None if snapshot is None else largest_difference(expected, positions(snapshot))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('levels', nargs='+')
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--no-fresh', action='store_true')
    parser.add_argument('--retry-first', action='store_true', help='Record the random run after one retry reset.')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, name in enumerate(args.levels):
        level = level_file(name)
        try:
            row = check(level, args.steps, args.seed + i, args.out/'maps', not args.no_fresh, args.retry_first)
        except Exception as error:
            row = dict(level=level, error=f'{type(error).__name__}: {error}')
        rows.append(row)
        print(json.dumps(row), flush=True)
        (args.out/'replay_check.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
