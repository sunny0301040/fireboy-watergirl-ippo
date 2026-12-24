"""Check that in-page key delivery (FirewaterEnv.input_mode='page') gives the same transitions as the browser keyboard.

Usage: python test_fast_step.py [LEVEL_FILE ...]   (default: four forest levels with devices)
Each level plays one fixed random action sequence four times after a warm-up episode (the first episode of a page
starts from the loaded level, later ones from Retry): keyboard, in-page keys, keyboard, in-page keys. The two keyboard
runs show whether the game replays deterministically. Positions, velocities, device states, rewards and episode ends
must match. Also prints the time per step of each mode.
"""
import json
import random
import sys
import time

from workflow_utils import game_environment

LEVELS = ('forest/levels/forest_12.json', 'forest/levels/forest_04.json', 'forest/levels/forest_14.json', 'forest/levels/forest_19.json')


def play(env, mode, actions):
    env.input_mode = mode;obs, info = env.reset();trace = [];started = time.perf_counter()
    for a in actions:
        obs, reward, terminated, truncated, info = env.step(a)
        s = info['snapshot']
        trace.append((round(reward, 9), terminated, truncated, info['success'],
                      json.dumps({'actors': {r: s['actors'][r]['body'] for r in s['actors']}, 'devices': [(d['id'], d.get('raw_state'), d.get('body')) for d in s['devices']]}, sort_keys=True),
                      [round(float(v), 6) for v in obs['fireboy']] + [round(float(v), 6) for v in obs['watergirl']]))
        if terminated or truncated:break
    return trace, (time.perf_counter() - started) / len(trace)


def main():
    failed = False
    for level in sys.argv[1:] or LEVELS:
        rng = random.Random(level);actions = [(rng.randrange(6), rng.randrange(6)) for _ in range(150)]
        with game_environment(max_steps=1200, action_repeat=8, on_error=lambda e, d: None, close_on_error=True, headless=True,
                              reward_condition='generic_door_distance_reward_v8', observation='ego', level_file=level) as env:
            play(env, 'keyboard', actions[:5])
            first, slow = play(env, 'keyboard', actions);fast, quick = play(env, 'page', actions)
            second, _ = play(env, 'keyboard', actions);again, _ = play(env, 'page', actions)
        replay = first == second;same = fast == first and again == first
        failed |= replay and not same
        print(f'{level}: {len(first)} steps, keyboard replays the same: {replay}, in-page keys the same: {same}, '
              f'ms/step keyboard {1000 * slow:.1f}, in-page {1000 * quick:.1f}')
        if not same:
            k = next(i for i, (x, y) in enumerate(zip(first, fast)) if x != y) if len(first) == len(fast) else min(len(first), len(fast))
            print('  first difference at step', k)
    if failed:raise SystemExit('FAILED')
    print('OK')


if __name__ == '__main__':main()
