"""Record keyboard demonstrations on a training level for behaviour cloning in train_levels.py.

Usage:
  python record_demo.py LEVEL [--fps 7.5] [--keep-failed]   play a level in a visible Chrome window
  python record_demo.py --list                              training levels with fans, pulleys or hanging platforms
  python record_demo.py LEVEL --replay ACTIONS.json         replay a recorded action file instead of the keyboard

LEVEL is a level stem such as forest_14 (or its game filename). Only training levels are accepted, so
validation and test levels stay unseen (--allow-heldout overrides this for experiments that are not reported).

One person plays both roles: Fireboy with the arrow keys, Watergirl with W/A/D. The game runs in the same
steps as training (8 physics frames per step, at most 2,000 steps), and every step stores both roles'
ego observation and action, so the file feeds train_levels.py --bc-demos directly.
Keys are read from the keyboard itself, so keep this terminal window focused and only watch Chrome;
recording pauses while Chrome has the focus. P pauses or resumes, R restarts the episode without saving,
Esc stops. Each successful episode is saved to demonstrations/levels/STEM_TIME.npz; failures are discarded
unless --keep-failed (then their last 12 steps before a death are left out).
"""
from __future__ import annotations
import argparse
import collections
import ctypes
import json
from pathlib import Path
import sys
import time

import numpy as np

from features import ROLES, REWARD_V8
from firewater_env import ACTION_KEYS
from workflow_utils import game_environment

HERE = Path(__file__).resolve().parent
OUT = HERE / 'demonstrations' / 'levels'
MAX_STEPS = 2000
ACTION_REPEAT = 8
DEATH_STEPS = 12
# Windows virtual-key codes: (left, right, up) per role, then the control keys.
ROLE_KEYS = {'fireboy': (0x25, 0x27, 0x26), 'watergirl': (0x41, 0x44, 0x57)}
KEY_PAUSE, KEY_RESTART, KEY_STOP = 0x50, 0x52, 0x1B
ACTION_OF = {keys: action for action, keys in enumerate(ACTION_KEYS)}   # (0,)=left, (1,)=right, (2,)=up, (0,2), (1,2)


def level_sets():
    return json.loads((HERE / 'level_sets.json').read_text(encoding='utf-8'))


def resolve(level, allow_heldout):
    sets = level_sets();stem = Path(level).stem
    for name in ('train', 'validation', 'test'):
        for file in sets[name]:
            if Path(file).stem == stem:
                if name != 'train' and not allow_heldout:
                    raise SystemExit(f'{stem} is a {name} level; demonstrations come from training levels only.')
                return file
    raise SystemExit(f'{level} is not in level_sets.json.')


def list_levels():
    wanted = ('wind', 'pulley', 'hanging')
    print('Training levels with fans (wind), pulleys or hanging platforms:')
    for file in level_sets()['train']:
        path = HERE / 'parsed_level' / 'levels' / (Path(file).stem + '.json')
        if not path.exists():continue
        kinds = collections.Counter(e.get('type') for e in json.loads(path.read_text(encoding='utf-8'))['entities'])
        if any(kinds[k] for k in wanted):
            print(f"  {Path(file).stem:16s}", ', '.join(f'{k} {kinds[k]}' for k in ('wind', 'pulley', 'hanging', 'lever', 'pusher', 'platform', 'box') if kinds[k]))


class Keyboard:
    """Physical key state through GetAsyncKeyState (Windows), independent of which window has the focus."""
    def __init__(self):
        if sys.platform != 'win32':raise SystemExit('Keyboard recording reads the Windows key state.')
        self.user32 = ctypes.windll.user32;self.was = {}

    def down(self, key):
        return bool(self.user32.GetAsyncKeyState(key) & 0x8000)

    def pressed(self, key):
        """True once per press (on the transition from up to down)."""
        now = self.down(key);before = self.was.get(key, False);self.was[key] = now
        return now and not before

    def action(self, role):
        left, right, up = (self.down(k) for k in ROLE_KEYS[role])
        if left and right:left = right = False
        keys = tuple(i for i, held in enumerate((left, right, up)) if held)
        return ACTION_OF[keys]

    def drain_console(self):
        import msvcrt
        while msvcrt.kbhit():msvcrt.getwch()


def render(page):
    # The training driver freezes the game between steps and skips drawing; draw the current frame for the player.
    page.evaluate('() => {const g=Phaser.GAMES.find(Boolean);g.updateRender?.(1);}')


def save(level_file, steps, success, source, feature_names):
    OUT.mkdir(parents=True, exist_ok=True)
    stem = Path(level_file).stem
    path = OUT / f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    n = len(steps)
    meta = {'schema_version': 'firewater.level_demo.v1', 'level_file': level_file, 'success': success, 'steps': n,
            'source': source, 'action_repeat': ACTION_REPEAT, 'max_steps': MAX_STEPS, 'observation': 'ego',
            'feature_count': len(feature_names), 'recorded_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'actions': {r: ''.join(str(s[1][i]) for s in steps) for i, r in enumerate(ROLES)}}
    np.savez_compressed(path, meta=np.array(json.dumps(meta)),
        **{f'{r}_obs': np.stack([s[0][r] for s in steps]).astype(np.float32) for r in ROLES},
        **{f'{r}_actions': np.array([s[1][i] for s in steps], dtype=np.int8) for i, r in enumerate(ROLES)})
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('level', nargs='?')
    parser.add_argument('--list', action='store_true', help='List training levels with fans, pulleys or hanging platforms.')
    parser.add_argument('--fps', type=float, default=60 / ACTION_REPEAT, help='Steps per second (default 7.5 = game speed; lower is slow motion).')
    parser.add_argument('--keep-failed', action='store_true', help='Also save failed episodes, without the steps just before a death.')
    parser.add_argument('--replay', type=Path, help='Play the fireboy/watergirl action strings of a JSON file instead of the keyboard.')
    parser.add_argument('--headless', action='store_true', help='With --replay: no window.')
    parser.add_argument('--allow-heldout', action='store_true', help='Allow validation and test levels (not for reported experiments).')
    args = parser.parse_args()
    if args.list:
        list_levels();return 0
    if not args.level:parser.error('Give a level, or --list.')
    if args.headless and not args.replay:parser.error('--headless needs --replay.')
    level_file = resolve(args.level, args.allow_heldout)
    replay = None
    if args.replay:
        data = json.loads(args.replay.read_text(encoding='utf-8'))
        replay = list(zip(*(map(int, data[r]) for r in ROLES)))
    keyboard = None if replay else Keyboard()
    saved = []
    with game_environment(max_steps=MAX_STEPS, action_repeat=ACTION_REPEAT, on_error=lambda e, d: None, close_on_error=True,
                          headless=args.headless, reward_condition=REWARD_V8, level_file=level_file, observation='ego') as env:
        names = env.encoder.names;page = env.page
        if keyboard:
            print(f'{Path(level_file).stem}: Fireboy = arrow keys, Watergirl = W/A/D. P pause, R restart, Esc stop.')
            print('Click this terminal window now; Chrome only shows the game. Recording starts in 3 s.', flush=True)
            time.sleep(3)
        stop = False
        while not stop:
            obs, _ = env.reset()
            if not args.headless:render(page)
            steps = [];paused = False;restart = False;info = {};terminated = truncated = False;next_tick = time.perf_counter()
            while True:
                if keyboard:
                    if keyboard.pressed(KEY_STOP):stop = True;break
                    if keyboard.pressed(KEY_RESTART):restart = True;break
                    if keyboard.pressed(KEY_PAUSE):
                        paused = not paused;print('paused' if paused else 'resumed', flush=True)
                    if not paused and page.evaluate('() => document.hasFocus()'):
                        paused = True;print('Chrome has the focus: paused. Click the terminal and press P.', flush=True)
                    keyboard.drain_console()
                    if paused:
                        time.sleep(.05);next_tick = time.perf_counter();continue
                    actions = tuple(keyboard.action(r) for r in ROLES)
                else:
                    if len(steps) >= len(replay):break
                    actions = replay[len(steps)]
                steps.append((obs, actions))
                obs, _, terminated, truncated, info = env.step(actions)
                if not args.headless:render(page)
                if terminated or truncated:break
                if keyboard:
                    next_tick += 1 / args.fps
                    time.sleep(max(0., next_tick - time.perf_counter()))
                    if len(steps) % 75 == 0:print(f'step {len(steps)}', flush=True)
            if restart:
                print('restart: episode discarded', flush=True);continue
            if stop and not steps:break
            success = bool(terminated and info.get('success') is True)
            died = bool(terminated and not success)
            print(f"episode: {len(steps)} steps, {'success' if success else 'died' if died else 'not finished'}, gems {info.get('gems_collected')}", flush=True)
            keep = steps[:-DEATH_STEPS] if died else steps
            if keep and (success or args.keep_failed):
                path = save(level_file, keep, success, 'replay:' + str(args.replay) if replay else 'keyboard', names)
                saved.append(str(path));print('saved', path, flush=True)
            if replay:break
    print(f'{len(saved)} demonstration file(s) saved.')
    return 0 if saved or not replay else 1


if __name__ == '__main__':
    raise SystemExit(main())
