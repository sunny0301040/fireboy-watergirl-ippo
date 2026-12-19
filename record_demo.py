"""Record keyboard demonstrations on a training level for behaviour cloning in train_levels.py.

Usage:
  python record_demo.py LEVEL [--fps 7.5] [--keep-failed]   play a level in a visible Chrome window
  python record_demo.py --list                              training levels with fans, pulleys or hanging platforms
  python record_demo.py LEVEL --replay ACTIONS.json         replay a recorded action file instead of the keyboard
  python record_demo.py --replay DEMO.npz --observation ego2 --headless
                                                            replay a saved demonstration's actions and store it again
                                                            with another observation (same file name, its own folder)
  python record_demo.py LEVEL --policy CHECKPOINT.pt --episodes 20 --headless
                                                            let a trained policy play (sampled actions) and keep its clears

LEVEL is a level stem such as forest_14 (or its game filename). Only training levels are accepted, so
validation and test levels stay unseen (--allow-heldout overrides this for experiments that are not reported).

One person plays both roles: Fireboy with the arrow keys, Watergirl with W/A/D. The game runs in the same
steps as training (8 physics frames per step, at most 1,200 steps), and every step stores both roles'
ego observation and action, so the file feeds train_levels.py --bc-demos directly.
Keys are read from the keyboard itself, so keep this terminal window focused and only watch Chrome;
recording pauses while Chrome has the focus and resumes (after a 3 s countdown shown over the game) once the
terminal has it again. P pauses or resumes, R restarts the episode without saving,
holding Esc for a second stops. Each successful episode is saved to demonstrations/levels/STEM_TIME.npz (ego observation;
--observation ego2 saves to demonstrations/levels_ego2/); failures are discarded unless --keep-failed (then their last 12
steps before a death are left out). Files also keep every step's game snapshot (zlib-compressed JSON), so level_demos.py
can encode them for another observation later without replaying.
"""
from __future__ import annotations
import argparse
import collections
import ctypes
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np

from features import ROLES, REWARD_V8, make_encoder, observation_of
from firewater_env import ACTION_KEYS
from workflow_utils import game_environment

HERE = Path(__file__).resolve().parent
OUT = HERE / 'demonstrations' / 'levels'
OUT_DIRS = {'ego': OUT, 'ego2': HERE / 'demonstrations' / 'levels_ego2'}
MAX_STEPS = 1200   # the training episode limit; recorded clears took 458-618 steps
ACTION_REPEAT = 8
DEATH_STEPS = 12
# Physics is not exactly repeatable, so a replayed clear can reach the doors a step late: after the recorded
# actions, a replay may stand still for up to this many steps (stored like any other step).
REPLAY_PAD = 30
# Windows virtual-key codes: (left, right, up) per role, then the control keys.
ROLE_KEYS = {'fireboy': (0x25, 0x27, 0x26), 'watergirl': (0x41, 0x44, 0x57)}
KEY_PAUSE, KEY_RESTART, KEY_STOP = 0x50, 0x52, 0x1B
STOP_HOLD = 1.0   # seconds Esc must be held to stop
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
        self.user32 = ctypes.windll.user32;self.user32.GetAsyncKeyState.restype = ctypes.c_short
        # Keys already held when recording starts do not count as a press.
        self.was = {k: self.down(k) for k in (KEY_PAUSE, KEY_RESTART, KEY_STOP)};self.stop_since = None

    def down(self, key):
        return bool(self.user32.GetAsyncKeyState(key) & 0x8000)

    def pressed(self, key):
        """True once per press (on the transition from up to down)."""
        now = self.down(key);before = self.was.get(key, False);self.was[key] = now
        return now and not before

    def chrome_in_front(self):
        """True when the foreground window belongs to chrome.exe. document.hasFocus() cannot tell: Playwright
        makes its pages report the focus all the time."""
        from ctypes import wintypes
        window = self.user32.GetForegroundWindow()
        if not window:return False
        pid = wintypes.DWORD();self.user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid.value)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:return False
        try:
            buffer = ctypes.create_unicode_buffer(1024);size = wintypes.DWORD(1024)
            if not kernel.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):return False
            return Path(buffer.value).name.lower() == 'chrome.exe'
        finally:kernel.CloseHandle(handle)

    def stop(self):
        """True after Esc has been held for STOP_HOLD seconds, so a stray tap (say, in Chrome) does not end the session."""
        if not self.down(KEY_STOP):
            self.stop_since = None;return False
        if self.stop_since is None:self.stop_since = time.perf_counter()
        if time.perf_counter() - self.stop_since >= STOP_HOLD:
            print('偵測到長按 Esc：結束錄製。', flush=True);return True
        return False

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


def show(page, text):
    """Status line drawn over the game, since the player watches Chrome rather than the terminal."""
    page.evaluate('''(text) => {let d=document.getElementById('__demoStatus');
        if(!d){d=document.createElement('div');d.id='__demoStatus';document.body.appendChild(d);
          d.style.cssText='position:fixed;left:12px;top:12px;z-index:99999;padding:8px 14px;font:20px sans-serif;'+
            'color:#fff;background:rgba(0,0,0,.75);border-radius:6px;pointer-events:none;white-space:pre';}
        d.textContent=text;d.style.display=text?'block':'none';}''', text)


def wait_for_terminal(page, keyboard, note='', countdown=False):
    """Hold the game while Chrome has the focus; return False if Esc was pressed. Resumes by itself after a countdown."""
    if not keyboard.chrome_in_front():
        if countdown:
            for n in (3, 2, 1):show(page, f'{n} 秒後開始');time.sleep(1)
            show(page, '');keyboard.drain_console()
        return True
    print('Chrome 在前景，已暫停：請點一下 Terminal 視窗（按鍵要送到 Terminal）。', flush=True)
    while keyboard.chrome_in_front():
        show(page, note + '已暫停：請點一下 Terminal 視窗\n（Chrome 只用來看，按鍵要送到 Terminal）')
        if keyboard.stop():return False
        time.sleep(.1)
    for n in (3, 2, 1):
        show(page, f'{n} 秒後開始');time.sleep(1)
    show(page, '');keyboard.drain_console()
    return True


def save(level_file, steps, success, source, feature_names, observation, max_steps, name=None):
    """steps: (observations, actions, snapshot the observations were encoded from) per step."""
    out = OUT_DIRS[observation];out.mkdir(parents=True, exist_ok=True)
    stem = Path(level_file).stem
    path = out / (name or f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}.npz")
    n = len(steps)
    meta = {'schema_version': 'firewater.level_demo.v1', 'level_file': level_file, 'success': success, 'steps': n,
            'source': source, 'action_repeat': ACTION_REPEAT, 'max_steps': max_steps, 'observation': observation,
            'feature_count': len(feature_names), 'feature_names': list(feature_names), 'recorded_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'actions': {r: ''.join(str(s[1][i]) for s in steps) for i, r in enumerate(ROLES)}}
    snapshots = zlib.compress(json.dumps([s[2] for s in steps], separators=(',', ':')).encode('utf-8'), 9)
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), snapshots=np.frombuffer(snapshots, dtype=np.uint8),
        **{f'{r}_obs': np.stack([s[0][r] for s in steps]).astype(np.float32) for r in ROLES},
        **{f'{r}_actions': np.array([s[1][i] for s in steps], dtype=np.int8) for i, r in enumerate(ROLES)})
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('level', nargs='?')
    parser.add_argument('--list', action='store_true', help='List training levels with fans, pulleys or hanging platforms.')
    parser.add_argument('--fps', type=float, default=60 / ACTION_REPEAT, help='Steps per second (default 7.5 = game speed; lower is slow motion).')
    parser.add_argument('--keep-failed', action='store_true', help='Also save failed episodes, without the steps just before a death.')
    parser.add_argument('--replay', type=Path, help='Play the fireboy/watergirl action strings of a JSON file, or the actions of a '
                        'saved .npz demonstration (then LEVEL may be left out), instead of the keyboard.')
    parser.add_argument('--observation', choices=tuple(OUT_DIRS), default='ego', help='Observation to store (default ego).')
    parser.add_argument('--policy', type=Path, help='Let this checkpoint play (sampled actions) instead of the keyboard; only clears are saved.')
    parser.add_argument('--episodes', type=int, default=10, help='With --policy: episodes to play (default 10).')
    parser.add_argument('--max-saved', type=int, default=0, help='With --policy: stop after this many clears (0 = no limit).')
    parser.add_argument('--headless', action='store_true', help='With --replay or --policy: no window.')
    parser.add_argument('--allow-heldout', action='store_true', help='Allow validation and test levels (not for reported experiments).')
    args = parser.parse_args()
    if args.list:
        list_levels();return 0
    source_demo = None
    if args.replay and args.replay.suffix == '.npz':
        with np.load(args.replay) as data:
            meta = json.loads(str(data['meta']))
            replay = list(zip(data['fireboy_actions'].tolist(), data['watergirl_actions'].tolist()))
        source_demo = {'meta': meta, 'actions': replay}
        args.level = args.level or Path(meta['level_file']).stem
    if not args.level:parser.error('Give a level, or --list.')
    if args.headless and not (args.replay or args.policy):parser.error('--headless needs --replay or --policy.')
    if args.replay and args.policy:parser.error('Give --replay or --policy, not both.')
    level_file = resolve(args.level, args.allow_heldout)
    replay = None
    if source_demo:
        replay = source_demo['actions']
    elif args.replay:
        data = json.loads(args.replay.read_text(encoding='utf-8'))
        replay = list(zip(*(map(int, data[r]) for r in ROLES)))
    # A replay may be longer than the training limit (forest_01's clear takes 1,559 steps); level_demos.py cuts it for training.
    max_steps = max(MAX_STEPS, len(replay) + REPLAY_PAD) if replay else MAX_STEPS
    pair = None
    if args.policy:
        import torch
        from ippo_core import IndependentPPO
        torch.set_num_threads(1)  # a tiny net: more threads only spin and slow the game
        pair, _ = IndependentPPO.load(args.policy)
    keyboard = None if replay or pair else Keyboard()
    played = 0
    saved = []
    with game_environment(max_steps=max_steps, action_repeat=ACTION_REPEAT, on_error=lambda e, d: None, close_on_error=True,
                          headless=args.headless, reward_condition=REWARD_V8, level_file=level_file, observation=args.observation) as env:
        names = env.encoder.names;page = env.page
        # A policy trained on another observation acts on its own encoding of the same snapshot; the file stores --observation.
        policy_encoder = None
        if pair and observation_of(pair.feature_names) != args.observation:
            policy_encoder = make_encoder(env.level, observation_of(pair.feature_names))
        if keyboard:
            print(f'{Path(level_file).stem}：火人用方向鍵，水人用 W/A/D。P 暫停／繼續，R 重來，長按 Esc 1 秒結束。', flush=True)
        stop = False
        while not stop:
            obs, info = env.reset();snapshot = info['snapshot']
            if not args.headless:render(page)
            steps = [];paused = False;restart = False;info = {};terminated = truncated = False
            if keyboard:
                if not wait_for_terminal(page, keyboard, countdown=True):break
            next_tick = time.perf_counter()
            while True:
                if keyboard:
                    if keyboard.stop():stop = True;break
                    if keyboard.pressed(KEY_RESTART):restart = True;break
                    if keyboard.pressed(KEY_PAUSE):
                        paused = not paused;show(page, '暫停中（按 P 繼續）' if paused else '')
                    if not wait_for_terminal(page, keyboard):stop = True;break
                    keyboard.drain_console()
                    if paused:
                        time.sleep(.05);next_tick = time.perf_counter();continue
                    actions = tuple(keyboard.action(r) for r in ROLES)
                elif pair:
                    seen = obs if policy_encoder is None else {
                        r: policy_encoder.encode(snapshot, r, max(0., 1 - len(steps) / max_steps)) for r in ROLES}
                    actions = pair.act(seen)[0]
                else:
                    if len(steps) >= len(replay) + REPLAY_PAD:break
                    actions = replay[len(steps)] if len(steps) < len(replay) else (0, 0)
                steps.append((obs, actions, snapshot))
                obs, _, terminated, truncated, info = env.step(actions);snapshot = info['snapshot']
                if not args.headless:render(page)
                if terminated or truncated:break
                if keyboard:
                    next_tick += 1 / args.fps
                    time.sleep(max(0., next_tick - time.perf_counter()))
                    if len(steps) % 75 == 0:print(f'第 {len(steps)} 步', flush=True)
            if restart:
                print('重來：這局不存', flush=True);continue
            if stop and not steps:break
            success = bool(terminated and info.get('success') is True)
            died = bool(terminated and not success)
            result = '通關' if success else '死亡' if died else '沒走完'
            print(f"這局：{len(steps)} 步，{result}，寶石 {info.get('gems_collected')}", flush=True)
            if keyboard and not args.headless:
                show(page, f"這局{result}（{len(steps)} 步）" + ('，已存檔' if success or args.keep_failed else '，不存') + '\n2 秒後開始下一局，長按 Esc 結束')
                time.sleep(2)
            keep = steps[:-DEATH_STEPS] if died else steps
            if keep and (success or args.keep_failed):
                source = 'replay:' + str(args.replay) if replay else 'policy:' + str(args.policy) if pair else 'keyboard'
                if source_demo:source += ' (originally ' + source_demo['meta']['source'] + ')'
                path = save(level_file, keep, success, source, names, args.observation, max_steps,
                            name=args.replay.name if source_demo else None)
                saved.append(str(path));print('已存檔', path, flush=True)
            if replay:break
            if pair:
                played += 1
                if played >= args.episodes or (args.max_saved and len(saved) >= args.max_saved):break
    print(f'共存了 {len(saved)} 個示範檔。')
    return 0 if saved or keyboard else 1


if __name__ == '__main__':
    raise SystemExit(main())
