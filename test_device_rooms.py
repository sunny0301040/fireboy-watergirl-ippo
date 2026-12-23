"""Check again that device rooms can be cleared: replay the stored actions, and if that fails play the plan (3 tries).

A fresh load leaves the roles up to 0.02 px apart from the last one, which lift rides can amplify, so a stored solution does
not always replay; the plan reacts to the state. A room fails only when neither clears it.

Usage: python test_device_rooms.py [SET] [COUNT]   (default: 8 rooms spread over variants/probe_devices)
"""
import sys

from device_rooms import play_plan
from features import REWARD_V8
from workflow_utils import expand_levels, game_environment, switch_level, variant_document


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'probe_devices';count = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    files = expand_levels([f'variants/{name}']);files = files[::max(1, len(files) // count)][:count];failed = []
    with game_environment(max_steps=1200, action_repeat=8, on_error=lambda *_: None, headless=True, reward_condition=REWARD_V8,
                          level_file=files[0], observation='ego3') as env:
        for level_file in files:
            switch_level(env, level_file);env.reset();solution = (doc := variant_document(level_file))['solution'];success = False
            for actions in zip(solution['fireboy'], solution['watergirl']):
                _, _, terminated, truncated, info = env.step(tuple(map(int, actions)))
                if terminated or truncated:success = bool(info['success']);break
            how = 'replay cleared' if success else 'NOT CLEARED'
            for attempt in range(0 if success else 3):
                success = play_plan(env, doc['plan'], doc['tiled'])[0]
                if success:how = f'replay failed, plan cleared on try {attempt + 1}';break
            print(level_file, len(solution['fireboy']), how, flush=True)
            if not success:failed.append(level_file)
    print(f'{len(files) - len(failed)}/{len(files)} can be cleared');sys.exit(bool(failed))


if __name__ == '__main__':main()
