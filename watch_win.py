"""Watch the trained forest_01 policy play one live game in Chrome."""
import argparse
from pathlib import Path

import torch
from playwright.sync_api import sync_playwright

from features import REWARD_V4
from firewater_env import FirewaterEnv
from train_lift_rl import HORIZON, REPEAT, STAGES, Level, greedy, restore
from workflow_utils import URL, open_forest_level


DEFAULT = Path(__file__).resolve().parent / 'checkpoints/shared/pure_rl_forest01_step123994.pt'

# Give Chrome a chance to paint between physics ticks. Keep all eight
# frames of each decision for the original pool and reward checks.
ANIMATE = """() => {
    const driver = window.__fwEnv;
    const advance = driver.advance.bind(driver);
    driver.advance = async frames => {
        const before = driver.status();
        const fire = [], water = [];
        let result;
        for (let i = 0; i < frames; ++i) {
            if (i) await new Promise(requestAnimationFrame);
            result = advance(1);
            fire.push(...result.fireboy_frames);
            water.push(...result.watergirl_frames);
            if (result.ending || result.snapshot.game_state !== 'level') break;
        }
        return {...result, fireboy_frames: fire, watergirl_frames: water,
                physics_frames: result.status.physics_frames - before.physics_frames,
                physics_seconds: result.status.physics_seconds - before.physics_seconds,
                logic_ticks: result.status.ticks - before.ticks};
    };
}"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, nargs='?', default=DEFAULT)
    parser.add_argument('--close-after', type=float, help='Close automatically this many seconds after play.')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint missing: {args.checkpoint}')
    torch.set_num_threads(1)
    base, models, _, completed = restore(args.checkpoint)
    if completed != len(STAGES):
        parser.error('Use a checkpoint trained through both exit doors.')
    choices = [greedy(heads) for heads in models]
    print(f'Opening forest_01 with {args.checkpoint.name} ...', flush=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=False)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 720})
            page.goto(URL, wait_until='domcontentloaded', timeout=60000)
            open_forest_level(page)
            page.wait_for_function("""() => {
                const g = window.Phaser?.GAMES?.find(Boolean);
                return g?.state?.current === 'level' && g.state.getCurrentState().levelStarted &&
                       !g.paused && !g.state.fading && g.physics.box2d.paused === false;
            }""", timeout=60000)
            page.bring_to_front()
            env = FirewaterEnv(page, max_steps=HORIZON, action_repeat=REPEAT, reward_condition=REWARD_V4)
            try:
                page.evaluate(ANIMATE)
                print('Playing automatically. Keep the game visible and leave the controls idle.', flush=True)
                result = Level(env, base, native=True).play(choices)
            finally:
                env.close()
            print(f"steps={result['steps']} success={result['success']}", flush=True)
            if args.close_after is None:
                print('Close the Chrome window to finish.', flush=True)
                page.wait_for_event('close', timeout=0)
            else:
                page.wait_for_timeout(args.close_after * 1000)
        finally:
            browser.close()


if __name__ == '__main__':
    main()
