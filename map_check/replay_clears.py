"""Replay the repository's recorded level clears in the current web game and report whether they still clear.

Sources: demonstrations/levels/*.npz (keyboard or policy clears, 8 physics frames per step) and
demonstrations/full_clear.json (forest_01's scripted clear). Each replay loads the level fresh, plays the recorded
actions of both roles, then stands still for up to 30 steps (physics is not exactly repeatable, so a replayed clear
can reach the doors a step late, as in record_demo.py).
Read only: the map comes from map_check/web/runtime/, nothing in parsed_level/ or demonstrations/ is written.
Output: map_check/results/replays.json
"""
from __future__ import annotations
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from workflow_utils import URL, open_forest_level, wait_level_ready  # noqa: E402

PAD = 30
ROLES = ('fireboy', 'watergirl')


def sources():
    out = []
    for f in sorted((ROOT / 'demonstrations' / 'levels').glob('*.npz')):
        with np.load(f) as d:
            meta = json.loads(str(d['meta']))
            out.append((str(f.relative_to(ROOT)), meta['level_file'], meta['source'],
                        list(zip(d['fireboy_actions'].tolist(), d['watergirl_actions'].tolist()))))
    fc = json.loads((ROOT / 'demonstrations' / 'full_clear.json').read_text(encoding='utf-8'))
    out.append(('demonstrations/full_clear.json', 'tutorials/levels/forest_01.json', fc.get('note', 'scripted'),
                list(zip(*(map(int, fc[r]) for r in ROLES)))))
    return out


def main():
    from playwright.sync_api import sync_playwright
    from firewater_env import FirewaterEnv
    results = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page(viewport={'width': 1280, 'height': 720})
        for name, level_file, source, actions in sources():
            stem = Path(level_file).stem
            page.goto(URL, wait_until='domcontentloaded')
            open_forest_level(page, level_file);wait_level_ready(page)
            env = FirewaterEnv(page, level_path=HERE / 'web' / 'runtime' / f'{stem}.json', action_repeat=8,
                               max_steps=len(actions) + PAD, observation='ego')
            env.reset();info = {};term = trunc = False;steps = 0
            while not (term or trunc) and steps < len(actions) + PAD:
                act = actions[steps] if steps < len(actions) else (0, 0)
                _, _, term, trunc, info = env.step(tuple(int(a) for a in act));steps += 1
            ok = bool(term and info.get('success') is True)
            res = {'file': name, 'level': stem, 'recorded_by': source[:80], 'recorded_steps': len(actions), 'steps_played': steps,
                   'cleared': ok, 'ended': 'clear' if ok else 'death' if term else 'not finished'}
            results.append(res);print(json.dumps(res, ensure_ascii=False), flush=True)
            env.close()
        browser.close()
    out = HERE / 'results' / 'replays.json';out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
