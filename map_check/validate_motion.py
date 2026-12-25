"""Check motion.py against the web game: play jumps frame by frame on forest_01 and compare the trajectories.

Each trial starts from the level's spawn (fresh reset) and holds the given keys for one physics frame per step
(action_repeat 1). From the frame before take-off on, the model flies the same keys over the captured geometry; the
report gives the largest gap between the two body centres while airborne and both landing points.
Read only: the map comes from map_check/web/runtime/, nothing in parsed_level/ is written.
Output: map_check/results/motion_check.json
"""
from __future__ import annotations
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT));sys.path.insert(0, str(HERE))
from workflow_utils import URL, open_forest_level, wait_level_ready  # noqa: E402
import motion  # noqa: E402

LEVEL = 'tutorials/levels/forest_01.json'
NONE, LEFT, RIGHT, UP, LEFT_UP, RIGHT_UP = range(6)
DIR = {NONE: 0, LEFT: -1, RIGHT: 1, UP: 0, LEFT_UP: -1, RIGHT_UP: 1}
TRIALS = [  # (name, role, per-frame actions of that role; the other role idles)
    ('standing jump under the ledge', 'fireboy', [UP] + [NONE] * 40),
    ('run 30, jump, right held', 'fireboy', [RIGHT] * 30 + [RIGHT_UP] + [RIGHT] * 45),
    ('run 30, jump, left held', 'fireboy', [RIGHT] * 30 + [RIGHT_UP] + [LEFT] * 45),
    ('run 30, jump, no keys', 'fireboy', [RIGHT] * 30 + [RIGHT_UP] + [NONE] * 45),
    ('run 75, jump, right held (past the ledge)', 'fireboy', [RIGHT] * 75 + [RIGHT_UP] + [RIGHT] * 60),
    ('run 75, stop 30, standing jump (past the ledge)', 'fireboy', [RIGHT] * 75 + [NONE] * 30 + [UP] + [NONE] * 60),
    ('watergirl: jump right, fall off the ledge', 'watergirl', [RIGHT_UP] + [RIGHT] * 99),
]


def fields(level, role):
    m = level['map']
    solid = [[(v['x'], v['y']) for v in p['vertices']] for p in level['physics']['ground_polygons_map_pixels']]
    deadly = {'fireboy': ('water', 'green'), 'watergirl': ('fire', 'green')}[role]
    liquid = [[(v['x'], v['y']) for v in f['vertices_map_pixels']] for pool in level['liquids'] if pool['kind'] in deadly
              for f in pool['collision_fixtures_map_pixels']]
    return (motion.Field(motion.rasterize(solid, m['width_px'], m['height_px'])),
            motion.Field(motion.rasterize(liquid, m['width_px'], m['height_px']), outside_solid=False))


def model_path(solid, hazard, x0, y0, vx0, vy0, dirs):
    """Body centre after each frame (frame by frame with the same held directions)."""
    d1 = dirs[0];change = next((i for i, d in enumerate(dirs) if d != d1), None)
    d2 = dirs[change] if change is not None else d1;ts = (change + .5) * motion.DT if change is not None else 99.
    path = []
    for f in range(1, len(dirs) + 1):
        st, x, y, _, touched = motion.simulate(solid, [hazard], [], [x0], [y0], [vx0], [vy0], [d1], [d2], [ts], frames=f)
        path.append((float(x[0]), float(y[0]), int(st[0]) if not touched[0] else 2))
        if st[0] != motion.AIRBORNE or touched[0]:break
    return path


def main():
    from playwright.sync_api import sync_playwright
    from firewater_env import FirewaterEnv
    level_path = HERE / 'web' / 'runtime' / 'forest_01.json'
    level = json.loads(level_path.read_text(encoding='utf-8'))
    results = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page(viewport={'width': 1280, 'height': 720})
        page.goto(URL, wait_until='domcontentloaded')
        open_forest_level(page, LEVEL);wait_level_ready(page)
        env = FirewaterEnv(page, level_path=level_path, action_repeat=1, max_steps=400, observation='ego')
        for name, role, actions in TRIALS:
            solid, hazard = fields(level, role)
            _, info = env.reset()
            b = info['snapshot']['actors'][role]['body'];trace = [(b['position']['x'], b['position']['y'], b['velocity']['x'])]
            for act in actions:
                _, _, term, trunc, info = env.step((act, NONE) if role == 'fireboy' else (NONE, act))
                b = info['snapshot']['actors'][role]['body'];trace.append((b['position']['x'], b['position']['y'], b['velocity']['x']))
                if term or trunc:break
            k = next(i for i, a in enumerate(actions) if a in (UP, LEFT_UP, RIGHT_UP))  # jump pressed on step k
            x0, y0, vx0 = trace[k]
            vxj, vyj = motion.jump_velocity(np.array([vx0]))
            dirs = [DIR[a] for a in actions[k + 1:]]
            path = model_path(solid, hazard, x0, y0, float(vxj[0]), float(vyj[0]), [DIR[actions[k]]] + dirs)
            game = trace[k + 1:k + 1 + len(path)]
            land = next((i for i in range(3, len(trace) - k - 1) if abs(trace[k + 1 + i][1] - trace[k + i][1]) < 0.05
                         and trace[k + 1 + i][1] > min(t[1] for t in trace[k + 1:k + 1 + i])), None)
            gap = max(np.hypot(g[0] - p[0], g[1] - p[1]) for g, p in zip(game, path))
            res = {'trial': name, 'role': role, 'takeoff': [round(x0, 1), round(y0, 1), round(vx0, 1)],
                   'game_rise_px': round(y0 - min(t[1] for t in trace[k + 1:]), 1),
                   'model_rise_px': round(y0 - min(p[1] for p in path), 1),
                   'game_landing': [round(v, 1) for v in trace[k + 1 + land][:2]] if land is not None else None,
                   'model_landing': [round(v, 1) for v in path[-1][:2]], 'model_status': path[-1][2],
                   'largest_gap_px': round(float(gap), 1), 'frames_compared': len(path)}
            results.append(res)
            print(json.dumps(res, ensure_ascii=False), flush=True)
        env.close();browser.close()
    out = HERE / 'results' / 'motion_check.json';out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
