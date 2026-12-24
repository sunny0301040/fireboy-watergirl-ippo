"""Download what the web game itself holds for every level, to check the cached maps against it.

Read only: opens the original game (workflow_utils.URL) in Chrome, reads the temple menu, fetches each level's raw
Tiled file and the three tilesets, then starts every level, captures it with the repo's level_capture.js and takes a
screenshot right after the level is ready. Nothing in parsed_level/ is written; output goes to map_check/web/.

Usage: python map_check/collect_web.py [--levels forest_02 forest_13 ...] [--headed]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from workflow_utils import URL, open_forest_level, wait_level_ready  # noqa: E402

OUT = HERE / 'web'
TILESETS = ('Ground', 'Chars', 'Objects', 'LargeObjects')  # every tileset the forest levels reference

MENU_JS = """() => Phaser.GAMES.find(Boolean).progress.get('temples').map(t => ({id: t.id, label: t.label, type: t.type,
    levels: t.levels.map(l => ({id: l.id, _id: l._id, filename: l.filename, type: l.type, required: l.required}))}))"""

FETCH_JS = """async (path) => {const r = await fetch(path, {cache: 'no-store'}); if (!r.ok) throw new Error(path + ' ' + r.status);
    return await r.json();}"""

# Screen transform of map pixels (from the characters' sprites and bodies) and the runtime objects' own options.
EXTRA_JS = """() => {
  const g = Phaser.GAMES.find(Boolean), s = g.state.getCurrentState();
  const pts = [s.pers1, s.pers2].map(p => [p.body.x, p.body.y, p.sprite.worldPosition.x, p.sprite.worldPosition.y]);
  const sx = (pts[1][2] - pts[0][2]) / ((pts[1][0] - pts[0][0]) || 1e-9);
  const sy = (pts[1][3] - pts[0][3]) / ((pts[1][1] - pts[0][1]) || 1e-9);
  const root = s.root || null;
  const scale = root ? root.worldScale?.x ?? root.scale?.x : null;
  const objects = Array.from(s.objects || []).map(o => ({type: o.options?.type ?? null, ctor: o.constructor?.name ?? null,
    options: JSON.parse(JSON.stringify(o.options || {}, (k, v) => (k === 'game' || k === 'parent') ? undefined : v)),
    state: typeof o.state === 'number' || typeof o.state === 'boolean' ? Number(o.state) : null}));
  return {screen: {canvas: [g.canvas.width, g.canvas.height], root_scale: scale, root_x: root?.worldPosition?.x ?? root?.x ?? null,
          root_y: root?.worldPosition?.y ?? root?.y ?? null, sprite_points: pts, fit_sx: sx, fit_sy: sy},
          objects, level_path: s.levelPath};
}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--levels', nargs='*', help='level stems such as forest_02 (default: every level in the menu)')
    ap.add_argument('--headed', action='store_true', help='show the Chrome window')
    ap.add_argument('--tilesets-only', action='store_true', help='only refresh the menu and the tilesets')
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright
    for sub in ('raw', 'tilesets', 'runtime', 'screens', 'extra'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=not args.headed)
        page = browser.new_page(viewport={'width': 1280, 'height': 720})
        page.goto(URL, wait_until='domcontentloaded')
        page.wait_for_function("() => {const g=window.Phaser?.GAMES?.find(Boolean);return g?.state?.current==='menu'&&!g.state.fading;}",
                               timeout=90000)
        temples = page.evaluate(MENU_JS)
        (OUT / 'temples.json').write_text(json.dumps(temples, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        for name in TILESETS:
            data = page.evaluate(FETCH_JS, f'assets/tilemaps/tilesets/{name}.json')
            (OUT / 'tilesets' / f'{name}.json').write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        files = [] if args.tilesets_only else [lv['filename'] for t in temples for lv in t['levels']]
        if args.levels:
            files = [f for f in files if Path(f).stem in set(args.levels)]
        capture_js = (ROOT / 'level_capture.js').read_text(encoding='utf-8')
        log = []
        for i, filename in enumerate(files):
            stem = Path(filename).stem
            raw = page.evaluate(FETCH_JS, 'data/' + filename)
            (OUT / 'raw' / f'{stem}.json').write_text(json.dumps(raw, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
            missing = {Path(t['source']).stem for t in raw['tilesets']} - set(TILESETS)
            if missing:
                print(f'{stem}: tilesets {sorted(missing)} are not downloaded; add them to TILESETS', flush=True)
            try:
                page.goto(URL, wait_until='domcontentloaded')
                open_forest_level(page, filename)
                wait_level_ready(page)
                level = page.evaluate(capture_js)
                page.screenshot(path=str(OUT / 'screens' / f'{stem}.png'))
                extra = page.evaluate(EXTRA_JS)
                if level['level_path'] != 'data/' + filename:
                    raise RuntimeError(f"captured {level['level_path']}, expected data/{filename}")
                (OUT / 'runtime' / f'{stem}.json').write_text(json.dumps(level, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
                (OUT / 'extra' / f'{stem}.json').write_text(json.dumps(extra, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
                log.append({'level': filename, 'ok': True})
                print(f'[{i + 1}/{len(files)}] {stem} ok', flush=True)
            except Exception as error:  # keep going; the report lists the failure
                log.append({'level': filename, 'ok': False, 'error': str(error)})
                print(f'[{i + 1}/{len(files)}] {stem} FAILED: {error}', flush=True)
        if files:
            (OUT / 'collect_log.json').write_text(json.dumps(log, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        browser.close()


if __name__ == '__main__':
    main()
