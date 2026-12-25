"""Draw each cached map (parsed_level/levels/) over the web game's own screenshot of that level.

The screenshot comes from collect_web.py; map pixels go to the screen with the transform measured from the two
characters' sprites in the same frame. Drawn: ground polygons (white outline), liquids (water blue, fire red,
green), gems (small circles in their colour), doors (F/W boxes at the goal anchor), spawns (F/W crosses) and every
mechanism's collision shape with its type and group. Output: map_check/results/overlay/<level>.png
"""
from __future__ import annotations
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEB = HERE / 'web'
OUT = HERE / 'results' / 'overlay'
LIQUID = {'water': (40, 140, 255), 'fire': (255, 60, 40), 'green': (60, 230, 60)}
ROLE = {'fireboy': (255, 90, 40), 'watergirl': (60, 170, 255)}
DEVICE = {'platform': (255, 230, 0), 'lever': (255, 0, 255), 'pusher': (255, 0, 255), 'box': (255, 160, 0), 'boxheavy': (255, 120, 0),
          'ball': (255, 160, 0), 'wind': (0, 255, 255), 'pulley': (200, 200, 255), 'hanging': (200, 200, 255), 'roman': (255, 255, 255),
          'window': (255, 255, 255)}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def render(stem):
    level = load(ROOT / 'parsed_level' / 'levels' / f'{stem}.json')
    extra = load(WEB / 'extra' / f'{stem}.json')
    s = extra['screen']
    (mx, my, px, py), (mx2, my2, px2, py2) = s['sprite_points']
    # uniform scale, from the axis on which the two characters are further apart (they share x on forest_01)
    k = (px2 - px) / (mx2 - mx) if abs(mx2 - mx) >= abs(my2 - my) else (py2 - py) / (my2 - my)
    ox, oy = px - k * mx, py - k * my

    def P(x, y):
        return ox + k * x, oy + k * y

    img = Image.open(WEB / 'screens' / f'{stem}.png').convert('RGB')
    shade = Image.new('RGB', img.size, (0, 0, 0))
    img = Image.blend(img, shade, 0.35)  # darken so the outlines stand out
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype('arial.ttf', 13)
    except OSError:
        font = ImageFont.load_default()
    for poly in level['physics']['ground_polygons_map_pixels']:
        pts = [P(v['x'], v['y']) for v in poly['vertices']]
        d.polygon(pts, outline=(255, 255, 255))
    for pool in level['liquids']:
        for f in pool['collision_fixtures_map_pixels']:
            pts = [P(v['x'], v['y']) for v in f['vertices_map_pixels']]
            if len(pts) >= 3:
                d.polygon(pts, outline=LIQUID.get(pool['kind'], (255, 255, 255)), width=2)
    for e in level['entities']:
        c = e.get('authored_center') or {}
        if e['type'] == 'diamond':
            x, y = P(c['x'], c['y']);col = {'red': (255, 80, 60), 'blue': (80, 160, 255)}.get(e.get('color'), (220, 220, 220))
            d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=col, width=2)
        elif e['type'] == 'door':
            g = e['goal_anchor'];x, y = P(g['x'], g['y'])
            d.rectangle([x - 14, y - 45, x + 14, y], outline=ROLE[e['role']], width=2)
            d.text((x - 4, y - 42), e['role'][0].upper(), fill=ROLE[e['role']], font=font)
        else:
            col = DEVICE.get(e['type'], (255, 255, 255))
            for f in e.get('collision_fixture_snapshot') or []:
                pts = [P(v['x'], v['y']) for v in f['vertices_map_pixels']]
                if len(pts) >= 3:
                    d.polygon(pts, outline=col, width=1 if f.get('sensor') else 2)
            for part in ((e.get('pulley') or {}).get('platforms') or []) + [((e.get('hanging') or {}).get('platform'))]:
                if part:
                    d.rectangle([*P(part['left'], part['top']), *P(part['right'], part['bottom'])], outline=col, width=2)
            x, y = P(c['x'], c['y'])
            label = e['type'] + (f" g{e['properties']['group']}" if 'group' in e.get('properties', {}) else '')
            if 'initial_state' in e and e['initial_state']:
                label += ' on'
            d.text((x + 4, y + 2), label, fill=col, font=font)
    for role, p in (level.get('starts') or {}).items():
        x, y = P(p['x'], p['y'])
        d.line([x - 8, y - 8, x + 8, y + 8], fill=ROLE[role], width=3);d.line([x - 8, y + 8, x + 8, y - 8], fill=ROLE[role], width=3)
    d.text((8, 8), f'{stem}: cached map over the web screenshot', fill=(255, 255, 255), font=font)
    OUT.mkdir(parents=True, exist_ok=True)
    img.save(OUT / f'{stem}.png')


def main():
    stems = sys.argv[1:] or [Path(f['filename']).stem for t in load(WEB / 'temples.json') for f in t['levels']]
    for stem in stems:
        render(stem)
    print(f'{len(stems)} overlays in {OUT}')


if __name__ == '__main__':
    main()
