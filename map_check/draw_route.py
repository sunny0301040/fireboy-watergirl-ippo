"""Draw a level's reachable spots and found route over the web screenshot (map_check/results/reach/<level>.png).

Dots: spots each character can reach on its own with the devices as the level starts (orange Fireboy, blue
Watergirl, white both). Lines: the joint route reach.py found, one colour per character, numbered by move (L: a lever switched,
B: where a box or ball was pushed to).
"""
from __future__ import annotations
from collections import deque
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reach  # noqa: E402

COL = {'fireboy': (255, 120, 30), 'watergirl': (60, 180, 255)}


def transform(stem):
    s = reach.load(reach.WEB / 'extra' / f'{stem}.json')['screen']
    (mx, my, px, py), (mx2, my2, px2, py2) = s['sprite_points']
    k = (px2 - px) / (mx2 - mx) if abs(mx2 - mx) >= abs(my2 - my) else (py2 - py) / (my2 - my)
    ox, oy = px - k * mx, py - k * my
    return lambda x, y: (ox + k * x, oy + k * y)


def reachable(search, role):
    L = search.L
    g = search.graph(search.normalize(L.dev0(), set()), set())
    start = search.settle(g, L.starts[role])
    if start is None:return g, set()
    indptr, indices, bad, _ = g.adj[role]
    seen = {start};dq = deque([start])
    while dq:
        u = dq.popleft()
        for v in indices[indptr[u]:indptr[u + 1]]:
            if int(v) not in seen:seen.add(int(v));dq.append(int(v))
    return g, seen


def draw(stem, search, result):
    P = transform(stem)
    img = Image.open(reach.WEB / 'screens' / f'{stem}.png').convert('RGB')
    img = Image.blend(img, Image.new('RGB', img.size, (0, 0, 0)), 0.45)
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype('arial.ttf', 13)
    except OSError:
        font = ImageFont.load_default()
    sets = {}
    for role in reach.ROLES:
        g, seen = reachable(search, role);sets[role] = (g, seen)
    g = sets['fireboy'][0]
    both = sets['fireboy'][1] & sets['watergirl'][1]
    for role in reach.ROLES:
        for v in sets[role][1]:
            x, y = P(*g.xy(v));c = (255, 255, 255) if v in both else COL[role]
            d.point([(x, y + reach.FOOT * 0.7)], fill=c)
            d.rectangle([x - 1, y + reach.FOOT * 0.7 - 1, x + 1, y + reach.FOOT * 0.7], fill=c)
    for role in reach.ROLES:
        dx, dy = search.L.doors[role];x, y = P(dx, dy)
        d.rectangle([x - 14, y - 45, x + 14, y], outline=COL[role], width=2)
        sx, sy = P(*search.L.starts[role]);d.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], outline=COL[role], width=3)
    if result.get('route'):
        for n, step in enumerate(result['route'], 1):
            path = [p for p in step['path'] if isinstance(p, (list, tuple)) and len(p) == 2 and not isinstance(p[0], str)]
            pts = [P(*p) for p in path]
            if len(pts) >= 2:d.line(pts, fill=COL[step['mover']], width=2)
            for p in step['path']:
                if isinstance(p, (list, tuple)) and p and p[0] == 'lever':
                    lv = next(l for l in search.L.levers if l['id'] == p[1]);x, y = P(lv['x'], lv['y'])
                    d.text((x - 4, y - 24), 'L', fill=(255, 0, 255), font=font)
                elif isinstance(p, (list, tuple)) and p and p[0] == 'push':
                    o = next(o for o in search.L.objects if o['id'] == p[1]);x, y = P(p[2][0] + o['w'] / 2, p[2][1])
                    d.text((x - 4, y - 16), 'B', fill=(255, 255, 0), font=font)
            if pts:d.text((pts[-1][0] + 4, pts[-1][1] - 14), str(n), fill=COL[step['mover']], font=font)
    verdict = {True: 'route found', False: 'no route in the model', None: 'search incomplete'}[result['passable']]
    d.text((8, 8), f"{stem}: {verdict}. Dots: spots each character reaches alone at the start (white = both)",
           fill=(255, 255, 255), font=font)
    out = reach.OUT / f'{stem}.png';out.parent.mkdir(parents=True, exist_ok=True);img.save(out)
    return out


if __name__ == '__main__':
    for stem in sys.argv[1:]:
        extra = reach.WEB / 'extra' / f'{stem}.json'
        L = reach.Level(reach.load(reach.WEB / 'runtime' / f'{stem}.json'), reach.load(extra) if extra.exists() else None)
        S = reach.Search(L, log=lambda s: None)
        res = reach.load(reach.OUT / f'{stem}.json') if (reach.OUT / f'{stem}.json').exists() else {'passable': None}
        print(draw(stem, S, res))
