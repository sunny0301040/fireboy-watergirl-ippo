"""Point-mass model of one character's motion, with the game's own constants, on a 2 px raster of the real geometry.

Constants read from the game's character class (forest temple, original web version) and checked frame by frame
against the game (validate_motion.py):
  gravity 31.25 m/s^2 = 1000 px/s^2 (32 px per metre), mass 0.9548 kg; a jump sets the velocity to (vx, 15.5 m/s),
  scaled down to 15.5 m/s when longer (so a running jump rises 95 px and a standing one 123 px); top running speed
  8.5 m/s; in the air a held direction pushes with 30 N (about 1000 px/s^2) up to about 280 px/s, and with no key held
  a 7*(-vx) N brake slows the body by 12% a frame. Fans push along their axis with (1.2 +- 0.2) * 100 N *
  (1 - distance / length), damp the velocity by 0.975 a frame and cap it at 15 m/s.

The body (a head circle, a trapezoid and a feet circle) is approximated by four boxes around its centre; standing on a
floor puts the centre 35.4 px above it.
"""
from __future__ import annotations
import math

import numpy as np
from PIL import Image, ImageDraw

R = 2                       # raster cell, map px
DT = 1 / 60
G = 1000.0                  # px/s^2
MASS = 0.9548
PX = 32.0                   # px per metre
VMAX = 8.5 * PX             # 272 px/s on the ground
AIR_VMAX = 280.0            # in the air the push overshoots 272 by up to one frame's 16.7 px/s (measured 273-286)
JUMP = 15.5 * PX            # 496 px/s
AIR_ACC = 30 / MASS * PX    # 1005 px/s^2
BRAKE = 7 / MASS            # 1/s
FOOT = 35.4                 # centre to sole, px
# body boxes (x0, x1, y0, y1) relative to the centre, map px (y down)
BODY = ((-14, 14, -21.5, 6), (-10, 10, 6, 20), (-7, 7, 20, 29), (-5, 5, 29, FOOT))
WIND_FORCE = 1.2 * 100 / MASS * PX   # px/s^2 at the fan, falling to 0 at its length
WIND_DAMP = 0.975
WIND_CAP = 15 * PX
LANDED, AIRBORNE, OUTSIDE = 1, 3, 4


def rasterize(polygons, width, height):
    """Boolean raster (rows, cols) of filled polygons given in map px."""
    img = Image.new('1', (int(math.ceil(width / R)), int(math.ceil(height / R))), 0)
    d = ImageDraw.Draw(img)
    for poly in polygons:
        if len(poly) >= 3:
            d.polygon([(x / R, y / R) for x, y in poly], fill=1)
    return np.array(img, dtype=bool)


class Field:
    """Summed-area table of a raster for O(1) box queries, vectorised over many boxes."""

    def __init__(self, mask, outside_solid=True):
        self.mask = mask
        self.rows, self.cols = mask.shape
        self.outside_solid = outside_solid
        s = np.zeros((self.rows + 1, self.cols + 1), np.int32)
        s[1:, 1:] = mask.astype(np.int32).cumsum(0).cumsum(1)
        self.sat = s

    def box(self, x0, x1, y0, y1):
        """True where the map-px box [x0,x1) x [y0,y1) touches a set cell."""
        c0 = np.floor(x0 / R).astype(np.int64);c1 = np.ceil(x1 / R).astype(np.int64)
        r0 = np.floor(y0 / R).astype(np.int64);r1 = np.ceil(y1 / R).astype(np.int64)
        outside = (c0 < 0) | (r0 < 0) | (c1 > self.cols) | (r1 > self.rows)
        c0 = np.clip(c0, 0, self.cols);c1 = np.clip(c1, 0, self.cols);r0 = np.clip(r0, 0, self.rows);r1 = np.clip(r1, 0, self.rows)
        s = self.sat
        n = s[r1, c1] - s[r0, c1] - s[r1, c0] + s[r0, c0]
        return (n > 0) | (outside & self.outside_solid)

    def body(self, x, y, shrink=0.0):
        hit = np.zeros(np.shape(x), bool)
        for bx0, bx1, by0, by1 in BODY:
            hit |= self.box(x + bx0 + shrink, x + bx1 - shrink, y + by0 + shrink, y + by1 - shrink)
        return hit


class Wind:
    """A fan's air stream: the captured sensor box, pushing along `direction` (unit vector, map px, y down)."""

    def __init__(self, vertices, base, direction, length_px):
        self.vertices = vertices
        self.base = np.array(base, float);self.dir = np.array(direction, float) / np.hypot(*direction)
        self.length = length_px
        self.side = np.array([-self.dir[1], self.dir[0]])
        rel = np.array(vertices, float) - self.base
        along = rel @ self.dir;across = rel @ self.side
        self.a0, self.a1 = along.min(), along.max();self.s0, self.s1 = across.min(), across.max()
        xs = [v[0] for v in vertices];ys = [v[1] for v in vertices]
        self.bbox = (min(xs), max(xs), min(ys), max(ys))
        self.upward = self.dir[1] < -0.7

    def inside(self, x, y, margin=12.0):
        """Whether a body centred at (x, y) touches the stream (the body reaches about `margin` px past its centre)."""
        rx, ry = x - self.base[0], y - self.base[1]
        a = rx * self.dir[0] + ry * self.dir[1];s = rx * self.side[0] + ry * self.side[1]
        return (a >= self.a0 - margin) & (a <= self.a1 + margin) & (s >= self.s0 - margin) & (s <= self.s1 + margin), a


SHRINK = 1.0  # px taken off the body boxes against the solid raster, which the polygon fill widens by about 1-2 px


def simulate(solid, hazards, winds, x, y, vx, vy, d1, d2, t_switch, frames=200, height=None):
    """Advance many trajectories at once.

    solid: Field; hazards: list of Fields (liquid kinds; touching one does not stop the body, it only sets that kind's
    bit in `touched`); winds: active Wind list; arrays x, y, vx, vy (start state, px and px/s, y down); d1/d2 in
    {-1,0,1}: direction held before/after t_switch seconds. Returns (status, x, y, t, touched): status LANDED (x, y =
    standing centre), AIRBORNE after `frames` (e.g. held up by a fan) or OUTSIDE the map.
    """
    x = np.array(x, float).ravel();y = np.array(y, float).ravel()
    vx = np.broadcast_to(np.asarray(vx, float), x.shape).copy();vy = np.broadcast_to(np.asarray(vy, float), x.shape).copy()
    d1 = np.broadcast_to(np.asarray(d1), x.shape);d2 = np.broadcast_to(np.asarray(d2), x.shape)
    ts = np.broadcast_to(np.asarray(t_switch, float), x.shape)
    n = x.size;status = np.zeros(n, np.int8);tend = np.zeros(n);touched = np.zeros(n, np.int8);atouch = np.zeros(n, np.int8)
    idx = np.arange(n)
    ax_, ay_, avx, avy = x.copy(), y.copy(), vx, vy
    a1, a2, ats = d1.copy(), d2.copy(), ts.copy()
    t = 0.0
    for _ in range(frames):
        if idx.size == 0:break
        t += DT
        d = np.where(t < ats, a1, a2)
        ax = np.where((d > 0) & (avx < AIR_VMAX), AIR_ACC, np.where((d < 0) & (avx > -AIR_VMAX), -AIR_ACC, 0.0))
        ax = np.where(d == 0, -BRAKE * avx, ax)
        avx = avx + ax * DT
        avx = np.where(d != 0, np.clip(avx, -AIR_VMAX, AIR_VMAX), avx)
        for w in winds:
            inside, along = w.inside(ax_, ay_)
            if inside.any():
                k = WIND_FORCE * np.clip(1 - along / w.length, 0, 1)
                avx = np.where(inside, (avx + w.dir[0] * k * DT) * WIND_DAMP, avx)
                avy = np.where(inside, (avy + w.dir[1] * k * DT) * WIND_DAMP, avy)
                sp = np.hypot(avx, avy);scale = np.where(inside & (sp > WIND_CAP), WIND_CAP / np.maximum(sp, 1e-9), 1.0)
                avx = avx * scale;avy = avy * scale
        avy = avy + G * DT
        sub = int(min(8, max(1, math.ceil(float(np.max(np.maximum(np.abs(avx), np.abs(avy)))) * DT / 3))))
        st = np.zeros(idx.size, np.int8)
        for _ in range(sub):
            live = st == 0
            nx = ax_ + avx * DT / sub
            hit = solid.body(nx, ay_, SHRINK) & live
            avx = np.where(hit, 0.0, avx);ax_ = np.where(live & ~hit, nx, ax_)
            ny = ay_ + avy * DT / sub
            hit = solid.body(ax_, ny, SHRINK) & live
            st[hit & (avy > 0)] = LANDED
            avy = np.where(hit, 0.0, avy);ay_ = np.where(live & ~hit, ny, ay_)
            for k, hz in enumerate(hazards):
                atouch |= hz.body(ax_, ay_, 1.0).astype(np.int8) << k
        if height is not None:
            st[(st == 0) & (ay_ > height + 40)] = OUTSIDE
        done = st != 0
        if done.any():
            j = idx[done];status[j] = st[done];x[j] = ax_[done];y[j] = ay_[done];tend[j] = t;touched[j] = atouch[done]
            keep = ~done
            idx, ax_, ay_, avx, avy, a1, a2, ats, atouch = idx[keep], ax_[keep], ay_[keep], avx[keep], avy[keep], a1[keep], a2[keep], ats[keep], atouch[keep]
    status[idx] = AIRBORNE;x[idx] = ax_;y[idx] = ay_;tend[idx] = t;touched[idx] = atouch
    return status, x, y, tend, touched


def jump_velocity(vx):
    """Take-off velocity (vx, vy) for a jump at horizontal speed vx (the game scales it down to 15.5 m/s)."""
    vx = np.asarray(vx, float);vy = np.full_like(vx, -JUMP)
    norm = np.hypot(vx, vy);scale = np.where(norm > JUMP, JUMP / norm, 1.0)
    return vx * scale, vy * scale
