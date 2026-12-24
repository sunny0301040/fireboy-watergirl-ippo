// Read-only ground truth for map_check/observation_check.py, plus test pokes. Two entry points, chosen by request.op:
//  'truth': for every device entity, every Box2D body its runtime object owns (found through its own fields and joints),
//           with type (0 static, 1 kinematic, 2 dynamic), pose and fixtures in map px.
//  'poke' : change one device in the running game, the way play would: switch a group, flip a lever arm,
//           put a character on a button, or give a loose body (box, ball, seesaw bar, pulley or hanging platform) a push.
(request) => {
  'use strict';
  const s = Phaser.GAMES.find(Boolean).state.getCurrentState();
  const M = -32;  // map px per Box2D metre (sign included), as calibrated by firewater_state_reader.js
  const isBody = x => x && typeof x === 'object' && typeof x.GetPosition === 'function' && typeof x.GetAngle === 'function' &&
    (typeof x.GetFixtureList === 'function' || 'm_fixtureList' in x);
  const raw = w => { if (!w || typeof w !== 'object') return null; for (const c of [w, w.data, w.body, w.body?.data]) if (isBody(c)) return c; return null; };
  const ground = raw(s.game?.level?.groundBody);
  const objs = Array.from(s.objects || []);
  const find = e => objs.filter(o => o.options?.type === e.type && Math.hypot(o.options.x - e.x, o.options.y - e.y) < .05 &&
    (o.options.properties?.group ?? null) === (e.group ?? null));
  const SKIP = new Set(['game', 'options', 'lights', 'sounds', '_defaults']);
  function bodies(o) {
    const out = new Map();
    const add = (b, path) => { if (b && b !== ground && !out.has(b)) out.set(b, path); };
    for (const k of Object.keys(o)) {
      if (SKIP.has(k)) continue;
      const v = o[k];
      if (!v || typeof v !== 'object') continue;
      add(raw(v), k);
      if (typeof v.GetBodyA === 'function') { add(v.GetBodyA(), k + '.A'); add(v.GetBodyB(), k + '.B'); }
    }
    // a joint created in the constructor but kept only in a local variable is still on the bodies' joint lists
    for (const [b, path] of Array.from(out)) {
      for (let je = b.GetJointList ? b.GetJointList() : b.m_jointList, n = 0; je && n < 20; je = je.next, n++) add(je.other, path + '~joint');
    }
    return out;
  }
  function info(b, path) {
    const p = b.GetPosition(), a = b.GetAngle();
    const T = q => ({x: M * (p.x + Math.cos(a) * q.x - Math.sin(a) * q.y), y: M * (p.y + Math.sin(a) * q.x + Math.cos(a) * q.y)});
    const fixtures = [];
    for (let f = b.GetFixtureList(), n = 0; f && n < 60; f = f.GetNext(), n++) {
      const sh = f.GetShape(), type = typeof sh.GetType === 'function' ? sh.GetType() : sh.m_type;
      const filter = f.m_filter || {};
      fixtures.push({sensor: !!f.IsSensor(), shape: type, category: filter.categoryBits ?? null, mask: filter.maskBits ?? null,
        vertices: Array.from(sh.m_vertices || []).slice(0, sh.m_count ?? sh.m_vertexCount ?? 0).map(T),
        center: type === 0 ? T(sh.m_p) : null, radius: type === 0 ? Math.abs(M) * sh.m_radius : null});
    }
    const v = b.GetLinearVelocity();
    return {path, type: b.GetType(), x: M * p.x, y: M * p.y, angle: a, vx: M * v.x, vy: M * v.y, w: b.GetAngularVelocity(), fixtures};
  }
  const one = e => { const m = find(e); return m.length === 1 ? m[0] : null; };
  // this Box2D port names the pose setters differently from the C++ API
  const setPose = (b, x, y, angle) => b.SetTransformXYRadians(x, y, angle);
  if (request.op === 'truth') {
    return request.entities.map(e => {
      const m = find(e);
      if (m.length !== 1) return {id: e.id, matches: m.length};
      const o = m[0];
      return {id: e.id, matches: 1, state: typeof o.state === 'number' ? o.state : null,
        bodies: Array.from(bodies(o)).map(([b, path]) => info(b, path))};
    });
  }
  const t = request.poke, o = t.entity ? one(t.entity) : null;
  if (t.kind === 'group') {
    const out = [];
    for (const d of objs) if ((d.options?.properties?.group ?? null) === t.group && !d.signal && typeof d._updateState === 'function') {
      d.state = d.state ? 0 : 1; d._updateState(); out.push(d.options.type);
    }
    return {switched: out};
  }
  if (!o) return {error: 'device not found'};
  const own = Array.from(bodies(o).keys());
  if (t.kind === 'lever') {
    const moved = own.filter(b => b.GetType() === 2);
    for (const b of moved) { const p = b.GetPosition(); setPose(b, p.x, p.y, -b.GetAngle()); b.SetAwake(true); }
    return {flipped: moved.length};
  }
  if (t.kind === 'press') {
    const who = t.role === 'watergirl' ? s.pers2 : s.pers1, body = raw(who?.body || who?.sprite?.body);
    const box2d = window.box2d;
    setPose(body, t.x / M, t.y / M, 0); body.SetLinearVelocity(new box2d.b2Vec2(0, 0)); body.SetAwake(true);
    return {placed: [t.x, t.y]};
  }
  if (t.kind === 'kick') {
    // t.each: one {vx, vy (map px/s), w (rad/s)} per dynamic body, in the order 'truth' lists them; else t itself for all
    const box2d = window.box2d, moved = own.filter(b => b.GetType() === 2);
    moved.forEach((b, i) => {
      const k = t.each ? t.each[i] : t;
      if (!k) return;
      b.SetAwake(true);
      if (k.w) b.SetAngularVelocity(k.w);
      if (k.vx || k.vy) b.SetLinearVelocity(new box2d.b2Vec2((k.vx || 0) / M, (k.vy || 0) / M));
    });
    return {kicked: moved.length};
  }
  return {error: 'unknown poke'};
}
