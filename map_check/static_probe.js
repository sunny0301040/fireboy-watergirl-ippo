// Read-only: every Box2D body in the running level, tagged by owner, with its fixtures in map px.
// For map_check/static_check.py. Owners: 'ground' (the level's ground body), 'device' (a body a mechanism object owns,
// found as map_check/obs_probe.js does), 'door', 'unowned' (anything else: pools, gems, ...). Characters are left out
// but their non-sensor fixture filters are returned, so each fixture says whether a character collides with it.
(request) => {
  'use strict';
  const s = Phaser.GAMES.find(Boolean).state.getCurrentState();
  const world = s.game.physics.box2d.world;
  const M = (window.__firewaterLiveReader && window.__firewaterLiveReader.scale) || -32;
  const isBody = x => x && typeof x === 'object' && typeof x.GetPosition === 'function' && typeof x.GetAngle === 'function' &&
    (typeof x.GetFixtureList === 'function' || 'm_fixtureList' in x);
  const raw = w => { if (!w || typeof w !== 'object') return null; for (const c of [w, w.data, w.body, w.body?.data]) if (isBody(c)) return c; return null; };
  const scalar = x => x === null || x === undefined || typeof x === 'string' || typeof x === 'number' || typeof x === 'boolean' ? (x ?? null) : String(typeof x);
  const fixtureList = b => { const out = []; for (let f = b.GetFixtureList(), n = 0; f && n < 400; f = f.GetNext(), n++) out.push(f); return out; };
  const filterOf = f => { const g = f.m_filter || {}; return [g.categoryBits ?? 1, g.maskBits ?? 0xFFFF]; };
  const ground = raw(s.game?.level?.groundBody);
  const characters = [s.pers1, s.pers2].map(p => raw(p?.body || p?.sprite?.body)).filter(Boolean);
  const filters = [];
  for (const b of characters) for (const f of fixtureList(b)) if (!f.IsSensor()) filters.push(filterOf(f));
  const SKIP = new Set(['game', 'options', 'lights', 'sounds', '_defaults']);
  function owned(o) {
    const out = new Map();
    const add = (b, path) => { if (b && b !== ground && !characters.includes(b) && !out.has(b)) out.set(b, path); };
    for (const k of Object.keys(o)) {
      if (SKIP.has(k)) continue;
      const v = o[k];
      if (!v || typeof v !== 'object') continue;
      add(raw(v), k);
      if (typeof v.GetBodyA === 'function') { add(v.GetBodyA(), k + '.A'); add(v.GetBodyB(), k + '.B'); }
    }
    for (const [b, path] of Array.from(out)) {
      for (let je = b.GetJointList ? b.GetJointList() : b.m_jointList, n = 0; je && n < 20; je = je.next, n++) add(je.other, path + '~joint');
    }
    return out;
  }
  const tags = new Map();
  if (ground) tags.set(ground, {kind: 'ground'});
  for (const o of Array.from(s.objects || [])) for (const [b, path] of owned(o))
    if (!tags.has(b)) tags.set(b, {kind: 'device', type: o.options?.type ?? null, x: o.options?.x ?? null, y: o.options?.y ?? null, path});
  for (const [name, d] of [['fire', s.door1], ['water', s.door2]]) if (d) for (const [b, path] of owned(d))
    if (!tags.has(b)) tags.set(b, {kind: 'door', role: name, path});
  const solidTo = f => !f.IsSensor() && (!filters.length || filters.some(([c, m]) => { const [cat, mask] = filterOf(f); return (cat & m) !== 0 && (c & mask) !== 0; }));
  const bodies = [];
  let b = typeof world.GetBodyList === 'function' ? world.GetBodyList() : world.m_bodyList;
  for (let n = 0; b && n < 5000; b = typeof b.GetNext === 'function' ? b.GetNext() : b.m_next, n++) {
    if (characters.includes(b)) continue;
    const p = b.GetPosition(), a = b.GetAngle(), c = Math.cos(a), sn = Math.sin(a);
    const T = q => ({x: M * (p.x + c * q.x - sn * q.y), y: M * (p.y + sn * q.x + c * q.y)});
    const fixtures = fixtureList(b).map(f => {
      const sh = f.GetShape(), type = typeof sh.GetType === 'function' ? sh.GetType() : sh.m_type;
      const [cat, mask] = filterOf(f);
      let vertices = [];
      if (type === 2 || type === 3) vertices = Array.from(sh.m_vertices || []).slice(0, sh.m_count ?? sh.m_vertexCount ?? (sh.m_vertices || []).length).map(T);
      else if (type === 1) vertices = [sh.m_vertex1, sh.m_vertex2].filter(Boolean).map(T);
      return {sensor: !!f.IsSensor(), solid: solidTo(f), shape: type, category: cat, mask, user: scalar(f.m_userData ?? (f.GetUserData && f.GetUserData())),
              vertices, center: type === 0 ? T(sh.m_p) : null, radius: type === 0 ? Math.abs(M) * sh.m_radius : null};
    });
    bodies.push({tag: tags.get(b) || {kind: 'unowned'}, type: b.GetType(), x: M * p.x, y: M * p.y, angle: a,
                 user: scalar(b.m_userData ?? (b.GetUserData && b.GetUserData())), fixtures});
  }
  return {scale: M, character_filters: filters, bodies};
}
