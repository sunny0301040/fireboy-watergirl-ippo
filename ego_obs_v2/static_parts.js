// ego_obs_v2: the static solid bodies of every device (fan bodies, seesaw bases, window frames), read once per level.
// Read-only. Run with page.evaluate after controlled_driver.js has installed the reader (ego_obs_v2.env.LiveEgoEnv
// does it in load_level): it uses the reader's own bindings of level entities to runtime objects and its pixel
// scale (window.__firewaterLiveReader).
//
// Bodies are found as live_parts.js finds them (the object's own fields, its joints and the bodies' joint lists; the
// ground body and the characters left out). Kept: static bodies (Box2D type 0) with a fixture a character collides
// with, judged by the characters' own non-sensor fixture filters. These never move, so their fixtures in map px are
// final. Returns [{id, type, path, solids: [{vertices: [{x, y}, ...]} | {center: {x, y}, radius}]}], or {error}.
() => {
  'use strict';
  const C = window.__firewaterLiveReader;
  if (!C || !Array.isArray(C.bindings)) return {error: 'The state reader has not run on this page.'};
  if (C.scale === null || C.scale === undefined) return {error: 'The state reader could not calibrate Box2D to pixels.'};
  const M = C.scale;
  const isBody = x => x && typeof x === 'object' && typeof x.GetPosition === 'function' && typeof x.GetAngle === 'function' &&
    (typeof x.GetFixtureList === 'function' || 'm_fixtureList' in x);
  const raw = w => {
    if (!w || typeof w !== 'object') return null;
    for (const c of [w, w.data, w.body, w.body?.data]) if (isBody(c)) return c;
    return null;
  };
  const fixtureList = b => { const out = []; for (let f = b.GetFixtureList(), n = 0; f && n < 60; f = f.GetNext(), n++) out.push(f); return out; };
  const filterOf = f => { const g = f.m_filter || (typeof f.GetFilterData === 'function' ? f.GetFilterData() : {}) || {};
    return [g.categoryBits ?? 1, g.maskBits ?? 0xFFFF]; };
  const state = C.state;
  const ground = raw(state?.game?.level?.groundBody);
  const characters = [state?.pers1, state?.pers2].map(p => raw(p?.body || p?.sprite?.body)).filter(Boolean);
  if (characters.length !== 2) return {error: 'The characters\' bodies were not found.'};
  const filters = [];
  for (const b of characters) for (const f of fixtureList(b)) if (!f.IsSensor()) filters.push(filterOf(f));
  const solid = f => {
    if (f.IsSensor()) return false;
    if (!filters.length) return true;
    const [cat, mask] = filterOf(f);
    return filters.some(([c, m]) => (cat & m) !== 0 && (c & mask) !== 0);
  };
  const SKIP = new Set(['game', 'options', 'lights', 'sounds', '_defaults']);
  const skip = new Set([ground, ...characters].filter(Boolean));
  const bodies = o => {
    const out = new Map();
    const add = (b, path) => { if (b && !skip.has(b) && !out.has(b)) out.set(b, path); };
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
  };
  const solids = b => {
    const p = b.GetPosition(), a = b.GetAngle(), c = Math.cos(a), s = Math.sin(a);
    const T = q => ({x: M * (p.x + c * q.x - s * q.y), y: M * (p.y + s * q.x + c * q.y)});
    const out = [];
    for (const f of fixtureList(b)) {
      if (!solid(f)) continue;
      const sh = f.GetShape(), type = typeof sh.GetType === 'function' ? sh.GetType() : sh.m_type;
      if (type === 0) out.push({center: T(sh.m_p), radius: Math.abs(M) * sh.m_radius});
      else {
        const vertices = Array.from(sh.m_vertices || []).slice(0, sh.m_count ?? sh.m_vertexCount ?? 0).map(T);
        if (vertices.length >= 3) out.push({vertices});
      }
    }
    return out;
  };
  const result = [];
  for (const {entity, object} of C.bindings) {
    if (!object) continue;
    for (const [body, path] of bodies(object)) {
      if (body.GetType() !== 0) continue;
      const list = solids(body);
      if (list.length) result.push({id: entity.id, type: entity.type, path, solids: list});
    }
  }
  return result;
}
