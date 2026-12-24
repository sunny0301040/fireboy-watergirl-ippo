// ego_obs_v2: live Box2D parts for the devices the ego observation could not see (pulley, hanging, seesaw/roman,
// ball, window, and any platform/box without a captured fixture snapshot). Read-only.
//
// Called on the result of firewater_state_reader.js (unchanged), with the ids to extend. For each such device it adds
// d.live_parts: one entry per Box2D body the runtime object owns (found through its own fields, its joints and the
// bodies' joint lists, as map_check/obs_probe.js does), keeping only bodies with a fixture a character collides with:
//   {path, body_type (0 static, 1 kinematic, 2 dynamic), position, velocity (map px, px/s), angle_rad,
//    angular_velocity, solids: [{vertices: [{x, y}, ...]} | {center: {x, y}, radius}]}
// "Collides with a character" uses the characters' own non-sensor fixture filters (category/mask), so a hanging
// platform's anchor (category 0) is left out and a window (category 1) is kept. Bodies are found once per reader
// session (a reset starts a new one); poses are read every call. d.body and every other field are left as they are.
(result, ids) => {
  'use strict';
  if (!result || result.game_state !== 'level' || result.error || !Array.isArray(result.devices)) return result;
  const wanted = new Set(ids || []);
  if (!wanted.size) return result;
  const C = window.__firewaterLiveReader;
  if (!C || C.scale === null) return result;
  const M = C.scale;  // map px per Box2D metre, sign included (calibrated by the reader)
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
  let V = window.__egoObsV2Parts;
  if (!V || V.reader !== C || V.session !== C.session) {
    const state = C.state;
    const ground = raw(state?.game?.level?.groundBody);
    const characters = [state?.pers1, state?.pers2].map(p => raw(p?.body || p?.sprite?.body)).filter(Boolean);
    const filters = [];
    for (const b of characters) for (const f of fixtureList(b)) if (!f.IsSensor()) filters.push(filterOf(f));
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
      // a joint kept only in a constructor's local variable is still on its bodies' joint lists
      for (const [b, path] of Array.from(out)) {
        for (let je = b.GetJointList ? b.GetJointList() : b.m_jointList, n = 0; je && n < 20; je = je.next, n++) add(je.other, path + '~joint');
      }
      return out;
    };
    const solid = f => {
      if (f.IsSensor()) return false;
      if (!filters.length) return true;
      const [cat, mask] = filterOf(f);
      return filters.some(([c, m]) => (cat & m) !== 0 && (c & mask) !== 0);
    };
    const parts = new Map();
    for (const {entity, object} of C.bindings) {
      if (!wanted.has(entity.id) || !object) continue;
      parts.set(entity.id, Array.from(bodies(object)).filter(([b]) => fixtureList(b).some(solid)).map(([body, path]) => ({body, path})));
    }
    V = window.__egoObsV2Parts = {reader: C, session: C.session, parts, solid};
  }
  const part = (b, path) => {
    const p = b.GetPosition(), a = b.GetAngle(), v = b.GetLinearVelocity(), c = Math.cos(a), s = Math.sin(a);
    const T = q => ({x: M * (p.x + c * q.x - s * q.y), y: M * (p.y + s * q.x + c * q.y)});
    const solids = [];
    for (const f of fixtureList(b)) {
      if (!V.solid(f)) continue;
      const sh = f.GetShape(), type = typeof sh.GetType === 'function' ? sh.GetType() : sh.m_type;
      if (type === 0) solids.push({center: T(sh.m_p), radius: Math.abs(M) * sh.m_radius});
      else {
        const vertices = Array.from(sh.m_vertices || []).slice(0, sh.m_count ?? sh.m_vertexCount ?? 0).map(T);
        if (vertices.length >= 2) solids.push({vertices});
      }
    }
    return {path, body_type: b.GetType(), position: {x: M * p.x, y: M * p.y}, velocity: {x: M * v.x, y: M * v.y},
      angle_rad: a, angular_velocity: b.GetAngularVelocity(), solids};
  };
  for (const d of result.devices) {
    if (!wanted.has(d.id)) continue;
    const list = V.parts.get(d.id);
    d.live_parts = list ? list.map(({body, path}) => part(body, path)) : null;
  }
  return result;
}
