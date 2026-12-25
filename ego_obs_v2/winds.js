// ego_obs_v2: every fan's air stream, read once per level (the streams never move), and the characters' weights.
// Read-only. Run with page.evaluate after controlled_driver.js has installed the reader (ego_obs_v2.env.LiveEgoEnv
// does it in load_level): it uses the reader's bindings of level entities to runtime objects and its pixel scale.
//
// The game's fan (its update()): while it blows ((invertInput ? !state : state) == 1) every character whose body
// touches the fan's windSensor fixture (an oriented box from 0.5 m to 0.5 + length m along the fan's direction,
// windWidth wide) is in its activeBodies and gets the force
//   direction * (1.2 + 0.2 sin(game.time.now / 1000)) * 100 * (1 - |character - fan body| / length)   (N, metres)
// with its velocity damped by 0.975 a 60 Hz frame and capped at 15 m/s.
// Returns {winds: [{id, position: {x, y}, angle_rad, rotation_rad, length_m, invert, stream: [{x, y}, ...]}],
//          weights: {fireboy, watergirl} (N: body mass * |world gravity|), gravity}, or {error}.
// stream is the windSensor polygon in map px; rotation_rad is the fan's options.rotation, which turns the force.
() => {
  'use strict';
  const C = window.__firewaterLiveReader;
  if (!C || !Array.isArray(C.bindings)) return {error: 'The state reader has not run on this page.'};
  if (C.scale === null || C.scale === undefined) return {error: 'The state reader could not calibrate Box2D to pixels.'};
  const M = C.scale;
  const isBody = x => x && typeof x === 'object' && typeof x.GetPosition === 'function' && typeof x.GetAngle === 'function';
  const raw = w => {
    if (!w || typeof w !== 'object') return null;
    for (const c of [w, w.data, w.body, w.body?.data]) if (isBody(c)) return c;
    return null;
  };
  const state = C.state;
  const characters = {fireboy: raw(state?.pers1?.body || state?.pers1?.sprite?.body),
                      watergirl: raw(state?.pers2?.body || state?.pers2?.sprite?.body)};
  if (!characters.fireboy || !characters.watergirl) return {error: 'The characters\' bodies were not found.'};
  const world = typeof characters.fireboy.GetWorld === 'function' ? characters.fireboy.GetWorld() : characters.fireboy.m_world;
  const g = world && typeof world.GetGravity === 'function' ? world.GetGravity() : null;
  if (!g) return {error: 'The Box2D world gravity was not found.'};
  const gravity = Math.hypot(g.x, g.y);
  const weights = {};
  for (const [role, b] of Object.entries(characters)) weights[role] = b.GetMass() * gravity;
  const winds = [];
  for (const {entity, object} of C.bindings) {
    if (entity.type !== 'wind' || !object) continue;
    const body = raw(object.body), sensor = object.windSensor;
    if (!body || !sensor) return {error: `Fan ${entity.id} has no body or air stream.`};
    const p = body.GetPosition(), a = body.GetAngle(), c = Math.cos(a), s = Math.sin(a);
    const T = q => ({x: M * (p.x + c * q.x - s * q.y), y: M * (p.y + s * q.x + c * q.y)});
    const sh = sensor.GetShape();
    const stream = Array.from(sh.m_vertices || []).slice(0, sh.m_count ?? sh.m_vertexCount ?? 0).map(T);
    const props = object.options?.properties || {};
    winds.push({id: entity.id, position: {x: M * p.x, y: M * p.y}, angle_rad: a, rotation_rad: object.options?.rotation || 0,
                length_m: props.length, invert: !!props.invertInput, stream});
  }
  return {winds, weights, gravity};
}
