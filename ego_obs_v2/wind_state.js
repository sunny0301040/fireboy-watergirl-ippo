// ego_obs_v2: each fan's live state, on every read. Read-only.
//
// Called on the result of firewater_state_reader.js (and live_parts.js). For each fan (device type 'wind') it adds
//   d.wind = {blowing, inside: {fireboy, watergirl}}
// blowing is the game's own test in the fan's update(): (invertInput ? !state : state) == 1; inside says whether the
// character's body is in the fan's activeBodies, the bodies its air stream pushes (the game adds and removes them as
// they touch its windSensor fixture). The game time the force's strength follows is the reader's game_time_ms.
// Every other field is left as it is.
(result) => {
  'use strict';
  if (!result || result.game_state !== 'level' || result.error || !Array.isArray(result.devices)) return result;
  const C = window.__firewaterLiveReader;
  if (!C || !Array.isArray(C.bindings)) return result;
  const isBody = x => x && typeof x === 'object' && typeof x.GetPosition === 'function' && typeof x.GetAngle === 'function';
  const raw = w => {
    if (!w || typeof w !== 'object') return null;
    for (const c of [w, w.data, w.body, w.body?.data]) if (isBody(c)) return c;
    return null;
  };
  let W = window.__egoObsV2Winds;
  if (!W || W.reader !== C || W.session !== C.session) {
    const fans = new Map();
    for (const {entity, object} of C.bindings) if (entity.type === 'wind' && object) fans.set(entity.id, object);
    W = window.__egoObsV2Winds = {reader: C, session: C.session, fans};
  }
  if (!W.fans.size) return result;
  const state = C.state;
  const characters = {fireboy: raw(state?.pers1?.body || state?.pers1?.sprite?.body),
                      watergirl: raw(state?.pers2?.body || state?.pers2?.sprite?.body)};
  for (const d of result.devices) {
    const fan = W.fans.get(d.id);
    if (!fan) continue;
    const props = fan.options?.properties || {};
    const active = Object.values(fan.activeBodies || {}).map(x => raw(x?.body));
    const inside = {};
    for (const [role, b] of Object.entries(characters)) inside[role] = !!b && active.includes(b);
    d.wind = {blowing: (props.invertInput ? +!fan.state : fan.state) === 1, inside};
  }
  return result;
}
