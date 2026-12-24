// For map_check/blocked_check.py, in the running game. Two entry points, chosen by request.op:
//  'inspect': the device's dynamic bodies: angle, whether awake, and every body touching each one, by owner; and the
//             device's joint (angle and limits) when it has one;
//  'remove' : take every body of request.blocker out of the simulation (disabled; where this Box2D port cannot, made
//             static far outside the map). A test device only: in play the blocker has to be moved away.
(request) => {
  'use strict';
  const s = Phaser.GAMES.find(Boolean).state.getCurrentState();
  const isBody = x => x && typeof x === 'object' && typeof x.GetPosition === 'function' && typeof x.GetAngle === 'function';
  const raw = w => { if (!w || typeof w !== 'object') return null; for (const c of [w, w.data, w.body, w.body?.data]) if (isBody(c)) return c; return null; };
  const objs = Array.from(s.objects || []);
  const find = e => objs.filter(o => o.options?.type === e.type && Math.hypot(o.options.x - e.x, o.options.y - e.y) < .05 &&
    (o.options.properties?.group ?? null) === (e.group ?? null));
  const one = e => { const m = find(e); if (m.length !== 1) throw new Error(`${e.type} ${e.id}: ${m.length} matches`); return m[0]; };
  const SKIP = new Set(['game', 'options', 'lights', 'sounds', '_defaults']);
  const own = o => {  // the bodies a runtime object owns, through its own fields and joints (as obs_probe.js finds them)
    const out = [];
    const add = b => { if (b && !out.includes(b)) out.push(b); };
    for (const k of Object.keys(o)) {
      if (SKIP.has(k)) continue;
      const v = o[k];
      if (!v || typeof v !== 'object') continue;
      add(raw(v));
      if (typeof v.GetBodyA === 'function') { add(v.GetBodyA()); add(v.GetBodyB()); }
    }
    return out;
  };
  const ground = raw(s.game?.level?.groundBody);
  const device = one(request.device);
  const dynamic = own(device).filter(b => b.GetType() === 2);
  if (request.op === 'inspect') {
    const chars = [['fireboy', raw(s.pers1?.body || s.pers1?.sprite?.body)], ['watergirl', raw(s.pers2?.body || s.pers2?.sprite?.body)]];
    const owner = other => {
      if (other === ground) return 'ground';
      const c = chars.find(([, b]) => b === other);
      if (c) return c[0];
      if (own(device).includes(other)) return 'itself';
      for (const o of objs) if (own(o).includes(other)) return `${o.options.type} @${Math.round(o.options.x)},${Math.round(o.options.y)}`;
      return 'unknown body';
    };
    const bodies = dynamic.map(b => {
      const touching = [];
      for (let ce = b.GetContactList ? b.GetContactList() : b.m_contactList, n = 0; ce && n < 50; ce = ce.next, n++)
        if (ce.contact.IsTouching()) touching.push(owner(ce.other));
      return {angle: b.GetAngle(), awake: b.IsAwake(), touching};
    });
    const j = device.joint, call = (x, f) => (x && typeof x[f] === 'function') ? x[f]() : null;
    return {bodies, joint: j ? {angle: call(j, 'GetJointAngle'), lower: call(j, 'GetLowerLimit'), upper: call(j, 'GetUpperLimit'),
                                limit_enabled: call(j, 'IsLimitEnabled')} : null};
  }
  if (request.op === 'remove') {
    const how = [];
    for (const b of own(one(request.blocker))) {
      if (typeof b.SetEnabled === 'function') { b.SetEnabled(false); how.push('SetEnabled(false)'); }
      else if (typeof b.SetActive === 'function') { b.SetActive(false); how.push('SetActive(false)'); }
      else { b.SetType(0); b.SetTransformXYRadians(-100, 100, 0); how.push('made static outside the map'); }
    }
    for (const b of dynamic) b.SetAwake(true);
    return {removed: how};
  }
  throw new Error('unknown op');
}
