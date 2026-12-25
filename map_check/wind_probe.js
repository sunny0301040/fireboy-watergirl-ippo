// Air stream check (ego3_check.py --live), in the running game. request.op:
//  'blows'     : whether fan request.id blows now;
//  'set'       : make fan request.id blow or not (request.blowing): its state flipped if the game's own test in
//                update(), (invertInput ? !state : state) == 1, does not already give that; returns whether it blows;
//  'place'     : put fireboy's body at (request.x, request.y) map px, at rest, angle 0;
//  'log_start' : log fireboy after every Box2D world.Step (observing only: the physics is not changed):
//                [game.time.now, game.time.elapsed, step dt, x, y, vx, vy (map px, px/s), fan blows, fireboy in the
//                fan's activeBodies]; returns whether fireboy is in the fan's activeBodies now (the fan pushes
//                before each world.Step, the bodies in its stream since the step before);
//  'log_read'  : the log, and world.Step restored.
// Fans are found through the state reader's bindings (window.__firewaterLiveReader), by level entity id.
(request) => {
  'use strict';
  const C = window.__firewaterLiveReader;
  if (!C || !Array.isArray(C.bindings)) throw new Error('The state reader has not run on this page.');
  const M = C.scale, game = Phaser.GAMES.find(Boolean);
  const isBody = x => x && typeof x === 'object' && typeof x.GetPosition === 'function' && typeof x.GetAngle === 'function';
  const raw = w => { if (!w || typeof w !== 'object') return null; for (const c of [w, w.data, w.body, w.body?.data]) if (isBody(c)) return c; return null; };
  const fireboy = () => raw(C.state?.pers1?.body || C.state?.pers1?.sprite?.body);
  const fanOf = id => { const b = C.bindings.find(x => x.entity.id === id && x.entity.type === 'wind'); if (!b || !b.object) throw new Error(`fan ${id} not found`); return b.object; };
  const blows = f => (f.options.properties.invertInput ? +!f.state : f.state) === 1;
  const inStream = (f, b) => Object.values(f.activeBodies || {}).some(d => raw(d?.body) === b);
  if (request.op === 'blows') return {blows: blows(fanOf(request.id))};
  if (request.op === 'set') {
    const f = fanOf(request.id);
    if (blows(f) !== !!request.blowing) {
      f.state = f.state ? 0 : 1;
      if (typeof f._updateState === 'function') f._updateState();
    }
    return {blows: blows(f), state: f.state};
  }
  if (request.op === 'place') {
    const b = fireboy();
    b.SetTransformXYRadians(request.x / M, request.y / M, 0);
    b.SetLinearVelocity(new box2d.b2Vec2(0, 0)); b.SetAngularVelocity(0); b.SetAwake(true);
    return {placed: [M * b.GetPosition().x, M * b.GetPosition().y]};
  }
  if (request.op === 'log_start') {
    const f = fanOf(request.id), world = game.physics.box2d.world, original = world.Step, rows = [];
    window.__windLog = {world, original, rows};
    world.Step = function (dt, ...rest) {
      const value = original.call(this, dt, ...rest);
      const b = fireboy();
      if (b) {
        const p = b.GetPosition(), v = b.GetLinearVelocity();
        rows.push([game.time.now, game.time.elapsed, dt, M * p.x, M * p.y, M * v.x, M * v.y, blows(f) ? 1 : 0, inStream(f, b) ? 1 : 0]);
      }
      return value;
    };
    return {started: true, in_stream: inStream(f, fireboy())};
  }
  if (request.op === 'log_read') {
    const log = window.__windLog;
    log.world.Step = log.original;
    delete window.__windLog;
    return {rows: log.rows};
  }
  throw new Error('unknown op');
}
