() => {
  // Build a parsed-level manifest (the subset ObservationEncoder, the live reader and FirewaterEnv use)
  // from the running level: Tiled objects, devices, doors, gems, Box2D ground and liquid fixtures.
  'use strict';
  const game = window.Phaser?.GAMES?.find(Boolean);
  const state = game?.state?.getCurrentState?.();
  if (game?.state?.current !== 'level' || !state?.levelStarted) throw new Error('Enter a level before capturing it.');
  const raw = w => [w?.data, w?.body, w].find(x => x && typeof x.GetPosition === 'function') || null;
  const pairs = [];
  for (const p of [state.pers1, state.pers2]) {
    const r = raw(p?.body), pos = r?.GetPosition();
    if (pos && Number.isFinite(p.body.x)) pairs.push([pos.x, p.body.x], [pos.y, p.body.y]);
  }
  const scale = pairs.reduce((s, [a, b]) => s + a * b, 0) / pairs.reduce((s, [a]) => s + a * a, 0);
  const residual = Math.max(...pairs.map(([a, b]) => Math.abs(a * scale - b)));
  if (!(Math.abs(scale) >= 1 && residual < .05)) throw new Error('Cannot calibrate Box2D to map pixels.');
  const round = v => Math.round(v * 100) / 100;
  function fixtures(body) {
    const out = [], pos = body.GetPosition(), angle = body.GetAngle();
    const c = Math.cos(angle), s = Math.sin(angle);
    for (let f = body.GetFixtureList(), i = 0; f; f = f.GetNext(), i++) {
      const shape = f.GetShape(), count = shape.m_count ?? shape.m_vertexCount ?? 0;
      const vertices = Array.from(shape.m_vertices || []).slice(0, count).map(p => ({
        x: round((pos.x + c * p.x - s * p.y) * scale), y: round((pos.y + s * p.x + c * p.y) * scale)}));
      const data = f.GetUserData();
      out.push({index: i, sensor: !!f.IsSensor(), user_type: data && typeof data === 'object' ? data.type ?? null : data ?? null,
        liquid_type: data && typeof data === 'object' ? data.liquidType ?? null : null, vertices_map_pixels: vertices});
    }
    return out;
  }
  const md = state.mapData;
  const map = {columns: md.width, rows: md.height, tile_width: md.tileWidth, tile_height: md.tileHeight,
    width_px: md.widthInPixels, height_px: md.heightInPixels};
  const entities = [];
  let next = 1;
  const roleOf = c => c === 'fb' ? 'fireboy' : c === 'wg' ? 'watergirl' : c;
  for (const o of md.objects.Chars || []) {
    const center = {x: o.x + 32, y: o.y - 32};
    if (o.type === 'diamond') {
      const color = {fb: 'red', wg: 'blue'}[o.properties?.char] ?? o.properties?.char ?? null;
      entities.push({id: next++, type: 'diamond', layer: 'Chars', color, role: roleOf(o.properties?.char), authored_center: center,
        properties: o.properties || {}});
    }
  }
  for (const [role, door] of [['fireboy', state.door1], ['watergirl', state.door2]]) {
    entities.push({id: next++, type: 'door', layer: 'Chars', role, goal_anchor: {x: door.pos.x, y: door.pos.y},
      authored_center: {x: door.pos.x, y: door.pos.y - 32}, properties: {}});
  }
  const starts = {};
  for (const [role, p] of [['fireboy', state.pers1], ['watergirl', state.pers2]])
    if (Number.isFinite(p?.body?.x)) starts[role] = {x: round(p.body.x), y: round(p.body.y)};
  next = Math.max(next, 100);
  for (const object of Array.from(state.objects || [])) {
    const o = object.options || {};
    const body = raw(object.body || object.button?.body || object.sprite?.body);
    const entity = {id: next++, type: o.type, layer: 'Objects', authored_center: {x: o.x, y: o.y},
      properties: o.properties || {}};
    if (body) {
      const p = body.GetPosition();
      entity.collision_reference_pose = {position: {x: round(p.x * scale), y: round(p.y * scale)}, angle_rad: body.GetAngle()};
      entity.collision_fixture_snapshot = fixtures(body).map(f => ({...f, sensor: f.sensor}));
    }
    // Starting on/off state, and the moving bodies of pulleys and swings, for the device-aware route model.
    if (typeof object.state === 'number' || typeof object.state === 'boolean') entity.initial_state = Number(object.state);
    const part = w => {
      const b = raw(w?.body || w);
      if (!b) return null;
      const vs = fixtures(b).flatMap(f => f.vertices_map_pixels), p = b.GetPosition();
      return {x: round(p.x * scale), y: round(p.y * scale), left: Math.min(...vs.map(v => v.x)), right: Math.max(...vs.map(v => v.x)),
        top: Math.min(...vs.map(v => v.y)), bottom: Math.max(...vs.map(v => v.y))};
    };
    const anchor = a => a ? {x: round(a.x * scale), y: round(a.y * scale)} : null;
    if (o.type === 'pulley' && object.joint) {
      entity.pulley = {anchors: [anchor(object.joint.m_groundAnchorA), anchor(object.joint.m_groundAnchorB)],
        rope_px: round(Math.abs((object.joint.m_lengthA + object.joint.m_lengthB) * scale)),
        platforms: [part(object.platform1), part(object.platform2)]};
    }
    if (o.type === 'hanging') entity.hanging = {platform: part(object.platform)};
    entities.push(entity);
  }
  const liquids = [], ground = [];
  const groundBody = raw(state.groundBody);
  const kinds = {5: 'water', 6: 'fire', 7: 'green'};
  for (let b = game.physics.box2d.world.GetBodyList(); b; b = b.GetNext()) {
    if (b === groundBody) {
      for (const f of fixtures(b)) if (!f.sensor && f.vertices_map_pixels.length) ground.push({fixture_index: f.index, vertices: f.vertices_map_pixels});
      continue;
    }
    const list = fixtures(b);
    const liquid = list.find(f => f.liquid_type !== null);
    if (!liquid) continue;
    const xs = list.flatMap(f => f.vertices_map_pixels.map(p => p.x)), ys = list.flatMap(f => f.vertices_map_pixels.map(p => p.y));
    const top = Math.min(...ys);
    liquids.push({id: 'liquid_' + (liquids.length + 1), kind: kinds[liquid.liquid_type] ?? String(liquid.liquid_type),
      ground_type: liquid.liquid_type,
      tile_extent: {x: Math.min(...xs), y: top, width: Math.max(...xs) - Math.min(...xs), height: Math.max(...ys) - top},
      collision_fixtures_map_pixels: list});
  }
  return {schema_version: 'firewater.parsed_level.runtime.v1', level_path: state.levelPath,
    source_capture: new Date().toISOString(), map, entities, liquids, starts,
    physics: {engine: 'Box2D', raw_box2d_to_map_scale: scale, ground_polygons_map_pixels: ground}};
}
