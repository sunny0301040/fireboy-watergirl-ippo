(request) => {
  'use strict';
  request = request || {};
  const level = request.level;
  const game = window.Phaser?.GAMES?.find(Boolean);
  const stateName = game?.state?.current ?? null;
  const state = game?.state?.getCurrentState?.();
  const finite = x => typeof x === 'number' && Number.isFinite(x) ? x : null;
  const vector = x => x ? {x: finite(x.x), y: finite(x.y)} : null;
  const valid = p => p && p.x !== null && p.y !== null;
  const flag = x => x === true || x === 1 ? true : x === false || x === 0 ? false : null;
  const scalar = x => x === null || typeof x === 'string' || typeof x === 'boolean' || finite(x) !== null;
  const call = (o, method) => {
    try { return typeof o?.[method] === 'function' ? o[method]() : null; }
    catch (_) { return null; }
  };
  // Read physical contacts only. A null sample breaks attribution in Python.
  function readLift(cache, actors, devices, frame) {
    try {
      const raw = w => w?.data ?? w;
      const binding = id => cache.bindings.find(b => b.entity.id === id).object;
      const bodies = [20,22,30].map(id => {
        const o = binding(id);
        return raw(id === 30 ? o.body : o.button.body);
      });
      if (!cache.scale || bodies.some(b => !b?.GetFixtureList())) return null;
      const signal = id => devices.find(d => d.id === id).raw_state;
      const sample = {frame,
        lower_depth:devices.find(d=>d.id===22).button.position.y-480,
        upper_depth:devices.find(d=>d.id===20).button.position.y-352,
        upper:signal(20), lower:signal(22), lift:signal(30),
        y:devices.find(d=>d.id===30).body.position.y};
      for (const [role,p] of [['fireboy',cache.state.pers1],['watergirl',cache.state.pers2]]) {
        const body = raw(p.body), actor = actors[role];
        const a = sample[role] = {...actor.body.position, vy:actor.body.velocity.y,
          alive:actor.alive === true && actor.is_dead !== true,
          upper:false, lower:false, riding:false, ground:false};
        const seen = new Set();
        for(let edge=body.GetContactList();edge;edge=edge.next) {
          if(seen.has(edge)) return null;
          seen.add(edge);
          const c = edge.contact;
          if(!c.IsTouching() || !c.IsEnabled()) continue;
          const fa=c.GetFixtureA(), fb=c.GetFixtureB();
          if(fa.IsSensor() || fb.IsSensor()) continue;
          const other=fa.GetBody()===body ? fb.GetBody() : fa.GetBody();
          if(other!==edge.other) return null;
          if(other===bodies[0]) a.upper=true;
          if(other===bodies[1]) a.lower=true;
          if(other===bodies[2] && Math.abs(a.x-1152)<=64 &&
             Math.abs(sample.y-a.y-48)<5) a.riding=true;
          if(other.GetType()===0) a.ground=true;
        }
      }
      return sample;
    } catch (_) { return null; }
  }
  const result = {
    schema_version: 'firewater.live_state.v1', captured_at: new Date().toISOString(),
    game_state: stateName, level_path: state?.levelPath ?? null,
    success: stateName === 'endGame' ? flag(state?.levelState?.success) : null,
    game_time_ms: finite(game?.time?.now),
    physics_elapsed_s: finite(game?.time?.physicsElapsed),
  };
  if (stateName !== 'level') return result;
  if (!level || state.levelPath !== level.level_path) {
    return {...result, error: 'Level differs from the supplied map; enter forest_01.'};
  }
  function rawBody(wrapper) {
    return [wrapper?.data, wrapper?.body, wrapper].find(x => x &&
      (typeof x.GetPosition === 'function') && ('m_fixtureList' in x || typeof x.GetFixtureList === 'function')) || null;
  }
  function scan(root) {
    const queue = [root], seen = new Set();
    for (let i = 0; i < queue.length && i < 6000; i++) {
      const o = queue[i];
      if (!o || typeof o !== 'object' || seen.has(o)) continue;
      seen.add(o);
      if (Array.isArray(o.children)) queue.push(...o.children);
    }
    return seen;
  }
  const nodes = scan(state.root);
  const deviceEntities = level.entities.filter(e => e.layer === 'Objects');
  let cache = window.__firewaterLiveReader;
  let fresh = !cache || cache.state !== state || cache.root !== state.root || cache.pers1 !== state.pers1;
  if (fresh) {
    const warnings = [];
    const bindings = deviceEntities.map(entity => {
      const matches = Array.from(state.objects || []).filter(o => {
        const options = o.options;
        return options?.type === entity.type &&
          Math.hypot(options.x-entity.authored_center.x, options.y-entity.authored_center.y) < .05 &&
          (options.properties?.group ?? null) === (entity.properties.group ?? null);
      });
      if (matches.length !== 1) warnings.push('Device '+entity.id+' has '+matches.length+' runtime matches.');
      return {entity, object: matches.length === 1 ? matches[0] : null};
    });
    // Infer the sign from real pixel/raw body pairs; ptmRatio alone loses the sign.
    const wrappers = [state.pers1?.body, state.pers2?.body,
      ...bindings.map(b => b.object?.body)];
    const pairs = [];
    for (const wrapper of wrappers) {
      const raw = vector(call(rawBody(wrapper), 'GetPosition')), pixel = vector(wrapper);
      if (valid(raw) && valid(pixel)) for (const axis of ['x','y']) pairs.push([raw[axis],pixel[axis]]);
    }
    const denom = pairs.reduce((sum, [x]) => sum+x*x, 0);
    const scale = denom ? pairs.reduce((sum, [x,y]) => sum+x*y, 0)/denom : null;
    const residual = scale === null ? null : Math.max(...pairs.map(([x,y]) => Math.abs(x*scale-y)));
    const scaleOK = pairs.length >= 4 && residual <= .05 && Math.abs(scale) >= 1;
    if (!scaleOK) warnings.push('Cannot calibrate Box2D to pixels; raw fallback/geometry disabled.');
    cache = window.__firewaterLiveReader = {
      state, root: state.root, pers1: state.pers1, bindings,
      session: (cache?.session || 0)+1, scale: scaleOK ? scale : null,
      calibration: {scale: scaleOK ? scale : null, components: pairs.length, maximum_error_px: residual},
      warnings,
    };
  }
  const scaled = p => valid(p) && cache.scale !== null ? {x:p.x*cache.scale,y:p.y*cache.scale} : null;
  function bodyState(wrapper) {
    if (!wrapper) return null;
    const raw = rawBody(wrapper), pixel = vector(wrapper), velocity = vector(wrapper.velocity);
    return {
      position: valid(pixel) ? pixel : scaled(vector(call(raw,'GetPosition'))),
      velocity: valid(velocity) ? velocity : scaled(vector(call(raw,'GetLinearVelocity'))),
      angle_rad: finite(call(raw,'GetAngle')),
    };
  }
  function fixtures(wrapper) {
    const raw = rawBody(wrapper);
    if (!raw || cache.scale === null) return [];
    const out = [], seen = new Set(), pos = vector(call(raw,'GetPosition'));
    const angle = finite(call(raw,'GetAngle'));
    if (!valid(pos) || angle === null) return [];
    const transform = p => valid(p) ? scaled({x:pos.x+Math.cos(angle)*p.x-Math.sin(angle)*p.y,
      y:pos.y+Math.sin(angle)*p.x+Math.cos(angle)*p.y}) : null;
    let f = call(raw,'GetFixtureList') || raw.m_fixtureList;
    while (f && !seen.has(f) && out.length < 1500) {
      seen.add(f);
      const shape = call(f,'GetShape') || f.m_shape;
      const type = finite(call(shape,'GetType')) ?? finite(shape?.m_type);
      const points = Array.from(shape?.m_vertices || []).slice(0,shape?.m_count ?? shape?.m_vertexCount ?? 0).map(vector);
      const sensorValue = call(f,'IsSensor') ?? f.m_isSensor;
      const userData = call(f,'GetUserData') ?? f.m_userData;
      out.push({index:out.length, shape_type:type, sensor:flag(sensorValue), sensor_raw:scalar(sensorValue)?sensorValue:null,
        user_data:scalar(userData)?userData:null,
        vertices_map_pixels:points.map(transform),
        circle_center_map_pixels:type===0?transform(vector(shape?.m_p)):null,
        radius_px:finite(shape?.m_radius)!==null?Math.abs(cache.scale)*shape.m_radius:null});
      f = call(f,'GetNext') || f.m_next;
    }
    return out;
  }
  function deviceBody(object) { return object?.body || object?.button?.body || object?.sprite?.body || null; }
  const devices = cache.bindings.map(({entity,object}) => ({
    id:entity.id, type:entity.type, group:entity.properties.group ?? null, bound:!!object,
    raw_state:object && scalar(object.state)?object.state:null,
    body:bodyState(deviceBody(object)),
    button:entity.type==='pusher'?bodyState(object?.button?.body):null,
    base:entity.type==='pusher'?bodyState(object?.base?.body):null,
    anchor_position:entity.authored_center,
    joint_translation_raw:finite(call(object?.joint,'GetJointTranslation')),
  }));
  const actor = p => ({alive:flag(p?.alive),is_dead:flag(p?.isDead),collected_diamonds:finite(p?.data?.diamonds),collected_silver:finite(p?.data?.silverDiamond),body:bodyState(p?.body || p?.sprite?.body)});
  const gemNodes = [...nodes].filter(o => o.key === 'CharAssets' && o.body &&
    o !== state.pers1?.sprite && o !== state.pers2?.sprite);
  const gems = level.entities.filter(e => e.type === 'diamond').map(entity => {
    const matches = gemNodes.filter(o => {
      const p = vector(o.body);
      return valid(p) && Math.hypot(p.x-entity.authored_center.x,p.y-entity.authored_center.y) < 2;
    });
    const o = matches.length === 1 ? matches[0] : null;
    return {id:entity.id,color:entity.color,position:entity.authored_center,
      present_in_active_root:matches.length===1,ambiguous:matches.length>1,
      exists:o?flag(o.exists ?? o._exists):null,visible:o?flag(o.visible):null};
  });
  const diamonds = {};
  for (const color of ['red','blue','silver']) diamonds[color] = finite(state.levelState?.diamonds?.[color]);
  const door = object => ({goal_anchor:vector(object?.pos), is_up:scalar(object?.isUp)?object.isUp:null,
    current_fraction:finite(object?.currentFrac)});
  Object.assign(result, {session_id:cache.session, actors:{fireboy:actor(state.pers1),watergirl:actor(state.pers2)},
    devices,gems,diamond_counts:diamonds,doors:{fire:door(state.door1),water:door(state.door2)},
    warnings:cache.warnings});
  if (request.assist) result.assist = readLift(cache,result.actors,devices,request.frame);
  if (fresh || request.include_metadata) {
    const methods = object => {
      const out = {};
      for (const name of ['checkState','_updateState','updateState','doRegister','registerDevice','update']) {
        if (typeof object?.[name] === 'function') out[name]=Function.prototype.toString.call(object[name]).slice(0,5000);
      }
      return out;
    };
    const pools = level.liquids.map(pool => {
      const b=pool.tile_extent;
      const matches=[...nodes].filter(o => {
        if(o.key!=='GroundAssets'||!o.body) return false;
        const p=vector(o.body);
        return valid(p)&&Math.hypot(p.x-b.x,p.y-b.y)<2;
      });
      const o=matches.length===1?matches[0]:null;
      return {id:pool.id,kind:pool.kind,matched_by:'GroundAssets body at authored pool origin inside active state.root',
        matches:matches.length,body:bodyState(o?.body),fixtures:fixtures(o?.body),
        child_frames:o?Array.from(o.children||[]).map(c=>c.frameName??null):[]};
    });
    result.metadata={calibration:cache.calibration,
      devices:cache.bindings.map(({entity,object}) => {
        const joint=object?.joint;const jointScalars={};
        for(const name of ['m_type','m_lowerTranslation','m_upperTranslation','m_lowerAngle','m_upperAngle',
          'm_motorSpeed','m_enableMotor','m_enableLimit','m_maxMotorForce','m_maxMotorTorque'])
          if(joint&&scalar(joint[name]))jointScalars[name]=joint[name];
        return {id:entity.id,type:entity.type,methods:methods(object),joint:jointScalars,
          fixtures:fixtures(deviceBody(object)),base_fixtures:fixtures(object?.base?.body)};
      }),pools,actor_fixtures:{fireboy:fixtures(state.pers1?.body),watergirl:fixtures(state.pers2?.body)},
      note:'Read-only. Raw states are not interpreted as on/off until a transition is observed. No training or fixed-step control.'};
  }
  return result;
}
