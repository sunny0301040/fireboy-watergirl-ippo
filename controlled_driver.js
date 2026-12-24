(request) => {
  'use strict';
  const game = window.Phaser?.GAMES?.find(Boolean);
  if (!game) throw new Error('Phaser game not found.');
  if (window.__fwEnv) throw new Error('Environment already installed.');
  const getState = () => game.state.getCurrentState();
  if (game.state.current !== 'level' || !getState().levelStarted || game.physics.box2d.paused)
    throw new Error('Wait for the level startup animation to finish.');
  if (game.paused) throw new Error('Unpause the game before installing the environment.');
  if (typeof game.updateLogic !== 'function' || typeof game.raf?.stop !== 'function')
    throw new Error('Unsupported Phaser update API.');
  if (!window.GameConfig || GameConfig.ticking.quantumEdition)
    throw new Error('Unsupported game scheduler configuration.');
  if(!Function.prototype.toString.call(game.updateLogic).includes('executeTick'))
    throw new Error('The site update scheduler differs from the inspected version.');
  const read = eval('('+request.reader_source+')');
  const dt = request.dt ?? 1/60;
  if (!(dt > 0 && dt <= .02)) throw new Error('Use a positive dt <= 0.02 seconds.');
  const saved = {update:game.update, logic:game.updateLogic, executeTick:game.executeTick,
    visibility:game.stage.disableVisibilityChange};
  const env = {
    mode:'frozen', inside:false, dt, ticks:0, physicsFrames:0, physicsSeconds:0,
    unexpectedUpdates:0, world:null, originalWorldStep:null, lastLive:null, error:null,
    manifest:request.level, resetFromRoot:null, pausedTransitionTicks:0, errorContext:null,
  };
  function snapshot() {
    const s = read({level:env.manifest});
    delete s.metadata;
    if (s.game_state === 'level' && s.actors && !s.error &&
        ['fireboy','watergirl'].every(role=>Number.isFinite(s.actors[role]?.body?.position?.x)&&
          Number.isFinite(s.actors[role]?.body?.position?.y))) env.lastLive=s;
    return s;
  }
  function hookWorld(allowMissing=false) {
    const world=game.physics.box2d?.world;
    if (!world || typeof world.Step !== 'function') {
      if(allowMissing) return;
      throw new Error('Box2D world.Step not found.');
    }
    if (world === env.world) return;
    env.world=world;env.originalWorldStep=world.Step;
    const original=world.Step;
    world.Step=function(stepDt,...rest) {
      if (!env.inside) throw new Error('Physics advanced outside an authorized tick.');
      if (Math.abs(stepDt-dt)>1e-10) throw new Error('Unexpected Box2D dt: '+stepDt);
      const value=original.call(this,stepDt,...rest);
      env.physicsFrames++;env.physicsSeconds+=stepDt;
      return value;
    };
  }
  function tick() {
    if (env.inside) throw new Error('Recursive environment tick.');
    const transition=env.mode==='resetting'||env.mode==='ending';
    if (game.paused&&!transition) throw new Error('Game was paused during controlled stepping.');
    if(game.paused) env.pausedTransitionTicks++;
    hookWorld(transition);
    const time=game.time;
    env.inside=true;
    try {
      time.prevTime=time.now;
      time.now+=dt*1000;
      time.time+=dt*1000;
      time.elapsed=time.elapsedMS=dt*1000;
      time.physicsElapsed=dt;time.physicsElapsedMS=dt*1000;
      // Advance Phaser timers with virtual time, matching Time.update's order.
      // Native Retry pauses the game while the fade tween is queued. Phaser
      // still runs its paused branch (state.pauseUpdate/tweens), but skips
      // normal timers and physics until the native transition resumes it.
      if(!game.paused) {
        time.events.update(time.time);
        if(time._timers.length) time.updateTimers();
      }
      game.pendingStep=false;game.stepping=false;
      // The site's modified updateLogic consumes this scheduler. Exactly one
      // scheduled stage/physics update is authorized per tick.
      game.executeTick=(executor) => executor(dt);
      saved.logic.call(game,time.desiredFpsMult);
      env.ticks++;
      game.updateRender(0);
    } finally { env.inside=false; }
  }
  game.stage.disableVisibilityChange=true;
  game.updateLogic=function(...args) {
    if(env.inside) return saved.logic.apply(this,args);
    env.unexpectedUpdates++;
  };
  game.update=function() {
    if(env.mode==='resetting'||env.mode==='ending') {
      try {tick();} catch(error) {
        env.error=String(error);
        env.errorContext={mode:env.mode,game_state:game.state.current,paused:!!game.paused,
          code_paused:!!game._codePaused,physics_paused:game.physics.box2d?.paused??null,
          fading:!!game.state.fading};
        env.mode='frozen';
      }
    }
    // In frozen mode neither Game.Time nor game logic advances with wall time.
  };
  hookWorld();
  env.read=snapshot;
  env.status=()=>({mode:env.mode,ticks:env.ticks,physics_frames:env.physicsFrames,
    physics_seconds:env.physicsSeconds,dt,unexpected_updates:env.unexpectedUpdates,
    game_state:game.state.current,error:env.error,error_context:env.errorContext,
    paused:!!game.paused,code_paused:!!game._codePaused,
    physics_paused:game.physics.box2d?.paused??null,fading:!!game.state.fading,
    paused_transition_ticks:env.pausedTransitionTicks});
  env.advance=function(frames) {
    if(env.mode!=='frozen') throw new Error('Environment is not frozen.');
    if(!Number.isInteger(frames)||frames<1||frames>120) throw new Error('Invalid frame count.');
    if(game.state.current!=='level') throw new Error('Call reset before stepping.');
    if(env.error) throw new Error(env.error);
    const before=env.physicsFrames,seconds=env.physicsSeconds,ticks=env.ticks;
    const fireboyFrames = [], watergirlFrames = [];
    for(let i=0;i<frames;i++) {
      if(game.state.current!=='level'||getState().ended) break;
      const start=env.physicsFrames;
      tick();
      const state = snapshot();
      if (env.physicsFrames > start) {
        const actors = state.game_state === 'level' && !state.error ? state.actors : null;
        fireboyFrames.push(actors?.fireboy ?? null);
        watergirlFrames.push(actors?.watergirl ?? null);
      }
      if(game.state.current==='level'&&!getState().ended&&env.physicsFrames-start!==1)
        throw new Error('Expected one physics update per tick; got '+(env.physicsFrames-start));
      if(game.state.current!=='level'||getState().ended) break;
    }
    const ending=game.state.current==='level'&&!!getState().ended;
    if(ending) env.mode='ending';
    return {snapshot:snapshot(),last_live:env.lastLive,ending,fireboy_frames:fireboyFrames,watergirl_frames:watergirlFrames,
      physics_frames:env.physicsFrames-before,physics_seconds:env.physicsSeconds-seconds,
      logic_ticks:env.ticks-ticks,status:env.status()};
  };
  // act(): the same key events FirewaterEnv used to send through the browser keyboard (release all six keys,
  // press the chosen ones, advance, release all six), delivered to Phaser's keyboard handlers inside the page
  // so a step costs one round trip.
  const keyboard=game.input.keyboard;
  const KEY_CODES={ArrowLeft:37,ArrowUp:38,ArrowRight:39,a:65,d:68,w:87};
  const keyEvent=(key)=>({key,code:key.length===1?'Key'+key.toUpperCase():key,keyCode:KEY_CODES[key],which:KEY_CODES[key],
    altKey:false,ctrlKey:false,shiftKey:false,metaKey:false,repeat:false,preventDefault(){},stopPropagation(){}});
  const releaseAll=()=>{for(const key of Object.keys(KEY_CODES)) keyboard.processKeyUp(keyEvent(key));};
  env.act=function(keys,frames) {
    if(!keys.every(key=>key in KEY_CODES)) throw new Error('Unknown key.');
    const before=env.physicsFrames;
    releaseAll();
    try {
      for(const key of keys) keyboard.processKeyDown(keyEvent(key));
      return {...env.advance(frames),before_physics_frames:before};
    } finally {releaseAll();}
  };
  env.beginReset=function() {
    if(env.mode!=='frozen') throw new Error('Cannot reset an active transition.');
    const state=getState();env.resetFromRoot=state.root;env.mode='resetting';env.error=null;env.errorContext=null;
    try {
      // The failure menu's Retry calls game.level.retry(); the success menu has no Retry, so call it directly.
      if(game.state.current==='endGame'&&typeof state.menu?.retry==='function') state.menu.retry();
      else if(game.state.current==='endGame'&&typeof game.level?.retry==='function') game.level.retry();
      else if(game.state.current==='level') state.retry();
      else throw new Error('Cannot retry scene '+game.state.current);
    } catch(error) {env.mode='frozen';throw error;}
  };
  env.ready=()=>env.mode==='resetting'&&game.state.current==='level'&&getState().root!==env.resetFromRoot&&
    getState().levelStarted===true&&!!getState().pers1?.body&&!!getState().pers2?.body&&
    !game.paused&&!game.state.fading&&game.physics.box2d.paused===false;
  env.freeze=function() {
    env.mode='frozen';hookWorld();
    if(env.error) throw new Error(env.error);
    return snapshot();
  };
  env.detach=function() {
    game.update=saved.update;game.updateLogic=saved.logic;game.executeTick=saved.executeTick;
    game.stage.disableVisibilityChange=saved.visibility;
    if(env.world&&env.originalWorldStep) env.world.Step=env.originalWorldStep;
    delete window.__fwEnv;
  };
  window.__fwEnv=env;
  return {snapshot:snapshot(),status:env.status()};
}
