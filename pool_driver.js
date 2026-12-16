// Fast, headless transport for the existing fixed-step driver. Keep the native
// scene, physics, per-frame state reader, and Retry path. No game-state writes.
() => {
  const game = Phaser.GAMES.find(Boolean), driver = window.__fwEnv;
  const keys = [[37, 39, 38], [65, 68, 87]];
  const actions = [[], [0], [1], [2], [0, 2], [1, 2]];
  const roles = ['fireboy', 'watergirl'];
  game.updateRender = () => {};
  function key(type, keyCode) {
    window.dispatchEvent(new KeyboardEvent(type, {keyCode, which:keyCode, bubbles:true}));
  }
  function release() {
    for (const group of keys) for (const k of group) key('keyup', k);
  }
  // Pump the existing virtual clock. Give asynchronous scene loads time to finish.
  async function transition(ready) {
    const start = performance.now(), frames = driver.physicsFrames;
    while (!ready()) {
      for (let i = 0; i < 160 && !ready(); ++i) {
        game.update();
        if (driver.error) throw new Error(driver.error);
      }
      if (performance.now() - start > 15000) throw new Error('Transition timeout');
      if (!ready()) await new Promise(resolve => setTimeout(resolve, 4));
    }
    if (driver.mode === 'ending' && driver.physicsFrames !== frames)
      throw new Error('Extra physics during terminal animation');
    return driver.freeze();
  }
  function actors(state) {
    if (state.error || state.game_state !== 'level') throw new Error('Invalid live snapshot');
    return roles.map(role => state.actors[role]);
  }
  window.poolReset = async () => {
    release();
    driver.beginReset();
    const state = await transition(driver.ready);
    if (state.gems.some(g => !g.present_in_active_root || g.exists === false))
      throw new Error('Missing gems at reset');
    return actors(state);
  };
  window.poolStep = async joint => {
    let step;
    try {
      joint.forEach((action, i) => {
        for (const k of actions[action]) key('keydown', keys[i][k]);
      });
      step = driver.advance(8);
    } finally {
      release();
    }
    const ended = step.ending || step.snapshot.game_state === 'endGame';
    if (step.ending) await transition(() => game.state.current === 'endGame');
    if (!ended && step.physics_frames !== 8) throw new Error('Incomplete step');
    const compact = a => a && [a.alive === true && !a.is_dead,
      a.body.position.x, a.body.position.y, a.body.velocity.y];
    return [actors(step.last_live), ended,
      step.fireboy_frames.map(compact), step.watergirl_frames.map(compact)];
  };
}
