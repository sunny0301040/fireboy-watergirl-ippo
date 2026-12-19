() => {
  // Installed only in the dedicated headless environment, never in team drivers.
  const g=Phaser.GAMES.find(Boolean), w=window.__fwEnv;
  const render=g.updateRender, advance=w.advance;
  let tracing=false, frame=0;
  g.updateRender=function(...args){
    const ret=render.apply(this,args);
    if(!tracing || frame===w.physicsFrames) return ret;
    frame=w.physicsFrames;
    const cache=window.__firewaterLiveReader;
    const body=b=>b?.data??b;
    const device=id=>cache.bindings.find(b=>b.entity.id===id).object;
    const solids=[body(device(22).button.body),body(device(20).button.body),body(device(30).body)];
    const sample=p=>{
      const b=body(p.body), out={ground:false,button:0,ride:false};
      for(let edge=b.GetContactList();edge;edge=edge.next){
        const c=edge.contact;
        if(!c.IsTouching()||!c.IsEnabled()||c.GetFixtureA().IsSensor()||c.GetFixtureB().IsSensor())continue;
        const other=edge.other;
        if(other.GetType()===0)out.ground=true;
        if(other===solids[0])out.button=22;
        if(other===solids[1])out.button=20;
        if(other===solids[2] && Math.abs(device(30).body.y-p.body.y-48)<5)out.ride=true;
      }
      return out;
    };
    w.trace.push({frame,fireboy:sample(cache.state.pers1),watergirl:sample(cache.state.pers2),
      lift:device(30).body.y,b22:device(22).state,b20:device(20).state});
    return ret;
  };
  w.advance=n=>{
    w.trace=[];frame=w.physicsFrames;tracing=true;
    try {
      const z=advance(n);
      if(z.physics_frames!==w.trace.length)throw Error('incomplete contact stream');
      for(const r of ['fireboy','watergirl']) z[r+'_frames'].forEach((a,i)=>{
        if(!a){w.trace[i][r].alive=false;return;}
        Object.assign(w.trace[i][r],a.body.position,{vx:a.body.velocity.x,vy:a.body.velocity.y,alive:a.alive&&!a.is_dead});
      });
      return z;
    }finally{tracing=false;}
  };
}
