"""Several headless games, one per worker process, stepped together for multi-level training.

Each worker owns a Chrome page and a FirewaterEnv. It draws its own levels, switches level every
few episodes, resets after each episode, and rebuilds its browser when the game stops responding.
The main process sends joint actions to all workers at once and then collects the transitions, so
the browsers advance in parallel.
"""
from __future__ import annotations
from pathlib import Path
import math
import multiprocessing as mp
import random
import time
import traceback

MAX_CONSECUTIVE_FAILURES=4


def _path_tiles(env,snapshot):
    """Walking distance (tiles) from each role to its own door, as in evaluate_levels.py."""
    from features import ROLES,level_grid
    grid=level_grid(env.level);result={}
    for role in ROLES:
        p=snapshot['actors'][role]['body']['position'];result[role]=grid.door_distance(role,p['x'],p['y'])
    return result


def _progress(start,closest):
    values=[1-closest[r]/max(start[r],1) for r in start if math.isfinite(start[r]) and math.isfinite(closest[r])]
    return sum(values)/len(values) if values else None


NEAR_DOOR_SETTLE_STEPS=2


def near_door_start(env,reach,rng,scatter=False):
    """Move both roles to standing tiles about `reach` walking tiles from their own doors (LevelGrid distance),
    let them land, and restart the episode there: a reverse curriculum that starts near the goal.
    Where no standing tile lies in [reach-4, reach], the tiles closest to that distance are used instead.
    With scatter, reach is ignored and each role gets its own distance, uniform between 2 tiles and the level's farthest
    standing tile, so episodes start all over the level and one role often waits for the other.
    Devices stay in their initial state. Returns the new (obs, snapshot), or None when no start fits."""
    import numpy as np
    from features import ROLES,level_grid
    grid=level_grid(env.level);spots={};farthest=0. if scatter else reach
    below=np.vstack([grid.solid[1:],np.ones((1,grid.cols),bool)])
    for role in ROLES:
        d=grid.distance[role]
        standing=grid.open&below&np.isfinite(d)&(d>=2)
        if not standing.any():return None
        if scatter:reach=rng.uniform(2.,float(d[standing].max()))
        ok=standing&(d<=reach)&(d>=reach-4)
        if not ok.any():
            nearest=min(d[standing],key=lambda v:abs(v-reach));ok=standing&(abs(d-nearest)<=2)
        cells=list(zip(*np.nonzero(ok)));farthest=max(farthest,float(d[ok].max()))
        r,c=rng.choice(cells)
        spots[role]=((c+.5)*grid.tile,(r+.5)*grid.tile-16.-4.)
    return _restart_at(env,spots,farthest)


DEVICE_START_TILES=3


def device_start(env,rng,radius=DEVICE_START_TILES):
    """Restart around one lever/pusher -> platform group, as if the level were cut down to that device: one role
    (chosen at random) on a standing tile within DEVICE_START_TILES of one of the group's levers or pushers, the
    other within DEVICE_START_TILES of one of its platforms (each on a tile its own route reaches, so it can still
    walk to its door). The episode limit follows the farther role's walking distance to its door, as for near-door
    starts. With a radius above DEVICE_START_TILES (the device curriculum), each role takes a tile in the ring between
    radius-DEVICE_START_TILES and radius tiles (Chebyshev) from its anchor, or anywhere within radius if the ring has none.
    Returns (obs, snapshot), or None when the level has no such group or no tile fits. env.device_pick keeps the group's
    platform ids and the role placed by its platforms (the partner), for the 'pass' rule of the device curriculum."""
    import numpy as np
    from cooperation import CONTROLLERS
    from features import ROLES,level_grid
    grid=level_grid(env.level);members={}
    for e in env.level['entities']:
        g=(e.get('properties') or {}).get('group')
        if g is not None and e['type'] in CONTROLLERS+('platform',):
            m=members.setdefault(g,{'controller':[],'platform':[],'ids':[]});m['platform' if e['type']=='platform' else 'controller'].append(e['authored_center'])
            if e['type']=='platform':m['ids'].append(e['id'])
    groups=[v for v in members.values() if v['controller'] and v['platform']]
    if not groups:return None
    group=rng.choice(groups);operator=rng.choice(ROLES)
    below=np.vstack([grid.solid[1:],np.ones((1,grid.cols),bool)])
    rows,cols=np.indices(grid.solid.shape);spots={};farthest=0.
    for role in ROLES:
        anchor=rng.choice(group['controller' if role==operator else 'platform'])
        r0,c0=anchor['y']/grid.tile,anchor['x']/grid.tile;d=grid.distance[role]
        far=np.maximum(abs(rows+.5-r0),abs(cols+.5-c0));ok=grid.open&below&np.isfinite(d)&(d>=2)&(far<=radius)
        if not ok.any():return None
        if radius>DEVICE_START_TILES and (ok&(far>=radius-DEVICE_START_TILES)).any():ok&=far>=radius-DEVICE_START_TILES
        r,c=rng.choice(list(zip(*np.nonzero(ok))));farthest=max(farthest,float(d[r,c]))
        spots[role]=((c+.5)*grid.tile,(r+.5)*grid.tile-16.-4.)
    env.device_pick={'ids':list(group['ids']),'partner':next(r for r in ROLES if r!=operator)}
    return _restart_at(env,spots,farthest)


# Device curriculum, 'pass' rule: the partner must end at least this many walking tiles closer to its door than it started.
DEVICE_PASS_TILES=4


def _restart_at(env,spots,farthest):
    """Move the roles to spots ({role: (x, y)} body centres), let them land and restart the episode there."""
    from features import ROLES
    env.page.evaluate("""(spots) => {const st=Phaser.GAMES.find(Boolean).state.getCurrentState();
        for (const [key,[x,y]] of [['pers1',spots.fireboy],['pers2',spots.watergirl]]) {
            const b=st[key].body||st[key].sprite.body;b.x=x;b.y=y;b.setZeroVelocity();}}""",spots)
    for _ in range(NEAR_DOOR_SETTLE_STEPS):
        obs,_,terminated,truncated,info=env.step((0,0))
        if terminated or truncated:return None
    snapshot=info['snapshot']
    if any(snapshot['actors'][r]['alive'] is not True for r in ROLES):return None
    env.rewards.reset(snapshot);env.steps=0;env.episode_physics_frames=0;env.episode_physics_seconds=0.
    env._episode_step_limit=min(env.max_steps,int(30*farthest)+150)
    return obs,snapshot


def _worker(conn,index,config,weights,reach,device_reach):
    from workflow_utils import game_environment,switch_level
    from mirror import Mirror
    rng=random.Random(config['seed']*1000+index)
    levels=config['levels'];failures=0;pending=None;last_obs=None;episode=None;announced=False;mirror=None

    def draw():
        return rng.choices(levels,weights=list(weights))[0]

    def new_episode(env,snapshot,near=None,frontier=False,kind='normal',radius=None):
        start=_path_tiles(env,snapshot)
        return {'return':0.,'started':time.perf_counter(),'level':env.level_file,'start':start,'closest':dict(start),'near':near,'frontier':frontier,'kind':kind,'radius':radius,
            'mirrored':bool(config['mirror_prob']) and rng.random()<config['mirror_prob']}

    def seen(obs):
        # What the policy sees: the flipped observation in a mirrored episode.
        return mirror.observations(obs) if episode['mirrored'] else obs

    def start_episode(env,obs,snapshot):
        # With probability near_door_prob, restart near the doors at this level's current reach.
        draw_start=rng.random() if config['near_door_prob'] or config['scatter_prob'] or config['device_start_prob'] else 1.
        device_from=config['near_door_prob']  # device starts take the slice right after the near-door one
        if config['device_start_prob'] and device_from<=draw_start<device_from+config['device_start_prob']:
            radius=device_reach[levels.index(env.level_file)] if config['device_curriculum'] else DEVICE_START_TILES
            moved=device_start(env,rng,radius)
            if moved:
                tiles=[t for t in _path_tiles(env,moved[1]).values() if math.isfinite(t)]
                episode=new_episode(env,moved[1],near=max(tiles,default=0.),kind='device',radius=radius if config['device_curriculum'] else None)
                pick=getattr(env,'device_pick',None);state={d['id']:d.get('raw_state') for d in moved[1]['devices']}
                if pick:episode.update(pick=pick,pick_start={i:state.get(i) for i in pick['ids']},opened=False)
                return moved[0],episode
            obs,info=env.reset();snapshot=info['snapshot']
        elif config['scatter_prob'] and draw_start>=1-config['scatter_prob']:
            moved=near_door_start(env,0.,rng,scatter=True)
            if moved:
                tiles=[t for t in _path_tiles(env,moved[1]).values() if math.isfinite(t)]
                return moved[0],new_episode(env,moved[1],near=max(tiles,default=0.),kind='scatter')
            obs,info=env.reset();snapshot=info['snapshot']
        elif draw_start<config['near_door_prob']:
            # near_door_mix of these episodes review a distance between the minimum and the reach; only the others move the reach.
            k=levels.index(env.level_file);r=reach[k];frontier=not (config['near_door_mix'] and rng.random()<config['near_door_mix'])
            if not frontier:r=rng.uniform(config['near_door_min'],r)
            moved=near_door_start(env,r,rng)
            if moved:return moved[0],new_episode(env,moved[1],near=r,frontier=frontier,kind='near' if frontier else 'review')
            obs,info=env.reset();snapshot=info['snapshot']
        return obs,new_episode(env,snapshot)

    while True:
        try:
            with game_environment(max_steps=config['max_steps'],action_repeat=config['action_repeat'],on_error=lambda e,d:None,
                    close_on_error=True,headless=True,reward_condition=config['reward_condition'],
                    observation=config['observation'],level_file=draw()) as env:
                obs,reset_info=env.reset();on_level=0
                if mirror is None and config['mirror_prob']:mirror=Mirror(env.encoder.names)
                failed=episode
                obs,episode=start_episode(env,obs,reset_info['snapshot']);obs=seen(obs)
                if not announced:
                    conn.send(('ready',{'size':env.encoder.size,'names':env.encoder.names,'obs':obs}));announced=True
                elif pending is not None:
                    # The step that broke the browser ends its episode as truncated, bootstrapped from the last observation.
                    conn.send(('step',{'final_obs':last_obs,'obs':obs,'reward':0.,'terminated':False,'truncated':True,
                        'episode':{'level':(failed or {}).get('level'),'return':(failed or {}).get('return',0.),'steps':None,
                                   'success':False,'gems':None,'switches':None,'wall_seconds':None,'progress':None,'error':pending_error}}))
                    pending=None
                last_obs=obs;failures=0
                while True:
                    command,data=conn.recv()
                    if command=='close':return
                    pending=data
                    next_obs,reward,terminated,truncated,info=env.step(mirror.actions(data) if episode['mirrored'] else data);next_obs=seen(next_obs)
                    episode['return']+=reward
                    for role,tiles in _path_tiles(env,info['snapshot']).items():episode['closest'][role]=min(episode['closest'][role],tiles)
                    if episode.get('pick') and not episode['opened']:
                        state={d['id']:d.get('raw_state') for d in info['snapshot']['devices']}
                        episode['opened']=any(i in state and state[i]!=v for i,v in episode['pick_start'].items())
                    message={'final_obs':next_obs,'reward':reward,'terminated':terminated,'truncated':truncated,'episode':None}
                    if terminated or truncated:
                        message['episode']={'level':episode['level'],'return':episode['return'],'steps':info['episode_steps'],
                            'success':bool(terminated and info['success'] is True),'gems':info['gems_collected'],
                            'switches':len(env.rewards.activated),'wall_seconds':time.perf_counter()-episode['started'],
                            'progress':1. if terminated and info['success'] is True else _progress(episode['start'],episode['closest']),'error':None,
                            'near_door':episode['near'],'start':episode['kind'],'mirrored':episode['mirrored'],'device_radius':episode['radius']}
                        if episode['frontier']:
                            # Reverse curriculum: a clear moves this level's start further out, a failure closer. The reach settles
                            # where the clear rate is back/(step+back).
                            k=levels.index(episode['level']);won=message['episode']['success']
                            reach[k]=min(config['near_door_max'],reach[k]+config['near_door_step']) if won else max(config['near_door_min'],reach[k]-config['near_door_back'])
                        if episode['radius'] is not None:
                            # Device curriculum: a clear from a device start moves this level's start radius out, a failure back in.
                            k=levels.index(episode['level']);won=message['episode']['success']
                            if config['device_advance']=='pass' and episode.get('pick'):
                                # 'pass': the group was switched and the partner got DEVICE_PASS_TILES closer to its door.
                                partner=episode['pick']['partner']
                                passed=episode['start'][partner]-episode['closest'][partner]>=DEVICE_PASS_TILES
                                won=won or (episode['opened'] and passed)
                                message['episode']['device_note']=f"opened={episode['opened']}, partner gained {episode['start'][partner]-episode['closest'][partner]:.0f} tiles"
                            message['episode']['device_advanced']=bool(won)
                            device_reach[k]=min(config['device_max'],device_reach[k]+config['device_step']) if won else max(DEVICE_START_TILES,device_reach[k]-config['device_back'])
                        on_level+=1
                        if on_level>=config['level_switch_every']:
                            switch_level(env,draw());on_level=0
                        next_obs,reset_info=env.reset();next_obs,episode=start_episode(env,next_obs,reset_info['snapshot']);next_obs=seen(next_obs)
                    message['obs']=next_obs;last_obs=next_obs
                    conn.send(('step',message));pending=None
        except (EOFError,BrokenPipeError,KeyboardInterrupt):
            return
        except Exception as error:
            failures+=1;where=' < '.join(f'{Path(f.filename).name}:{f.lineno}' for f in reversed(traceback.extract_tb(error.__traceback__)[-5:]))
            pending_error=f'{type(error).__name__}: {error} [at {where}]'
            if failures>=MAX_CONSECUTIVE_FAILURES or (not announced and failures>=2):
                try:conn.send(('fatal',traceback.format_exc()))
                except Exception:pass
                return


class GameWorkers:
    """Start n game workers. Each draws levels in proportion to self.weights, which the trainer may change."""

    def __init__(self,n,*,levels,seed,max_steps,action_repeat,reward_condition,observation,level_switch_every,
                 near_door_prob=0.,near_door_start=8.,near_door_step=4.,near_door_back=1.,near_door_mix=0.,
                 near_door_min=4.,near_door_max=300.,scatter_prob=0.,mirror_prob=0.,device_start_prob=0.,
                 device_curriculum=False,device_step=2.,device_back=.5,device_max=60.,device_advance='clear'):
        config=dict(levels=list(levels),seed=seed,max_steps=max_steps,action_repeat=action_repeat,
            reward_condition=reward_condition,observation=observation,level_switch_every=level_switch_every,
            near_door_prob=near_door_prob,near_door_step=near_door_step,near_door_back=near_door_back,near_door_mix=near_door_mix,
            near_door_min=near_door_min,near_door_max=near_door_max,
            scatter_prob=scatter_prob,mirror_prob=mirror_prob,device_start_prob=device_start_prob,
            device_curriculum=device_curriculum,device_step=device_step,device_back=device_back,device_max=device_max,device_advance=device_advance)
        context=mp.get_context('spawn');self.connections=[];self.processes=[]
        self.levels=list(levels);self.weights=context.Array('d',[1.]*len(self.levels),lock=False)
        # Per-level start distance (walking tiles from the doors) of near-door episodes, shared by all games.
        self.reach=context.Array('d',[near_door_start]*len(self.levels),lock=False)
        # Per-level start radius (tiles around the device) of device-curriculum episodes.
        self.device_reach=context.Array('d',[float(DEVICE_START_TILES)]*len(self.levels),lock=False)
        for i in range(n):
            parent,child=context.Pipe()
            process=context.Process(target=_worker,args=(child,i,config,self.weights,self.reach,self.device_reach),daemon=True);process.start()
            child.close();self.connections.append(parent);self.processes.append(process)
        ready=[self._receive(i,'ready') for i in range(n)]
        self.size=ready[0]['size'];self.names=ready[0]['names'];self.observations=[r['obs'] for r in ready]
        self.errors=0

    def _receive(self,i,expected):
        kind,data=self.connections[i].recv()
        if kind=='fatal':raise RuntimeError(f'Game worker {i} failed:\n{data}')
        if kind!=expected:raise RuntimeError(f'Game worker {i} sent {kind}, expected {expected}.')
        return data

    def send(self,i,joint):
        """Start one step in game i; collect it later with finished()."""
        self.connections[i].send(('step',joint))

    def finished(self,waiting):
        """Block until at least one of the games in waiting has finished its step; return [(i, result)]."""
        index={id(self.connections[i]):i for i in waiting}
        done=[]
        for connection in mp.connection.wait([self.connections[i] for i in waiting]):
            i=index[id(connection)];result=self._receive(i,'step')
            self.observations[i]=result['obs']
            if result['episode'] and result['episode'].get('error'):self.errors+=1
            done.append((i,result))
        return done

    def close(self):
        for connection in self.connections:
            try:connection.send(('close',None))
            except Exception:pass
        for process in self.processes:
            process.join(timeout=20)
            if process.is_alive():process.kill()
