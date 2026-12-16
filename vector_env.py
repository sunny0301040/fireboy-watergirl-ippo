"""Several headless games, one per worker process, stepped together for multi-level training.

Each worker owns a Chrome page and a FirewaterEnv. It draws its own levels, switches level every
few episodes, resets after each episode, and rebuilds its browser when the game stops responding.
The main process sends joint actions to all workers at once and then collects the transitions, so
the browsers advance in parallel.
"""
from __future__ import annotations
import multiprocessing as mp
import random
import time
import traceback

MAX_CONSECUTIVE_FAILURES=4


def _worker(conn,index,config):
    from workflow_utils import game_environment,switch_level
    rng=random.Random(config['seed']*1000+index)
    levels=config['levels'];failures=0;pending=None;last_obs=None;episode=None;announced=False

    def new_episode(env):
        return {'return':0.,'started':time.perf_counter(),'level':env.level_file}

    while True:
        try:
            with game_environment(max_steps=config['max_steps'],action_repeat=config['action_repeat'],on_error=lambda e,d:None,
                    close_on_error=True,headless=True,reward_condition=config['reward_condition'],
                    observation=config['observation'],level_file=rng.choice(levels)) as env:
                obs,_=env.reset();on_level=0
                if not announced:
                    conn.send(('ready',{'size':env.encoder.size,'names':env.encoder.names,'obs':obs}));announced=True
                elif pending is not None:
                    # The step that broke the browser ends its episode as truncated, bootstrapped from the last observation.
                    conn.send(('step',{'final_obs':last_obs,'obs':obs,'reward':0.,'terminated':False,'truncated':True,
                        'episode':{**(episode or {}),'steps':None,'success':False,'gems':None,'switches':None,
                                   'wall_seconds':None,'error':pending_error}}))
                    pending=None
                episode=new_episode(env);last_obs=obs;failures=0
                while True:
                    command,data=conn.recv()
                    if command=='close':return
                    pending=data
                    next_obs,reward,terminated,truncated,info=env.step(data)
                    episode['return']+=reward
                    message={'final_obs':next_obs,'reward':reward,'terminated':terminated,'truncated':truncated,'episode':None}
                    if terminated or truncated:
                        message['episode']={'level':episode['level'],'return':episode['return'],'steps':info['episode_steps'],
                            'success':bool(terminated and info['success'] is True),'gems':info['gems_collected'],
                            'switches':len(env.rewards.activated),'wall_seconds':time.perf_counter()-episode['started'],'error':None}
                        on_level+=1
                        if on_level>=config['level_switch_every']:
                            switch_level(env,rng.choice(levels));on_level=0
                        next_obs,_=env.reset();episode=new_episode(env)
                    message['obs']=next_obs;last_obs=next_obs
                    conn.send(('step',message));pending=None
        except (EOFError,BrokenPipeError,KeyboardInterrupt):
            return
        except Exception as error:
            failures+=1;pending_error=f'{type(error).__name__}: {error}'
            if failures>=MAX_CONSECUTIVE_FAILURES or (not announced and failures>=2):
                try:conn.send(('fatal',traceback.format_exc()))
                except Exception:pass
                return


class GameWorkers:
    """Start n game workers; step(actions) returns one transition per worker."""

    def __init__(self,n,*,levels,seed,max_steps,action_repeat,reward_condition,observation,level_switch_every):
        config=dict(levels=list(levels),seed=seed,max_steps=max_steps,action_repeat=action_repeat,
            reward_condition=reward_condition,observation=observation,level_switch_every=level_switch_every)
        context=mp.get_context('spawn');self.connections=[];self.processes=[]
        for i in range(n):
            parent,child=context.Pipe()
            process=context.Process(target=_worker,args=(child,i,config),daemon=True);process.start()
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
