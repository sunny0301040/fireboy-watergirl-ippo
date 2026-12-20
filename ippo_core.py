"""Two independent clipped-PPO policies with separate critics and optimizers."""
from __future__ import annotations
from dataclasses import asdict,dataclass
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

ROLES=('fireboy','watergirl')


@dataclass
class PPOConfig:
    hidden_size:int=128
    learning_rate:float=3e-4
    gamma:float=.99
    gae_lambda:float=.95
    clip_range:float=.2
    entropy_coef:float=.01
    value_coef:float=.5
    max_grad_norm:float=.5
    epochs:int=4
    minibatch_size:int=128
    target_kl:float=.03


def mlp(obs_dim,hidden_size,out_dim,last_gain):
    network=nn.Sequential(nn.Linear(obs_dim,hidden_size),nn.Tanh(),
        nn.Linear(hidden_size,hidden_size),nn.Tanh(),nn.Linear(hidden_size,out_dim))
    for layer in network:
        if isinstance(layer,nn.Linear):
            nn.init.orthogonal_(layer.weight,np.sqrt(2));nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(network[-1].weight,last_gain)
    return network


class ActorCritic(nn.Module):
    def __init__(self,obs_dim,hidden_size):
        super().__init__();self.actor=mlp(obs_dim,hidden_size,6,.01);self.critic=mlp(obs_dim,hidden_size,1,1.)

    def distribution(self,observations):return Categorical(logits=self.actor(observations))
    def value(self,observations):return self.critic(observations).squeeze(-1)


def compute_gae(rewards,values,next_values,terminated,truncated,gamma,gae_lambda):
    """Bootstrap truncations, but cut GAE recurrence at every episode boundary."""
    advantages=np.empty(len(rewards),dtype=np.float32);carry=0.
    for i in reversed(range(len(rewards))):
        delta=rewards[i]+gamma*next_values[i]*(1-float(terminated[i]))-values[i]
        continuation=not (terminated[i] or truncated[i])
        carry=delta+gamma*gae_lambda*float(continuation)*carry
        advantages[i]=carry
    return advantages,advantages+np.asarray(values,dtype=np.float32)


class Rollout:
    def __init__(self,capacity,obs_dim):
        self.observations=np.empty((capacity,obs_dim),dtype=np.float32)
        self.actions=np.empty(capacity,dtype=np.int64)
        for name in ('log_probs','values','rewards','next_values'):
            setattr(self,name,np.empty(capacity,dtype=np.float32))
        self.terminated=np.empty(capacity,dtype=bool);self.truncated=np.empty(capacity,dtype=bool)
        self.size=0;self.capacity=capacity

    def add(self,observation,action,log_prob,value,reward,next_value,terminated,truncated):
        if self.size>=self.capacity:raise RuntimeError('Rollout capacity exceeded.')
        i=self.size;self.observations[i]=observation;self.actions[i]=action
        self.log_probs[i]=log_prob;self.values[i]=value;self.rewards[i]=reward;self.next_values[i]=next_value
        self.terminated[i]=terminated;self.truncated[i]=truncated;self.size+=1

    @classmethod
    def concatenate(cls,parts):
        """Join per-environment rollouts. Each part's last transition is marked truncated (unless terminated),
        so GAE bootstraps from its stored next value and does not run into the next environment's segment."""
        parts=[p for p in parts if p.size]
        result=cls(sum(p.size for p in parts),parts[0].observations.shape[1])
        for part in parts:
            n=part.size;i=result.size
            for name in ('observations','actions','log_probs','values','rewards','next_values','terminated','truncated'):
                getattr(result,name)[i:i+n]=getattr(part,name)[:n]
            if not result.terminated[i+n-1]:result.truncated[i+n-1]=True
            result.size+=n
        return result


def flat_parameters(module):
    return torch.cat([p.detach().flatten().cpu() for p in module.parameters()])


def update_policy(model,optimizer,rollout,cfg,device,anchor=None,anchor_coef=0.):
    """Clipped PPO; an optional policy_preservation.Anchor adds its demonstration and KL loss to every minibatch."""
    n=rollout.size
    if n<2:raise ValueError('Need at least two transitions for a PPO update.')
    actor_before=flat_parameters(model.actor);critic_before=flat_parameters(model.critic)
    advantages,returns=compute_gae(rollout.rewards[:n],rollout.values[:n],rollout.next_values[:n],
        rollout.terminated[:n],rollout.truncated[:n],cfg.gamma,cfg.gae_lambda)
    obs=torch.as_tensor(rollout.observations[:n],device=device)
    actions=torch.as_tensor(rollout.actions[:n],device=device)
    old_logp=torch.as_tensor(rollout.log_probs[:n],device=device)
    adv=torch.as_tensor(advantages,device=device);adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
    targets=torch.as_tensor(returns,device=device)
    logs=[];early_stop=False
    for epoch in range(cfg.epochs):
        permutation=torch.randperm(n,device=device)
        for start in range(0,n,cfg.minibatch_size):
            index=permutation[start:start+cfg.minibatch_size]
            distribution=model.distribution(obs[index]);logp=distribution.log_prob(actions[index])
            logratio=logp-old_logp[index];ratio=logratio.exp()
            policy_loss=torch.maximum(-adv[index]*ratio,-adv[index]*ratio.clamp(1-cfg.clip_range,1+cfg.clip_range)).mean()
            value_loss=.5*(model.value(obs[index])-targets[index]).square().mean()
            entropy=distribution.entropy().mean()
            with torch.no_grad():
                kl=((ratio-1)-logratio).mean();clip_fraction=((ratio-1).abs()>cfg.clip_range).float().mean()
            if kl.item()>1.5*cfg.target_kl:
                early_stop=True;break
            loss=policy_loss+cfg.value_coef*value_loss-cfg.entropy_coef*entropy
            if anchor is not None:loss=loss+anchor_coef*sum(anchor.loss(model.actor))
            if not torch.isfinite(loss):raise RuntimeError('Non-finite PPO loss.')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            gradient_norm=nn.utils.clip_grad_norm_(model.parameters(),cfg.max_grad_norm,error_if_nonfinite=True)
            optimizer.step()
            logs.append({'policy_loss':policy_loss.item(),'value_loss':value_loss.item(),'entropy':entropy.item(),
                         'approx_kl':kl.item(),'clip_fraction':clip_fraction.item(),'grad_norm':float(gradient_norm)})
        if early_stop:break
    if not logs:raise RuntimeError('No minibatch update completed.')
    result={k:float(np.mean([r[k] for r in logs])) for k in logs[0]}
    result.update(minibatches=len(logs),early_stop=early_stop,
        actor_parameter_change=float((flat_parameters(model.actor)-actor_before).norm()),
        critic_parameter_change=float((flat_parameters(model.critic)-critic_before).norm()))
    return result


class IndependentPPO:
    def __init__(self,obs_dim,feature_names,cfg=None,device='cpu'):
        self.cfg=cfg or PPOConfig();self.obs_dim=obs_dim;self.feature_names=list(feature_names);self.device=torch.device(device)
        self.models={role:ActorCritic(obs_dim,self.cfg.hidden_size).to(self.device) for role in ROLES}
        self.optimizers={role:torch.optim.Adam(self.models[role].parameters(),lr=self.cfg.learning_rate,eps=1e-5) for role in ROLES}

    @torch.no_grad()
    def act(self,observations,deterministic=False,temperature=1.):
        # temperature other than 1 is for evaluation only: PPO needs actions sampled from the trained distribution
        actions=[];log_probs={};values={}
        for role in ROLES:
            obs=torch.as_tensor(observations[role],dtype=torch.float32,device=self.device).unsqueeze(0)
            model=self.models[role];distribution=model.distribution(obs)
            if temperature not in (0,1):distribution=Categorical(logits=distribution.logits/temperature)
            action=distribution.logits.argmax(-1) if deterministic or temperature==0 else distribution.sample()
            actions.append(int(action.item()));log_probs[role]=float(distribution.log_prob(action).item());values[role]=float(model.value(obs).item())
        return tuple(actions),log_probs,values

    @torch.no_grad()
    def values(self,observations):
        return {role:float(self.models[role].value(torch.as_tensor(observations[role],dtype=torch.float32,device=self.device).unsqueeze(0)).item()) for role in ROLES}

    def update(self,rollouts,anchors=None,anchor_coef=0.):
        if len({r.size for r in rollouts.values()})!=1:raise RuntimeError('Agent rollout lengths differ.')
        return {role:update_policy(self.models[role],self.optimizers[role],rollouts[role],self.cfg,self.device,
            (anchors or {}).get(role),anchor_coef) for role in ROLES}

    def save(self,path,*,steps,updates,run_config):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        payload={'schema_version':'firewater.ippo.v1','obs_dim':self.obs_dim,'feature_names':self.feature_names,
            'ppo_config':asdict(self.cfg),'run_config':run_config,'steps':int(steps),'updates':int(updates),
            'models':{r:m.state_dict() for r,m in self.models.items()},
            'optimizers':{r:o.state_dict() for r,o in self.optimizers.items()},
            'torch_rng':torch.get_rng_state(),'python_rng':random.getstate()}
        if torch.cuda.is_available():payload['cuda_rng']=torch.cuda.get_rng_state_all()
        # Every checkpoint has a new filename; no repeated Windows replacement.
        with path.open('xb') as stream:torch.save(payload,stream)
        return path

    def copy_weights_from(self,source):
        """Copy another pair's weights; inputs are matched by feature name, and inputs the source does not have
        get zero first-layer weights, so the copied policy and values are unchanged at the start."""
        index={n:i for i,n in enumerate(source.feature_names)}
        with torch.no_grad():
            for role in ROLES:
                target=self.models[role].state_dict();state=source.models[role].state_dict()
                for key,value in state.items():
                    if target[key].shape==value.shape:target[key].copy_(value)
                    else:
                        if not key.endswith('0.weight'):raise ValueError(f'Cannot copy {key}: shapes differ.')
                        target[key].zero_()
                        for j,name in enumerate(self.feature_names):
                            if name in index:target[key][:,j]=value[:,index[name]]
                self.models[role].load_state_dict(target)

    @classmethod
    def load(cls,path,*,device='cpu',restore_rng=False):
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data.get('schema_version')!='firewater.ippo.v1':raise ValueError('Unsupported checkpoint.')
        result=cls(data['obs_dim'],data['feature_names'],PPOConfig(**data['ppo_config']),device)
        for role in ROLES:
            result.models[role].load_state_dict(data['models'][role]);result.optimizers[role].load_state_dict(data['optimizers'][role])
        if restore_rng:
            torch.set_rng_state(data['torch_rng']);random.setstate(data['python_rng'])
            if torch.cuda.is_available() and data.get('cuda_rng'):torch.cuda.set_rng_state_all(data['cuda_rng'])
        return result,data
