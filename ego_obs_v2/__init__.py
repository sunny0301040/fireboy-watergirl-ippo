"""ego_obs_v2: the ego (354 values) and ego3 (468 values) observations, with every moving mechanism observable.

features.EgocentricEncoder could not see pulleys, hanging platforms or seesaws at all, nor balls, windows and seesaw
bases in its rays (map_check/observation_check.py, 27 of the 48 forest levels), nor fan bodies, seesaw bases and window
frames in its rays or 9x7 grid (map_check/static_check.py, 18 levels); its ego3 travel points the opposite way to where
a platform goes, turning platforms and seesaws have no angle, and no observation says where a fan's air stream
is or how hard it pushes (map_check/ego3_check.py). This package adds them
without changing any existing file:
  live_parts.js  reads those devices' Box2D bodies live (pose, velocity and solid fixtures), after
                 firewater_state_reader.js, into d['live_parts'];
  static_parts.js reads every device's static solid bodies once per level (fan bodies, seesaw bases, window frames);
  encoder.py     LiveEgoEncoder(features.EgocentricEncoder): puts them in the rays, device slots and the 9x7 grid's
                 solid layer; ego keeps the 354 names; ego3 has features.py's 436 names, travel = where a platform goes
                 if its state flips, each of the 6 device slots' angle and turn, and the 2 nearest fans' air
                 streams (468);
  winds.js       reads every fan's air stream (its windSensor box) and the characters' weights once per level;
  wind_state.js  adds each fan's live state to every read: whether it blows, which characters its stream pushes;
  env.py         LiveEgoEnv(firewater_env.FirewaterEnv): installs those readers and the encoder (ego or ego3);
  train.py       python -m ego_obs_v2.train ... = frontier_ippo.train with LiveEgoEnv (ego; records it in config.json);
  evaluate.py    python -m ego_obs_v2.evaluate ... = frontier_ippo.evaluate with LiveEgoEnv;
  levels.py      install() for train_levels.py and evaluate_levels.py processes: LiveEgoEnv, the angle inputs in
                 mirror.py, the 468 ego3 names, and carrying features.py ego3 checkpoints over to them;
  train_levels.py, evaluate_levels.py  python -m ego_obs_v2.train_levels / .evaluate_levels ... = train_levels.py /
                 evaluate_levels.py with levels.install() (ego or ego3);
  check_checkpoint.py  python -m ego_obs_v2.check_checkpoint PATH ... says which observation a checkpoint was
                 trained with (ego_obs_v2 and which version of it, or the original ego or ego3): the ego ones have the
                 same 354 names and environment fingerprint, so frontier_ippo.evaluate cannot tell them apart.
The ego size and names are unchanged, so existing ego checkpoints load; levels without these devices (no live device and
no device static solid) give identical ego values. Training itself is unchanged (pure IPPO: each role's own actor,
critic and optimizer).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .encoder import LIVE_TYPES, LiveEgoEncoder
from .env import LiveEgoEnv

NAME = 'ego_obs_v2.live_parts'
PACKAGE = Path(__file__).resolve().parent


def install():
    """Make team_ippo.games.Game (and so frontier_ippo's games and evaluator) build LiveEgoEnv. Call it at module top
    level of an entry script: spawned workers import the main module, so they install it too."""
    import team_ippo.games as games
    games.FirewaterEnv = LiveEgoEnv


def installed():
    import team_ippo.games as games
    return games.FirewaterEnv is LiveEgoEnv


def tag():
    """Run-config fields that say a run used this observation reader."""
    files = ('live_parts.js', 'static_parts.js', 'winds.js', 'wind_state.js', 'encoder.py', 'env.py', 'levels.py')
    return dict(observation_reader=NAME, observation_live_types=list(LIVE_TYPES),
                observation_static_solids='every device static solid body: rays and 9x7 grid (covered at least half)',
                observation_reader_sha256={f: hashlib.sha256((PACKAGE/f).read_bytes()).hexdigest() for f in files})
