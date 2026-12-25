"""Demonstrations from the scripted plans of device rooms (device_rooms.PlanPlayer), for behaviour cloning and DAgger.

  python plan_demos.py record SET OUTDIR [--count N] [--workers W] [--observation ego3]
  python plan_demos.py dagger CHECKPOINT SET OUTDIR [--beta 0.5] [--count N] [--workers W] [--seed S]
  python plan_demos.py fit CHECKPOINT DEMO_DIR ... [--updates 2000] [--lr 3e-4] [--include-failed]

record plays each device room of level_variants/SET by its plan and saves the cleared episodes as record_demo.py
files (firewater.level_demo.v1, without snapshots): both roles' observations and the plan's actions. Up to three
tries per room, because a replay can differ by a fraction of a pixel (device_rooms.py).

dagger lets CHECKPOINT play the rooms, but at each step the plan's action for the state the game is in is stored as
the label: the policy's own mistakes lead to states the plain recordings never show, and the label says how to
recover from them. With --beta B a step is played by the plan with probability B (else by the policy), which keeps
the episodes from wandering off too early. An episode stops on a clear, a death, the time limit, the plan's end or
when one plan step has gone 250 steps without being reached (110 for recordings). Every episode is saved, cleared or not (meta success is the game's
result, meta source 'dagger'), so train or fit with --include-failed / train_levels.py --bc-include-failed.

fit loads CHECKPOINT, fits both actors to the demonstrations (level_demos.Demonstrations.pretrain, cross-entropy
on random minibatches) and writes ippo_levels_run_*/checkpoints/step_*_bc_fit.pt with the critics unchanged. Use it
between DAgger rounds; train_levels.py --bc-demos then keeps the demonstrations during PPO.
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import random
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROLES = ('fireboy', 'watergirl')
MAX_STEPS = 1200
STALL = 110       # plan steps without progress before a recording gives up
DAGGER_STALL = 250  # longer under --beta: the policy's steps slow the plan down


def room_files(name, count=None):
    files = sorted((HERE / 'level_variants' / name).glob('droom_*.json'))
    index = HERE / 'level_variants' / name / 'index.json'
    if index.exists():  # only rooms that passed the check
        kept = set(json.loads(index.read_text(encoding='utf-8')).get('kept', {}))
        if kept:files = [f for f in files if f'variants/{name}/{f.name}' in kept or f.name in kept]
    return files[:count] if count else files


def save(path, level_file, steps, success, source, names, observation):
    n = len(steps)
    meta = {'schema_version': 'firewater.level_demo.v1', 'level_file': level_file, 'success': success, 'steps': n,
            'source': source, 'action_repeat': 8, 'max_steps': MAX_STEPS, 'observation': observation,
            'feature_count': len(names), 'feature_names': list(names), 'recorded_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'actions': {r: ''.join(str(s[1][i]) for s in steps) for i, r in enumerate(ROLES)}}
    np.savez_compressed(path, meta=np.array(json.dumps(meta)),
        **{f'{r}_obs': np.stack([s[0][r] for s in steps]).astype(np.float32) for r in ROLES},
        **{f'{r}_actions': np.array([s[1][i] for s in steps], dtype=np.int8) for i, r in enumerate(ROLES)})


def play(env, doc, policy=None, beta=1., rng=None):
    """One episode; returns (steps [(obs, labels)], cleared, reason)."""
    from device_rooms import PlanPlayer
    obs, info = env.reset();player = PlanPlayer(doc['plan'], doc['tiled']);snapshot = info['snapshot'];steps = []
    while True:
        label = player.actions(snapshot)
        if label is None:return steps, False, 'plan finished'
        if player.age > (STALL if policy is None else DAGGER_STALL):return steps, False, 'plan stuck'
        played = label if policy is None or rng.random() < beta else policy.act(obs)[0]
        steps.append((obs, label))
        obs, _, terminated, truncated, info = env.step(played);snapshot = info['snapshot']
        if terminated:return steps, bool(info['success']), None if info['success'] else 'died'
        if truncated:return steps, False, 'time limit'


def _work(job):
    mode, name, files, out, observation, checkpoint, beta, seed = job
    sys.path.insert(0, str(HERE))
    from workflow_utils import game_environment, switch_level
    policy = None;rng = random.Random(seed)
    if checkpoint:
        import torch
        from ippo_core import IndependentPPO
        torch.set_num_threads(1);torch.manual_seed(seed);policy, _ = IndependentPPO.load(checkpoint)
    results = []
    with game_environment(max_steps=MAX_STEPS, action_repeat=8, on_error=lambda e, d: None, headless=True,
                          level_file=f'variants/{name}/{files[0].name}', observation=observation) as env:
        for f in files:
            level_file = f'variants/{name}/{f.name}';doc = json.loads(f.read_text(encoding='utf-8'))
            try:
                switch_level(env, level_file)
                if mode == 'record':
                    for attempt in range(3):
                        steps, cleared, why = play(env, doc)
                        if cleared:break
                    if cleared:save(Path(out) / f'{f.stem}.npz', level_file, steps, True, 'plan', env.encoder.names, observation)
                else:
                    steps, cleared, why = play(env, doc, policy, beta, rng)
                    if steps:save(Path(out) / f'{f.stem}_s{seed}.npz', level_file, steps, cleared, 'dagger', env.encoder.names, observation)
                results.append((f.name, cleared, len(steps), why))
            except Exception as error:
                results.append((f.name, False, 0, f'{type(error).__name__}: {error}'))
            print(f.name, *results[-1][1:], flush=True)
    return results


def collect(mode, args):
    files = room_files(args.set, args.count);out = Path(args.out);out.mkdir(parents=True, exist_ok=True)
    if not files:raise SystemExit(f'No device rooms in level_variants/{args.set}.')
    chunks = [files[i::args.workers] for i in range(min(args.workers, len(files)))]
    checkpoint = getattr(args, 'checkpoint', None);beta = getattr(args, 'beta', 1.);seed = getattr(args, 'seed', 0)
    observation = args.observation
    if checkpoint:
        from features import observation_of
        from ippo_core import IndependentPPO
        observation = observation_of(IndependentPPO.load(checkpoint)[0].feature_names)
    jobs = [(mode, args.set, c, str(out), observation, checkpoint, beta, seed * 100 + i) for i, c in enumerate(chunks)]
    with mp.get_context('spawn').Pool(len(jobs)) as pool:
        results = [r for part in pool.map(_work, jobs) for r in part]
    cleared = sum(r[1] for r in results);steps = sum(r[2] for r in results)
    reasons = {}
    for r in results:
        if not r[1]:reasons[r[3]] = reasons.get(r[3], 0) + 1
    summary = {'mode': mode, 'set': args.set, 'rooms': len(results), 'cleared': cleared, 'steps': steps, 'not_cleared': reasons,
               'checkpoint': checkpoint, 'beta': beta if mode == 'dagger' else None, 'seed': seed if mode == 'dagger' else None}
    (out / f'{mode}_summary{"_s" + str(seed) if mode == "dagger" else ""}.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(json.dumps(summary), flush=True)


def fit(args):
    import torch
    from ippo_core import IndependentPPO
    from level_demos import Demonstrations
    from workflow_utils import new_directory
    torch.set_num_threads(4);torch.manual_seed(args.seed)
    pair, data = IndependentPPO.load(args.checkpoint)
    demos = Demonstrations(args.demos, pair.feature_names, include_failed=args.include_failed, max_steps=MAX_STEPS)
    print(f'Demonstrations: {len(demos.episodes)} episodes, {demos.size} steps per role', flush=True)
    result = demos.pretrain(pair, args.updates, lr=args.lr)
    print('BC accuracy:', {r: f"{result['before'][r]['accuracy']:.2f} -> {result['after'][r]['accuracy']:.2f}" for r in ROLES}, flush=True)
    out = new_directory('ippo_levels_run')
    run_config = dict(data.get('run_config') or {}, trainer='plan_demos.py fit', source_checkpoint=str(args.checkpoint),
                      demos=[str(p) for p in args.demos], bc_fit={'updates': args.updates, 'lr': args.lr, 'include_failed': args.include_failed,
                      'episodes': len(demos.episodes), 'steps': demos.size, 'before': result['before'], 'after': result['after']},
                      run_directory=str(out.resolve()))
    steps = int(data.get('steps') or 0)
    path = pair.save(out / 'checkpoints' / f'step_{steps:09d}_u00000_bc_fit.pt', steps=steps, updates=0, run_config=run_config)
    (out / 'config.json').write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Checkpoint:', path.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    rec = sub.add_parser('record');rec.add_argument('set');rec.add_argument('out')
    dag = sub.add_parser('dagger');dag.add_argument('checkpoint');dag.add_argument('set');dag.add_argument('out')
    dag.add_argument('--beta', type=float, default=.5);dag.add_argument('--seed', type=int, default=1)
    for p in (rec, dag):
        p.add_argument('--count', type=int);p.add_argument('--workers', type=int, default=12);p.add_argument('--observation', default='ego3')
    f = sub.add_parser('fit');f.add_argument('checkpoint');f.add_argument('demos', nargs='+', type=Path)
    f.add_argument('--updates', type=int, default=2000);f.add_argument('--lr', type=float, default=3e-4)
    f.add_argument('--include-failed', action='store_true');f.add_argument('--seed', type=int, default=2032)
    args = parser.parse_args()
    if args.command == 'fit':fit(args)
    else:
        if args.command == 'dagger' and not 0 <= args.beta <= 1:parser.error('--beta must be between 0 and 1.')
        collect(args.command, args)


if __name__ == '__main__':
    main()
