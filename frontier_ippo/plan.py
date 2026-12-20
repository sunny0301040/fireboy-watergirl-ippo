"""Run the frontier plan end to end. Pure IPPO throughout: no demonstrations in training, each role its own actor,
critic and optimizer.

Usage: python -m frontier_ippo.plan [--out DIR] [--wait-log FILE] [--after-pid PID] [--skip-smoke] [--skip-baseline]
       [--envs 6] [--explorers 1]

Steps, recorded in OUT_DIR/plan_status.json and skipped once finished:
1. smoke: about 1,800 steps with one game on forest_03 and forest_06_1, then a short run continuing from its
   checkpoint and archive, so a broken trainer stops the plan within minutes instead of hours.
2. baseline: the pure "mixed" checkpoint on batch A's targets and the review levels, sampled and greedy.
3. A_finish (200,000 steps): forest_03, forest_03_1, forest_12_1 reach both doors but never clear. They have no
   lever/pusher -> platform groups, so the enabling credit could never fire there and A uses the team reward only.
4. smoke_enabling: a short run with the enabling credit (frontier_ippo/enabling.py) and the no-wall reward on
   forest_20, the settings C uses.
5. demo_control: the recorded demonstrations replayed and measured with cooperation.py, to show what the
   cooperation metrics report for play that does cooperate. Evaluation only: demonstrations never reach training.
6. C_enabling and C_control: the mechanism levels (without forest_16) from A's final checkpoint and archive with the
   same steps (250,000 each), once with the operator's enabling credit added to its own reward and once with the
   shared team reward only. Both are
   evaluated together on the same seeds with cooperation metrics (eval_C); the arm that clears more targets in at
   least half the episodes, then wins more, then has more joint progress, continues (a full tie goes to the enabling
   arm, since the B levels have lever/pusher groups as well).
7. B_hazards (250,000 steps): the early-hazard levels from the chosen arm, with that arm's reward.
8. final: mixed against the last checkpoint on all plan levels and the six validation levels.
9. coop_final: cooperation diagnosis (level_evaluation/coop_diag/run_pairs.py) of the last checkpoint in self-play
   and with a random or an idle partner for each role, and of mixed with an idle partner, on the diagnosis levels
   without forest_16; partner_report.py leaves forest_16 out of the earlier diagnosis runs as well, so every
   comparison covers the same five levels.
Targets cleared in at least half of the evaluation episodes join the review levels of later batches. A batch that
fails is resumed once from its latest checkpoint. A STOP file in OUT_DIR stops the plan between steps; a STOP file in a
batch directory stops that batch at its next update.

forest_16 is left out of training and evaluation. LevelGrid.door_distance uses a tile's 8 neighbours when the foot
tile is closed, and in a shaft next to forest_16's spawn that reads 5 tiles to Fireboy's door through a wall corner
instead of about 258, so one jump there pays nearly all of that role's route reward and shows as progress 0.98. A scan
of the cached maps finds closed tiles that could read through a wall on almost every other level as well; whether a
foot point reaches them depends on the ground's real shape, which the tile map cannot tell.

So both C arms and B pass --no-wall (NOWALL): their reward reads frontier_ippo/nowall.py's distance, which never
reads closer than the last ordinary tile while the foot tile is closed, and is recorded as joint_progress_v1_nowall.
A (already running when this was added) keeps joint_progress_v1. The observation is the same in every batch, and the
evaluations keep door_distance's progress next to a no-wall progress column, so every evaluation stays comparable.

The budgets were cut (A 300k -> 200k, each C arm 500k -> 250k, B 500k -> 250k) once training ran at about 14 steps a
second instead of the 30-40 assumed.

--after-pid waits until that process (an earlier plan for the same OUT_DIR) has exited. That plan is stopped with a
STOP file plus a STOP.handoff file; this plan then removes both and carries on. Without STOP.handoff a STOP file is
obeyed as usual. While it waits, a batch the earlier plan is still training is asked to stop (a STOP file in its
directory) once it has reached this plan's budget for it, and a batch stopped that way counts as finished.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from workflow_utils import HERE, new_directory
from .train import MIXED

REVIEW = ['forest_06_1', 'forest_12', 'forest_26', 'forest_07']
A = dict(name='A_finish', targets=['forest_03', 'forest_03_1', 'forest_12_1'], steps=200_000)
LEFT_OUT = ['forest_16']  # its door distances leak through a wall corner next to the spawn (see above)
C_TARGETS = ['forest_20', 'forest_27', 'forest_27_1', 'forest_31', 'forest_11']
C_STEPS = 250_000
ARMS = {'enabling': ['--enabling'], 'control': []}  # enabling first: a problem with the new credit shows up early
NOWALL = ['--no-wall']  # C (both arms) and B: the reward never reads the door distance through a wall (see above)
B = dict(name='B_hazards', targets=['forest_01', 'forest_06', 'forest_10', 'forest_14', 'forest_23', 'forest_28', 'forest_32_1'],
         steps=250_000)
VALIDATION = ['forest_05', 'forest_13', 'forest_13_1', 'forest_21', 'forest_25', 'forest_25_1']
COOP = HERE/'level_evaluation'/'coop_diag'
COOP_LEVELS = ['forest_07', 'forest_13', 'forest_10', 'forest_08', 'forest_05']  # run_pairs.py's levels without forest_16
SMOKE_ENABLING_LEVEL = 'forest_20'  # seven lever/pusher -> platform groups
SMOKE_ARGS = ['--envs', 1, '--rollout', 64, '--minibatch', 32, '--max-steps', 300, '--stall-steps', 100,
              '--start-budget', 100, '--start-share', .8, '--pool-every', 1, '--checkpoint-every', 8, '--level-switch-every', 2]


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8')) if Path(path).exists() else {}


def run(cmd, log_path):
    print(now(), 'run', ' '.join(map(str, cmd)), flush=True)
    with open(log_path, 'a', encoding='utf-8') as log:
        return subprocess.run([str(c) for c in cmd], cwd=HERE, stdout=log, stderr=subprocess.STDOUT).returncode


def alive(pid):
    out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/FO', 'CSV', '/NH'], capture_output=True, text=True).stdout
    return f'"{pid}"' in out


def evaluate(out, models, levels, episodes, mode, workers, log, cooperation=False):
    if (out/'summary.json').exists():
        return read_json(out/'summary.json')
    cmd = [sys.executable, '-m', 'frontier_ippo.evaluate', out, *[f'{k}={v}' for k, v in models.items()], '--levels', *levels,
           '--episodes', episodes, '--mode', mode, '--workers', workers] + (['--cooperation'] if cooperation else [])
    if run(cmd, log) != 0:
        raise RuntimeError(f'Evaluation failed: {out}')
    return read_json(out/'summary.json')


def cleared(result, label, targets):
    rows = [result['per_level'][t][f'{label}/sample'] for t in targets]
    return [t for t, p in zip(targets, rows) if p['episodes'] and p['wins'] / p['episodes'] >= .5]


def arm_score(result, label, targets):
    rows = [result['per_level'][t][f'{label}/sample'] for t in targets]
    return [len(cleared(result, label, targets)), sum(p['wins'] for p in rows),
            round(sum(p['mean_joint_progress'] or 0. for p in rows), 4)]


def reached(summary, budget, before=0):
    """A training attempt's last checkpoint when its batch is finished: complete, or stopped once the steps of this and
    earlier attempts reached the budget (a batch an earlier plan trained with a larger budget); otherwise None."""
    status = summary.get('status')
    if status == 'complete' or (status == 'stopped' and before + summary.get('steps_added', 0) >= budget):
        return summary.get('latest_checkpoint')
    return None


def cap_batch(directory, budget):
    """Ask a running batch to stop at its next update once it has trained budget steps. True if asked now."""
    summary = read_json(Path(directory)/'training_summary.json')
    stop = Path(directory)/'STOP'
    if summary.get('status') == 'running' and summary.get('steps_added', 0) >= budget and not stop.exists():
        stop.touch()
        return True
    return False


def smoke_test(out, explorers, log):
    """Two short runs: train from mixed with archived starts and an explorer, then continue from that checkpoint and
    archive, as the next batch would. Returns what they did; raises if either fails."""
    first = out/f'smoke_{time.strftime("%H%M%S")}'
    cmd = [sys.executable, '-m', 'frontier_ippo.train', '--targets', 'forest_03', '--review', 'forest_06_1', *SMOKE_ARGS,
           '--steps', 1536, '--critic-warmup', 256, '--explorers', min(1, explorers), '--out', first]
    code = run(cmd, log)
    summary = read_json(first/'training_summary.json')
    if code != 0 or summary.get('status') != 'complete':
        raise SystemExit(f'Smoke test failed; see {log}.')
    second = first.with_name(first.name + '_chain')
    cmd = [sys.executable, '-m', 'frontier_ippo.train', '--targets', 'forest_03', '--review', 'forest_06_1', *SMOKE_ARGS,
           '--steps', 256, '--explorers', 0, '--init', summary['latest_checkpoint'], '--archive', first/'archive.json',
           '--out', second]
    code = run(cmd, log)
    chained = read_json(second/'training_summary.json')
    if code != 0 or chained.get('status') != 'complete':
        raise SystemExit(f'Smoke test (continuing a batch) failed; see {log}.')
    return dict(directories=[str(first), str(second)], starts=summary['starts'], replay_steps=summary['replay_steps'],
                explore_reports=summary['explore_reports'], episodes=summary['episodes_completed'],
                worker_errors=summary['worker_errors'] + chained['worker_errors'],
                steps_per_second=round(summary['steps_per_second'], 1), archive=summary['archive'],
                chained_starts=chained['starts'])


def smoke_enabling(out, log):
    path = out/f'smoke_enabling_{time.strftime("%H%M%S")}'
    cmd = [sys.executable, '-m', 'frontier_ippo.train', '--targets', SMOKE_ENABLING_LEVEL, '--review', 'forest_06_1', *SMOKE_ARGS,
           '--steps', 768, '--critic-warmup', 256, '--explorers', 0, '--enabling', *NOWALL, '--out', path]
    code = run(cmd, log)
    summary = read_json(path/'training_summary.json')
    if code != 0 or summary.get('status') != 'complete':
        raise SystemExit(f'Smoke test of the enabling credit failed; see {log}.')
    return dict(directory=str(path), episodes=summary['episodes_completed'], enabling=summary.get('enabling'),
                nowall=summary.get('nowall'), worker_errors=summary['worker_errors'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--wait-log', type=Path, help='Wait until this run_diagnosis.py log reports all done or incomplete.')
    parser.add_argument('--after-pid', type=int, help='Wait until this process (an earlier plan) has exited.')
    parser.add_argument('--skip-smoke', action='store_true', help='Skip the short test runs.')
    parser.add_argument('--skip-baseline', action='store_true')
    parser.add_argument('--envs', type=int, default=6)
    parser.add_argument('--explorers', type=int, default=1)
    parser.add_argument('--eval-workers', type=int, default=6)
    parser.add_argument('--eval-episodes', type=int, default=4)
    args = parser.parse_args()
    out = args.out or new_directory('ippo_levels_run_frontier_plan')
    out.mkdir(parents=True, exist_ok=True)
    log = out/'plan.log'

    def stop_requested():
        return (out/'STOP').exists()

    if args.wait_log:
        print(now(), 'waiting for', args.wait_log, flush=True)
        while not re.search(r'all done|incomplete:', args.wait_log.read_text(encoding='utf-8') if args.wait_log.exists() else ''):
            if stop_requested():
                return
            time.sleep(60)
    if args.after_pid:
        print(now(), 'waiting for process', args.after_pid, flush=True)
        budgets = {A['name']: A['steps'], B['name']: B['steps'], **{f'C_{arm}': C_STEPS for arm in ARMS}}
        while alive(args.after_pid):
            for name, budget in budgets.items():
                if cap_batch(out/name, budget):
                    print(now(), f'{name} reached {budget} steps; asked it to stop', flush=True)
            time.sleep(60)
        if (out/'STOP.handoff').exists():
            for name in ('STOP', 'STOP.handoff'):
                (out/name).unlink(missing_ok=True)
            print(now(), 'took over from process', args.after_pid, flush=True)
    status_path = out/'plan_status.json'  # read only now: an earlier plan may have written it while this one waited
    status = read_json(status_path) or dict(steps={}, review=list(REVIEW))
    steps = status['steps']

    def save():
        tmp = status_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(status, indent=1), encoding='utf-8')
        tmp.replace(status_path)

    def train_batch(name, targets, budget, init, archive, extra):
        """Train one batch with one resume attempt. Returns the final checkpoint, or None when stopped."""
        directory = out/name
        attempts = [directory, directory.with_name(name + '_resumed')]
        before = 0
        for attempt, path in enumerate(attempts):
            summary = read_json(path/'training_summary.json')
            finished = reached(summary, budget, before)
            if finished:
                return finished
            before += summary.get('steps_added', 0)
            if path.exists():
                continue  # an unfinished earlier try (train.py never reuses a directory); the next attempt resumes it
            todo, start, source = budget, init, archive
            if attempt:
                earlier = read_json(attempts[0]/'training_summary.json')
                start = earlier.get('latest_checkpoint') or init
                todo = max(2, budget - earlier.get('steps_added', 0))
                source = str(attempts[0]/'archive.json') if (attempts[0]/'archive.json').exists() else archive
            cmd = [sys.executable, '-m', 'frontier_ippo.train', '--targets', *targets, '--review', *status['review'],
                   '--init', start, '--steps', todo, '--envs', args.envs, '--explorers', args.explorers, '--out', path, *extra]
            if source:
                cmd += ['--archive', source]
            code = run(cmd, out/f'{name}.log')
            summary = read_json(path/'training_summary.json')
            if code == 0 and summary.get('status') == 'complete':
                return summary['latest_checkpoint']
            if summary.get('status') == 'stopped' or stop_requested():
                return None
        steps[name] = dict(failed=now())
        save()
        raise SystemExit(f'Batch {name} failed twice; see {out/(name + ".log")}.')

    def archive_of(checkpoint):
        return str(Path(checkpoint).parent.parent/'archive.json')

    status.setdefault('started', now())
    save()
    if not args.skip_smoke and not steps.get('smoke', {}).get('finished') and not stop_requested():
        print(now(), 'smoke test', flush=True)
        steps['smoke'] = dict(started=now(), finished=None, **smoke_test(out, args.explorers, out/'smoke.log'))
        steps['smoke']['finished'] = now()
        save()
    if not args.skip_baseline and 'baseline' not in steps and not stop_requested():
        result = evaluate(out/'eval_baseline', {'mixed': MIXED}, A['targets'] + REVIEW, args.eval_episodes, 'both',
                          args.eval_workers, log)
        steps['baseline'] = dict(finished=now(), overall=result['overall'])
        save()

    # A: finishing levels, team reward only.
    if not steps.get(A['name'], {}).get('final'):
        if stop_requested():
            return
        final = train_batch(A['name'], A['targets'], A['steps'], str(MIXED), None, [])
        if final is None:
            return
        result = evaluate(out/f"eval_{A['name']}", {'frontier': final}, A['targets'] + status['review'], args.eval_episodes,
                          'sample', args.eval_workers, log)
        done = cleared(result, 'frontier', A['targets'])
        status['review'] = status['review'] + done
        steps[A['name']] = dict(finished=now(), final=final, archive=archive_of(final), cleared=done, overall=result['overall'])
        save()
    previous, archive = steps[A['name']]['final'], steps[A['name']]['archive']

    # Checks that need no long training: the enabling credit in a real game, and the demonstrations as a reference.
    if not args.skip_smoke and not steps.get('smoke_enabling', {}).get('finished') and not stop_requested():
        print(now(), 'smoke test of the enabling credit', flush=True)
        steps['smoke_enabling'] = dict(finished=now(), **smoke_enabling(out, out/'smoke.log'))
        save()
    if not steps.get('demo_control', {}).get('finished') and not stop_requested():
        target = out/'demo_control'
        code = run([sys.executable, COOP/'demo_control.py', target], out/'demo_control.log')
        report = read_json(target/'summary.json')
        # A failed reference is reported but does not hold up training.
        steps['demo_control'] = dict(finished=now(), returncode=code, summary=report.get('overall'))
        save()

    # C: the same mechanism levels and steps from A's result, with and without the enabling credit.
    if 'C_selection' not in steps:
        finals = {}
        for arm, extra in ARMS.items():
            name = f'C_{arm}'
            if steps.get(name, {}).get('final'):
                finals[arm] = steps[name]['final']
                continue
            if stop_requested():
                return
            final = train_batch(name, C_TARGETS, C_STEPS, previous, archive, [*extra, *NOWALL])
            if final is None:
                return
            steps[name] = dict(finished=now(), final=final, archive=archive_of(final), reward='enabling' if extra else 'team',
                               distance='no-wall')
            save()
            finals[arm] = final
        if stop_requested():
            return
        result = evaluate(out/'eval_C', finals, C_TARGETS + status['review'], args.eval_episodes, 'sample', args.eval_workers,
                          log, cooperation=True)
        scores = {arm: arm_score(result, arm, C_TARGETS) for arm in ARMS}
        winner = max(ARMS, key=lambda arm: (scores[arm], arm == 'enabling'))
        done = cleared(result, winner, C_TARGETS)
        status['review'] = status['review'] + done
        steps['C_selection'] = dict(finished=now(), scores=scores, winner=winner, final=finals[winner],
                                    archive=archive_of(finals[winner]), extra=ARMS[winner], cleared=done,
                                    overall=result['overall'])
        save()
    previous, archive = steps['C_selection']['final'], steps['C_selection']['archive']

    # B: early-hazard levels from the chosen arm, with its reward.
    if not steps.get(B['name'], {}).get('final'):
        if stop_requested():
            return
        final = train_batch(B['name'], B['targets'], B['steps'], previous, archive, [*steps['C_selection']['extra'], *NOWALL])
        if final is None:
            return
        result = evaluate(out/f"eval_{B['name']}", {'frontier': final}, B['targets'] + status['review'], args.eval_episodes,
                          'sample', args.eval_workers, log, cooperation=True)
        done = cleared(result, 'frontier', B['targets'])
        status['review'] = status['review'] + done
        steps[B['name']] = dict(finished=now(), final=final, archive=archive_of(final), cleared=done, overall=result['overall'])
        save()
    previous = steps[B['name']]['final']

    if 'final' not in steps and not stop_requested():
        levels = REVIEW + A['targets'] + C_TARGETS + B['targets']
        models = {'mixed': str(MIXED), 'frontier': previous}
        trained = evaluate(out/'eval_final_train', models, levels, args.eval_episodes, 'sample', args.eval_workers, log,
                           cooperation=True)
        held_out = evaluate(out/'eval_final_validation', models, VALIDATION, args.eval_episodes, 'sample', args.eval_workers,
                            log, cooperation=True)
        steps['final'] = dict(finished=now(), checkpoint=previous, train=trained['overall'], validation=held_out['overall'])
        save()
    if 'coop_final' not in steps and not stop_requested():
        target = out/'coop_final'
        pairs = {'final_final': (previous, previous), 'final_random': (previous, 'random'), 'random_final': ('random', previous),
                 'final_idle': (previous, 'idle'), 'idle_final': ('idle', previous),
                 'mixed_idle': (str(MIXED), 'idle'), 'idle_mixed': ('idle', str(MIXED))}
        cmd = [sys.executable, COOP/'run_pairs.py', target] + [f'{k}={f},{w}' for k, (f, w) in pairs.items()] + \
              ['--levels', *COOP_LEVELS]
        code = run(cmd, out/'coop_final.log')
        if code == 0:
            run([sys.executable, COOP/'partner_report.py', target, '--baseline', COOP, '--demos', out/'demo_control',
                 '--levels', *COOP_LEVELS], out/'coop_final.log')
        steps['coop_final'] = dict(finished=now(), returncode=code, directory=str(target))
        save()
    print(now(), 'plan complete', flush=True)


if __name__ == '__main__':
    main()
