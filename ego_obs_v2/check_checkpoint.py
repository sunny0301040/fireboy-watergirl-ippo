"""Which observation was a checkpoint trained with? A read-only check of IndependentPPO checkpoints (ippo_core.py).

Usage: python -m ego_obs_v2.check_checkpoint PATH [PATH ...] [--expect v2|v2-ego3|ego|ego3] [--json]
PATH is a .pt checkpoint, a directory (every .pt file below it) or LABEL=CHECKPOINT as given to the evaluators.

A checkpoint trained with ego_obs_v2.train (or ego_obs_v2.train_levels) has the same feature names and the same
environment_fingerprint as one trained with features.EgocentricEncoder, so frontier_ippo.evaluate and
evaluate_levels.py load either without complaint and always feed the original observation. Only run_config tells
them apart: ego_obs_v2.tag() adds observation_reader and the sha256 of the package files the observation came from.
Versions reported:
  ego_obs_v2    observation_reader is 'ego_obs_v2.live_parts' and the feature names are the 354 ego names. 'current'
                when the recorded sha256 equal today's live_parts.js, static_parts.js, encoder.py and env.py;
                otherwise the files that differ are listed (an earlier ego_obs_v2, whose observation is not today's).
  ego_obs_v2_ego3  the same with ego_obs_v2's 468 ego3 names (ego_obs_v2.train_levels --observation ego3), or with
                436 or 448 (earlier ego_obs_v2 versions, before the angle or the air stream inputs: never current);
  ego           the original 354-value ego observation (features.EgocentricEncoder);
  ego3          the original 436-value ego3 observation (features.EgocentricEncoder with devices=True); the
                ego_obs_v2 entry points carry it over to the 468 inputs when they load it (ego_obs_v2.levels.carry);
  ego2, ...     another observation features.observation_of knows (ego2: the ego observation plus subgoals);
  other         anything else (forest01's level-specific observation, for example);
  inconsistent  an unknown observation_reader, or one whose feature names are neither ego's nor ego3's;
  unsupported   a file in another trainer's format (no firewater.ippo.v1 schema, e.g. firewater.lift_options.v1);
  unreadable    a file torch.load cannot read.
For an ego_obs_v2 checkpoint the check follows run_config.init (frontier_ippo) or weights_from (train_levels.py)
back while the starting checkpoint exists and is ego_obs_v2, so a run fine-tuned from an ego or ego3 checkpoint shows
the step from which it saw the new observation.
The environment fingerprint (workflow_utils.environment_fingerprint) is compared with today's files too.
Exit status: 1 when a file is unreadable, or with --expect when a checkpoint is not that version
(v2, v2-ego3: ego_obs_v2 with today's package files; ego, ego3: the original observation); otherwise 0.
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import torch

from features import egocentric_names, observation_names, observation_of
from workflow_utils import environment_fingerprint

from ego_obs_v2 import NAME, tag
from ego_obs_v2.encoder import angle_names, observation_names as live_names

SCHEMA = 'firewater.ippo.v1'
V2 = 'ego_obs_v2'
V2_EGO3 = 'ego_obs_v2_ego3'
LIVE = (V2, V2_EGO3)
LABELS = {
    V2: 'ego_obs_v2（新觀測，354 維 ego）',
    V2_EGO3: 'ego_obs_v2＋ego3（新觀測，468 維 ego3）',
    'ego': 'ego（原本的 features.EgocentricEncoder）',
    'ego3': 'ego3（原本的 features.EgocentricEncoder，436 維）',
    'ego2': 'ego2（ego 加子目標特徵，ego_obs_v2 不適用）',
    'other': '其他（不是 ego 或 ego3，ego_obs_v2 不適用）',
    'inconsistent': '不一致',
    'unsupported': '其他格式（不是 IndependentPPO 檢查點）',
    'unreadable': '無法讀取',
}
SHORT = {'ego': 'ego', 'ego3': 'ego3', 'ego2': 'ego2', 'other': '其他觀測', 'inconsistent': '不一致', 'unsupported': '其他格式',
         'unreadable': '無法讀取'}


class OtherFormat(ValueError):
    """A torch file that is not an IndependentPPO checkpoint; args[0] is its schema, if any."""
EVALUATE = {
    V2: 'python -m ego_obs_v2.evaluate',
    V2_EGO3: 'python -m ego_obs_v2.evaluate_levels',
    'ego': 'python -m frontier_ippo.evaluate 或 evaluate_levels.py（用 ego_obs_v2 的評估則是在新觀測下測，和訓練時不同）',
    'ego3': 'evaluate_levels.py（用 ego_obs_v2.evaluate_levels 會先轉成 468 維，在新觀測下測，和訓練時不同）',
}


@lru_cache(maxsize=None)
def current_package():
    return tag()['observation_reader_sha256']


@lru_cache(maxsize=None)
def current_environment():
    return environment_fingerprint()


def differing(now, then):
    return sorted(name for name in set(now) | set(then) if now.get(name) != then.get(name))


def load(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(data, dict):
        raise OtherFormat(type(data).__name__)
    if data.get('schema_version') != SCHEMA:
        raise OtherFormat(str(data.get('schema_version') or data.get('schema') or 'no schema'))
    return data


def version_of(data):
    names = list(data.get('feature_names') or [])
    reader = (data.get('run_config') or {}).get('observation_reader')
    if reader is None:
        if names == egocentric_names():
            return 'ego'
        kind = observation_of(names)  # 'ego2' (and 'ego3' where features.py has it); 'forest01' for anything else
        return 'other' if kind == 'forest01' else kind
    if reader == NAME and names == egocentric_names():
        return V2
    plain = observation_names('ego3')  # today's 468; 448 before the air stream inputs, 436 before the angle inputs
    ego3 = (live_names('ego3'), plain, plain[:-1] + angle_names() + plain[-1:])
    return V2_EGO3 if reader == NAME and names in ego3 else 'inconsistent'


def v2_origin(path, data, limit=50):
    """Where the ego_obs_v2 training began: follow run_config.init (frontier_ippo) or weights_from (train_levels.py)
    while the starting checkpoint is ego_obs_v2."""
    seen = {Path(path).resolve()}
    for _ in range(limit):
        cfg = data.get('run_config') or {}
        levels = cfg.get('trainer') == 'train_levels.py'  # it records no start_steps: --resume keeps the step count
        start, init = (None, cfg.get('weights_from')) if levels else (cfg.get('start_steps'), cfg.get('init'))
        if not init:
            return dict(v2_from_step=0 if start is None and levels else start, init=None, init_version=None)
        parent_path = Path(init)
        if not parent_path.is_file():
            return dict(v2_from_step=start, init=str(parent_path), init_version='missing')
        if parent_path.resolve() in seen:
            return dict(v2_from_step=None, init=str(parent_path), init_version='cycle')
        seen.add(parent_path.resolve())
        try:
            parent = load(parent_path)
        except OtherFormat as error:
            return dict(v2_from_step=start, init=str(parent_path), init_version='unsupported', error=str(error))
        except Exception as error:  # noqa: BLE001 - reported, not raised
            return dict(v2_from_step=start, init=str(parent_path), init_version='unreadable', error=str(error))
        version = version_of(parent)
        if start is None and levels:
            start = parent.get('steps') if cfg.get('resume') else 0
        if version not in LIVE:
            return dict(v2_from_step=start, init=str(parent_path), init_version=version, init_steps=parent.get('steps'))
        data = parent
    return dict(v2_from_step=None, init=None, init_version='too long')


def check(path):
    path = Path(path)
    if not path.is_file():
        return dict(path=str(path), version='unreadable', error='找不到檔案')
    try:
        data = load(path)
    except OtherFormat as error:
        return dict(path=str(path), version='unsupported', schema=str(error))
    except Exception as error:  # noqa: BLE001 - one bad file must not stop the others
        first = str(error).strip().splitlines()[0] if str(error).strip() else ''
        first = first if len(first) <= 120 else first[:117] + '...'
        return dict(path=str(path), version='unreadable', error=f'{type(error).__name__}: {first}')
    cfg = data.get('run_config') or {}
    version = version_of(data)
    fingerprint = cfg.get('environment_fingerprint')
    out = dict(path=str(path), version=version, steps=data.get('steps'), obs_dim=data.get('obs_dim'),
               trainer=cfg.get('trainer'),
               environment_differs=None if not fingerprint else differing(current_environment(), fingerprint))
    if version in LIVE:
        out['package_differs'] = differing(current_package(), cfg.get('observation_reader_sha256') or {})
        out['origin'] = v2_origin(path, data)
    elif version == 'inconsistent':
        out['observation_reader'] = cfg.get('observation_reader')
    return out


def matches(result, expect):
    if expect in ('v2', 'v2-ego3'):
        return result['version'] == {'v2': V2, 'v2-ego3': V2_EGO3}[expect] and not result['package_differs']
    return result['version'] == expect


def checkpoints(args):
    out = []
    for arg in args:
        path = Path(arg)
        if not path.exists() and '=' in arg:  # LABEL=CHECKPOINT, as the evaluators take it
            path = Path(arg.split('=', 1)[1])
        out += sorted(path.rglob('*.pt')) if path.is_dir() else [path]
    return out


def steps_text(value):
    return '?' if value is None else f'{value:,}'


def describe(result):
    lines = [result['path']]
    version = result['version']
    if version == 'unreadable':
        return lines + [f"  無法讀取：{result['error']}"]
    if version == 'unsupported':
        return lines + [f"  其他格式（{result['schema']}），不是 IndependentPPO 檢查點，略過"]
    label = LABELS.get(version, f'{version}（不是 ego 或 ego3，ego_obs_v2 不適用）')
    if version == V2_EGO3 and result['obs_dim'] != len(live_names('ego3')):
        label = {436: 'ego_obs_v2＋ego3（新觀測加角度欄位之前的版本，436 維）',
                 448: 'ego_obs_v2＋ego3（新觀測加氣流欄位之前的版本，448 維）'}.get(result['obs_dim'], label)
    if version in LIVE:
        differs = result['package_differs']
        label += '，和目前的 ego_obs_v2 相同' if not differs else f"，較早的版本（{'、'.join(differs)} 不同）"
    elif version == 'inconsistent':
        label += f"（run_config 有 observation_reader={result['observation_reader']!r}，但特徵不是 ego 或 ego3）"
    lines.append(f'  觀測：{label}')
    lines.append(f"  步數：{steps_text(result['steps'])}，訓練程式：{result['trainer'] or '未記錄'}")
    origin = result.get('origin')
    if origin:
        kind = origin['init_version']
        if origin['init'] is None:
            lines.append(f"  v2 訓練從第 {steps_text(origin['v2_from_step'])} 步開始（run_config 沒有記錄起點）")
        elif kind in ('missing', 'unreadable', 'unsupported', 'cycle', 'too long'):
            reason = {'missing': '找不到', 'unreadable': '無法讀取', 'unsupported': '是其他格式', 'cycle': '起點互相循環',
                      'too long': '起點鏈太長'}[kind]
            lines.append(f"  v2 訓練從第 {steps_text(origin['v2_from_step'])} 步開始，起點檔案{reason}：{origin['init']}")
        else:
            lines.append(f"  v2 訓練從第 {steps_text(origin['v2_from_step'])} 步開始，起點 {origin['init']}"
                         f"（{kind}，{steps_text(origin.get('init_steps'))} 步）")
    differs = result['environment_differs']
    env = '未記錄' if differs is None else '和目前相同' if not differs else f"不同，訓練之後改過：{'、'.join(differs)}"
    lines.append(f'  環境指紋：{env}')
    evaluate = EVALUATE.get(version, '不適用 ego_obs_v2 的評估')
    if version in LIVE and result['package_differs']:
        evaluate += '（它用的是目前版本的 ego_obs_v2，觀測和訓練時不同）'
    lines.append(f'  評估：{evaluate}')
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('paths', nargs='+', help='Checkpoints, directories or LABEL=CHECKPOINT.')
    parser.add_argument('--expect', choices=('v2', 'v2-ego3', 'ego', 'ego3'), help='Exit 1 unless every checkpoint is this version.')
    parser.add_argument('--json', action='store_true', help='Print the results as JSON.')
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors='replace')
    sys.stderr.reconfigure(errors='replace')
    files = checkpoints(args.paths)
    if not files:
        parser.error('No checkpoint found.')
    results = [check(path) for path in files]
    failed = [r for r in results if r['version'] == 'unreadable' or (args.expect and not matches(r, args.expect))]
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        for result in results:
            print('\n'.join(describe(result)))
        counts = {}
        for result in results:
            key = SHORT.get(result['version'], result['version'])
            if result['version'] in LIVE:
                name = 'ego_obs_v2' if result['version'] == V2 else 'ego_obs_v2＋ego3'
                key = f'{name}（目前版本）' if not result['package_differs'] else f'{name}（較早版本）'
            counts[key] = counts.get(key, 0) + 1
        print(f"\n共 {len(results)} 個：" + '、'.join(f'{k} {n}' for k, n in counts.items()))
    sys.stdout.flush()
    if failed:
        what = f'不符合 --expect {args.expect}' if args.expect else '無法讀取'
        print(f'{what}：{len(failed)} 個', file=sys.stderr)
        for result in failed:
            print(f"  {result['path']}（{SHORT.get(result['version'], result['version'])}）", file=sys.stderr)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
