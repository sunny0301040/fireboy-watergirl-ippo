"""Build summary.xlsx: the numbers behind README.md, gathered into one Excel workbook.

Reads data/ (the snapshot of the training run folders next to this file) and
level_evaluation/coop_diag/analysis.json, and writes summary.xlsx next to this file. Three sheets copy numbers that
README.md took from elsewhere (the project README and the runs' reports); every other sheet is computed here.
Needs openpyxl, which the project's requirements do not list:

    pip install openpyxl
    python level_evaluation/training_report/build_summary.py
"""
import csv
import datetime
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE / 'data'
OUT = HERE / 'summary.xlsx'
PURE = DATA / 'ippo_levels_run_20261217_213957_902102'
BC = DATA / 'ippo_levels_run_20261218_073525_477484'
PLAN = DATA / 'ippo_levels_run_frontier_plan'
COOP = REPO / 'level_evaluation' / 'coop_diag' / 'analysis.json'
BIN = 200_000  # training curve bin, in environment steps; README.md's chart groups the episodes the same way

RUNS = [  # (name, method, folder under data/, note); smoke tests are left out
    ('純 IPPO 主線', '純 IPPO，隨機初始化', 'ippo_levels_run_20261217_213957_902102', '從零訓練 100 萬步'),
    ('BC＋IPPO 主線', 'BC＋IPPO：先模仿 forest_01 的 10 局示範', 'ippo_levels_run_20261218_073525_477484',
     '停在 963,072 步，紀錄停在 running；最後存檔 960,000 步'),
    ('team', '純 IPPO 續訓', 'ippo_levels_run_team_20261218_122049', '從純 IPPO 主線的 1,000,000 步續訓'),
    ('refine', '純 IPPO 續訓', 'ippo_levels_run_refine_20261219_0452', '起點是 finish 的 1,766,464 步；finish 的資料夾不在 data/'),
    ('mixed', '純 IPPO 續訓', 'ippo_levels_run_mixed_20261219_1119', '目前最好的純 IPPO'),
    ('skills', '純 IPPO 續訓', 'ippo_levels_run_skills_20261219_1633', '從 mixed 續訓'),
    ('consolidation', '純 IPPO 續訓', 'ippo_levels_run_skills_20261219_1633/consolidation', '從 mixed 續訓'),
    ('frontier A_finish', '純 IPPO 續訓（frontier 計畫 A 批次）', 'ippo_levels_run_frontier_plan/A_finish',
     '計畫的預算是 200,000 步，用完後由計畫停止'),
    ('frontier C_enabling', '純 IPPO 續訓（frontier C 批次：替隊友開路的一方有額外功勞）',
     'ippo_levels_run_frontier_plan/C_enabling', 'C 批次勝出，是 B 批次的起點'),
    ('frontier C_control', '純 IPPO 續訓（frontier C 批次：對照組）', 'ippo_levels_run_frontier_plan/C_control', ''),
    ('frontier B_hazards', '純 IPPO 續訓（frontier B 批次第一段，沿用替隊友開路的功勞）',
     'ippo_levels_run_frontier_plan/B_hazards', '12-21 03:23–09:19；電腦只能跑到 9:30，所以在 183,040 步存檔停下'),
    ('frontier B_hazards_resumed', '純 IPPO 續訓（frontier B 批次續練）', 'ippo_levels_run_frontier_plan/B_hazards_resumed',
     '12-21 15:44–18:56，從第一段的存檔練完剩下的 66,960 步；最後的權重是 frontier 計畫的最終模型'),
]
A_TARGETS = ['forest_03', 'forest_03_1', 'forest_12_1']
C_TARGETS = ['forest_20', 'forest_27', 'forest_27_1', 'forest_31', 'forest_11']
B_TARGETS = ['forest_01', 'forest_06', 'forest_10', 'forest_14', 'forest_23', 'forest_28', 'forest_32_1']

TITLE = Font(bold=True, size=13)
NOTE = Font(italic=True, color='555555')
HEAD = Font(bold=True)
HEAD_FILL = PatternFill('solid', fgColor='DDE7F3')
STEPS, PROGRESS, RATE, HOURS = '#,##0', '0.000', '0.0%', '0.00'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def csv_rows(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def is_true(value):
    return str(value).strip().lower() in ('true', '1')


def number(text):
    """CSV text to the value Excel should hold: number, TRUE/FALSE, text, or an empty cell."""
    if text is None or text == '':
        return None
    if text in ('True', 'False'):
        return text == 'True'
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def relative(path):
    """Run files hold absolute paths on the training machine; keep the part from the run folder on."""
    parts = re.split(r'[\\/]+', str(path))
    for i, part in enumerate(parts):
        if part.startswith('ippo_levels_run_'):
            return '/'.join(parts[i:])
    return parts[-1]


def step_of(path):
    found = re.search(r'step_0*(\d+)', str(path or ''))
    return int(found.group(1)) if found else None


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def text_width(value):
    return sum(2 if ord(c) > 0x2E80 else 1 for c in ('' if value is None else str(value)))


class Sheet:
    """Writes titled tables one under another and sizes the columns to what the tables hold."""

    def __init__(self, workbook, title, first=False):
        self.ws = workbook.active if first else workbook.create_sheet()
        self.ws.title = title
        self.row, self.widths = 1, {}

    def put(self, row, col, value, fmt=None, font=None, fill=None, wrap=False):
        if isinstance(value, str):
            value = ILLEGAL_CHARACTERS_RE.sub('', value)[:32000]
        cell = self.ws.cell(row, col)
        cell.value = value
        if isinstance(value, str) and value.startswith('='):
            cell.data_type = 's'  # text, not a formula
        if fmt and isinstance(value, (int, float)) and not isinstance(value, bool):
            cell.number_format = fmt
        if font:
            cell.font = font
        if fill:
            cell.fill = fill
        if wrap:
            cell.alignment = Alignment(wrap_text=True, vertical='top')

    def line(self, value='', font=None):
        self.put(self.row, 1, value, font=font)
        self.row += 1

    def table(self, title, header, rows, note=None, formats=None, cap=48):
        if title:
            self.line(title, TITLE)
        if note:
            self.line(note, NOTE)
        top = self.row
        for j, name in enumerate(header, 1):
            self.put(top, j, name, font=HEAD, fill=HEAD_FILL, wrap=True)
            self.widths[j] = max(self.widths.get(j, 0), min(text_width(name), 22))
        for i, values in enumerate(rows, 1):
            for j, value in enumerate(values, 1):
                self.put(top + i, j, value, fmt=(formats or {}).get(header[j - 1]), wrap=text_width(value) > cap)
                self.widths[j] = max(self.widths.get(j, 0), min(text_width(value), cap))
        self.row = top + len(rows) + 2
        return top

    def size(self):
        for j, w in self.widths.items():
            self.ws.column_dimensions[get_column_letter(j)].width = max(8, w + 2)


def overview(wb):
    rows = []
    for name, method, folder, note in RUNS:
        run = DATA / folder
        cfg, summary = load(run / 'config.json'), load(run / 'training_summary.json')
        episodes = csv_rows(run / 'episodes.csv')
        start_from = cfg.get('init') or cfg.get('resume')
        start = step_of(start_from) if start_from else 0
        origin = relative(start_from) if start_from else ('BC 預訓練後開始' if run == BC else '隨機初始化')
        seconds = summary.get('elapsed_seconds')
        cut = sum(e.get('reason') == 'block_cut' for e in episodes)
        rows.append([name, method, folder, origin, start, cfg.get('reward_condition'), cfg.get('seed'), cfg.get('max_steps'),
                     cfg.get('envs'), summary['env_steps'], summary['env_steps'] - start, summary['status'],
                     summary['updates_completed'], len(episodes) - cut, cut,
                     sum(e.get('start') == 'archive' for e in episodes) if 'start' in episodes[0] else None,
                     sum(is_true(e['success']) for e in episodes), seconds / 3600 if seconds else None, note])
    sheet = Sheet(wb, '訓練總覽')
    sheet.table('每次訓練的設定與結果', ['訓練', '方法', '資料夾（data/ 底下）', '起點存檔', '起點步數', '獎勵', '種子', '每局上限（步）',
                                  '平行環境數', '完成步數（累計）', '這次新增步數', '狀態', '更新次數', '打完的局', '區塊結束時被切斷的局',
                                  '從 archive 中途開始的局', '訓練中通關局', '訓練時間（小時）', '備註'],
                rows, note='續訓的步數接著起點往下算。局數和通關取自 episodes.csv；refine、mixed、skills、consolidation 分區塊訓練，每個區塊結束時沒打完的局另外列。'
                           'frontier 批次有些局從 archive 裡的中途狀態開始。各次訓練的關卡組合和設定不同，訓練中通關數不能互相比較，比較模型請看評估。smoke 測試沒有列入。'
                           'B_hazards_paused_0020 是 12-21 00:19 開始、跑了 1,280 步就暫停的嘗試；B 批次 03:23 從 C 的權重重新開始，沒有沿用它，所以也沒有列入。',
                formats={'起點步數': STEPS, '完成步數（累計）': STEPS, '這次新增步數': STEPS, '更新次數': STEPS, '打完的局': STEPS,
                         '訓練時間（小時）': HOURS})
    sheet.ws.freeze_panes = 'B4'
    sheet.size()
    return rows


def main_line_facts(run):
    cfg, summary = load(run / 'config.json'), load(run / 'training_summary.json')
    episodes = csv_rows(run / 'episodes.csv')
    wins = [e for e in episodes if is_true(e['success'])]
    progress = [float(e['progress']) for e in episodes if e['progress'] not in ('', None)]
    return dict(cfg=cfg, summary=summary, episodes=episodes, wins=wins, progress=progress,
                by_level=Counter(e['level'] for e in wins), first=int(wins[0]['env_steps']) if wins else None)


def demo_transitions(path):
    with np.load(path) as arrays:
        return arrays['observations'].shape[0]


def main_lines(wb):
    pure, bc = main_line_facts(PURE), main_line_facts(BC)
    validation = load(PURE / 'validation.json')
    levels = validation['levels']
    v_eps = sum(level['summary']['episodes'] for level in levels)
    v_wins = sum(level['summary']['success'] for level in levels)
    v_died = sum(level['summary']['died'] for level in levels)
    v_path = mean(level['summary']['mean_path_progress'] for level in levels)
    fire, water = demo_transitions(BC / 'bc_fireboy.npz'), demo_transitions(BC / 'bc_watergirl.npz')
    wins_text = lambda f: f"{len(f['wins'])}／{len(f['episodes']):,} 局" + (
        '（' + '、'.join(f'{Path(k).stem} {v} 局' for k, v in f['by_level'].most_common()) + '）' if f['wins'] else '')
    rows = [
        ['資料夾', PURE.name, BC.name, ''],
        ['起點', '隨機初始化', f'先模仿 forest_01 的 10 局示範（Fireboy {fire} 筆、Watergirl {water} 筆）', '示範筆數取自 bc_*.npz'],
        ['獎勵', pure['cfg']['reward_condition'], bc['cfg']['reward_condition'], ''],
        ['種子', pure['cfg']['seed'], bc['cfg']['seed'], ''],
        ['訓練關數', len(pure['cfg']['levels']), len(bc['cfg']['levels']), ''],
        ['每局上限（步）', pure['cfg']['max_steps'], bc['cfg']['max_steps'], '一步是 8 個遊戲畫格'],
        ['完成步數', pure['summary']['env_steps'], bc['summary']['env_steps'], ''],
        ['狀態', pure['summary']['status'], bc['summary']['status'] + '（沒有跑完，最後存檔 960,000 步）', 'training_summary.json'],
        ['更新次數', pure['summary']['updates_completed'], bc['summary']['updates_completed'], ''],
        ['訓練局數', len(pure['episodes']), len(bc['episodes']),
         f"episodes.csv 的列數；BC＋IPPO 的 training_summary.json 記 {bc['summary']['episodes_completed']:,} 局"],
        ['訓練中通關', wins_text(pure), wins_text(bc), ''],
        ['第一次通關（訓練步數）', pure['first'], bc['first'], ''],
        ['訓練中平均進度（全部）', mean(pure['progress']), mean(bc['progress']), 'episodes.csv 的 progress'],
        ['訓練中平均進度（最後 100 局）', mean(pure['progress'][-100:]), mean(bc['progress'][-100:]), ''],
        ['validation 通關（6 關 × 5 局）', f'{v_wins}/{v_eps}', '沒有做過', '亂按在同 6 關也是 0/30'],
        ['validation 死亡局', f'{v_died}/{v_eps}', '', '亂按 10/30'],
        ['validation 平均路徑進度', v_path, '', '亂按 0.2858（取自純 IPPO 的 REPORT.md）'],
        ['訓練時間（小時）', pure['summary']['elapsed_seconds'] / 3600, bc['summary']['elapsed_seconds'] / 3600, ''],
    ]
    sheet = Sheet(wb, '主線比較')
    top = sheet.table('兩條從零訓練的 100 萬步主線（seed 2029）', ['項目', '純 IPPO', 'BC＋IPPO', '說明'], rows,
                      note='兩條線的種子、V8 獎勵、354 維 ego 觀測、36 個訓練關和每局 2,000 步上限都相同，差別只在 BC＋IPPO 先模仿示範。')
    for offset, row in enumerate(rows, 1):
        fmt = PROGRESS if '進度' in row[0] else HOURS if '小時' in row[0] else '0' if row[0] == '種子' else STEPS
        for col in (2, 3):
            if isinstance(row[col - 1], (int, float)):
                sheet.ws.cell(top + offset, col).number_format = fmt
    sheet.size()
    return dict(pure=pure, bc=bc, validation=(v_wins, v_eps, v_died, v_path), demos=(fire, water))


def curves(wb, facts):
    def binned(rows, key='env_steps'):
        out = {}
        for row in rows:
            out.setdefault((int(row[key]) - 1) // BIN, []).append(row)
        return out

    def label(b, last):
        return f'{b * BIN:,}–{min((b + 1) * BIN, last):,}'

    pure_eps, bc_eps = binned(facts['pure']['episodes']), binned(facts['bc']['episodes'])
    last = {'pure': facts['pure']['summary']['env_steps'], 'bc': facts['bc']['summary']['env_steps']}
    rows = []
    for b in sorted(set(pure_eps) | set(bc_eps)):
        line = [label(b, max(last.values()))]
        progress = {}
        for key, eps in (('pure', pure_eps.get(b, [])), ('bc', bc_eps.get(b, []))):
            values = [float(e['progress']) for e in eps if e['progress'] not in ('', None)]
            progress[key] = mean(values)
            line += [len(eps), sum(is_true(e['success']) for e in eps), progress[key],
                     mean(float(e['team_return']) for e in eps if e['team_return'] not in ('', None)),
                     mean(int(e['episode_steps']) for e in eps if e['episode_steps'] not in ('', None))]
        line.append(progress['bc'] - progress['pure'] if None not in progress.values() else None)
        rows.append(line)
    sheet = Sheet(wb, '主線訓練曲線')
    header = ['步數區間', '純IPPO 局數', '純IPPO 通關', '純IPPO 平均進度', '純IPPO 平均回報', '純IPPO 平均每局步數',
              'BC＋IPPO 局數', 'BC＋IPPO 通關', 'BC＋IPPO 平均進度', 'BC＋IPPO 平均回報', 'BC＋IPPO 平均每局步數', '進度差（BC＋IPPO − 純）']
    sheet.table(f'訓練中每 {BIN:,} 步的表現（episodes.csv）', header, rows,
                note=f"依每局結束時的累計步數分組。BC＋IPPO 停在 {last['bc']:,} 步，最後一組不滿 {BIN:,} 步。只有一個種子，差幾個百分點不能當成顯著差異。",
                formats={h: PROGRESS for h in header if '進度' in h} | {h: '0.00' for h in header if '回報' in h} |
                        {h: '0' for h in header if '每局步數' in h})
    episode_rows, rows = rows, []
    pure_up, bc_up = binned(csv_rows(PURE / 'updates.csv')), binned(csv_rows(BC / 'updates.csv'))
    for b in sorted(set(pure_up) | set(bc_up)):
        line = [label(b, max(last.values()))]
        for ups in (pure_up.get(b, []), bc_up.get(b, [])):
            for role in ('fireboy', 'watergirl'):
                line.append(mean(float(u['entropy']) for u in ups if u['role'] == role))
            line += [mean(float(u['value_loss']) for u in ups), mean(float(u['approx_kl']) for u in ups)]
        rows.append(line)
    header = ['步數區間', '純IPPO entropy（火人）', '純IPPO entropy（水人）', '純IPPO value loss', '純IPPO approx KL',
              'BC＋IPPO entropy（火人）', 'BC＋IPPO entropy（水人）', 'BC＋IPPO value loss', 'BC＋IPPO approx KL']
    sheet.table(f'每 {BIN:,} 步的更新指標平均（updates.csv）', header, rows,
                note='兩個角色各有自己的網路，entropy 分開列；value loss 和 KL 是兩個角色的平均。',
                formats={h: '0.0000' for h in header[1:]})
    sheet.size()
    return episode_rows


POOLS = [('before_ippo', '純 IPPO', '初始權重'), ('pure_ippo_step7680', '純 IPPO', '7,680 步'),
         ('pure_ippo_step499200', '純 IPPO', '499,200 步'), ('pure_ippo', '純 IPPO', '1,000,000 步（最終）'),
         ('after_bc', 'BC＋IPPO', 'BC 剛結束'), ('bc_ippo_step7680', 'BC＋IPPO', '7,680 步'),
         ('bc_ippo_step499200', 'BC＋IPPO', '499,200 步')]


def pools(wb):
    rows = []
    for key, line, label in POOLS:
        test = load(BC / 'comparison' / f'{key}_pools.json')
        crossed = test.get('crossed') or {}
        rows.append([line, label, step_of(test['checkpoint']), test['episodes'], test['both_crossed'],
                     crossed.get('fireboy'), crossed.get('watergirl'), test['died_before_both_crossed'], test['max_steps'],
                     test['checkpoint']])
    sheet = Sheet(wb, '過池測試')
    sheet.table('雙人過池測試：BC 教的過池技能有沒有留下來', ['模型', '存檔', '訓練步數', '局數', '兩人都過池', '火人過池', '水人過池',
                                               '兩人都過池前有人死亡', '每局上限（步）', '存檔檔案'], rows,
                note='每個存檔跑 20 局。示範教的是 forest_01 的過池技能。', formats={'訓練步數': STEPS})
    sheet.size()
    return rows


CONTINUATION = [  # copied from README.md (純 IPPO 續訓); sources: the runs' REPORT.md, selection.json and assess.log
    ('從零訓練終點', 1_000_000, 0, 18, 0, 30, 0, 'V8 獎勵'),
    ('team', 1_668_160, 6, 18, 0, 30, 8, '再練 100 萬步後事後選出；最終的 2,000,000 步是 0/18'),
    ('refine', 1_791_040, 17, 30, 0, 30, 9, '從 finish 1,766,464（14/30）集中練 8 關；報告建議當研究基準'),
    ('mixed', 1_827_904, 31, 48, 0, 48, 15, '目前最好；同一組種子下 refine 是 29/48'),
    ('skills', 1_852_480, 29, 48, 0, 48, 16, '從 mixed 續訓後篩選出來'),
    ('consolidation', 1_864_768, 27, 48, 0, 48, 16, '從 mixed 續訓'),
]
SEED2028 = [  # copied from README.md (另一組對照), which took them from the project README
    ('第一次通關（訓練步數）', 233_984, 58_292),
    ('最近 100 局路徑進度到 0.4（訓練步數）', '沒有達到', 351_931),
    ('30 萬步後的平均路徑進度', 0.265, 0.383),
    ('訓練中通關（局）', 5, 3),
    ('評估：訓練關路徑進度（36 關 × 2 局）', 0.408, 0.407),
    ('評估：validation 路徑進度（6 關 × 10 局）', 0.313, 0.307),
    ('評估：validation 死亡', '8/60', '16/60'),
]
FOUR_MODELS = [  # copied from README.md (合作評估二), which took them from the project README
    ('Random', 0.280, 0.33, 6, 0.12, 0.42),
    ('BC only', 0.165, 0.33, 1, 0.02, 0.02),
    ('IPPO only', 0.316, 0.13, 8, 0.32, 0.88),
    ('BC＋IPPO', 0.295, 0.27, 7, 0.05, 0.05),
]


def copied_training(wb):
    sheet = Sheet(wb, '續訓評估')
    header = ['模型', '累計步數', '指定訓練關通關', '指定訓練關局數', 'validation 通關', 'validation 局數', 'validation 死亡局', '備註']
    sheet.table('純 IPPO 續訓：已見關卡進步，未見關卡沒有', header, [list(r) for r in CONTINUATION],
                note='數字取自 README.md「純 IPPO 續訓」段，原始來源是各訓練資料夾的 REPORT.md、selection.json、assess.log。'
                     '指定訓練關是 forest_06_1、07、12、16、26、bonus_3；各輪每關的局數（3、5、8 局）和種子不同，只能看大方向。',
                formats={'累計步數': STEPS})
    sheet.size()

    sheet = Sheet(wb, 'seed2028對照')
    sheet.table('從 seed 2028 權重續訓 40 萬步（每局 1,200 步）', ['指標', 'IPPO only（V8 對照）', 'BC＋IPPO'],
                [list(r) for r in SEED2028],
                note='組員在 main 上完成。數字取自 README.md「另一組對照」段（原始：專案 README 的「多關 BC＋RL」段）；'
                     '兩個 run 的資料夾不在這台電腦上，無法重算。BC＋IPPO 先模仿 forest_01、forest_14、forest_04 三局示範。')
    for row in range(1, sheet.row):
        for col in (2, 3):
            cell = sheet.ws.cell(row, col)
            if isinstance(cell.value, float):
                cell.number_format = PROGRESS
            elif isinstance(cell.value, int) and cell.value > 9999:
                cell.number_format = STEPS
    sheet.line('加上 ego2 子目標路點的兩個版本：validation 路徑進度 ego2 0.312、ego2＋BC 0.309，都沒有通關；ego2＋BC 訓練中通關 11 次。', NOTE)
    sheet.size()


def copied_cooperation(wb):
    sheet = Sheet(wb, '合作評估二')
    header = ['模型', 'validation 路徑進度', 'validation 死亡率', '有協助的局（50 局）', '協助成功率', '火人操作比例']
    sheet.table('四種模型的合作評估（組員）', header, [list(r) for r in FOUR_MODELS],
                note='數字取自 README.md「合作評估二」段（原始：專案 README 的「四種模型、合作指標與交換隊友」段，評估檔在 '
                     'level_evaluation/models_1200/）。模型是 seed 2028 那組的 IPPO only 與 BC＋IPPO，加上亂按和只做 BC 的模型；'
                     '每局上限 1,200 步，訓練關每關 2 局、validation 每關 10 局。',
                formats={'validation 路徑進度': PROGRESS, 'validation 死亡率': '0.00', '協助成功率': '0.00', '火人操作比例': '0.00'})
    for text in ('協助成功率＝協助次數÷有人操作的啟動次數。',
                 '交換隊友後，IPPO only 和 BC＋IPPO 的訓練／validation 路徑進度幾乎不變（自我對局 0.410／0.316，互換後 0.404／0.325 與 0.411／0.290）。',
                 '這組是在「反覆切換同一開關只算一次」的修正前跑的，所以只比有協助的局數。'):
        sheet.line(text, NOTE)
    sheet.size()


COOP_FIELDS = [('局數', 'episodes', None), ('通關', 'wins', None), ('死亡局', 'deaths', None), ('平均步數', 'mean_steps', '0'),
               ('路徑進度（火人）', 'progress_fireboy', PROGRESS), ('路徑進度（水人）', 'progress_watergirl', PROGRESS),
               ('機關啟動', 'activations', None), ('火人啟動', 'activations_fireboy', None), ('水人啟動', 'activations_watergirl', None),
               ('沒有人在操作的啟動', 'activations_no_operator', None), ('協助次數', 'assists', None),
               ('有協助的局', 'episodes_with_assist', None), ('每次啟動的協助', 'assists_per_activation', '0.000'),
               ('過早放開', 'premature_releases', None), ('協調失敗', 'coordination_failures', None),
               ('反應步數中位數', 'median_response_steps', None)]


def pair_roles(name):
    fireboy, watergirl = name.split('_')
    return [{'random': 'Random', 'idle': '不動'}.get(m, m) for m in (fireboy, watergirl)]


def cooperation(wb):
    analysis = load(COOP)
    header = ['配對', 'Fireboy', 'Watergirl'] + [label for label, _, _ in COOP_FIELDS]
    formats = {label: fmt for label, _, fmt in COOP_FIELDS if fmt}
    per_run = [[name, *pair_roles(name)] + [stats.get(key) for _, key, _ in COOP_FIELDS]
               for name, stats in analysis['per_run'].items()]
    sheet = Sheet(wb, '合作評估一')
    sheet.table('8 種配對在 6 關的合計（同為 96 萬步的純 IPPO 與 BC＋IPPO，加上 mixed 和亂按）', header, per_run, formats=formats,
                note='6 關（forest_07、13、16、10、08、05）各 5 局，每局上限 2,000 步。協助指一人啟動拉桿或推桿後，隊友藉由它帶動的平台前進。'
                     '來源：level_evaluation/coop_diag/analysis.json（analyze.py）。')
    per_level = [[level, name, *pair_roles(name)] + [stats.get(key) for _, key, _ in COOP_FIELDS]
                 for level, runs in analysis['per_level'].items() for name, stats in runs.items()]
    sheet.table('各關明細', ['關卡'] + header, per_level, formats=formats)
    comparisons = analysis.get('comparisons') or []
    keys = []
    for item in comparisons:
        keys += [k for k in item if k not in keys]
    sheet.table('統計比較（analyze.py 算的 p 值）', keys, [[item.get(k) for k in keys] for item in comparisons],
                note='每格是「a 的值 vs b 的值 (p=…)」。進度用的是兩組之間的檢定，有協助的局用 Fisher 檢定。', cap=40)
    sheet.size()
    return analysis


def frontier(wb):
    evals = [('eval_baseline', '開跑前基準（mixed）', A_TARGETS), ('eval_A_finish', 'A 批次之後', A_TARGETS),
             ('eval_C', 'C 批次之後', C_TARGETS), ('eval_B_hazards', 'B 批次之後', B_TARGETS),
             ('eval_final_train', '最終：訓練關', A_TARGETS + C_TARGETS + B_TARGETS),
             ('eval_final_validation', '最終：validation', None)]
    keys = [('局數', 'episodes'), ('通關', 'wins'), ('死亡', 'deaths'), ('超時', 'timeouts'), ('平均路徑進度', 'mean_path_progress'),
            ('平均兩人進度', 'mean_joint_progress'), ('不穿牆路徑進度', 'mean_nowall_path_progress'),
            ('不穿牆兩人進度', 'mean_nowall_joint_progress'), ('機關啟動', 'activations'), ('協助', 'assists'),
            ('有協助的局', 'episodes_with_assist')]
    rows = []
    for folder, label, targets in evals:
        summary = load(PLAN / folder / 'summary.json')
        for model, stats in summary['overall'].items():
            rows.append([label, model, '全部', ''] + [stats.get(k) for _, k in keys])
        for level, models in summary['per_level'].items():
            for model, stats in models.items():
                kind = 'validation' if targets is None else '目標關' if level in targets else '複習關'
                rows.append([label, model, level, kind] + [stats.get(k) for _, k in keys])
    sheet = Sheet(wb, 'frontier評估')
    header = ['評估', '模型／選動作方式', '關卡', '類型'] + [label for label, _ in keys]
    sheet.table('frontier 計畫各批次與最終的評估（每關 4 局）', header, rows,
                note='sample＝依機率選動作，greedy＝每步選機率最高的動作。A 批次的目標關是 forest_03、03_1、12_1；C 批次是 forest_20、27、27_1、31、11；'
                     'B 批次是 forest_01、06、10、14、23、28、32_1；其餘是複習關（forest_06_1、12、26、07）。「最終」比較 mixed 和 frontier 的最終模型'
                     '（B 批次續練的最後權重），訓練關是三批的目標關加複習關共 19 關，validation 是 6 個沒看過的關。'
                     '舊的評估檔沒有不穿牆進度和合作欄位，那幾格空白。',
                formats={h: PROGRESS for h in header if '進度' in h})
    sheet.ws.freeze_panes = 'D4'
    sheet.size()
    return rows


def frontier_cooperation(wb):
    report = load(PLAN / 'coop_final' / 'report.json')
    header = ['配對', 'Fireboy', 'Watergirl'] + [label for label, _, _ in COOP_FIELDS]
    formats = {label: fmt for label, _, fmt in COOP_FIELDS if fmt}
    runs = [[name, *pair_roles(name)] + [stats.get(key) for _, key, _ in COOP_FIELDS] for name, stats in report['runs'].items()]
    sheet = Sheet(wb, 'frontier合作檢查')
    sheet.table('frontier 最終模型的換隊友檢查（5 關合計）', header, runs, formats=formats,
                note='5 關（forest_07、13、10、08、05）各 5 局，每局上限 2,000 步，依機率選動作。final 是 frontier 的最終模型，'
                     '不動＝每步都不按鍵的隊友。final 和不動的配對是這次新跑的；mixed、pure960k、bc960k 和 Random 的配對沿用合作評估一的局，'
                     '只留這 5 關（去掉 forest_16）。來源：data/ippo_levels_run_frontier_plan/coop_final/report.json（partner_report.py）。')
    comparisons = report.get('comparisons') or []
    keys = []
    for item in comparisons:
        keys += [k for k in item if k not in keys]
    sheet.table('統計比較（partner_report.py 算的 p 值）', keys, [[item.get(k) for k in keys] for item in comparisons],
                note='每格是「a 的值 vs b 的值 (p=…)」。進度用 permutation test，有協助的局和通關用 Fisher 檢定。'
                     '隊友不動時兩人不可能一起到門口，所以通關一定是 0；看依不依賴隊友，要看留下的角色自己的進度。', cap=40)
    demo_keys = ['file', 'level', 'source', 'reproduced', 'groups', 'activations', 'assists', 'premature_releases', 'door_arrival_gap']
    demos = report.get('demos') or {}
    sheet.table('人類示範重播（會合作的玩法拿來對照）', demo_keys,
                [[item.get(k) for k in demo_keys] for item in demos.get('files', [])],
                note='有拉桿或推桿的 2 份示範（forest_01、forest_04）都測到協助，表示指標抓得到真正的合作。door_arrival_gap 是兩人到門口相差的步數。')
    sheet.size()
    return runs


def raw(wb, title, filename, note):
    header, rows = ['訓練'], []
    for name, _, folder, _ in RUNS:
        path = DATA / folder / filename
        if not path.exists():
            continue
        for record in csv_rows(path):
            header += [k for k in record if k is not None and k not in header]
            rows.append((name, record))
    def value(record, key):  # success is 0/1 in the first runs and True/False later; Excel gets TRUE/FALSE for both
        text = record.get(key)
        return is_true(text) if key == 'success' and text not in ('', None) else number(text)

    sheet = Sheet(wb, title)
    sheet.line(note, NOTE)
    sheet.table(None, header, [[name] + [value(record, k) for k in header[1:]] for name, record in rows], cap=24)
    sheet.ws.freeze_panes = 'B3'
    sheet.ws.auto_filter.ref = f'A2:{get_column_letter(len(header))}{len(rows) + 2}'
    sheet.size()
    return len(rows), header


SHEETS = [
    ('訓練總覽', '每次訓練的設定、步數、狀態、訓練局數和訓練中通關', 'data/*/config.json、training_summary.json、episodes.csv'),
    ('主線比較', '兩條從零訓練的 100 萬步主線（純 IPPO、BC＋IPPO）的重點數字', 'data/ 兩條主線的資料夾'),
    ('主線訓練曲線', f'兩條主線每 {BIN:,} 步的訓練中進度、通關、回報與 entropy、value loss、KL', '兩條主線的 episodes.csv、updates.csv'),
    ('過池測試', 'BC 教的過池技能隨訓練消失的測試，各存檔 20 局', 'data/ippo_levels_run_20261218_073525_477484/comparison/*_pools.json'),
    ('續訓評估', '純 IPPO 續訓各版本在指定訓練關與 validation 的結果', '取自 README.md（原始：各訓練資料夾的報告）'),
    ('seed2028對照', '組員從 seed 2028 權重續訓 40 萬步的 IPPO only 與 BC＋IPPO', '取自 README.md（原始：專案 README）'),
    ('合作評估一', '8 種配對在 6 關的合作指標、各關明細與統計比較', 'level_evaluation/coop_diag/analysis.json'),
    ('合作評估二', '組員的四種模型合作評估', '取自 README.md（原始：專案 README）'),
    ('frontier評估', 'frontier 計畫各批次與最終的評估', 'data/ippo_levels_run_frontier_plan/eval_*/summary.json'),
    ('frontier合作檢查', 'frontier 最終模型的換隊友檢查（隊友換成 Random 或不動）與人類示範對照',
     'data/ippo_levels_run_frontier_plan/coop_final/report.json'),
    ('每局紀錄', '各次訓練的 episodes.csv 合在一起，一列一局', 'data/*/episodes.csv（不含 smoke 測試）'),
    ('每次更新', '各次訓練的 updates.csv 合在一起，一列是一次更新的一個角色', 'data/*/updates.csv（不含 smoke 測試）'),
]
NOTES = [
    '所有評估過的模型在 validation 關都是 0 通關。',
    '各表每局的步數上限不同（1,200 或 2,000 步），不同表的數字不能直接比。',
    '每條線都只有一個種子；示範只涵蓋 1 關或 3 關，都沒有吊掛平台。',
    'BC＋IPPO 主線停在 963,072 步，沒有最終存檔，也沒有做 validation。',
    '路徑進度沿用 door_distance，在有封閉格的地圖可能讀到牆後較近的距離而偏高；通關數不受影響。frontier 的 C 批次起改用不穿牆的獎勵，評估另列不穿牆進度。',
    '「續訓評估」「seed2028對照」「合作評估二」三張表是照抄的數字，其餘由 build_summary.py 從資料檔算出。',
    '分組合作評估（訓練、validation、test 各 4 關）的完整報告在 level_evaluation/coop_diag/README.md，不在這個活頁簿裡。',
    '資料檔裡的存檔路徑是訓練機器上的絕對路徑，表中改成從訓練資料夾開始的相對路徑。',
]
FIELDS = [
    ('每局紀錄', '訓練', '哪一次訓練，名稱同「訓練總覽」'),
    ('每局紀錄', 'episode / worker', '局號／哪個平行環境'),
    ('每局紀錄', 'env_steps', '這局結束時的累計訓練步數（續訓接著起點往下算）'),
    ('每局紀錄', 'episode_steps', '這局走的步數，一步是 8 個遊戲畫格'),
    ('每局紀錄', 'team_return', '這局的團隊回報（獎勵累計）'),
    ('每局紀錄', 'success / reason', '是否過關／結束原因：win 過關、death 有人死亡、timeout 到達步數上限、stall 太久沒有進展提早結束、'
                                      'block_cut 區塊結束時被切斷（續訓之後的版本才有 reason）'),
    ('每局紀錄', 'start / start_steps / start_key / start_outcome', 'frontier 這局的起點：spawn 出生點，或 archive 裡的中途狀態'),
    ('每局紀錄', 'enable_*', 'frontier C 批次「替隊友開路」的功勞統計'),
    ('每局紀錄', 'nowall_*', '不穿牆距離算的進度與相關統計（frontier C 批次起）'),
    ('每局紀錄', '其他欄位（old_doors、mirrored、approach 等）', '個別續訓版本才有的細節，意思見該次訓練的程式'),
    ('每局紀錄', 'gems_collected / switches_activated', '收集的寶石數／觸發的機關數'),
    ('每局紀錄', 'wall_seconds', '這局花的實際秒數'),
    ('每局紀錄', 'progress', '兩個角色「離門最近距離比起點縮短的比例」的平均，過關記 1'),
    ('每局紀錄', 'joint_progress', '兩人合計的進度（續訓之後的版本才有）'),
    ('每局紀錄', 'route、together、doors、gems、switches、assist、time、outcome', '團隊獎勵各部分這局的累計（續訓之後的版本才有）'),
    ('每局紀錄', 'block', 'consolidation 的訓練區塊'),
    ('每局紀錄', 'error', '錯誤訊息，正常是空的'),
    ('每次更新', 'update / env_steps / rollout_steps', '第幾次更新／更新時的累計步數／這次更新用的步數'),
    ('每次更新', 'role', '角色（fireboy、watergirl），各有自己的 actor、critic 和 optimizer'),
    ('每次更新', 'phase', 'frontier 的訓練階段：critic（開頭先只練 critic 的暖身）或 ppo'),
    ('每次更新', 'policy_loss / value_loss / entropy / approx_kl / clip_fraction', 'PPO 的常見指標'),
    ('每次更新', 'grad_norm、actor_grad_norm、critic_grad_norm', '梯度大小（舊版只有合併的 grad_norm）'),
    ('每次更新', 'minibatches / early_stop', '這次更新跑了幾個 minibatch／是否因 KL 太大提早停'),
    ('每次更新', 'actor_parameter_change / critic_parameter_change', '這次更新後參數變化的大小'),
    ('每次更新', 'explained_variance / return_mean', 'critic 預測能解釋的回報變異／回報平均（frontier 才有）'),
]


def readme_sheet(wb):
    sheet = Sheet(wb, '說明', first=True)
    sheet.line('訓練數據總表：純 IPPO、BC＋IPPO 與續訓', TITLE)
    sheet.line('對應報告：level_evaluation/training_report/README.md（純 IPPO 與 BC＋IPPO 訓練程度報告）')
    sheet.line('資料：同資料夾的 data/（2026-12-20 21:10 的快照，2026-12-23 補上 frontier 計畫 B 批次之後的結果）和 level_evaluation/coop_diag/analysis.json；'
               f'本檔由同資料夾的 build_summary.py 在 {datetime.date.today().isoformat()} 產生。')
    sheet.row += 1
    sheet.line('注意', TITLE)
    for i, text in enumerate(NOTES, 1):
        sheet.line(f'{i}. {text}')
    sheet.row += 1
    sheet.table('工作表', ['工作表', '內容', '來源'], [list(s) for s in SHEETS], cap=60)
    sheet.table('「每局紀錄」「每次更新」的欄位', ['工作表', '欄位', '意思'], [list(f) for f in FIELDS], cap=60)
    sheet.size()


def main():
    wb = Workbook()
    readme_sheet(wb)
    runs = overview(wb)
    facts = main_lines(wb)
    curve_rows = curves(wb, facts)
    pool_rows = pools(wb)
    copied_training(wb)
    analysis = cooperation(wb)
    copied_cooperation(wb)
    frontier_rows = frontier(wb)
    frontier_coop_rows = frontier_cooperation(wb)
    n_episodes, episode_header = raw(wb, '每局紀錄', 'episodes.csv',
                                     '各次訓練的 episodes.csv 合在一起，一列一局；欄位意思見「說明」。可以用標題列的篩選按鈕挑訓練或關卡。')
    n_updates, update_header = raw(wb, '每次更新', 'updates.csv',
                                   '各次訓練的 updates.csv 合在一起，一列是一次更新的一個角色；欄位意思見「說明」。')
    wb.save(OUT)

    pure, bc = facts['pure'], facts['bc']
    print('wrote', OUT, f'{OUT.stat().st_size / 1e6:.2f} MB', [ws.title for ws in wb.worksheets])
    print('runs (name, steps, finished, cut, archive starts, wins):', [(r[0], r[9], r[13], r[14], r[15], r[16]) for r in runs])
    print('pure wins', len(pure['wins']), 'of', len(pure['episodes']), '| bc wins', len(bc['wins']), 'of', len(bc['episodes']),
          dict(bc['by_level']), 'first win', bc['first'], '| bc last csv env_steps', max(int(e['env_steps']) for e in bc['episodes']))
    print('validation (wins, episodes, died, path):', facts['validation'], '| demos', facts['demos'])
    print('curve (bin, pure progress, bc progress, pure wins, bc wins):',
          [(r[0], round(r[3], 3) if r[3] is not None else None, round(r[8], 3) if r[8] is not None else None, r[2], r[7])
           for r in curve_rows])
    print('pools both crossed:', [(r[0], r[1], r[4]) for r in pool_rows])
    print('coop assists vs episodes_with_assist:',
          {k: (v['assists'], v['episodes_with_assist']) for k, v in analysis['per_run'].items()})
    print('frontier rows', len(frontier_rows), '| frontier cooperation rows', len(frontier_coop_rows),
          '| episodes rows', n_episodes, '| updates rows', n_updates)
    print('episode columns', episode_header)
    print('update columns', update_header)


if __name__ == '__main__':
    main()
