# ego_obs_v2：看得到所有會動機關的 ego 觀測

ego_obs_v2 是 354 維 ego 觀測（`features.EgocentricEncoder`）的補強版：

- 欄位名稱和維度都不變。
- 原本看不到的機關改成每一步從遊戲的 Box2D 物體即時讀取。
- 既有檔案一個都沒改，這個資料夾只用 import 和繼承接上原本的環境和訓練程式。
- 訓練方法不變，仍是純 IPPO：每個角色有自己的 actor、critic 和 optimizer，沒有示範資料。

## 為什麼要補

`map_check` 在網頁遊戲裡逐關檢查 48 個森林關卡：推動每個機關，再比對觀測和遊戲。

| 檢查 | 原觀測 | ego_obs_v2 |
|---|---|---|
| 會動的機關，觀測有沒有跟著變 | 519 個裡 55 個看不到或看不全，分布在 27 關（球 20、吊台 19、滑輪 11、翹翹板 5） | 520 個，0 個問題 |
| 射線和遊戲的實心物是否一致 | 18 關共 1,376 個檢查點不同（風扇本體、翹翹板底座、窗框被當成空地） | 0 個不同 |
| 9×7 格子 | 機關的固定實心物都當成空格 | 補成實心 58 格，0 錯 |

詳細結果見 [observation_summary.md](../map_check/results/observation_summary.md)（原觀測）、[observation_live_summary.md](../map_check/results/observation_live_summary.md)（ego_obs_v2）和 [static_summary.md](../map_check/results/static_summary.md)。兩次動態檢查的機關都是 521 個，會動的數目不同（519、520），是因為 forest_25_1 的吊台 111 在原觀測那次沒有被推動；不會動的另一個是 forest_24_1 被箱子壓住的翹翹板 105。

## 新觀測看得到什麼

| 機關 | 原觀測 | ego_obs_v2 |
|---|---|---|
| 滑輪 pulley | 看不到 | 機關欄位讀離自己較近的平台，射線看得到兩個平台 |
| 吊台 hanging | 看不到 | 機關欄位讀平台，射線看得到平台 |
| 翹翹板 roman | 看不到 | 機關欄位讀橫桿，射線看得到橫桿的傾斜和底座 |
| 球 ball | 只在機關欄位 | 另外加進射線（圓形以 12 邊形近似） |
| 窗 window | 只在機關欄位 | 另外加進射線，窗框也加進 9×7 格子 |
| 風扇 wind | 只在機關欄位 | 風扇本體另外加進射線和 9×7 格子 |

- 機關欄位的類型旗標沿用 features.py：吊台是 `hanging`，滑輪、翹翹板、球、窗都是 `other`。
- 9×7 格子只會增加實心格。一格原本是空的時候，要同時符合兩個條件才改成實心：
  - 有機關的固定實心物碰到它；
  - 地形加上機關固定實心物蓋住這格至少一半（每格取 8×8 個點量測）。
- 其他機關（平台、箱子、重箱、拉桿、推桿、按鈕等）、寶石、液體，以及導航特徵（到門的距離、路標）都照原觀測計算。唯一的例外：關卡擷取時沒有抓到實心形狀的平台、箱子等，也會改成即時讀取。
- 關卡裡沒有上表這些機關時，數值和原觀測完全相同。

## 用法

在儲存庫根目錄執行。需要的環境和 frontier_ippo 相同：Python、PyTorch、Playwright、Chrome，以及能連上原遊戲網頁的網路。以下沿用根目錄 README 的寫法：

```powershell
$python = '.\.venv\Scripts\python.exe'
```

### 訓練

```powershell
& $python -m ego_obs_v2.train --targets forest_14 forest_21 --review forest_12 --init <checkpoint.pt> --steps 200000 --out <輸出資料夾>
```

- 參數和 `frontier_ippo.train` 完全相同，說明見 [frontier_ippo/README.md](../frontier_ippo/README.md)。唯一的差別是每個遊戲都改用 `LiveEgoEnv`。
- 預設值也和 frontier_ippo.train 相同：
  - 不給 `--init` 時，從 pure「mixed」checkpoint 開始；
  - 不給 `--out` 時，輸出到新建的 `ippo_levels_run_frontier_日期時間`。
- `--init` 可以用任何 354 維 ego 的 checkpoint，因為觀測名稱相同。原觀測訓練出來的模型，在有上表機關的關卡會看到新的輸入值。
- `config.json`，以及每個 checkpoint 的 `run_config`，會多記 4 個欄位：
  - `observation_reader`：`'ego_obs_v2.live_parts'`
  - `observation_live_types`：即時讀取的機關類型
  - `observation_static_solids`：補進射線和格子的固定實心物
  - `observation_reader_sha256`：live_parts.js、static_parts.js、encoder.py、env.py 的 sha256

### 評估

```powershell
& $python -m ego_obs_v2.evaluate <輸出資料夾> v2=<checkpoint.pt> --levels forest_14 forest_21 --episodes 4 --mode both
```

參數和 `frontier_ippo.evaluate` 相同。

**ego_obs_v2 訓練出來的 checkpoint 一定要用 `ego_obs_v2.evaluate` 評估。** `frontier_ippo.evaluate`、`team_ippo.evaluate` 和 `evaluate_levels.py` 也載入得了它，不會報錯，因為兩種觀測的名稱和環境指紋都相同，但它們餵給模型的是原觀測。

反過來，用 `ego_obs_v2.evaluate` 評估原觀測的模型也能跑，等於讓舊模型在新觀測下測。

### 檢查 checkpoint 用的是哪種觀測

```powershell
# 一個檔案、一個資料夾（底下所有 .pt），或評估程式用的 LABEL=CHECKPOINT
& $python -m ego_obs_v2.check_checkpoint <checkpoint.pt> <資料夾> v2=<checkpoint.pt>

# 不是目前版本的 ego_obs_v2 就回傳 1，適合放在評估腳本前面
& $python -m ego_obs_v2.check_checkpoint <checkpoint.pt> --expect v2

# 原觀測用 --expect ego；--json 改成輸出 JSON
& $python -m ego_obs_v2.check_checkpoint <資料夾> --expect ego --json
```

這個工具只讀檔，不改任何東西。輸出範例：

```text
...\A_finish\checkpoints\step_001827904_u02381_initial.pt
  觀測：ego（原本的 features.EgocentricEncoder）
  步數：1,827,904，訓練程式：frontier_ippo.train
  環境指紋：不同，訓練之後改過：controlled_driver.js、features.py、firewater_env.py
  評估：python -m frontier_ippo.evaluate（用 ego_obs_v2.evaluate 則是在新觀測下測，和訓練時不同）
```

| 判定 | 意思 |
|---|---|
| ego_obs_v2 | 用 ego_obs_v2 訓練。sha256 和現在的檔案相同時標「目前版本」，不同時列出哪些檔案不同。舊版的觀測和現在不同，但 ego_obs_v2.evaluate 只能用現在的版本 |
| ego | 原本的 354 維 ego 觀測 |
| ego2、ego3 等 | features.observation_of 認得的其他觀測，ego_obs_v2 不適用 |
| 其他 | 其他觀測，例如 forest01 專用的觀測 |
| 不一致 | run_config 記的觀測來源不認得，或欄位名稱不是 354 個 ego 名稱 |
| 其他格式 | 不是 IndependentPPO 的 checkpoint，例如 `firewater.lift_options.v1` |
| 無法讀取 | torch.load 讀不了的檔案 |

- 如果 ego_obs_v2 的訓練是從原觀測的 checkpoint 接續，工具會沿著 `run_config.init` 往回找，列出從第幾步開始看到新觀測。
- 環境指紋（`workflow_utils.environment_fingerprint`）也會和現在的檔案比較，並列出不同的檔案。
- 回傳值：有檔案無法讀取，或 `--expect` 不符時回傳 1，否則回傳 0。

### 在自己的程式裡使用

```python
import ego_obs_v2
ego_obs_v2.install()   # 放在入口腳本的模組最上層
```

- `install()` 讓 `team_ippo.games.Game` 改建 `LiveEgoEnv`。frontier_ippo 的訓練、探索和評估都透過它建立遊戲。
- 必須放在模組最上層：子程序會重新 import 主模組，這樣子程序也會一起換掉。
- 自己寫的訓練入口，請把 `ego_obs_v2.tag()` 的欄位寫進 run_config，check_checkpoint 才認得出來。

直接建立環境，參數和 `FirewaterEnv` 相同：

```python
from ego_obs_v2 import LiveEgoEnv
env = LiveEgoEnv(page, level_path=path, action_repeat=8, max_steps=600)
```

`observation` 只能是 `'ego'`（預設值），給其他值會丟出 ValueError。

## 限制

- **只支援 354 維 ego。** 不支援 ego2，也不支援 ego3（main 上 `train_levels.py --observation ego3` 用的 436 維觀測）。
- **`install()` 只換掉 team_ippo.games 建立的環境。** `train_levels.py` 和 `evaluate_levels.py` 透過 `vector_env.GameWorkers` 自己建立 `FirewaterEnv`，仍是原觀測。
- **和 ego3 的重疊還沒比較。** ego3 也把風、球、滑輪加進機關欄位，和 ego_obs_v2 有部分重疊；兩者能看到的範圍還沒比較過。
- **環境指紋分不出兩種觀測。** 環境指紋沒有包含這個資料夾的檔案，所以其他訓練程式的續訓檢查分不出原觀測和 ego_obs_v2，要用 check_checkpoint 判斷。
- **拉桿的桿身不在射線裡。** 拉桿的狀態從機關欄位讀到，這點和原觀測相同。
- **forest_24_1 的翹翹板 105 被箱子壓住，** 在遊戲裡推不動，所以沒有驗證到它擺動時的觀測。
- **還沒有用 ego_obs_v2 實際訓練過，** 不知道它對通關率有沒有幫助。

## 速度

以下是合併 main（含快速步進）之後的本機量測。每關各跑兩次，量測時沒有其他程式同時執行，單位是每步毫秒：

| 關卡 | 原觀測 | ego_obs_v2 |
|---|---|---|
| forest_01 | 38.7、35.4 | 37.2、37.1 |
| forest_03 | 36.0、34.4 | 37.8、36.2 |
| forest_14 | 76.3、73.7 | 75.9、78.0 |

多出的時間約 1–3 ms，在量測的雜訊範圍內。

## 重跑檢查

```powershell
# 動態：逐一推動每個機關，確認觀測跟著變。加 --live 檢查 ego_obs_v2，不加則檢查原觀測
& $python map_check\observation_check.py --live forest_14 forest_21
& $python map_check\observation_check.py --live --summary

# 靜態：地形、液體、門、機關固定實心物、9×7 格子和射線
& $python map_check\static_check.py forest_14
& $python map_check\static_check.py --summary
```

- 不給關卡名稱時跑全部 48 關。
- 每關的結果寫到 `map_check/results/observation_live/` 和 `map_check/results/static/`；`--summary` 會重寫總表的 .md 和 .json。
- 兩個檢查都不會寫入 `parsed_level/`。
- 動態檢查也會用原觀測重新計算同一批狀態，並在每關的結果裡列出兩者不同的欄位（`identity`）。

## 檔案

| 檔案 | 用途 |
|---|---|
| `live_parts.js` | 接在 firewater_state_reader.js 之後執行，每一步讀取滑輪、吊台、翹翹板、球、窗的 Box2D 物體（位置、速度、實心形狀），放進 `d['live_parts']` |
| `static_parts.js` | 每關讀一次所有機關的固定實心物（風扇本體、翹翹板底座、窗框） |
| `encoder.py` | `LiveEgoEncoder(features.EgocentricEncoder)`：同樣 354 個名稱，把上面兩者放進射線、機關欄位和 9×7 格子 |
| `env.py` | `LiveEgoEnv(firewater_env.FirewaterEnv)`：裝上讀取程式和 encoder，其他和 FirewaterEnv 相同 |
| `train.py` | `python -m ego_obs_v2.train`：frontier_ippo.train 加上 LiveEgoEnv，並在 config.json 記錄觀測版本 |
| `evaluate.py` | `python -m ego_obs_v2.evaluate`：frontier_ippo.evaluate 加上 LiveEgoEnv |
| `check_checkpoint.py` | `python -m ego_obs_v2.check_checkpoint`：判斷 checkpoint 用哪種觀測訓練 |
| `__init__.py` | `install()`、`installed()`、`tag()` |
