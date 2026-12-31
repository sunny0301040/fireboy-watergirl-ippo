# Fireboy & Watergirl · 分段 PPO 與逐步 IPPO

**火人和水人已能從原版 `forest_01` 出生點自動走到各自的門並通關。** 這份共用模型使用純 RL 分段 PPO，沿途依任務切換雙人獨立策略、參數共享策略和共同動作。全程示範 0 局、0 筆動作。逐步 IPPO 是專案中另一組實驗。

- **[看雙人通關與重測](#看雙人通關與重測)**　標準環境全程選最高機率，通關 **5/5**。加速步進、只在進門段抽樣，通關 **24/24**。
- **[從出生點到雙門的訓練方法](#從出生點到雙門的訓練方法)**　逐段列出 30 個目標、誰選動作、回報與更新批數。[從機關或出口接力](#從機關或出口接力)
- **[純 RL 毒池接力](#純-rl-毒池接力)**　從出生點過下層雙池、爬樓梯，再由右往左跳過綠色毒池。只在毒池段抽樣時，兩人同局安全抵達左岸 **97/100**。
- **[純 RL 過池接力](#純-rl-過池接力)**　專練開頭的藍色水池與紅色岩漿池。下層過池選項保留抽樣時，兩人同局安全過池 **87/100**。

## 實驗方法與標記

| 方法 | 訓練時用到的訊號 | 用途 |
|---|---|---|
| **純 RL（IPPO）** | 從隨機初始化的模型開始，讓角色在原版關卡自己選動作，再依共享獎勵和互動經驗做 PPO 更新。 | 主實驗，觀察只靠獎勵能學到哪些技能。 |
| **純 RL（分段 IPPO）** | 先學助跑，再學何時切換及切換後的動作。兩階段都依原版互動與自訂共享獎勵更新。 | 專練雙人過池，動作與回報設計和逐步 IPPO 不同，成績分開列出。 |
| **純 RL（毒池分段 PPO）** | 固定下層分段 IPPO 的最高機率選項。上層每一段由兩人共享策略參數，各自選擇動作組合，依遊戲回報更新。 | 依序學習爬樓梯、轉向、站穩右岸與跳過綠色毒池。 |
| **純 RL（機關與出口分段 PPO）** | 固定雙池與毒池策略。依分工讓兩人選同一個動作組合、分別選，或只讓一人換動作。用個人進度與雙人達標回報更新當段策略。 | 拉桿、兩座平台、踏板接力、推箱、跳上高台與分流進門。 |
| **BC＋RL（行為模仿＋IPPO）** | 先用成功示範的動作標籤訓練指定角色的 actor，再用 PPO 讓兩個模型從遊戲互動中學習。 | 比較示範是否能幫助模型學會過池。評估時兩個模型依觀測自行選動作。 |
| **Random（無訓練）** | 每步隨機選動作。 | 評估基準。 |

發布訓練結果時，請標明方法、獎勵版本、訓練 seed、PPO 聯合步數、示範局數與動作筆數，以及初始化或續訓用的 checkpoint。使用做過 BC 的權重時，後續即使只跑 PPO，這份模型仍標為 **BC＋RL**。可用 `effective_config.json` 和 `training_summary.json` 核對當輪設定與示範紀錄，沿用隊友權重時也要查閱來源的紀錄。

要比較 BC 對 V4 的影響，兩組從同一份尚未做 BC 的權重出發，使用相同的 V4 獎勵、觀測、動作、原版出生點、回合步數上限和 PPO 聯合步數。用數個配對的訓練種子重跑，並用相同的評估種子、局數和選動作方式比較。兩組分別列出示範用量與任何先前的 PPO 步數。過池率用來衡量各角色的移動技能。要判定機關合作，可回看一個角色操作機關後，隊友是否實際利用機關通過障礙，並另列完整通關率。

## 組員安裝與共用

已在 Windows、Python 3.13.17、CPU 版 PyTorch 2.15 和 Google Chrome 上執行。請先安裝 Python 和 Google Chrome，並確認可以連到[原版森林冰火人](https://apps.ak-ioi.com/fireboy-and-watergirl/A/dist/gameIndex.html)。使用 Git 協作時另需安裝 Git。

1. **拿到通關交接 ZIP 時**，解壓縮至新目錄，在有 `watch_win.py` 和 `checkpoints` 的資料夾開 PowerShell，接著做第 2 步。ZIP 包含程式、共用模型與實驗紀錄。執行遊戲仍需連網。

   使用 Git 的組員可接受私有儲存庫邀請後下載專案。請確認目前分支已包含通關版程式與模型，單獨下載舊版 `main` 會缺少這些檔案。[GitHub 協作者設定](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)

   ```powershell
   git clone 'https://github.com/sunny0301040/fireboy-watergirl-ippo.git'
   Set-Location 'fireboy-watergirl-ippo'
   ```

   **拿到 Git bundle 時**，在已有 `c2c973c` 這筆提交的專案中，將 `forest01_team.bundle` 放到專案根目錄的上一層。先驗證，再從交接版本開新分支。只用 ZIP 執行時可跳過這段。

   ```powershell
   git bundle verify ..\forest01_team.bundle
   git fetch ..\forest01_team.bundle refs/heads/feature/purRL_init
   git switch -c experiment/forest01-team FETCH_HEAD
   ```

2. 在有 `train_ippo.py` 的目錄建立自己的虛擬環境並安裝套件。已在專案目錄時可以直接執行。

   ```powershell
   python -m venv .venv
   $python = '.\.venv\Scripts\python.exe'
   & $python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   & $python -m pip install -r requirements_ippo.txt
   ```

   以下範例都使用 `$python`。每次開新的 PowerShell 可重新貼上 `$python = '.\.venv\Scripts\python.exe'`。

3. 若使用 Git 協作，各自開分支，以 Pull Request 合併改動。程式、依賴、文件、觀測規格、關卡地圖與選定的共用 checkpoint 隨 Git 交接。虛擬環境、快取和訓練時自動產生的輸出留在本機。[保存並分享最終 checkpoint](#保存並分享最終-checkpoint)

   ```powershell
   git switch main
   git pull --ff-only
   git switch -c experiment/pool-reward
   # 修改、檢查並提交後，推送分支以開啟 Pull Request
   git push -u origin experiment/pool-reward
   ```

## 看雙人通關與重測

完成[安裝](#組員安裝與共用)後，在專案根目錄執行這一行。程式會打開 Chrome、自動進入 `forest_01`，並載入[完整通關 checkpoint](checkpoints/shared/pure_rl_forest01_step123994.pt)。

```powershell
.\.venv\Scripts\python.exe .\watch_win.py
```

保持視窗可見，讓程式控制兩個角色。終端機印出 `success=True` 代表通關。預設會停在結算畫面，關閉 Chrome 即可結束，或在指令後加 `--close-after 5` 自動等 5 秒關閉。這是即時遊戲，觀看時不更新權重。

![標準環境第一局的雙人通關路線](experiments/pure_rl_forest01_step123994/win_route.png)

**判定通關看 `wins`。** 只有遊戲結算回傳 `game_state=endGame` 且 `success=true` 才計入。`both` 表示兩人完成該存檔的目標，例如第 16 段的目標只到高層。兩組評估皆從原始出生點開始，所有測試局都列入分母。

| 2026-12-14 固定通關權重 | 通關 | 死亡 | 成功局步數 | seed |
|---|---:|---:|---:|---|
| 標準 `FirewaterEnv.step()`，各段選最高機率 | **5/5** | 0 | 282–287 | 81000–81004 |
| 加速步進，僅 `exit` 依機率抽樣 | **24/24** | 0 | 276–286 | 82000–82023 |

兩組都固定地圖、出生點與角色分工。第二組實際抽到兩種進門選項。seed 控制策略抽樣，瀏覽器亂數未固定。這些結果只驗證此路線，未評估換關、換起點或全程抽樣。另從共用目錄做了[一次交接驗證](experiments/pure_rl_forest01_step123994/shared_check.json)，標準環境 282 步通關，未併入上表。

```powershell
$python = '.\.venv\Scripts\python.exe'
$win = '.\checkpoints\shared\pure_rl_forest01_step123994.pt'
& $python train_lift_rl.py --evaluate $win --native --episodes 5 --workers 2 --seed 81000
& $python train_lift_rl.py --evaluate $win --sample-last --episodes 24 --workers 3 --seed 82000
```

每次重測會建立 `ippo_evaluation_lift_*`，內含 `evaluation_summary.json` 與逐局 `episodes.jsonl`。[29 局結算紀錄](experiments/pure_rl_forest01_step123994/terminal_records.json) · [評估摘要與 SHA-256](experiments/pure_rl_forest01_step123994/verified_summary.json)

## 從出生點到雙門的訓練方法

**PPO 學的是每一段要選哪個動作組合。** 人工設計路線順序、角色分工、可選動作與持續時間、切段條件和進度獎勵。程式依角色座標、速度、落地與機關狀態決定何時換段。模型沒有從零自行發現整條路線。

每段的 `OptionPolicy` 用固定輸入 `1` 學習各選項的機率和一個價值估計。訓練時按當前機率分層抽樣，執行選項後，用該段回報做 clipped PPO 更新。已完成的前段固定選最高機率，每局都從出生點實際跑過前段。每個聯合步同時控制兩人，通常持續 8 個物理幀。這裡沿用 V4 的過池事件判定，另行設計各段回報。

這條路線的「純 RL」指權重更新只使用遊戲互動的回報，未使用 BC、示範標籤、人工接管、預錄動作或 Go-Explore 起點。整體方法是**分段合作式 PPO**。下層兩段採用分段 IPPO，後續依任務改用不同的控制方式。依 108 維觀測逐步選動作的 IPPO 另有實驗，兩者的動作空間、回報和控制方式不同。

| 接力順序 | 程式與 seed | 本段新增聯合步 | 局數 | 更新批數 | 交接存檔 |
|---|---|---:|---:|---:|---|
| ① 出生點到下層雙池 | [train_pools.py](train_pools.py) · 2028 | 9,693 | 324 | 17 | [雙池選項](checkpoints/shared/pure_rl_pools_step9693_options.pt) |
| ② 樓梯到毒池左岸 | [train_goo_rl.py](train_goo_rl.py) · 2029 | 14,304 | 250 | 15 | [毒池](checkpoints/shared/pure_rl_goo_step14304.pt) |
| ③ 拉桿到雙人上樓 | [train_lift_rl.py](train_lift_rl.py) · 2030 | 62,275 | 428 | 37 | [高層](checkpoints/shared/pure_rl_lift_step62275.pt) |
| ④ 推箱到雙門 | [train_lift_rl.py](train_lift_rl.py) · 接續 2030 | 61,719 | 240 | 21 | [通關](checkpoints/shared/pure_rl_forest01_step123994.pt) |
| **最終權重採用的訓練資料** | | **147,991** | **1,242** | **90** | |

步數含每局從出生點走到訓練段的過程。前兩輪合計 23,997 步，後兩輪共用計數器，所以通關檔名的 `123994` 已包含高層檔的 62,275 步。當中曾調整階段設計並從較早存檔重跑。表內只計入最後採用的更新，排除未沿用的分支、未抵達訓練段的嘗試、未完成批次與驗證局。

各段都用 Adam，`gamma` 與 `gae_lambda` 皆為 1。表中是每批更新的設定上限，達到 KL 條件時可提早結束。

| PPO 設定 | 學習率 | clip 範圍 | 最多 epochs | minibatch 大小 | 熵係數 | 目標 KL |
|---|---:|---:|---:|---:|---:|---:|
| [雙池](experiments/pure_rl_pools_step9693/effective_config.json) | 0.075 | 0.30 | 9 | 128 | 0.010 | 0.09 |
| [樓梯與毒池](experiments/pure_rl_goo_step14304/effective_config.json) | 0.13 | 0.55 | 12 | 256 | 0.010 | 0.20 |
| [機關](experiments/pure_rl_lift_step62275/effective_config.json)與[出口](experiments/pure_rl_forest01_step123994/effective_config.json) | 0.16 | 0.60 | 12 | 128 | 0.008 | 0.22 |

### ① 助跑與下層雙池

從隨機權重開始。火人和水人各有獨立的 actor、critic 與 Adam，收到相同團隊回報。火人學跨藍色水池，水人學跨紅色岩漿池。[下層訓練與評估](#純-rl-過池接力)

| 階段 | 每名角色學什麼 | 回報依據 | 批數 |
|---|---|---|---:|
| `approach` | 各從 6 個動作選 1 個，最多持續 12 步 | 水平位移，垂直速度低時的位移另加分 | 7 |
| `crossing` | 固定助跑，從池前 128 px 的 8 個切換點與 6 個後續動作中選 1 組，共 48 種 | 飛越距離、各自安全落地、雙人過池加分，扣除耗時 | 10 |

### ② 樓梯、轉向與綠色毒池

固定 ① 的最高機率選項。每段用一套新策略，兩人**共享參數、各自抽樣**，依各自的進度換段。團隊回報為兩人分數相加，雙人達標再加 0.25。每人的更新訊號從團隊回報扣除隊友分數的 90%，讓自己的表現更直接影響更新。[毒池逐批紀錄](experiments/pure_rl_goo_step14304/updates.csv)

| 階段 | 可學的動作組合 | 進度與達標條件 | 批數 |
|---|---|---|---:|
| `stairs` | 第 1 步與後續動作，共 36 組 | 往右上樓，抵達樓梯頂並停穩 | 2 |
| `turn` | 第 1、2 或 3 步後切換，共 108 組 | 轉向左上，抵達毒池右岸上方 | 3 |
| `bank` | 持續 1 個動作，共 6 種 | 落在右岸，依起跳位置評分 | 2 |
| `goo` | 持續動作或 1–3 步後切換，共 114 組 | 飛越綠色池面、左岸落地，再過至少 2 步仍在左岸且存活 | 8 |

### ③ 拉桿、升降平台與雙人上樓

固定 ①②，從 `lever` 開始逐段練習。下表和下一節的「共同」表示一個策略選一次，兩人執行同一選項。「各自」表示兩套獨立策略各選一次。「只練水人」或「只練火人」時，另一人延續上一段學到的動作。一般策略有 6 個持續動作可選，標有「可切換」的策略另有 30 種第 1 步後換動作的組合。

每人回報為該段最佳進度分，加上個人達標 3 分及雙人達標 4 分，死亡扣 2 分，每步扣 0.012 分。進度分依下表的目標位置、速度與機關狀態計算。兩套策略各用自己的分數，只有一套策略時取兩人平均。通過最高機率選項實測後才進入下一段。

| 階段 | 選動作的方式 | 回報與過段目標 | 批數 |
|---|---|---|---:|
| `lever` | 共同 | 往左靠近並啟動拉桿 25 | 2 |
| `lower33` | 共同 | 在拉桿附近停穩，等左側平台 33 降到底 | 2 |
| `approach33` | 共同 | 移到 640 層的起跳區 | 2 |
| `board33` | 共同 | 兩人落在降下的平台 33 上 | 2 |
| `line33` | 共同 | 在平台左端停穩，留出起跳距離 | 2 |
| `floor480` | 共同，可切換 | 從平台向右跳，在固定的 480 層站穩 2 步 | 3 |
| `touch22` | 共同 | 抵達並啟動下方踏板 22 | 2 |
| `lower30` | 各自 | 火人踩住 22 降下右側平台 30，水人移到右岸 | 2 |
| `board30` | 只練水人，可切換 | 火人維持踏板，水人跳上平台 30 | 3 |
| `ride30` | 各自 | 火人離開踏板，水人隨平台升到 384 層 | 2 |
| `touch20` | 各自 | 水人跳到 352 層踩踏板 20，火人在下方等候 | 2 |
| `return30` | 各自 | 水人維持踏板 20，等平台再度降到底 | 2 |
| `approach_back` | 只練火人 | 水人維持踏板，火人助跑到起跳區 | 2 |
| `board_back` | 只練火人，可切換 | 火人跳上降下的平台 30 | 2 |
| `ride_back` | 各自 | 水人離開踏板，火人隨平台升到 384 層 | 2 |
| `both352` | 只練火人，可切換 | 火人跳離平台，兩人連續 3 步都在 352 層或更高的固定地面 | 5 |

地圖的 y 座標向下增加。左側平台降下後，兩人直接從上面起跳。右側平台則實際載水人、火人各上升一次。高層存檔在標準環境選最高機率時 **5/5** 達標，加速步進且只抽樣 `both352` 時 **39/40** 達標。[機關與角色高度圖](experiments/pure_rl_lift_step62275/lift_progress.png) · [高層驗證紀錄](experiments/pure_rl_lift_step62275/verified_summary.json)

### ④ 推箱、跳上高台與分流進門

從高層存檔接續，保留前 16 個機關階段的模型與 Adam 狀態，沿用同一套 PPO 回報計算方式，依序訓練以下 8 段。

| 階段 | 選動作的方式 | 回報與過段目標 | 批數 |
|---|---|---|---:|
| `box` | 共同 | 把箱子推到左牆邊，兩人在箱旁停穩 | 2 |
| `on_box` | 共同 | 兩人站上箱子，也接受直接跳到左側高台 | 2 |
| `shelf224` | 共同，可切換 | 登上 224 層，在左端停穩 | 2 |
| `runway` | 共同 | 向右加速到起跳區 | 2 |
| `crest` | 共同，可切換 | 越過缺口，兩人都落在 128 層 | 6 |
| `hall` | 共同 | 往右跑到 192 層的出口走廊 | 2 |
| `split` | 各自 | 火人在火門前停下，水人繼續向右靠近水門 | 2 |
| `exit` | 共同 | 依兩人離各自門口的距離與速度給進度分，只有遊戲判定勝利才達標 | 3 |

最後三批 `exit` 依序通關 2/8、6/8、8/8。最後一批達到設定的 80% 門檻，最高機率策略也通關。這些是訓練局，固定權重的結果見[通關重測](#看雙人通關與重測)。

[第 1–58 批完整紀錄](experiments/pure_rl_forest01_step123994/all_updates.csv) · [最後一次續訓設定](experiments/pure_rl_forest01_step123994/effective_config.json) · [最後一次續訓摘要](experiments/pure_rl_forest01_step123994/training_summary.json) · [各段來源與未沿用的嘗試](experiments/pure_rl_forest01_step123994/verified_summary.json)

### 從機關或出口接力

`firewater.lift_options.v1` 存有下層與毒池已選定的選項編號、已訓練的機關與出口策略、Adam 狀態和 PyTorch 亂數狀態。觀看或續訓只需對應的共用檔與專案程式。紀錄裡的 `resume` 和 `source_runs` 保留歷史實驗名稱。若要改練前面的雙池或毒池，請分別用[雙池存檔](#純-rl-過池接力)或[毒池存檔](#純-rl-毒池接力)。

```powershell
$python = '.\.venv\Scripts\python.exe'
$mid = '.\checkpoints\shared\pure_rl_lift_step62275.pt'
$win = '.\checkpoints\shared\pure_rl_forest01_step123994.pt'

# 以下三個用途擇一
# 重測到雙人站穩高層，讀取 both
& $python train_lift_rl.py --evaluate $mid --native --workers 2 --episodes 5 --seed 75000

# 從第 17 段 box 開始，訓練到雙門
& $python train_lift_rl.py --finish --resume $mid --workers 4 --rounds 9

# 從第 59 批開始，只微調第 24 段 exit
& $python train_lift_rl.py --finish --resume $win --workers 4 --rounds 8 --last-rate 0.8
```

訓練另建 `ippo_run_lift_*`，每批保存 `lift_NNN.pt`，保留原檔。`--rounds` 是每段最多批數，至少跑兩批才檢查。最後一段另要求該批雙人達標率達到 `--last-rate`。看 `training_summary.json` 的 `status`、`completed` 和 `latest_checkpoint`。若為 `incomplete_*` 或 `stalled_*`，可核對 `updates.csv` 後用最新存檔續訓。完成 16 段可接推箱，完成 24 段才可交給 `watch_win.py`。

### 分別重練各段

下列指令依訓練順序排列。第一行從隨機初始化開始，後兩行預設分別讀取共用的雙池、毒池存檔。每行獨立執行，不會自動選取前一行新產生的模型。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python train_pools.py --seed 2028 --workers 1
& $python train_goo_rl.py --seed 2029
& $python train_lift_rl.py --seed 2030 --workers 4 --rounds 9 --finish
```

若要讓整條路線都沿用自己重練的結果，先確認雙池過關，將 `train_goo_rl.py` 的 `SOURCE` 指向第一輪摘要的 `options_checkpoint`。練完毒池四段後，再把 `train_lift_rl.py` 的 `GOO` 指向第二輪摘要的 `latest_checkpoint`。省略最後一行的 `--finish` 會在雙人上樓後停止。原實驗經過多次調整與續訓，使用同一 seed 仍可能得到不同的批數與結果。

## 純 RL（IPPO）從零訓練

以下使用 `train_ippo.py` 做逐步 IPPO 實驗。要重練上面的通關路線，請使用[分段訓練指令](#分別重練各段)。

在專案根目錄執行下列任一指令。兩種模式都以隨機初始化的模型和 V4 獎勵開始，每局從原版出生點出發。這次短跑共 2,048 個聯合步，預設每 512 步更新兩個模型一次，共四次成對更新，可用來確認環境、模型更新與檔案輸出。

| 模式 | 操作 |
|---|---|
| 無視窗訓練 | 加 `--headless`，Chrome 會自動進入 `forest_01`。進度顯示在目前終端機。 |
| 有畫面訓練 | Chrome 開啟後手動進入 `forest_01`。兩個角色出現後回終端機按 Enter，程式就會接管遊戲。 |

```powershell
# 純 RL，無視窗
& $python train_ippo.py --total-steps 2048 --headless --reward-condition shared_dual_pool_crossing_reward_v4

# 純 RL，有畫面
& $python train_ippo.py --total-steps 2048 --reward-condition shared_dual_pool_crossing_reward_v4
```

訓練會在回合結束後自動 Retry。在終端機前景執行時，按一次 Ctrl+C，程式會完成當前安全的更新並存檔。第二次 Ctrl+C 會立即中止，此時請使用已完成的 checkpoint。

### 純 RL 的 Windows 背景訓練(不太必要)

要把訓練放到獨立背景程序，並照常使用目前的 PowerShell，可在專案根目錄執行。兩份日誌會保存進度與錯誤，程式在指定步數存檔並結束。

```powershell
$runTag = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$trainingLog = "training-background-$runTag.log"
$trainingErrors = "training-background-$runTag.err.log"
$trainingProcess = Start-Process -FilePath (Resolve-Path -LiteralPath $python).Path `
    -WorkingDirectory (Get-Location).Path `
    -ArgumentList '-u', 'train_ippo.py', '--total-steps', '2048', '--headless', '--reward-condition', 'shared_dual_pool_crossing_reward_v4' `
    -WindowStyle Hidden -RedirectStandardOutput $trainingLog -RedirectStandardError $trainingErrors -PassThru
$trainingProcess.Id
Get-Content -LiteralPath $trainingLog -Tail 20
```

## 從隊友的 checkpoint 開始

先依[共用 checkpoint 表](#查找-checkpoint)確認存檔格式，再在專案根目錄執行對應的指令。要練推箱到雙門或微調最後進門動作，請直接看[從機關或出口接力](#從機關或出口接力)。

### 純 RL 毒池接力

用 [train_goo_rl.py](train_goo_rl.py) 載入 [pure_rl_goo_step14304.pt](checkpoints/shared/pure_rl_goo_step14304.pt)。這份 `firewater.goo_options.v1` 存檔已包含下層策略、上層四段的模型、Adam 狀態與 PyTorch 亂數狀態。`train_ippo.py`、`train_pools.py --resume` 與 `evaluate_goo.py` 使用其他格式。

```powershell
$python = '.\.venv\Scripts\python.exe'
$goo = '.\checkpoints\shared\pure_rl_goo_step14304.pt'

# 快速確認能載入，用標準環境跑一局，全程選最高機率
& $python train_goo_rl.py --evaluate $goo --native --greedy --episodes 1 --seed 65000
```

**接力訓練**時，在同一個 PowerShell 執行下列指令。程式只更新最後一段，從第 16 次更新接續。每批 18 局，`--rounds 2` 最多跑兩批，`--episodes 3` 指達標後自動評估 3 局。

```powershell
& $python train_goo_rl.py --resume $goo --rounds 2 --episodes 3
```

續訓另建 `ippo_run_goo_*`，保留原共用檔。至少跑兩批才會檢查是否達標。查看 `training_summary.json` 的 `status` 與 `latest_checkpoint`。若為 `incomplete_goo`，可用新存檔再跑 `--resume`，完成四段後才能用 `--evaluate`。要從下層權重重新訓練上層四段，可執行 `& $python train_goo_rl.py --seed 2029`。

#### 毒池訓練與評估

2026-12-14 以 seed 2029 接續[下層 9,693 步的純 RL 策略](checkpoints/shared/pure_rl_pools_step9693_options.pt)，新增 **14,304 個聯合步、250 局、15 次 PPO 更新**，歷次合計 23,997 步。階段判定、動作持續時間選項與進度獎勵由人工設計，PPO 依原版遊戲互動學習選項機率。更新時從團隊回報扣除隊友得分的 90% 作為基線。全程示範 0 局、0 筆動作，未使用 BC 或成功路線重播。

**重測共用權重**可依下表順序執行。程式自動開啟無頭 Chrome，預設用原版關卡加速步進，`--native` 改用 `FirewaterEnv.step()`。每次評估另建 `ippo_evaluation_goo_*`。

```powershell
& $python train_goo_rl.py --evaluate $goo --episodes 100 --seed 45000
& $python train_goo_rl.py --evaluate $goo --native --episodes 20 --seed 55000
& $python train_goo_rl.py --evaluate $goo --native --greedy --episodes 5 --seed 65000
```

| 原始出生點，固定權重 | 火人過毒池 | 水人過毒池 | 同局雙過毒池 | 動作序列種類 | seed |
|---|---:|---:|---:|---:|---|
| 加速步進，最後一段抽樣 | 98/100 | 98/100 | **97/100** | 7 | 45000–45099 |
| 標準環境，最後一段抽樣 | 20/20 | 20/20 | **20/20** | 4 | 55000–55019 |
| 標準環境，全程最高機率 | 5/5 | 5/5 | **5/5** | 1 | 65000–65004 |

三組都固定下層與上層前三段的最高機率選項，每局兩人都通過下層雙池。毒池成功要求兩人都先在右岸站穩、飛越綠色池面、在左岸落地，至少再過兩個聯合步仍存活且都在左岸。每步 8 幀，每局上限 96 步。加速測試有 3 局在毒池階段的 16 步內未能雙過。全程最高機率的 5 局重複同一條路線。這份毒池存檔的評估到左岸為止，後續機關另見[通關重測](#看雙人通關與重測)。

[訓練設定](experiments/pure_rl_goo_step14304/effective_config.json) · [訓練摘要](experiments/pure_rl_goo_step14304/training_summary.json) · [逐批成績](experiments/pure_rl_goo_step14304/updates.csv) · [訓練曲線與落地軌跡](experiments/pure_rl_goo_step14304/goo_training.png) · [驗證摘要與 SHA-256](experiments/pure_rl_goo_step14304/verified_summary.json)

### 純 RL 過池接力

**繼續練過池請用 `_options.pt`**。這份檔案保留兩個角色的助跑和過池策略、critic、Adam 狀態及 PyTorch 亂數狀態。下列指令從 9,693 個聯合步、17 次成對更新接續，固定已學到的助跑，從第 18 次更新開始練過池。

```powershell
$python = '.\.venv\Scripts\python.exe'
$options = '.\checkpoints\shared\pure_rl_pools_step9693_options.pt'
$export = '.\checkpoints\shared\pure_rl_pools_step9693.pt'

# 先重測共用的分段策略，再接續一批 24 局
& $python evaluate_pools.py $options 100 --options --seed 35000
& $python train_pools.py --resume $options --rounds 1 --workers 1

# 用原本的逐步環境重測匯出模型
& $python evaluate_pools.py $export 100 --seed 25000
```

`--rounds` 是這次最多新增的過池批數。每批 24 局，雙人同局過池至少 20 局便提早結束。程式自動開啟無頭 Chrome，另建 `ippo_run_pools_*` 資料夾。摘要的 `env_steps`、`updates_completed` 含先前訓練，`episodes_completed` 只計本輪。下次續訓看 `training_summary.json` 的 `options_checkpoint`，逐步評估看 `latest_checkpoint`。從零重跑可用 `& $python train_pools.py --seed 2028 --workers 1`。

**兩個檔案的用途不同**。分段權重只交給 `train_pools.py --resume` 或 `evaluate_pools.py --options`。匯出檔可用於 `evaluate_pools.py`、`evaluate_ippo.py --checkpoint` 和 `train_ippo.py --init-weights-from`。它把學到的切換位置和動作分布轉成 108 維輸入的 actor，只使用角色自身的水平位置。critic 歸零、optimizer 重新建立，無法用它恢復分段 PPO 的訓練狀態。匯出策略的動作機率高度集中，轉用逐步 PPO 時需另測探索能力和過池率。

#### 訓練與固定權重測試

2026-12-14 的 `ippo_run_pools_20261214_034800_184326` 從隨機初始化開始，seed 2028，無來源 checkpoint、示範 0 局與 0 筆動作。助跑 84 局、1,008 步，過池 240 局、8,685 步，每次動作重複 8 幀。過池階段的每個角色從左岸 128 像素內的 8 個位置和 6 種動作組成的 48 個選項中學習。沿用 V4 的安全落地判定，回報依助跑位移、飛越距離、安全落地、雙人過池和耗時設計。這輪不列入原始 V4 逐步 PPO 與 BC 的同條件比較。

| 固定權重，原始出生點 | 火人 | 水人 | 同局雙過 | 每局上限 | 抽樣種子 |
|---|---:|---:|---:|---:|---|
| 分段 IPPO，助跑取最高機率，過池選項依原分布抽樣 | 95/100 | 92/100 | **87/100** | 44 步 | 35000–35099 |
| 匯出模型，固定最高機率選項的切換位置，溫度 0.1 逐步抽樣 | 100/100 | 100/100 | 100/100 | 150 步 | 25000–25099 |

分段策略測得 18 種雙人選項組合，未雙過的 13 局有 3 局死亡、10 局超時。匯出模型的 100 局動作序列完全相同，都在第 28 步雙過。兩組均未驗證其他出生點、綠色毒液、機關或完整通關。種子控制策略抽樣，瀏覽器本身的亂數未固定。

[訓練設定](experiments/pure_rl_pools_step9693/effective_config.json) · [訓練摘要](experiments/pure_rl_pools_step9693/training_summary.json) · [兩份權重的 SHA-256、逐批成績和評估摘要](experiments/pure_rl_pools_step9693/verified_summary.json)

### 逐步 IPPO 的兩種接法

以下選項適用於 `train_ippo.py` 產生的逐步 IPPO checkpoint。

| 選項 | 保存的訓練狀態 | `--total-steps` 的意義 |
|---|---|---|
| `--resume` | 恢復兩個模型、optimizer、Python 與 PyTorch 亂數狀態、累計步數和更新次數，從新遊戲回合繼續。保留原獎勵版本，`--max-steps` 和 `--action-repeat` 須與原輪相同。 | 累計目標，須大於存檔步數。從 1,024 步續訓到 4,096，會再跑 3,072 步。 |
| `--init-weights-from` | 用兩個模型的權重和 PPO 設定開新實驗，建立新的 optimizer 和步數計數。可改用另一版獎勵，也可加入示範。 | 這一輪從第 0 步開始累積。 |

### 沿用原設定續訓

以下從 V4 **BC＋RL** 的 1,024 步繼續到 4,096 步。`--resume` 會從 `.pt` 讀取 V4 獎勵，兩份模型的分類仍為 BC＋RL。共用表中 V1～V4 的逐步訓練模型使用每局 1,200 步、每次動作重複 8 幀。自訂 checkpoint 請以隊友提供的 `effective_config.json` 核對設定。若要維持原更新節奏，也沿用 `--rollout`。

```powershell
$checkpoint = '.\checkpoints\shared\v4_bc_rl_step1024_final.pt'
& $python train_ippo.py --headless --resume $checkpoint --total-steps 4096 --max-steps 1200 --action-repeat 8 --rollout 512
```

純 RL 接法相同。例如將 `$checkpoint` 改為 `.\checkpoints\shared\v2_pure_rl_step4096_final.pt`，並把 `--total-steps` 改成 `8192`，可接著跑 4,096 步的 V2 純 RL。每次續訓會建立新的 `ippo_run_*`，預設沿用原模型的池前課程步數門檻。較早版本的 checkpoint 若使用舊版環境程式，摘要的 `environment_matches_checkpoint` 會記為 `false`。重現舊實驗時請使用原訓練對應的程式版本。

### 沿用權重開新實驗

下面範例從 V3 **純 RL** 權重開始，換成 V4 獎勵，這輪再跑 2,048 步。若來源曾做過 BC，重設 optimizer 與步數後仍要標記 **BC＋RL**。

```powershell
$checkpoint = '.\checkpoints\shared\v3_pure_rl_step4096_final.pt'
& $python train_ippo.py --headless --init-weights-from $checkpoint --reward-condition shared_dual_pool_crossing_reward_v4 --total-steps 2048
```

## 保存並分享最終 checkpoint

- [機關與出口分段 PPO](#從機關或出口接力) 依 `training_summary.json` 的 `latest_checkpoint` 取出 `lift_*.pt`。用 `training.steps` 命名為 `pure_rl_lift_step<步數>.pt` 或 `pure_rl_forest01_step<步數>.pt`，放進 `checkpoints/shared/`。一併提供對應程式版本、設定、訓練與驗證摘要。通關檔請附原版結算結果，並用 `watch_win.py <存檔路徑>` 確認可觀看。
- [毒池分段 PPO](#純-rl-毒池接力) 完成後，依 `training_summary.json` 的 `latest_checkpoint` 找到 `goo_*.pt`，以 `training.steps` 命名為 `checkpoints/shared/pure_rl_goo_step<步數>.pt`。一併提供設定、訓練摘要與評估結果。
- [下層分段 IPPO](#純-rl-過池接力) 需同時保存 `options_*.pt` 和 `pure_rl_pools_step*.pt`，並標明各自用途。

以下流程適用於 `train_ippo.py`。訓練到達目標步數時會自動寫出 `*_final.pt`，終端機的 `Summary:` 會顯示當輪 `training_summary.json`。按一次 Ctrl+C 正常停下也會存 `*_final.pt`，此時摘要為 `stopped`，應記錄實際步數。若跑到錯誤或強制中斷，可從已寫好的存檔接續，分享時請註明它是中途存檔。

確認摘要的 `checkpoint_step` 是要交付的步數。在專案根目錄執行下列 PowerShell，把 `$run` 換成此次訓練資料夾，把 `$methodTag` 換成與獎勵版本及訓練方法相符的標記，例如 `v2_pure_rl`、`v3_pure_rl_pool_practice` 或 `v4_bc_rl`。

```powershell
$run = '.\ippo_run_日期時間'
$methodTag = 'v4_bc_rl'
$summary = Get-Content -LiteralPath "$run\training_summary.json" -Raw | ConvertFrom-Json

if ($summary.status -notin @('complete', 'stopped') -or $summary.latest_checkpoint -notlike '*_final.pt') {
    throw '找不到正常收尾的最終 checkpoint。請先檢查訓練摘要。'
}

$runId = Split-Path -Leaf $run
$final = Join-Path "$run\checkpoints" (Split-Path -Leaf $summary.latest_checkpoint)
$checkpointName = "${methodTag}_${runId}_step$($summary.checkpoint_step)_final.pt"
$teamCheckpoint = Join-Path '.\checkpoints\shared' $checkpointName
New-Item -ItemType Directory -Path '.\checkpoints\shared' -Force | Out-Null
if (Test-Path -LiteralPath $teamCheckpoint) { throw "共用檔案已存在：$teamCheckpoint" }
Copy-Item -LiteralPath $final -Destination $teamCheckpoint -ErrorAction Stop
Get-FileHash -LiteralPath $teamCheckpoint -Algorithm SHA256
```

在自己的實驗分支只加入這份共用 `.pt`，提交並推送後開 Pull Request。`checkpoints/shared/` 的 `.pt` 可以由 Git 追蹤，`ippo_run_*` 的自動存檔仍留在本機。

```powershell
git add -- $teamCheckpoint
git diff --cached --stat
git commit -m "Share $checkpointName" -- $teamCheckpoint
git push -u origin HEAD
```

在 Pull Request 記下共用路徑、訓練方法、獎勵版本、來源 checkpoint、訓練用的 Git commit、seed、實際 PPO 步數、示範資料數和 SHA-256。把 `effective_config.json` 與 `training_summary.json` 一併交給隊友，方便查設定與結果。合併後，隊友在 `main` 執行 `git pull --ff-only` 取得共用檔，再把 `--resume` 或 `--init-weights-from` 指到該 `.pt`。

## BC＋RL 過池訓練

- `--pool-demo-episodes 10` 在 PPO 開始前以 10 個成功示範為收集目標，再以行為模仿更新指定角色的 actor。示範動作、模仿更新和 PPO 步數各自記錄。預設角色是火人，加 `--pool-demo-role watergirl` 則改為水人。收集時從原始起點出發，另一個角色由其模型控制。示範使用 `--action-repeat 8`，回合上限至少 36 步。
- 下列指令以已會過藍色水池的 V3 火人 BC＋RL checkpoint 初始化兩個模型。水人模仿完成後輸出 `_demo_pretrained.pt`，接著跑 1,024 個 PPO 聯合步並輸出 `_final.pt`。

  ```powershell
  # BC＋RL，水人先做行為模仿，再讓兩人做 IPPO
  $fireboyCheckpoint = '.\checkpoints\shared\v3_bc_rl_fireboy_step1024_final.pt'
  & $python train_ippo.py --total-steps 1024 --headless --init-weights-from $fireboyCheckpoint --reward-condition shared_dual_pool_crossing_reward_v4 --pool-demo-role watergirl --pool-demo-episodes 10
  ```

### 使用池前練習的 RL

從新模型開始時，使用 `--pool-practice-steps 1536` 須標為 **純 RL＋池前課程**。程式在訓練前段把火人帶到藍色水池附近，水人仍從原始位置開始。模型接手後，每個練習回合最多 48 步，PPO 用接手後的互動更新。達到累計步數門檻後，下一回合恢復原始起點。`training_summary.json` 的 `start_modes` 可查閱兩種起點的紀錄。池前課程改變了訓練起點，須單獨列出結果。

### 使用樓梯起點的 RL

`--stair-start-prob 0.5` 讓每回合有 50% 機率從右側樓梯頂開始：環境先重播一段錄好的 60 步聯合動作，兩人依序安全過池、站上樓梯頂（x≈1200、y≈764.5），過池事件照常記錄，回合最多 400 步。重播是確定性的，只支援 forest_01 與 `--action-repeat 8`。評估時加 `--start-on-stairs` 可單獨測這個起點（不可與過池檢查並用）。`training_summary.json` 的 `start_modes.stairs` 記錄這類回合。使用樓梯起點的結果須單獨列出。`firewater_env.py` 加入此功能後，舊 checkpoint 的 `environment_matches_checkpoint` 會記為 `false`，原版起點的環境行為不變。

### 自動探索（Go-Explore）起點

`go_explore.py` 讓程式自己找路線節點：從樓梯起點出發，把「兩人各自所在的 32 px 格子＋機關與平台狀態」當成一個 cell 存進 archive，每個 cell 記錄抵達它的最短聯合動作字串。每輪依新奇度（越少被選、越少被走到的位置權重越高）並略偏向接近門口高度挑一個 cell，重播回去後再隨機探索 40 步。角色死亡或身體位於會殺死自己的液體內時，該狀態不收入 archive。結束時以最遠點取樣挑出分散的起點：兩人都站穩、y ≤ 780，且回放後原地不動 10 步仍存活。

```powershell
# 探索 60 分鐘，輸出 go_explore_日期時間/archive.json
.\.venv\Scripts\python.exe go_explore.py --minutes 60
# 只對既有 archive 重新挑選並驗證起點
.\.venv\Scripts\python.exe go_explore.py --reselect go_explore_日期時間\archive.json --starts 12
```

訓練加 `--explore-archive <archive.json> --explore-start-prob 0.6`，每回合依機率從其中一個起點開始（可與 `--stair-start-prob` 並用，兩者機率總和 ≤ 1，回合最多 400 步）。評估加 `--explore-archive`，第 i 局使用第 i mod 起點數 個起點。重播只支援 forest_01 與 `--action-repeat 8`。`go_explore_*` 資料夾不進版控。

### 升降梯合作示範

左側平台 33 由機關 25（拉桿）控制：拉下拉桿平台會降到 y≈576，推回拉桿平台才會升回 480 層。站在平台上的人推不到拉桿，所以要兩人配合。`lift_demo.py` 一次只讓一個角色動，另一個原地等。`--operator` 指定推拉桿的角色（預設 fireboy），另一人坐平台。兩人從同一個樓梯起點出發、身體物理相同，所以推拉桿的人照走 archive 中 Watergirl 爬上 640 樓層的路線，坐平台的人照走她拉下拉桿並站上平台的路線，最後只搜尋推拉桿的人把拉桿推回去的那段。輸出 `lift_demo_日期時間/demo.json`。兩種分工都已錄好並驗證重播確定：[Fireboy 推拉桿、Watergirl 坐平台](demonstrations/lift_fireboy_operator.json)（457 步）與 [Watergirl 推拉桿、Fireboy 坐平台](demonstrations/lift_watergirl_operator.json)（453 步）。

```powershell
.\.venv\Scripts\python.exe lift_demo.py --archive go_explore_日期時間\archive.json --operator watergirl
# 從示範結尾繼續自動探索，起點只挑兩人都在 640 樓層以上（y ≤ 620）的狀態
.\.venv\Scripts\python.exe go_explore.py --root-demo demonstrations\lift_fireboy_operator.json --start-max-y 620 --minutes 60
```

訓練加 `--lift-demos demonstrations\lift_fireboy_operator.json demonstrations\lift_watergirl_operator.json` 會在 PPO 前對兩個角色做 BC：從原始起點重播示範，收錄樓梯起點前的兩人動作、之後每段正在動的角色動作，以及最後一段坐平台者在平台上等待的動作（推拉桿者在拉桿旁空等的部分不收）。同時把每段示範的分段點（推拉桿者到拉桿旁、坐平台者站上降下的平台）加入探索起點，搭配 `--explore-start-prob` 使用。評估加 `--lift-demos` 從這 4 個起點開始。`python lift_demonstrations.py 示範... --every 24 --out 起點.json` 另外沿路每 24 步切出中途起點、驗證後寫成可給 `--explore-archive` 使用的起點檔；訓練再加 `--start-curriculum` 時，先只抽離示範終點最近的起點，到 75% 訓練步數時線性開放全部起點。`--death-penalty` 可調整成形獎勵失敗時的懲罰（預設 2）。`evaluate_lift.py CHECKPOINT 20 輸出.json` 另外統計坐平台的人是否被送上 480 層（每個起點 20 局；較早的紀錄每個起點只有 5 局）。`--explore-archive` 可給多個起點檔，起點會合併。

### 跳過綠色毒液示範

704 通道的綠色毒液（x 768–928）兩人碰到都會死。`goo_demonstrations.py` 從升降梯示範中，某角色正在移動、第一次站上毒液右側通道的那一步開始重播，把該角色走到隨機位置（x 985–1045，再往右會滑下樓梯），一半的情況先停 1–4 步，再用固定規則跨越：往左走，到隨機的起跳點（x 935–985）往左跳，空中繼續往左，另一人原地等。只保留安全落在毒液左側的樣本。輸出的每個樣本含完整聯合動作字串、跨越開始的步數與跨越的角色，另可寫出跨越前的狀態當練習起點。訓練加 `--goo-demos`（需搭配 `--lift-demos`）會把跨越動作與升降梯示範一起做 BC。

```powershell
.\.venv\Scripts\python.exe goo_demonstrations.py demonstrations\lift_fireboy_operator.json demonstrations\lift_watergirl_operator.json --per-point 16 --out demonstrations\goo_jumps.json --starts-out demonstrations\goo_practice_starts.json
```

從已經會升降梯的模型開始時，用 `--preserve-init` 取代 `--lift-demos`（需搭配 `--init-weights-from`、`--goo-demos`，且 `--explore-archive` 要包含 `lift_demonstrations.py` 產生的起點檔）。程式先讓原模型從升降梯起點與原始起點各玩幾局，再只對跳過毒液的動作做 BC，同時用 KL 讓模型在其他狀態維持原本的動作分布；PPO 每個 minibatch 也加上同一個損失，權重由 `--anchor-coef` 調整。毒液旁通道內的狀態與死亡前最後 12 步不列入保留範圍。`python evaluate_goo.py CHECKPOINT 20` 統計完整回合中各角色走到毒液通道與跳過毒液的局數；只看死亡數會把「不敢走過去」誤認為安全。過水池只占每局開頭約 30 步，所以另外錄 60 局成功過池的狀態，用獨立的 batch 計算 KL。建議加上 `--anchor-coef 2`：預設 0.5 時，PPO 仍會磨掉部分跳躍能力（見下表）。`python evaluate_pools.py CHECKPOINT 400 OUT.json` 只測開頭的過池率，`python evaluate_normal.py CHECKPOINT 30 SEED OUT.json` 統計完整回合的過池、跳毒液與死亡原因。

`goo_takeover.py CHECKPOINT` 產生較準確的跳躍示範，可取代 `goo_jumps.json` 給 `--goo-demos` 使用：模型從樓梯起點自己玩，角色一進入毒液右側通道，就由只看位置與速度的固定規則接手，直到落在毒液左側；隊友繼續照模型行動，只收錄安全跳過的片段。角色若會從斜坡直接飛進毒液，規則會先在空中往右煞車，落在通道上再跳。加上 `--turn-back` 則改錄折返示範：跳過毒液的角色又回到左岸（x 600–800）時，固定往左走到離開為止。`--goo-demos` 可同時給多個檔案；`--preserve-init` 的保留範圍也不再包含左岸，以免把走回毒液的習慣一起保留。

```powershell
.\.venv\Scripts\python.exe goo_takeover.py <checkpoint.pt> --episodes 80 --out demonstrations\goo_takeover.json --starts-out demonstrations\goo_takeover_starts.json
```

### 推桿 22／平台 30 示範搜尋

推桿 20、22 任一被壓住時，右側平台 30（x 1088–1216，頂端 y 384）會降到 512 樓層。`pusher_demo.py` 一次只讓一個角色動：壓推桿的人先在推桿 22 中央站穩到平台 30 完全降下（archive 的狀態常帶著滑動，會滑離推桿），坐平台的人再站上降下的平台 30，壓推桿 22 的人再離開推桿讓平台升到 384 層，最後坐平台的人去壓推桿 20。起點取 Go-Explore archive 中壓推桿的人站在推桿 22 上、另一人在 512 樓層、平台 30 左邊（x 1000–1085）的最短 cell（站在平台正下方的人會擋住平台、被壓住動不了），每段用和 `lift_demo.py` 相同的貪婪搜尋，輸出 `pusher_demo_日期時間/demo.json`（不進版控）。

```powershell
.\.venv\Scripts\python.exe pusher_demo.py --archive go_explore_日期時間\archive.json --minutes 30
```

`--extend demonstrations\pusher_fireboy_operator.json` 在完成的示範後接兩段：Fireboy 先照爬升示範（`climb_demo.py`）爬上 480 層，再重播 Watergirl 原本的路線站上被推桿 20 壓低的平台 30（第 4 段）；接著 Watergirl 離開推桿 20，平台把 Fireboy 送上 384 層（第 5 段）。結果存成 [demonstrations/pusher_fireboy_operator_full.json](demonstrations/pusher_fireboy_operator_full.json)。

### 過池後折返、操作者爬升與後段評估

- `goo_takeover.py CHECKPOINT --pool-back`：角色過了自己的危險池後，又回到池子與樓梯之間的底層通道（Fireboy x 992–1060、Watergirl x 736–1060，y > 740）時，由固定規則往右走回樓梯。`--preserve-init` 的保留範圍也排除這段通道。
- `climb_demo.py`：升降梯結束後，搜尋坐平台的人走上 480 層（A 段），推拉桿的人再拉一次拉桿、站上降下的平台 33（B 段），最後跳上 480 層（C 段）。`--starts` 依段落邊界和每 16 步切出練習起點。`python evaluate_climb.py CHECKPOINT 20 OUT.json` 從升降梯結尾與 A 段結尾出發，統計兩人同時站上 480 層（y < 470）的局數。
- 路線示範：`demonstrations/route_after_lift.json`（`kind: route`）把兩段爬升示範與推桿完整示範中升降梯之後的動作，整段交給 `--goo-demos` 做 BC。`--preserve-init` 的 KL 不納入任何一人已站上 480 層以上（x > 170、y < 470）的狀態，以免和爬升示範互相抵銷。
- 完整通關路線：[demonstrations/full_clear.json](demonstrations/full_clear.json)（`firewater.top_route.v1`，從關卡起點共 1,559 步，重播結果為通關）。前 1,234 步是 `box_climb_wf.json`，接著 Watergirl 照 `go_explore_20261213_205451_620970` 的動作越過凸台，Fireboy 再照同樣 129 步越過，最後兩人各自走到門口。[demonstrations/full_clear_starts.json](demonstrations/full_clear_starts.json) 從第 940 步起每 24 步切一個起點（25 個全部通過存活檢查）；[demonstrations/route_to_doors.json](demonstrations/route_to_doors.json)（`kind: route`）把第 940～1,558 步交給 `--goo-demos`。一般訓練與完整回合評估每局最多 1,200 步，從關卡起點走這條路線會先被截斷，所以通關要從這些起點用 `evaluate_upper.py` 測。
- `controlled_driver.js` 的重置：通關後的結算畫面沒有「重試」，改為直接呼叫失敗畫面「重試」所用的 `game.level.retry()`。直接重新載入關卡狀態（`game.state.start`）不可行，之後角色死亡時結束動畫會卡住。
- `python evaluate_upper.py CHECKPOINT 2 OUT.json ARCHIVE...`：從 Go-Explore archive 的起點出發，每局最多 400 步，統計往上爬超過 40 px、站上左上方平台（y < 200）、站上門口那層（y < 200 且 x > 384）與通關的局數。
- 門口練習：以 V7 訓練，`--explore-archive` 除 Go-Explore archive 外加入 `demonstrations/full_clear_starts.json`，`--explore-start-prob 0.7`。`--preserve-init` 需要 `lift_demonstrations.py` 產生的起點檔，所以也一併加入 `demonstrations/lift_practice_starts.json`。通關率用 `python evaluate_upper.py CHECKPOINT 4 door_evaluation.json demonstrations/full_clear_starts.json` 測。

### 多關卡訓練（對付 overfitting）

只在 forest_01 訓練的模型換關卡後表現不如亂按（見下方結果），所以加了一套不依賴 forest_01 的觀測、獎勵與關卡切換：

- `level_navigation.py`：把關卡切成 32 px 格子（39×29），用簡化的平台移動規則（腳下 3 格內有地板才能往上，左右 2 格內的地板也算，否則只能往下掉；身高兩格；對該角色致命的液體上方那格不能進入）從門口倒推，算出每個角色到自己門口的走路距離（格數）。升降梯、移動平台和箱子不算，連不到門口的格子改用一般的空格距離。48 關都算得到門口，最長路徑中位數約 93 格、最長 267 格。
- `--observation ego`：354 維、以角色為中心的觀測：自身速度與存活、隊友相對位置與速度、到自己門口的方向、走路距離與 3 格後的路徑點、腳邊 9×7 格（地面、岩漿、水、毒液）、最近 4 個機關（相對位置、速度、狀態、類型）、最近 3 顆自己能拿的寶石、8 方向射線（含移動中的平台），以及剩餘步數比例。不含任何絕對座標，所以可以用在每一關。`--observation forest01`（預設）維持原本 108 維。
- V8 `generic_door_distance_reward_v8`：每步 −0.001；存活的角色往自己門口每近 1 格 +0.1、遠 1 格 −0.1（每步最多 ±3 格，避免距離圖跳動）；站在自己門前 +1、離開 −1；寶石 +0.2；拉桿／推桿第一次離開初始狀態 +0.2；通關 +20，失敗 −2。都只用關卡本身的資料計算。
- V9 `generic_door_novelty_reward_v9`：V8 加上單局的新奇度獎勵。存活的角色每走進一個 32 px 格子，給 0.02/n（n 是該角色本局第幾次進入這格），計數每局歸零，站著不動不給分。和 V6 不同，計數不跨局累積，所以每局都可以重新探索。`train_levels.py --reward-condition generic_door_novelty_reward_v9`。
- ego2 觀測（`train_levels.py --observation ego2`）：在 ego 的 354 個數值後面（剩餘步數比例之前）再加 18 個子目標數值，共 372 個。它們用和門口路線相同的格子模型（`LevelGrid.target_distance`，角色站在拉桿或按鈕旁），算出到拉桿與按鈕的走路路線：
  - `switch_near0/1`：走路距離最近的兩個拉桿或按鈕的路點、距離、該 group 是否已打開、是否存在。
  - `partner_switch`：最近一個「它控制的平台在隊友去門口的路上」的開關，也就是能幫隊友開路的那個。
  - `own_block`：自己去門口的路是否經過某個 group 的平台、那個 group 是否已打開，以及隊友到它的開關的走路距離。
  路線本身忽略會動的平台，所以關著的門會顯示成「路上有平台」。滑輪、風扇、吊掛平台和箱子不在其中。`--init-weights-from` 可以從 ego 模型開始：同名輸入照搬，新增的 18 個輸入第一層權重從 0 開始，所以一開始的動作和價值與原模型完全相同（已驗證差距 < 1e-6）。原本 354 個數值與 ego 完全相同，`evaluate_levels.py` 依 checkpoint 的特徵名稱自動選 ego 或 ego2。ego2 的示範在 `demonstrations/levels_ego2/`（`--bc-demos demonstrations/levels_ego2`）：`record_demo.py --replay 示範.npz --observation ego2 --headless` 重播原示範的動作、用 ego2 重新記錄，檔名不變；動作播完還沒進門時最多原地再等 30 步。遊戲物理不是每次都一樣，所以重播要確認仍然通關：forest_01、forest_04、forest_12 的第 1 局一次成功，forest_14 第 2 次重播才成功（有一次在中途分岔，只拿到 12 顆寶石）；forest_12 的第 2、3 局重播 3 次都一樣沒過關（它們是同一個瀏覽器裡接著錄的第 2、3 局，重置後還留著的遊戲狀態重現不了），改由同一個 BC 模型用自己的 ego 觀測代打、存 ego2 觀測，6 局通關 2 局（365、629 步）。`--policy` 的模型觀測和 `--observation` 不同時，模型用自己的編碼決定動作。之後錄的示範檔也存每一步的遊戲狀態（zlib 壓縮的 JSON），`level_demos.py` 遇到特徵名稱不同的檔案會用它和 `parsed_level/levels/` 的關卡重新編碼（已驗證 ego2 重算與直接記錄相差 < 1e-7）；沒有存狀態的舊檔則會提示用 `--replay` 重播。`level_demos.py` 現在比對特徵名稱而不只是數量。編碼每步約多 6 ms。
- `level_navigation.DeviceRoutes`（V10 用）：考慮機關的走路距離。`LevelGrid` 保持不變，路徑進度評估與 ego 觀測仍用它，所以和先前的結果可以比較。
  - **分層：** 每一組同時有拉桿／推桿和平台／風扇的機關，各占一個位元，最多 6 組，共 64 層；位元為 1 表示這組已從初始狀態切換。
  - **平台：** 在每一層裡，滑動平台是實心地板，位置在初始處或移動 (dx, dy) 格後；旋轉平台在初始處是地板，切換後消失。
  - **其他機關：** 吹著的風扇讓氣流內的格子可以往上；滑輪繩長範圍內的格子可以往上；吊台在靜止處是地板；直立滑動平台掃過的那一欄可以往上。
  - **切換：** 站上拉桿或推桿的格子，算 1 格的代價切換該組。推桿也當成會保持（偏樂觀，遊戲裡推桿要有人站著才會維持）。
  - **找路：** 從門口對（層, 格）倒推廣度優先搜尋。在自己這層到不了門口的格子，例如推桿在隊友那一側的閘門，改用其他層的距離，每差一組加 5 格（`SWITCH_PENALTY_TILES`）。這樣隊友站上推桿時，另一人的距離會變短，團隊獎勵就會鼓勵合作。再不行就用任一層的空格距離，最後用 `LevelGrid` 的距離。
  - **目前狀態：** 遊戲中由各組平台／風扇的 `raw_state` 判斷目前在哪一層。
  - **沒有模擬的：** 箱子、球、滑輪兩端的重量平衡。
  - **關卡擷取：** `level_capture.js` 因此多記錄 `starts`（兩人起點）、每個機關的 `initial_state`、滑輪的錨點／繩長／平台位置與吊台平台位置。
- V10 `generic_device_door_reward_v10`：與 V8 相同，但走路距離改用 `DeviceRoutes` 在目前機關狀態下的距離。
- **路線檢查（訓練 36 關＋validation 6 關的 84 個起點）：**
  - **舊模型：** 56 個起點在路線上。
  - **新模型：** 46 個在目前狀態就有完整路線（可包含自己去切換機關）；其餘要靠隊友切換或備用距離。
  - **路線變少的原因：** 主要是舊模型直接穿過關著的閘門，例如 forest_08 火人從 36 格變成 152 格，因為門口那間房要先到最底下的拉桿打開閘門。
  - **與實際軌跡比對：** 用診斷軌跡比對，實際走過的格子沒有一格在新模型的每一層都是封閉的。
  - **驗證：** 在 forest_13 把火人放上推桿，閘門平台狀態變成 1，水人的距離從 54 降到 49 格（拿掉 5 格切換罰分）。
  - **計算時間：** 每關約 0.1～0.2 秒。
- `diagnose_levels.py CHECKPOINT EPISODES OUT.json [--argmax] 關卡...`：記錄每一步兩人的位置與死亡，整理出每個角色最接近門口的格子、在第幾步到達、之後還走過幾格、那一格是否在走路距離模型算出的路線上，以及附近 3 格內的機關，用來判斷模型卡在哪裡。
- `--levels train`（或 `heldout`、或關卡檔名清單）：[level_sets.json](level_sets.json) 把森林神殿分成訓練 36 關、保留 12 關（05、09、13、17、21、25、29、bonus_2，連同它們的 `_1` 變體），保留關卡完全不參與訓練，用來量測對沒看過的關卡的表現。保留的 12 關再分成 validation 6 關（05、13、13_1、21、25、25_1）與 test 6 關（09、09_1、17、17_1、29、bonus_2），兩組都把關卡和它的 `_1` 變體放在一起：比較方法、決定下一步只看 validation，test 只在最後報告時計分，不拿來挑設定。`--levels` 與 `evaluate_levels.py` 可用 `train`、`validation`、`test`，`heldout` 等於 validation＋test。這個分法在看到下方 seed 2028 的結果之前就定下了；但先前的 12 關整體結果曾影響 seed 2028 的設定，所以 test 不是完全乾淨。每 `--level-switch-every` 局（預設 3）隨機換一關；換關會重新載入遊戲，約 5 秒。`--levels` 需要 `--observation ego` 與 `--headless`，獎勵預設 V8，不能和 forest_01 的練習起點或示範並用。`episodes.csv` 多了 `level` 欄。

```powershell
& $python train_ippo.py --headless --observation ego --levels train --total-steps 327680 --max-steps 2000
& $python evaluate_levels.py $checkpoint 5 level_evaluation\heldout.json heldout
```

- `train_levels.py`：多關卡的平行訓練。`--envs`（預設 6）個子程式各開一個無視窗 Chrome，各自抽關卡（每 `--level-switch-every` 局換一關）、各自重置，主程式只負責選動作和 PPO 更新。收集是非同步的：哪個遊戲先回來就先給它下一個動作，正在換關（約 5 秒）的遊戲不會讓其他遊戲停下來。每次更新用 `--rollout`（預設 128）× 遊戲數個步數，各遊戲的片段分開算 GAE（`Rollout.concatenate`）。瀏覽器出錯時該子程式重開 Chrome，出錯的那局記為截斷，連續失敗 4 次才中止。只支援 ego 觀測與 V8、V9、V10（或 V1）獎勵，`--resume`、`--init-weights-from`、`--entropy-coef` 可用，checkpoint 格式與 `train_ippo.py` 相同，`evaluate_levels.py` 可直接讀取。輸出在 `ippo_levels_run_*`。
- `record_demo.py`：在訓練關卡錄鍵盤示範，給多關 BC 用。`python record_demo.py forest_14` 開一個看得到的 Chrome，一個人同時操作兩個角色：火人用方向鍵，水人用 W／A／D。遊戲用和訓練相同的步長推進（每步 8 個物理幀，每秒 7.5 步，最多 1,200 步，和訓練上限相同），每一步記下兩個角色的 ego 觀測與動作。按鍵直接讀 Windows 的鍵盤狀態，所以要讓 Terminal 保持在前景、Chrome 只用來看；Chrome 取得焦點時會暫停，並在遊戲畫面左上角提示；點回 Terminal 後倒數 3 秒自動繼續。P 暫停／繼續，R 重來（不存），長按 Esc 1 秒結束；`--fps 4` 可放慢。通關的局存成 `demonstrations/levels/關卡_時間.npz`，失敗的局預設不存（`--keep-failed` 會存，並去掉死前 12 步）。只接受訓練關卡，validation 與 test 關卡不能錄。`--list` 列出有風、滑輪或吊掛平台的訓練關卡；`--replay 動作檔.json` 用錄好的動作字串代替鍵盤，例如 `demonstrations/full_clear.json` 在 forest_01 重播可通關（1,559 步、7 顆寶石），已存成 `demonstrations/levels/forest_01_20261218_084145.npz`。目前另有兩份鍵盤錄製的通關示範：forest_14（風＋箱子，618 步）與 forest_04（滑輪＋拉桿＋推桿＋箱子，458 步）；有吊掛平台的關卡還沒有示範。`--policy CHECKPOINT.pt --episodes N --headless` 改由訓練好的模型抽樣代打，只存通關的局（`--max-saved` 存到幾局就停）；seed 2028 的模型在 forest_12 跑 6 局都沒有通關（每局 1,200 步、4 顆寶石），下面 BC 模型的評估則在 forest_12 兩局都通關。後來改用這個 BC 模型（`ippo_levels_run_20261218_120820_916737` 的 final）代打 forest_12，4 局通關 3 局（606、474、581 步），存成 `demonstrations/levels/forest_12_20261219_*.npz`（來源記為 `policy:`，是模型自己的通關，不是人錄的）。
- 每局上限：2026-12-18 起 `train_levels.py --max-steps` 預設 1,200（先前的實驗是 2,000）。錄到的通關只花 458–618 步，1,200 步足夠。BC 讀示範時以訓練的上限截斷（forest_01 重播的 1,559 步只用前 1,200 步），並依該上限重算觀測裡的剩餘步數比例。`evaluate_levels.py` 預設用 checkpoint 自己的上限（`run_config.max_steps`，舊模型仍是 2,000），`--max-steps N` 可覆寫；`--temperature T` 調整抽樣的隨機性（1 是訓練時的分布，越小越不隨機，0 是永遠選機率最高的動作），`--seed N` 換抽樣種子；評估與代打的 PyTorch 只用 1 個執行緒，原本 6 個評估各自空轉 2 個以上核心，Chrome 搶不到 CPU。
- `train_levels.py --bc-demos demonstrations/levels`（`level_demos.py`）：PPO 開始前，先用示範的動作對兩個 actor 做 `--bc-pretrain-updates`（預設 1,000）個 minibatch 的行為模仿；PPO 期間每個 minibatch 再加上權重 `--bc-coef`（預設 0.1）的示範 cross-entropy，避免示範學到的行為被 RL 很快洗掉。預設只用通關的局（`--bc-include-failed` 也用失敗的局）。示範檔、步數、各動作次數，以及模仿前後的準確率都記錄在 `config.json` 和 `training_summary.json`。用到示範的模型屬於 BC＋RL。
- `--near-door-prob P`（反向課程）：每局重置後，以機率 P 把兩個角色直接移到離自己門口約 r 格走路距離（`LevelGrid`）、腳下是實地的格子（該距離沒有可站的格子時，用最接近的），原地等 2 步落地後再開始這一局（`vector_env.near_door_start`）。r 是每關各自的出發距離，所有遊戲共用：從那裡過關就往外加 `--near-door-step`（預設 4）格，失敗就往內縮 `--near-door-back`（預設 1）格，最少 4 格，起始 `--near-door-start`（預設 8）。r 會停在通關率約 back／(step＋back) 的距離：預設 4／1 是 20%，兩者相等是 50%。`--near-door-mix M` 讓這類局有 M 的比例改從 4 格到 r 之間隨機的距離出發，複習較近的起點，這些局不會改變 r。這類局的步數上限是 30r＋150，機關維持初始狀態，路徑進度從移動後的位置算，不計入 `--weight-levels` 的權重；`episodes.csv` 的 `near_door` 欄記錄 r，`training_summary.json` 記錄各關目前的 r 與這類局的通關數。評估一律從原始出生點開始。
- `--scatter-prob P`：以機率 P 讓兩個角色各自從關卡中任一可站的格子出發，距離各自獨立抽（2 格到全關最遠），所以常有一人先到門口、要等另一人的情況。這類局不改變課程的 r，也不計入 `--weight-levels`；`episodes.csv` 的 `start` 欄區分 `normal`、`near`（會改變 r）、`review`（`--near-door-mix`）與 `scatter`，`training_summary.json` 的 `starts` 記錄各類的局數與通關數。
- `--mirror-prob P`（`mirror.py`）：以機率 P 讓策略玩左右鏡像的關卡。遊戲本身不變，只把觀測左右翻轉（水平位移與速度變號，格子視窗與射線左右對調），再把策略選的左右動作換回來。`evaluate_levels.py --mirror` 可在鏡像關卡上評估。`python test_mirror.py` 把擷取到的地圖真的左右翻轉後重新編碼，48 關、1,920 筆觀測與 `mirror.py` 的結果完全相同；例外是 45 度斜坡剛好切過格子中心、或門剛好在格線上時，`LevelGrid` 的取捨方向固定，測試時會避開；另外左右兩條路一樣短時，路點固定選左邊，測試會另外計數。
- `--lr-final-fraction F` 與 `--entropy-final E`：整段訓練中把學習率線性降到起始值的 F 倍、把熵係數線性改到 E（預設都不變）。過關要兩人走進門口後一起站住約 6 步（8 影格一步），策略太隨機時很難站穩。直接把角色傳送到門上不會觸發開門，必須走進去。
- `--weight-levels`：依各關最近的路徑進度加權抽關。每局結束後把該局的路徑進度（通關算 1）以 0.8／0.2 做指數平均，抽關權重為 `--weight-floor`（預設 0.25）＋1－平均進度，所以還走不到門口的關卡抽得多、已經會走的關卡抽得少；沒玩過的關卡權重 1。權重放在各子程式共用的記憶體，`training_summary.json` 記錄 `level_progress`、`level_weights`。
- 速度（V8、每局最多 2,000 步、訓練 36 關）：1 個遊戲每秒約 25 步；6 個遊戲同步收集（每步都等最慢的遊戲）約 55 步，改成非同步後約 83 步；10 個遊戲也是約 83 步，沒有更快，所以預設 6 個。多關卡的 `train_ippo.py` 前一晚約每秒 8.5 步，但當時同時跑了兩個訓練和評估，不是單獨量測的。

```powershell
& $python train_levels.py --levels train --envs 6 --total-steps 1000000
& $python train_levels.py --levels train --total-steps 1000000 --entropy-coef 0.02 --weight-levels --init-weights-from $checkpoint
& $python evaluate_levels.py $checkpoint 5 level_evaluation\validation.json validation
```

### 關卡變體、ego3 觀測與加速（2026-12-23）

先前的模型在訓練關卡最多通關 20/144，沒看過的關卡一局都沒過。這一輪做了四件事：

1. 用訓練關卡生成大量新地圖。
2. 讓觀測看得到更多機關。
3. 加快模擬速度。
4. 另留一組沒訓練過的變體，用來量泛化。

validation 和 test 關卡維持原本的分法，生成時都不碰。

- **關卡變體 `level_variants.py`**：遊戲本身不改，只把一張新的 Tiled 地圖交給瀏覽器，取代原關卡的檔案。物理、液體和機關都由遊戲照常建立。變體有兩種：
  - **edit**：拿一個訓練關卡做部分修改：
    - 把角色出生點或門移到別的可站位置。
    - 在平地挖火池、水池或綠池。
    - 在空中加短平台。
    - 移動寶石。
  - **room**：從零生成的一個房間，有隨機的地板、平台、斜坡和水池，沒有機關。用來練走路、跳平台、跳過各色水池這些單一技能。

  每個候選地圖都會在瀏覽器裡載入一次並擷取地圖。只有兩個角色都走得到自己的門（`LevelGrid` 的走路距離有限）才保留，結果記在 `level_variants/NAME/index.json`。

  ```powershell
  & $python level_variants.py make train_mix --edits 30 --rooms 600 --seed mix1
  & $python level_variants.py make probe --edits 3 --rooms 60 --seed probe1
  ```

  - `train_mix`：從 1,680 個候選保留 1,510 個（935 個 edit、575 個 room），用來訓練。
  - `probe`：從 168 個候選保留 155 個（96 個 edit、59 個 room），種子不同，不拿來訓練，只用來量通關率。
  - `--edits` 只接受訓練關卡。訓練和評估時用 `--levels variants/train_mix` 指定整組，或用 `variants/train_mix/檔名.json` 指定單一變體（檔案放在 `level_variants/`，但參數的開頭是 `variants/`）。
- **變體的已知限制**：
  - `LevelGrid` 不考慮機關，所以 edit 仍可能把出生點或門放到只能從另一側打開的閘門後面。生成時會讓新東西離原有機關至少幾格，但這個檢查不能證明每個變體都過得了。
  - probe 的 edit 和訓練用的 edit 來自同樣 36 張底圖，所以 probe 的 edit 只能算「同一張圖改過」的泛化；room 才是真正沒看過的地形。
- **換關改由頁面處理**：最早用 Playwright 的 `page.route` 攔截地圖檔，但這會關掉瀏覽器快取，換一次關要約 12 秒。現在改用 `workflow_utils.VARIANT_INIT_JS`：
  - 頁面初始化時，攔截 `XMLHttpRequest.open` 和 `fetch`。
  - `sessionStorage.__fwVariant` 有值時，把 `/data/<原關卡>` 換成變體地圖的 blob URL。
  - 換一次關約 3.3 秒。
- **加速**：
  - 按鍵改在頁面內一次送出（`env.act`），不再透過 Playwright 一個一個按。
  - 射線改成向量化計算（`features.py`，`test_rays.py` 確認和舊版結果相同；`test_fast_step.py` 確認快速步進和原本一致）。
  - 用變體關卡、1,200 步上限的短測結果：

  | 遊戲數 | 每秒步數 |
  |---:|---:|
  | 6 | 105 |
  | 8 | 131 |
  | 12 | 146 |
  | 16 | 157 |

  先前在原始關卡、6 個遊戲時約每秒 83 步。這一輪用 16 個遊戲，長時間訓練約每秒 165–175 步，最後的 795 萬步花了約 13 小時。
- **ego3 觀測（`--observation ego3`，436 維）**：在 ego（354 維）上加 82 維：
  - 機關欄位從 4 個增加到 6 個（多 2 × 21 維）。
  - 6 個機關各加：
    - 類型旗標：重箱、風、球、滑輪。
    - 平台的移動量 `travel.dx/dy`（地圖屬性 dx/dy ÷ 8）。
      - 這個值的方向和平台實際移動相反，旋轉平台也不會這樣平移；ego_obs_v2 的 ego3 已改正，見 [ego3 的平台移動量](#ego3-的平台移動量)。
    - `link.dx/dy/state/present`：開關（拉桿、推桿）與同組被控制機關（平台、風、窗）之間，最近一個的相對位置與狀態。
  - 從 ego 的 checkpoint 接續時，新增輸入的權重從 0 開始，所以一開始的行為和原模型相同。
- **修正的錯誤**：
  - 生成器曾把兩顆寶石放在同一格（177 個 train_mix 變體），或把寶石放在出生點 96 像素內（292 個）。原版關卡兩種情況都沒有。這會讓遊戲 Retry 後寶石對不上，造成約 5% 的重置錯誤。
    - 現在 `_gem_spots` 會避開實心格、機關、出生點 96 像素內，以及其他寶石 64 像素內的位置。
    - `fix_gems` 修正了已生成的檔案。
  - 重置時若仍遇到寶石重複或缺少，`firewater_env.reset` 會重新載入關卡頁，最多試 3 次（`reset_reloads`）。
  - 子程式的錯誤訊息現在會附上發生位置（最後 5 個呼叫層）。
  - 修正後重置錯誤沒有再增加：整段訓練共 66 次，都在修正之前。
- **訓練**：
  - 從改良版課程（v2，`ippo_levels_run_20261220_070526_734570` 的 final）的權重開始，改用 ego3。
  - 關卡是 36 個訓練關卡各重複 10 次，加上 1,510 個 train_mix 變體，共 1,870 項，所以原版關卡約佔 19%。
  - 前 204.8 萬步分兩段跑（中途因寶石錯誤停下修正）。之後從 u1000 續訓到 1,000 萬步（`ippo_levels_run_20261222_233653_731471`，seed 2030）。
  - 總計 13,835 局，3,550 局通關：正常起點 1,684／9,693 局、門附近起點 1,587／2,788 局、隨機起點 279／1,288 局，另有 66 局因錯誤中止。
  - 熵在最後降到約 0.40／0.35。

  ```powershell
  & $python train_levels.py --levels train train train train train train train train train train variants/train_mix --observation ego3 --envs 16 --total-steps 10000000 --near-door-prob 0.2 --scatter-prob 0.1 --lr-final-fraction 0.3 --checkpoint-every 100 --seed 2030 --resume <u1000 checkpoint>
  ```

  訓練中從原始出生點出發的通關率如下，三類在 300 萬步之後都大致持平：

  | 訓練步數 | 原版關卡 | edit | room |
  |---|---:|---:|---:|
  | 205 萬–300 萬 | 9.5% | 5.6% | 32.8% |
  | 300 萬–400 萬 | 16.1% | 7.1% | 36.3% |
  | 400 萬–500 萬 | 13.0% | 7.1% | 40.3% |
  | 500 萬–600 萬 | 12.7% | 9.1% | 33.5% |
  | 600 萬–700 萬 | 12.6% | 5.7% | 38.8% |
  | 700 萬以上 | 10.0% | 6.7% | 43.6% |

- **評估（2026-12-23）**：上限 1,200 步、評估種子 13026。validation 6 關各 20 局；probe 155 個變體各 2 局。檔案在 `level_evaluation/variants/`。這一輪沒有跑 test。

  | 模型 | validation 通關 | validation 路徑進度 | probe edit 通關 | probe edit 路徑進度 | probe room 通關 | probe room 路徑進度 |
  |---|---:|---:|---:|---:|---:|---:|
  | v2（改良版課程，ego） | 0/120 | 0.324 | 17/192（8.9%） | 0.487 | 33/118（28.0%） | 0.770 |
  | ego3＋變體，400 萬步 | 0/120 | 0.299 | 15/192（7.8%） | 0.453 | 41/118（34.7%） | 0.754 |
  | ego3＋變體，700 萬步 | 0/120 | 0.301 | 19/192（9.9%） | 0.444 | 44/118（37.3%） | 0.770 |
  | ego3＋變體，1,000 萬步 | 0/120 | 0.296 | 18/192（9.4%） | 0.461 | 44/118（37.3%） | 0.771 |

  - 有通關的 probe 變體數：v2 是 edit 9／96、room 18／59；1,000 萬步是 edit 10／96、room 23／59。
  - probe 的 edit 有一半左右的局死亡（v2 94 次、1,000 萬步 93 次，共 192 局）；room 四個模型都沒有死亡。
  - validation 各關的路徑進度和 v2 幾乎相同（forest_13 約 0.53–0.55，forest_21 約 0.1）。
- **結論**：
  - 變體訓練讓沒看過的簡單 room 通關從 28% 升到 37%。
  - 改過的原關卡（edit）沒有進步。
  - 原版 validation 仍是 0 通關，路徑進度也沒有比 v2 好。
  - 也就是說，模型學到了更多單純地形的走法，但還不會應付沒看過的機關組合。原版關卡過關需要兩人配合機關，這正是 room 沒有、edit 只能沿用原關卡的部分。
  - 只有一個訓練種子，每個 probe 變體只跑 2 局，幾個百分點的差距不足以排名。
- **帶機關的 room（`device_rooms.py`，`droom_*`）**：上面的 room 沒有機關，所以另外生成有機關的房間。每個房間 1–4 層，兩個角色從最下層蛇形往上走，每層中間放一種機關：
  - `lever_gate`：拉桿打開閘門。
  - `pusher_gate`：閘門兩側各一個推桿，要壓著才會開，兩人輪流替對方開門。
  - `box_gate`：把箱子推到推桿上，讓閘門保持打開。
  - `bridge`：10 格寬的綠池跳不過去，要用拉桿放下平台當橋。
  - `plain`：沒有機關，最多兩個水池。

  層與層之間是樓梯或升降梯。升降梯上下各有一個推桿，壓著才會升起，兩人要輪流替對方壓。左右方向、位置、層數和誰先走都是隨機的。

  每個房間生成時會附一份解法（`plan`），檢查時由腳本依解法在遊戲裡實際操作兩個角色，**遊戲判定通關才保留**，所以保留的房間都確定過得了。通關動作存在變體檔的 `solution`，每人一串 0–5 的動作。

  ```powershell
  & $python level_variants.py make probe_devices --edits 0 --device-rooms 60 --seed devprobe1 --workers 4
  & $python level_variants.py make train_devices --edits 0 --device-rooms 600 --exclude probe_devices --seed dev1 --workers 12
  ```

  | 組別 | 用途 | 保留 | 解法沒走完而刷掉 | 1／2／3／4 層 |
  |---|---|---:|---:|---:|
  | `train_devices` | 訓練 | 372 | 110 | 90／162／55／65 |
  | `probe_devices` | 只用來量泛化 | 48 | 9 | 19／22／3／4 |

  - 五種機關（含升降梯）在訓練組各出現在 127–200 個房間。刷掉的房間不一定過不了，多半是腳本沒走完，而且多層的比較容易被刷掉。
  - 單層房間的變化不多，第一次生成時 probe 有 12 個房間和訓練組完全相同。現在同一組內不會有重複的地形與機關，`--exclude` 會再排除和 probe 相同或左右鏡像的房間；兩組目前沒有重疊，但用的是同一套機關樣板。
  - 每次載入後角色位置會差約 0.02 px，搭升降梯時會放大，所以存下的動作不一定能原樣重播；`plan` 會依當下狀態反應。`python test_device_rooms.py [組別] [數量]` 先重播動作，失敗再用 `plan` 最多試 3 次；兩組各抽 6 個都能通關，其中 1 個要靠 `plan`。

  限制：機關只有拉桿、推桿、箱子、閘門、橋和升降梯，沒有風、球、滑輪和吊掛平台；每層的結構固定，比原版關卡規律。結果見下一段。

- **加入帶機關 room 的續訓（2026-12-24）**：
  - 從上面 1,000 萬步的 ego3 模型接著練 500 萬步（`ippo_levels_run_20261223_205027_324751`，seed 2031），每秒約 181 步，約 7.7 小時，沒有 worker 錯誤。
  - 關卡是 36 個訓練關卡 × 10、`train_mix`、`train_devices` × 2，共 2,614 項，抽到帶機關 room 約 28%。
  - 熵係數從 0.01 降到 0.003（上一輪固定用預設值），讓模型多試新機關；熵先升到約 0.7，最後回到約 0.41／0.50。

  ```powershell
  & $python train_levels.py --levels train train train train train train train train train train variants/train_mix variants/train_devices variants/train_devices --observation ego3 --envs 16 --total-steps 5000000 --near-door-prob 0.2 --scatter-prob 0.1 --lr-final-fraction 0.3 --entropy-coef 0.01 --entropy-final 0.003 --checkpoint-every 100 --seed 2031 --init-weights-from ippo_levels_run_20261222_233653_731471/checkpoints/step_010000000_u04883_final.pt
  ```

  訓練中從原始出生點出發的通關率（共 8,535 局）：

  | 區段 | 帶機關 room | room | 原版關卡 | edit |
  |---|---:|---:|---:|---:|
  | 前半 | 86/836（10%） | 277/692（40%） | 45/359（13%） | 94/1,069（9%） |
  | 後半 | 110/887（12%） | 284/719（39%） | 49/377（13%） | 62/1,010（6%） |

  評估設定和上面相同（上限 1,200 步、種子 13026；`probe_devices` 48 個房間各 2 局），檔案是 `level_evaluation/variants/devices_final_*.json`、`ego3mix_final_probe_devices.json`、`v2_probe_devices.json`。沒有跑 test。

  | 模型 | validation 通關 | validation 路徑進度 | probe edit 通關 | probe room 通關 | probe_devices 通關 | probe_devices 路徑進度 |
  |---|---:|---:|---:|---:|---:|---:|
  | v2（改良版課程，ego） | 0/120 | 0.324 | 17/192（8.9%） | 33/118（28.0%） | 8/96（8.3%） | 0.545 |
  | ego3＋變體，1,000 萬步 | 0/120 | 0.296 | 18/192（9.4%） | 44/118（37.3%） | 10/96（10.4%） | 0.505 |
  | ＋帶機關 room 續訓 500 萬步 | 0/120 | 0.307 | 21/192（10.9%） | 43/118（36.4%） | 14/96（14.6%） | 0.532 |

  - 有通關的 `probe_devices` 房間數：v2 6／48、1,000 萬步 5／48、續訓後 9／48。死亡局數三者差不多（21、23、20）。
  - probe 的 room 持平，edit 略升（有通關的變體 10 → 12 個），但差距都在雜訊範圍內。
  - validation 仍是 0 通關；各關路徑進度和之前幾乎一樣（forest_13 約 0.54，forest_21 約 0.12）。
- **結論（帶機關 room）**：
  - 沒看過的帶機關 room 通關從 10% 升到 15%，訓練中也從 10% 升到 12%，方向是對的，但只有 96 局、一個種子，幅度還小。
  - 其他能力沒有因此退步，原版 validation 也還是沒有起色。原版關卡的機關組合（多組連動、風、球、滑輪）和這些固定樣板差距仍大。

### validation 卡關診斷與第二批機關 room（2026-12-26）

#### 卡在哪裡

`diagnose_levels.py` 現在可以用任何觀測（ego、ego3），步數上限跟 checkpoint 一致。每局會記下：

- 最遠走到哪一格、在哪裡死；
- 最常停下的格子附近 5 格內有哪些機關組（group）；
- 每組有沒有被打開過（`cooperation.py` 的摘要多了 `groups_activated`）。

`stall_report.py` 把這些整理成表；加 `--train` 會連訓練關卡一起看，並列出各類機關的使用率。

```powershell
& $python diagnose_levels.py --checkpoint CHECKPOINT --levels validation --episodes 10 --no-trace --output level_evaluation/diag_validation.json
& $python stall_report.py level_evaluation/diag_validation.json --train level_evaluation/diag_train.json
```

上面 1,500 萬步的最終模型，validation 每關 10 局、訓練關卡每關 4 局：

| validation 關卡 | 機關組 | 打開過的比例 | 路徑進度 |
|---|---:|---:|---:|
| forest_05 | 3 | 0% | 0.17 |
| forest_13／13_1 | 6 | 2% | 約 0.54 |
| forest_25／25_1 | 2 | 0% | 約 0.25 |
| forest_21 | 0 | — | 0.21／0.02 |

- validation 沒有死亡，只是停在第一個需要機關的地方。
- 訓練關卡上，各類機關組被打開的比例也只有 4–8%。
- 從出生點能通關的訓練關卡（forest_07、12、26、03_1、06_1、12_1）都不需要拉桿或推桿。

結論：模型幾乎沒學會用機關，問題出在學法，不是關卡不夠多。所以接下來的改動都是讓模型更常碰到機關、更容易嘗到打開機關的好處。

#### 評估多了子目標

`evaluate_levels.py` 的摘要多兩項：

- `path_milestones`：路徑進度到 25%／50%／75% 的局數比例；
- `groups_activated`：每局打開過的機關組比例（平均）。

通關率是 0 時，可以用這兩項看出有沒有進步。

#### 從機關旁出發

`train_levels.py --device-start-prob P`：比例 P 的局一開始就把一個角色放在拉桿或推桿 3 格內，另一個放在同組平台附近。兩個位置都必須是角色自己走得到的格子，步數上限跟出口附近出發一樣。

- 只用在訓練關卡和變體上；`--levels` 含 validation 或 test 時直接報錯。
- 這仍是純 IPPO：只換起點，不用示範。
- 這類局不算進出口附近出發的統計，日誌標成 `at a device`。

#### 第二批機關 room（`--mix devices2`）

全部生成在新資料夾。組員推桿實驗用的 `train_devices`（56 個訓練房間）和 `probe_devices`（8 個測試房間）沒有動，舊種子生成的房間也完全相同（57/57）。

- **兩三個機關連動（`--chained P`，或 mix 內）**：
  - `lever_pusher`：拉桿開第一道門，推桿要有人壓著，第二道門才會開。
  - `hold_bridge`：一人壓推桿讓橋留在綠池上，另一人過橋後去壓對面的推桿換人。
- **只有一個角色碰得到的開關**：`solo_bridge` 的拉桿在一池只有自己能走的液體後面（水給 Watergirl、火給 Fireboy）。拉了才放下橋給另一人。
- **一開始關著的上吹風扇**：`fan_lift` 連接兩層。下方和上方各有一個推桿，有人壓著風扇才會吹，被吹的人會飄上去。

```powershell
& $python level_variants.py make probe_devices2 --edits 0 --device-rooms 80 --mix devices2 --exclude probe_devices train_devices --seed dev2probe1 --workers 6
& $python level_variants.py make train_devices2 --edits 0 --device-rooms 473 --mix devices2 --exclude probe_devices train_devices probe_devices2 --seed dev2 --workers 12
```

| 組別 | 用途 | 保留 | 1／2／3／4 層 | 新機關出現的房間數 |
|---|---|---:|---:|---|
| `train_devices2` | 訓練 | 401／473 | 23／195／89／94 | fan_lift 255、hold_bridge 168、lever_pusher 157、solo_bridge 152 |
| `probe_devices2` | 只用來量泛化 | 52／66 | 13／23／7／9 | fan_lift 27、lever_pusher 25、hold_bridge 24、solo_bridge 14 |

`map_check/ego3_check.py` 抽 8 個 `probe_devices2` 房間（含四種新機關），原觀測和 `--live` 都是 0 個問題。

#### 滑輪（`--mix devices3`，`pulley_box`）

先在測試房間量了滑輪的物理：

- 兩個角色一樣重。所以一人站一邊，滑輪不會動；落下的衝力會讓另一邊滑走。
- 箱子比角色重：箱子在一邊時，另一邊站兩個人也不會下沉。

`pulley_box` 依這個設計：

- 一池 8 格寬、跳不過的綠池，滑輪的 B 板平放在池面上。
- 只踩 B 的話，B 會沉下去，人會掉進池子。
- 把箱子從 3 格高台推到 2 格高的 A 板上，A 會降到地面、B 升高 2 格。之後兩人可以踩著 B 跳過去。
- A 右邊有一格矮牆擋住箱子，不讓它被踢下 A。
- 整組機關都在第 12 欄右邊、下一段推桿（w−9）左邊，所以搭升降梯或風扇上來的人有地方等，過池後的停點也不會壓到推桿。

驗證結果：

- 腳本解法 8/8 通關（含左右鏡像）。
- 拿掉箱子後，3 個房間 × 3 種走法（踩上 B、從高台助跑、從矮牆助跑）全部死亡，證明機關確實是必要的。
- 另一個角色站在 A 上也能讓 B 升起，這是合法的另一種解法。

`devices3` = `devices2` 再加 3 份 `pulley_box`；`devices2` 維持原樣，跟已生成的兩組一致。

```powershell
& $python level_variants.py make probe_devices3 --edits 0 --device-rooms 40 --mix devices3 --exclude probe_devices train_devices probe_devices2 train_devices2 --seed dev3probe1 --workers 8
```

```powershell
& $python level_variants.py make train_devices3 --edits 0 --device-rooms 480 --mix devices3 --exclude probe_devices train_devices probe_devices2 train_devices2 probe_devices3 --seed dev3 --workers 12
```

| 組別 | 用途 | 保留 | 1／2／3／4 層 | 有滑輪的房間 |
|---|---|---:|---:|---:|
| `train_devices3` | 訓練 | 199／308 | 8／86／67／38 | 75 |
| `probe_devices3` | 只用來量泛化 | 25／32 | 2／15／3／5 | 14 |

- `train_devices3` 的 480 個候選，排除重複和鏡像後剩 308 個。
- `probe_devices3` 刷掉的 7 個裡有 5 個含滑輪，多半是跟樓梯段的位置衝突。

ego3_check 抽了 4 個有滑輪的房間（droom_0000、0001、0005、0031），兩種觀測都是 0 個格子問題，但**兩種觀測看滑輪的結果不一樣**：

| 觀測 | 有讀到滑輪板 | 滑輪板移動 54 px 後跟著動 | 出現在射線裡 |
|---|---|---|---|
| 原本的 ego3（`train_levels.py --observation ego3`） | 否 | 否 | 否 |
| `ego_obs_v2` 的 ego3（`--live`） | 是，位置誤差 0 px | 是 | 是 |

所以有滑輪的房間要用 `ego_obs_v2` 的 ego3 訓練和評估。原本的 ego3 看不到滑輪板，也就看不到 B 有沒有升起。

#### 用新房間續訓（2026-12-26）

從上面 1,500 萬步的 ego3 模型接著練 500 萬步。改用 `ego_obs_v2` 的 ego3，入口會把 checkpoint 自動轉成 468 維。

- 關卡：36 個訓練關卡 × 10、`train_mix`、`train_devices`、`train_devices2`、`train_devices3`。
- 新開兩個選項：兩成的局從機關旁出發，一半的局左右鏡像。
- run 資料夾：`ippo_levels_run_20261226_021440_520898`。
- 跑滿 500 萬步，平均每秒約 171 步，0 個 worker 錯誤。最終 checkpoint 是 `checkpoints/step_005000000_u02442_final.pt`（不進 git）。

```powershell
& $python -m ego_obs_v2.train_levels --levels train train train train train train train train train train variants/train_mix variants/train_devices variants/train_devices2 variants/train_devices3 --observation ego3 --envs 16 --total-steps 5000000 --near-door-prob 0.2 --scatter-prob 0.1 --device-start-prob 0.2 --mirror-prob 0.5 --lr-final-fraction 0.3 --entropy-coef 0.01 --entropy-final 0.003 --checkpoint-every 100 --seed 2032 --init-weights-from ippo_levels_run_20261223_205027_324751/checkpoints/step_005000000_u02442_final.pt
```

評估要用 `python -m ego_obs_v2.evaluate_levels`。

結果如下：
- 「新模型」是這次的模型，「上一輪」是起點那個 1,500 萬步的模型。兩者都用 `ego_obs_v2` 的觀測評估。
- validation 每關 20 局，probe 系列每個房間 2 局，最多 1200 步。
- 「路徑進度」是兩個角色離門最近時，走完的路徑比例的平均。
- 「機關組」是有被觸發過的機關組比例。
- 沒有跑 test。

| 評估組 | 新模型成功 | 上一輪成功 | 新模型死亡 | 上一輪死亡 | 新模型路徑進度 | 上一輪路徑進度 | 新模型機關組 | 上一輪機關組 |
|---|---|---|---|---|---|---|---|---|
| validation（6 關） | 0/120 | 0/120 | 2% | 0% | 0.310 | 0.305 | 0.008 | 0.007 |
| probe_devices | 15/96 | 13/96 | 25% | 21% | 0.507 | 0.525 | 0.651 | 0.638 |
| probe_devices2 | 7/104 | 2/104 | 49% | 49% | 0.375 | 0.354 | 0.466 | 0.469 |
| probe_devices3（含滑輪） | 0/50 | 0/50 | 66% | 72% | 0.292 | 0.283 | 0.337 | 0.246 |
| probe（新模型） | 64/310 | — | 31% | — | 0.576 | — | — | — |

舊觀測下的上一輪結果：probe 64/310（路徑進度 0.573），probe_devices 14/96，validation 0/120（路徑進度 0.307）。

validation 逐關（新模型／上一輪的路徑進度）：

| 關卡 | 新模型 | 上一輪 |
|---|---|---|
| forest_05 | 0.163 | 0.151 |
| forest_13 | 0.545 | 0.533 |
| forest_13_1 | 0.547 | 0.534 |
| forest_21 | 0.116 | 0.112 |
| forest_25 | 0.247 | 0.251 |
| forest_25_1 | 0.242 | 0.248 |

結論：
- 新房間上有小幅進步：
  - probe_devices2 成功 2 → 7 局；
  - probe_devices3 觸發的機關組 0.246 → 0.337，死亡也略少。
- 但 probe_devices3 還是 0 成功，滑輪房完全沒過。
- validation 仍是 0/120，路徑進度幾乎沒變（0.305 → 0.310），卡在同樣的地方。
- 舊的 probe 也沒有退步（64/310 對 64/310）。
- 光加新房間、從機關旁出發和鏡像，500 萬步不足以解開 validation 的卡關。

結果檔在 `level_evaluation/variants/dev3_*.json`（新模型）與 `base3_*.json`（上一輪）。評估做法：每份呼叫 `ego_obs_v2.evaluate_levels`，16 份同時跑，共 96 份，約 3.5 小時。

#### 訓練房間也過不了：問題在學法，不在泛化（2026-12-27）

同一個新模型從出生點跑練過的房間。每組抽約 65 間，每間 2 局；36 個訓練關卡每關 2 局。結果檔在 `level_evaluation/train_check/`。

| 組別 | 訓練房間成功 | 對應 probe 成功 | 訓練房間死亡 | 機關組打開比例 |
|---|---|---|---|---|
| devices | 20/124 | 15/96 | 28% | 0.48 |
| devices2 | 3/134 | 7/104 | 57% | 0.30 |
| devices3 | 2/134 | 0/50 | 48% | 0.32 |

- 練過的房間沒有比沒見過的好，所以不是泛化問題。
- 36 個訓練關卡只過 5 關（forest_07、12、26、03_1、06_1），而且都沒用到機關。有機關組的關卡，每局平均只打開 0.22 組。
- train_devices 有 40 局打開了全部機關組，卻只有 20 局過關：打開之後沒有接著讓另一個人通過。
- 成功的局幾乎都只用了一組機關。

#### V11 獎勵與機關起點課程（2026-12-28）

V8 的走路距離獎勵是雙向的：離門遠一格就扣 0.1。要先折回去開機關時，這段路會扣分，打開機關卻只拿 0.2，所以模型學會停在門前。

V11（`--reward-condition generic_device_group_best_reward_v11`）有兩處和 V8 不同：
- 走路距離只在創下本局最近距離時給獎勵，往回走不扣分。死亡、每步扣分和門前獎勵都不變。
- 每個由拉桿或推桿控制的機關組，本局第一次離開初始狀態時給 1.0（`DEVICE_GROUP_REWARD`），每局每組只給一次。原本每個開關的 0.2 保留。

用房間的解法在遊戲裡重播 10 間房檢查過：走路獎勵沒有出現負值，機關組獎勵每局都不超過房間裡的組數。

機關起點課程（`--device-curriculum`，要搭配 `--device-start-prob`）：
- 每個關卡各自記一個起點半徑，一開始是 3 格。
- 從機關旁出發的局如果過關，半徑加 `--device-step`（預設 2 格）；沒過就減 `--device-back`（預設 0.5 格），最多到 `--device-max`（預設 60 格）。
- 兩個角色各自從半徑邊緣那一圈的格子出發（以格數算的方框），所以會從機關旁逐漸退回接近出生點的位置。
- 各關目前的半徑記在 `training_summary.json` 的 `device_reach`。

冒煙測試（3 個遊戲、3,072 步）：0 個錯誤，過關後半徑從 3 擴到 6。Fireboy 的熵在 8 次更新內掉到 0.03，但用 V8 跑同樣的設定也掉到 0.09，所以是遊戲數太少、優化器剛重置造成的，不是 V11 的問題。

正式訓練從上面這次的新模型接著練 500 萬步，run 資料夾是 `ippo_levels_run_20261228_155049_164385`：

```powershell
& $python -m ego_obs_v2.train_levels --levels train train train train train train train train train train variants/train_mix variants/train_devices variants/train_devices2 variants/train_devices3 --observation ego3 --envs 16 --total-steps 5000000 --reward-condition generic_device_group_best_reward_v11 --near-door-prob 0.15 --scatter-prob 0.1 --device-start-prob 0.3 --device-curriculum --mirror-prob 0.5 --lr-final-fraction 0.3 --entropy-coef 0.01 --entropy-final 0.003 --checkpoint-every 100 --seed 2033 --init-weights-from ippo_levels_run_20261226_021440_520898/checkpoints/step_005000000_u02442_final.pt
```

跑滿 500 萬步，平均每秒約 174 步，0 個 worker 錯誤，訓練中成功 1537 局。從機關旁出發的局只成功約 4%，半徑擴大過的關卡有 42 個，但最遠只到 9 格：「通關才擴大」對多組機關的房間太嚴。

另外加了 `--device-advance pass`（預設 `clear`）：該組機關被打開過，而且另一個角色離門近了 `DEVICE_PASS_TILES`（4）格，也算進步。冒煙測試中，有一局沒通關但打開了機關、另一人前進 7 格，半徑照規則擴大；另一人前進了但機關沒開的局則不算。這次的正式訓練沒有用它。

評估方式和上面一樣，不跑 test。V11 是這次的模型，「上一輪」是它的起點：

| 評估組 | V11 成功 | 上一輪成功 | V11 機關組 | 上一輪機關組 | V11 路徑進度 | 上一輪路徑進度 |
|---|---|---|---|---|---|---|
| validation | 0/120 | 0/120 | **0.145** | 0.008 | 0.322 | 0.310 |
| probe | 54/310 | 64/310 | 0.051 | 0.044 | 0.569 | 0.576 |
| probe_devices | 14/96 | 15/96 | 0.679 | 0.651 | 0.521 | 0.507 |
| probe_devices2 | 2/104 | 7/104 | 0.536 | 0.466 | 0.378 | 0.375 |
| probe_devices3 | 1/50 | 0/50 | 0.258 | 0.337 | 0.302 | 0.292 |
| train_devices（抽樣） | 22/124 | 20/124 | 0.546 | 0.477 | 0.480 | 0.483 |
| train_devices2（抽樣） | 3/134 | 3/134 | 0.346 | 0.298 | 0.270 | 0.265 |
| train_devices3（抽樣） | 2/134 | 2/134 | 0.377 | 0.319 | 0.319 | 0.298 |
| 36 個訓練關卡 | 6/72 | 10/72 | — | — | — | — |

- V11 讓模型更常去開機關：validation 從 0.008 升到 0.145，其中 forest_05 從 0.017 升到 0.617（路徑進度 0.163 → 0.242），訓練房間也各升約 0.05–0.07。
- 但過關沒有變多。probe 少了 10 局，訓練關卡少了 4 局（forest_26、03_1 沒過）：往回走不扣分後，模型比較少直接走向門口。
- 結果檔：`level_evaluation/variants/v11_*.json`、`level_evaluation/train_check/v11_*.json`。

#### validation 卡關診斷（V11 模型）

`python -m ego_obs_v2.diagnose_levels` 是用新觀測跑的 `diagnose_levels.py`；原本的那支會把 468 維的 checkpoint 當成舊觀測。每關 10 局，摘要在 `level_evaluation/diag_v11_validation.json`（不含軌跡）。位置是（列, 行），以格計：

| 關卡 | 死亡 | 機關組啟動 | 停在哪裡 | 卡住的原因 |
|---|---:|---:|---|---|
| forest_05 | 0 | 63%（共 3 組） | Fireboy (18,16) 8 局、Watergirl (12,22) | 第 2、3 組會開了，但第 0 組（拉桿在中央豎井 (10,13)，平台在 (13.5,18)）從沒拉過，兩人都停在它旁邊 |
| forest_13／13_1 | 0 | 7%（共 6 組） | 兩人都在 (22,28)，幾乎每局 | 直立閘門（第 4 組）擋住往門的路。控制它的推桿一個在上層 (8,16.5)，一個在閘門後面 (24,25)：要一人留在上層壓著，另一人才過得去，過去後再壓閘門後的推桿換人 |
| forest_21 | 0 | 不計（只有風扇） | Fireboy (11,35)、Watergirl (10,4)，Watergirl 幾乎沒動（0.03） | 三個風扇都由最下層的拉桿控制，兩人卻都在上層。`CooperationTracker` 只算控制平台的機關組，所以這關的機關使用沒有被記到 |
| forest_25／25_1 | 1 | 0%（共 2 組） | 兩人都在 (7,30)、(7,31) 的上層平台邊緣 | 往下的路要經過吊掛平台或右側直井（有拉桿控制的風扇）；訓練裡幾乎沒有吊掛平台 |

結論：
- 下一種最該補的房間是「跨層推桿閘門」：上層推桿控制下層閘門，閘門後還有一個推桿讓人換手。它直接對應 2 個 validation 關卡（forest_13、13_1）。
- 其次是「拉桿在另一層控制風扇」，對應 forest_21、25。
- `CooperationTracker` 也要把風扇組算進去，否則看不到 forest_21 的機關使用。

#### 還沒做到的

- **吊掛平台**：量到的物理如下：
  - 寬約 3 格，質量約是角色的 2 倍；
  - 用 160 px 的繩子吊著，平台繞中心轉；
  - 傾斜角度：沒設 `fullRotation` 時，Box2D 關節限制在 ±76.5°；原版設了 `fullRotation`（forest_02、forest_12），關節不設角度限制（`enableLimit` 為 false），可以整圈轉；
  - 從平台起跳只有約 1.5 格遠。

  兩種設定、六種擺法都試過（兩塊或三塊、高 1 或 2 格、長繩或短繩，以及在每塊上等平台停穩），腳本都過不了：踩偏一點平台就斜到把人倒進池子。所以沒有放進生成器。
- **側吹風扇**：風扇本體 3 格高，橫著放會擋住路，試的版本 0/3，已拿掉。
- **組員的 `plan_control.py`** 還不在任何遠端分支上。目前都用本分支的解法播放器驗證，等它推上來後要用它重驗全部新房間。
- **方向問題**（模型只會往左走）：用鏡像混合訓練（`--mirror-prob`）處理，不另外多生成門在右邊的房間。
- **`plan_demos.py`**（依解法錄示範、DAgger、行為複製預訓練）已寫好並做過小測試，但這不是純 IPPO，所以沒有拿來訓練。錄好的 `train_devices` 示範在 `plan_demonstrations/`（不進 git）。

### ego_obs_v2 觀測與逐關檢查

`ego_obs_v2/` 是 ego（354 維）和 ego3 觀測（`features.EgocentricEncoder`）的補強版：

- ego 的欄位名稱和維度都不變（354 維）。
- ego3 保留原本的 436 個欄位，6 個機關欄位各加角度 `angle` 和旋轉量 `turn`（12 維），再加最近 2 個風扇的氣流（20 維），共 468 維，見 [ego3 的機關角度](#ego3-的機關角度)、[ego3 的風扇氣流](#ego3-的風扇氣流)。
- 原本看不到的機關，改成每一步從遊戲的 Box2D 物體即時讀取。
- ego3 的平台移動量 `travel` 改照遊戲實際的移動計算，見 [ego3 的平台移動量](#ego3-的平台移動量)。
- 原本的 ego3 checkpoint 可以直接接續訓練：載入時自動轉成 468 維，見 [接續現有的 ego3 模型](#接續現有的-ego3-模型)。
- 既有程式都沒改，只用 import 和繼承接上 `FirewaterEnv`、`EgocentricEncoder`、frontier_ippo，以及 `train_levels.py`、`evaluate_levels.py`。
- 訓練方法不變，仍是純 IPPO：每個角色有自己的 actor、critic 和 optimizer，沒有示範資料。

`map_check/` 在網頁遊戲裡逐關檢查 48 個森林關卡：推動每個機關，再比對觀測和遊戲：

| 檢查 | 原觀測 | ego_obs_v2 |
|---|---|---|
| 會動的機關，觀測有沒有跟著變 | 519 個裡 55 個看不到或看不全，分布在 27 關（球 20、吊台 19、滑輪 11、翹翹板 5） | 521 個，0 個問題（其中 1 個是移開擋住它的箱子後補檢查） |
| 射線和遊戲的實心物是否一致 | 18 關共 1,376 個檢查點不同（風扇本體、翹翹板底座、窗框被當成空地） | 0 個不同 |
| 9×7 格子 | 機關的固定實心物都當成空格 | 補成實心 58 格，0 錯 |

- 兩次動態檢查的機關都是 521 個，會動的數目不同（519、520），是因為 forest_25_1 的吊台 111 在原觀測那次沒有被推動。
- 兩次都推不動的是 forest_24_1 的翹翹板 105：橫桿一端靠在地面，另一個方向被箱子 106 擋住。`map_check/blocked_check.py` 另外補檢查：
  - 把箱子 106 移出物理世界後，橫桿往兩個方向各翻轉一次（0.285 ↔ −0.285 rad）。
  - 新觀測每一步的角度、位置、射線形狀，和遊戲的誤差都是 0。旁邊的機關欄位和射線跟著變，原觀測完全沒變。
  - 箱子是直接在物理引擎裡停用的；實際遊玩時要先把箱子推開，這一點沒有測。
  - 結果：[forest_24_1_105.json](map_check/results/observation_live_blocked/forest_24_1_105.json)。
- 詳細結果：
  - [observation_summary.md](map_check/results/observation_summary.md)（原觀測）
  - [observation_live_summary.md](map_check/results/observation_live_summary.md)（ego_obs_v2）
  - [static_summary.md](map_check/results/static_summary.md)（靜態檢查）
  - [summary.md](map_check/results/summary.md)（地圖和網頁版是否相符、路線）

ego3 另外用 `map_check/ego3_check.py` 檢查（原本的 436 維；加 `--live` 時檢查 ego_obs_v2 的 468 維）：

| 檢查 | 原本的 ego3（features.py） | ego_obs_v2 的 ego3 |
|---|---|---|
| 和 ego 共有的 354 個值 | 和原觀測的 ego 完全相同 | 和 ego_obs_v2 的 ego 完全相同（1,698 次編碼） |
| 會動的機關，觀測有沒有跟著變 | 521 個裡 57 個看不到或看不全（球 20、吊台 20、滑輪 11、翹翹板 6），和原觀測同一批 | 521 個，0 個問題 |
| 角色站到每個機關旁邊，6 個機關欄位逐欄和遊戲比對 | 滑輪、吊台、翹翹板共 37 個進不了欄位；其餘 484 個 0 錯 | 521 個都進得了，3,037 次比對（含角度）0 錯 |
| 推動機關後，機關欄位的 `angle`、`turn` 和遊戲物體的角度 | 沒有這兩個欄位 | 2,078 次比對 0 錯 |
| 風扇的氣流：角色放在氣流裡和旁邊，比對遊戲實際的推力 | 沒有這些欄位 | 15 關 33 個風扇、101 個點，0 錯 |
| 撥動開關後，平台的實際位移和 `travel` | 172 個方向相反；14 個旋轉平台給了不會發生的平移 | 190 個一致（14 個旋轉平台的 `turn` 也一致）；另有 25 個被擋住沒走完 |
| 開關連動 `link` | 147 次撥動 0 不符 | 147 次撥動 0 不符 |

- 欄位比對包括位置（誤差 4 px 以內）、狀態、類型旗標、`travel`、`link`（同組最近的開關或被控機關：位置、狀態、有無），ego_obs_v2 另比對 `angle`、`turn`（誤差 0.01 rad 以內）。forest_bonus_2 有 24 個機關旁邊沒有空位，改站在機關上方比對。
- ego3 的訓練也用變體關卡，所以另外抽 29 個變體，用同樣的方式檢查 ego_obs_v2 的 ego3。它們和訓練一樣從 `workflow_utils.open_level_page` 開啟：
  - 抽樣：12 個帶機關 room（`train_devices` 10 個、`probe_devices` 2 個，涵蓋拉桿門、推桿門、箱子門、橋、升降梯和 1–4 層）、14 個 edit（以有吊台、滑輪、翹翹板、旋轉平台、風扇、窗戶的關卡為底）、3 個 room。
  - 結果：
    - 227 個機關，0 個問題；
    - 和 ego 共有的值，732 次編碼都相同；
    - 欄位比對 1,289 次、推動後的角度比對 274 次，都是 0 錯；
    - 有風扇的 4 個 edit（以 forest_14、26、27、28 為底）：11 個風扇、31 個點的氣流比對，0 錯；
    - 平台 95 個：94 個一致（含 11 個旋轉平台），沒動的 1 個是 forest_bonus_1 edit 裡同樣被擋住的平台 129；
    - `link` 77 次，0 不符。
  - 唯一推不動的機關是 forest_24_1 edit 的翹翹板 105，和原關卡相同。
- 原本的 ego3 那次是 57 個，原觀測的 ego 是 55 個：差在 forest_25_1 的吊台 111 這次有被推動，以及推不動的 forest_24_1 翹翹板 105 也算進去。
- `travel` 的細節見下面的 [ego3 的平台移動量](#ego3-的平台移動量)。
- 詳細結果：[observation_ego3_summary.md](map_check/results/observation_ego3_summary.md)（原本的 ego3）、[observation_ego3_live_summary.md](map_check/results/observation_ego3_live_summary.md)（ego_obs_v2 的 ego3，48 關後面是 29 個變體）。

#### 新觀測看得到什麼

| 機關 | 原觀測 | ego_obs_v2 |
|---|---|---|
| 滑輪 pulley | 看不到 | 機關欄位讀離自己較近的平台，射線看得到兩個平台 |
| 吊台 hanging | 看不到 | 機關欄位讀平台，射線看得到平台 |
| 翹翹板 roman | 看不到 | 機關欄位讀橫桿，射線看得到橫桿的傾斜和底座 |
| 球 ball | 只在機關欄位 | 另外加進射線（圓形以 12 邊形近似） |
| 窗 window | 只在機關欄位 | 另外加進射線，窗框也加進 9×7 格子 |
| 風扇 wind | 只在機關欄位 | 風扇本體另外加進射線和 9×7 格子 |

- 機關欄位的類型旗標沿用 features.py：吊台是 `hanging`，滑輪、翹翹板、球、窗都是 `other`。ego3 另有重箱、風、球、滑輪的旗標；滑輪原本進不了機關欄位，所以 `is_pulley` 要用 ego_obs_v2 才會是 1。
- 9×7 格子只會增加實心格。一格原本是空的時候，要同時符合兩個條件才改成實心：
  - 有機關的固定實心物碰到它；
  - 地形加上機關固定實心物蓋住這格至少一半（每格取 8×8 個點量測）。
- 以下都照原觀測計算：
  - 其他機關（平台、箱子、重箱、拉桿、推桿、按鈕等）。例外：關卡擷取時沒抓到實心形狀的平台、箱子等，也改成即時讀取；
  - 寶石、液體；
  - 導航特徵（到門的距離、路標）。
- 關卡裡沒有上表這些機關時，數值和原觀測完全相同（ego3 的 `travel` 除外，見下一節）。

#### ego3 的平台移動量

遊戲裡平台怎麼動（讀遊戲原始碼確認，並在 48 關實測）：

- 一般平台裝在方向 (dx, dy) 的滑軌上。狀態 0 時停在原位（關卡擺放的位置），狀態 1 時移到「原位 − (dx, dy) 格」。
- 有 `dtheta` 的平台繞轉軸旋轉，遊戲不用它的 dx、dy。轉軸在原位中心 + (offsetX, offsetY) 格，狀態 1 時轉 dtheta 度。森林關卡的 14 個都是直立的柱子，轉 90° 後變橫的，中心移動 (32, −32) 或 (48, −48) px。

| | 原本的 ego3（features.py） | ego_obs_v2 的 ego3 |
|---|---|---|
| `travel.dx/dy` 的意思 | 地圖屬性 dx/dy ÷ 8，固定不變 | 現在撥動開關（狀態翻轉）後平台會去的位置，減去平台目前的位置；256 px（8 格）為 1，截在 ±1 |
| 平移平台 | 方向和實際移動相反 | 方向和距離都和實際移動一致 |
| 旋轉平台 | 給了一個不會發生的平移 | 中心實際的位移 |
| 移到一半、被壓住或擋住時 | 不變 | 從目前的位置算 |

- 平台停在端點時，新值就是「另一端 − 這一端」：狀態 0 時指向狀態 1 的位置，狀態 1 時指回原位。
- dx = dy = 0 的平台撥開關也不會動，值是 0（forest_bonus_2 有兩個這種平台坐在滑輪上，會被滑輪帶著走）。其他機關的 `travel` 仍是 0。
- 實測（`ego3_check.py --live`：每個平台直接切換它的組，跑到停下為止），215 個平台：
  - 190 個一致。163 個的實際位移和切換前的 `travel` 相差不到 2.7 px，停下後的 `travel` 也指回起點（誤差最多 1.6 px）；另外 27 個的 `travel` 是 0，實際也沒動。
  - 25 個被擋住：forest_bonus_2 的 24 個只走了約 7 或 16 px 就停，forest_bonus_1 的 129 完全沒動。抽查其中 5 個，都碰到箱子、重箱或其他平台；遊戲裡滑軌的上限和 `travel` 一致（例如 −1、−1.546、−4 m）。
  - 開始時是狀態 0 的 222 個平台裡，207 個就在擺放位置。其餘 15 個是被上面的東西壓得沿滑軌偏了 1.2–3.1 px，或是坐在滑輪上的 dx = dy = 0 平台。

#### ego3 的機關角度

ego_obs_v2 的 ego3 在 6 個機關欄位各加兩個輸入，共 12 維，放在最後的 `steps_remaining_fraction` 前面：

| 欄位 | 意思 |
|---|---|
| `angle` | 機關現在的角度減去開場時的角度，除以 π（−1～1）。開場角度取關卡擷取的 `collision_reference_pose`；翹翹板、吊台、滑輪、窗戶這些即時讀取的零件取 0，因為關卡把它們水平擺放。球是圓的，固定是 0 |
| `turn` | 有 `dtheta` 的旋轉平台，現在撥動開關後還要轉多少，除以 π：狀態 0 時轉到「開場角度 − dtheta」，狀態 1 時轉回開場角度。其他機關是 0 |

- 角度的方向和遊戲（Box2D）相同：在地圖上順時針為正。實測 forest_07 的平台 101 撥到狀態 1 後，角度從 0 變成 −π/2。
- 看得到的例子：翹翹板的傾斜（開場約 ±0.3 rad）、旋轉平台轉到一半、吊台的擺動、被推歪的箱子、拉桿扳動的程度。
- 實測（`ego3_check.py --live`，48 關）：
  - 推動機關後在旁邊重新編碼，2,078 次比對裡角度不是 0 的有：箱子 661、重箱 642、拉桿 96、旋轉平台 15、翹翹板 5、吊台 1、推桿 1。全部和遊戲物體的角度相差 0.01 rad 以內。
  - 14 個旋轉平台撥開關前的 `turn`，和實際轉的角度（−π/2）相差 0。停下後的 `turn` 指回原本的角度，誤差最多 0.009 rad（前一次量到 0.013 rad，是 forest_07 的平台 104 開場時就偏了這麼多）。

#### ego3 的風扇氣流

ego_obs_v2 的 ego3 再加最近 2 個風扇的氣流，每個 10 維（`wind_near0`、`wind_near1`），共 20 維，放在角度欄位後面、`steps_remaining_fraction` 前面。風扇依角色到氣流範圍的距離排序，關著的也算；附近不到 2 個風扇時，缺的那組全是 0。

遊戲裡風扇怎麼吹（讀遊戲原始碼確認）：

- 氣流是風扇前方的長方形感應區：從風扇本體往外 0.5 m（16 px）開始，長度是屬性 `length` m，寬度預設 2.6 m（83.2 px；forest_22 的風扇 103 設成 1.5 m）。森林關卡的 33 個風扇裡，23 個往上吹、6 個往右、4 個往左。
- 風扇開著時，每一步對碰到感應區的角色施力 100 ×（1.2 + 0.2 sin(遊戲時間 ÷ 1000 ms)）×（1 − 角色到風扇本體的距離 ÷ length）N，方向是氣流方向，同時把角色的速度乘上 0.975。
- 兩個角色的重量都是 29.84 N（重力 31.25 m/s²）。往上吹的氣流，推力大於重量的地方會把角色抬起來。

| 欄位 | 意思 |
|---|---|
| `on` | 風扇開著時為 1（遊戲的判斷：`invertInput` 時反過來） |
| `inside` | 遊戲把這個角色算在氣流裡時為 1（風扇的 `activeBodies`，也就是它會推的對象） |
| `along` | 角色在氣流方向上的位置：靠風扇的起點是 0，末端是 1 |
| `across` | 橫向的位置：中線是 0，兩邊邊緣是 −1、1（左右鏡像時變號） |
| `dir.dx`、`dir.dy` | 吹的方向（單位向量，地圖座標，dy > 0 是往下） |
| `push` | 風扇開著時，角色所在位置的推力（照上面的公式），除以角色重量再除以 4：0.25 代表推力和重量一樣大。風扇關著或超過末端時是 0 |
| `gap.dx`、`gap.dy` | 角色到氣流範圍最近一點的位移（在範圍內是 0），和其他位移一樣除以關卡的寬、高 |
| `length` | 氣流長度 ÷ 20 格 |

- 風扇的位置、方向、氣流範圍和角色重量，每關開始時讀一次（`ego_obs_v2/winds.js`）；開關狀態和 `inside` 每一步讀（`ego_obs_v2/wind_state.js`）。
- `push` 只看角色的中心點，不管角色在不在氣流裡，所以站在氣流旁邊時，它表示走進去會被推多大力。要看現在有沒有被推，看 `inside` 和 `on`。
- 實測（`ego3_check.py --live`，48 關裡有風扇的 15 關、33 個風扇）。把火人靜止放在氣流中線的 30%、55%、80% 處，以及氣流旁邊（身體外框離氣流 24 px），風扇強制關一次、開一次，各走一步（8 個物理步），用 `map_check/wind_probe.js` 記錄每個物理步的速度：
  - 氣流的長度、起點和施力方向，33 個風扇都和遊戲一致；
  - 量到 101 個點（中線 80 個、旁邊 21 個）。另有 31 個點在地面裡或地圖外，沒有量；
  - 風扇關著時只受重力的 96 個點：遊戲實際施的力和公式最多差 0.003 N，垂直氣流方向的力最多 0.004 N；
  - 走完一步後的 `push` 和遊戲公式在角色當時位置的值，最多差 0.007 N；`on`、`inside` 全部和遊戲一致；
  - 氣流旁邊的 21 個點：`inside` 都是 0，`gap` 有值，遊戲也沒有施力；
  - 其餘 5 個點在風扇關著時也受了別的力（例如碰到平台），只比對觀測，不比對力；
  - 推力是從角色進入氣流後的第一個物理步量的。側吹時，第二步起角色自己的水平阻力會抵掉一部分推力，見下面的限制。

#### 用 ego_obs_v2 訓練與評估

需要的環境和 frontier_ippo 相同，範例使用上面[組員安裝與共用](#組員安裝與共用)的 `$python`。

```powershell
# 訓練：參數和 frontier_ippo.train 完全相同，只是每個遊戲改用 LiveEgoEnv
& $python -m ego_obs_v2.train --targets forest_14 forest_21 --review forest_12 --init <checkpoint.pt> --steps 200000 --out <輸出資料夾>

# 評估：參數和 frontier_ippo.evaluate 相同
& $python -m ego_obs_v2.evaluate <輸出資料夾> v2=<checkpoint.pt> --levels forest_14 forest_21 --episodes 4 --mode both

# ego3：參數和 train_levels.py 完全相同，加 --observation ego3（不加是 ego）
& $python -m ego_obs_v2.train_levels --levels train --observation ego3 --envs 16 --total-steps 5000000 --init-weights-from <checkpoint.pt>

# 評估 ego3 或 ego 的 checkpoint：參數和 evaluate_levels.py 相同
& $python -m ego_obs_v2.evaluate_levels <checkpoint.pt> 2 <結果.json> validation
```

- `ego_obs_v2.train` 的參數說明見 [frontier_ippo/README.md](frontier_ippo/README.md)。預設值也相同：
  - 不給 `--init` 時，從 pure「mixed」checkpoint 開始；
  - 不給 `--out` 時，輸出到新建的 `ippo_levels_run_frontier_日期時間`。
- `--init` 可以用任何 354 維 ego 的 checkpoint，因為觀測名稱相同。原觀測訓練出來的模型，在有上表機關的關卡會看到新的輸入值。
- `ego_obs_v2.train_levels` 的參數和預設值都和 `train_levels.py` 相同，但有兩個限制：
  - `--observation` 只能是 `ego`（預設）或 `ego3`；
  - 不能用 `--bc-demos`：`level_demos.py` 會用 features.py 重新計算錄影的觀測，算不出新觀測。
- ego 的 `--resume`、`--init-weights-from` 可以用 `train_levels.py` 接受的同一批 checkpoint。ego3 的見下一節。
- 兩個訓練入口都會在 `config.json`，以及每個 checkpoint 的 `run_config`，多記 4 個欄位：
  - `observation_reader`：`'ego_obs_v2.live_parts'`；
  - `observation_live_types`：即時讀取的機關類型；
  - `observation_static_solids`：補進射線和格子的固定實心物；
  - `observation_reader_sha256`：live_parts.js、static_parts.js、winds.js、wind_state.js、encoder.py、env.py、levels.py 的 sha256。
- `--mirror-prob`（訓練）和 `--mirror`（評估）的左右鏡像，也會把 `angle`、`turn` 和氣流的 `across` 變號；氣流的 `dir.dx`、`gap.dx` 和 `travel.dx` 一樣，本來就會變號。
- **ego_obs_v2 訓練出來的 checkpoint 一定要用 ego_obs_v2 的評估入口。** ego 用 `ego_obs_v2.evaluate` 或 `ego_obs_v2.evaluate_levels`，ego3 用 `ego_obs_v2.evaluate_levels`。`frontier_ippo.evaluate`、`team_ippo.evaluate` 和 `evaluate_levels.py` 也載入得了它，不會報錯，因為兩種觀測的名稱和環境指紋都相同，但它們餵給模型的是原觀測。
- 反過來，用 ego_obs_v2 的評估入口評估原觀測的模型也能跑，等於讓舊模型在新觀測下測。

#### 接續現有的 ego3 模型

`ego_obs_v2.train_levels` 和 `ego_obs_v2.evaluate_levels` 載入原本的 ego3 checkpoint（436 維）時，會自動轉成 468 維（`ego_obs_v2/levels.py` 的 `carry`）。`--resume` 和 `--init-weights-from` 都可以用：

```powershell
# 其餘參數照原本那一輪；--resume 會保留 checkpoint 的步數，所以 --total-steps 要大於它
& $python -m ego_obs_v2.train_levels --observation ego3 --resume <原本的 ego3 checkpoint.pt> --total-steps <大於 checkpoint 步數的值> ...
```

- 原本 436 個輸入的權重照名稱複製；新加的 32 個輸入（角度 12 個、氣流 20 個）權重從 0 開始，所以剛轉好時模型的輸出不變。
- `travel.dx/dy` 的權重會變號：
  - 原本的值是「屬性 dx/dy ÷ 8」，新的值是撥開關後的位移。平台停在狀態 0 的端點時（大部分平台大部分的時間），兩者剛好差一個負號。變號後，模型在這些平台上看到的和以前一樣。
  - 停在狀態 1 或移動到一半的平台，值和以前不同，要重新學。
- Adam 的動量跟著同樣的欄位轉換：新輸入的一階動量是 0，二階動量取同一列的平均，讓它們的第一步不會比其他輸入大。Adam 的步數、學習率、checkpoint 的步數和亂數狀態都保留，所以 `--resume` 是從原本停下的地方接著練。
- `config.json` 和每個 checkpoint 的 `run_config` 會多記 `observation_carried_over`：轉換的檔案、新增的輸入，以及 `travel` 權重有沒有變號。
- 轉換之外，模型還會看到新的東西，要靠訓練適應：滑輪、吊台、翹翹板進入機關欄位（6 個欄位的順序可能因此改變），射線和 9×7 格子也多了機關的實心物。room 和帶機關 room 沒有這些機關和風扇，差別只有 `travel`（狀態 1 的平台）和新的角度輸入。
- 用假的 ego3 checkpoint（Adam 先走過 5 步）測試：
  - 轉換後，模型在新觀測上的 actor、critic 輸出，和原模型在對應舊觀測（`travel` 變號）上的輸出相同，誤差小於 1e-5；
  - Adam 的狀態、步數、學習率和亂數狀態都保留，之後的更新可以正常執行；
  - 加角度之前的 ego_obs_v2 ego3（436 維，`travel` 已經是新的意思）和加氣流之前的（448 維）也會轉換，但權重不變號。
- 用 `train_levels.py`（原觀測）接續原本的 ego3 checkpoint 和以前一樣，不受影響。
- 實際接上遊戲的測試（只照模型出手，沒有更新權重）：
  - `vector_env` 開 2 個遊戲，載入轉換後的假 checkpoint，在 forest_21（3 個風扇）、forest_07 和一個帶機關 room 之間換關，鏡像機率 0.5；
  - 200 步、8 局，0 個 worker 錯誤，子程序也裝上了 ego_obs_v2，觀測是 468 維；forest_21 上氣流欄位有值（`push` 最大 0.32）；
  - `ego_obs_v2.evaluate_levels --mirror` 在 forest_21 和帶機關 room 各跑完 1 局，結果記為 ego3。

#### 檢查 checkpoint 用的是哪種觀測

```powershell
# 一個檔案、一個資料夾（底下所有 .pt），或評估程式用的 LABEL=CHECKPOINT
& $python -m ego_obs_v2.check_checkpoint <checkpoint.pt> <資料夾> v2=<checkpoint.pt>

# 不是目前版本的 ego_obs_v2 就回傳 1，適合放在評估腳本前面
& $python -m ego_obs_v2.check_checkpoint <checkpoint.pt> --expect v2

# 原觀測用 --expect ego；ego3 用 --expect v2-ego3（ego_obs_v2）或 ego3（原本的）；--json 改成輸出 JSON
& $python -m ego_obs_v2.check_checkpoint <資料夾> --expect ego --json
```

這個工具只讀檔，不改任何東西。輸出範例：

```text
...\A_finish\checkpoints\step_001827904_u02381_initial.pt
  觀測：ego（原本的 features.EgocentricEncoder）
  步數：1,827,904，訓練程式：frontier_ippo.train
  環境指紋：不同，訓練之後改過：controlled_driver.js、features.py、firewater_env.py
  評估：python -m frontier_ippo.evaluate 或 evaluate_levels.py（用 ego_obs_v2 的評估則是在新觀測下測，和訓練時不同）
```

| 判定 | 意思 |
|---|---|
| ego_obs_v2 | 用 ego_obs_v2 訓練的 354 維 ego。sha256 和現在的檔案相同時標「目前版本」，不同時列出哪些檔案不同。舊版的觀測和現在不同，但 ego_obs_v2 的評估入口只能用現在的版本 |
| ego_obs_v2＋ego3 | 用 `ego_obs_v2.train_levels --observation ego3` 訓練的 468 維 ego3，版本判斷同上。448 維的是加氣流欄位之前、436 維的是加角度欄位之前的版本，一定標成較早的版本 |
| ego | 原本的 354 維 ego 觀測 |
| ego3 | 原本的 436 維 ego3 觀測。ego_obs_v2 的入口載入時會轉成 468 維 |
| ego2 等 | features.observation_of 認得的其他觀測，ego_obs_v2 不適用 |
| 其他 | 其他觀測，例如 forest01 專用的觀測 |
| 不一致 | run_config 記的觀測來源不認得，或欄位名稱既不是 ego 也不是 ego3 |
| 其他格式 | 不是 IndependentPPO 的 checkpoint，例如 `firewater.lift_options.v1` |
| 無法讀取 | torch.load 讀不了的檔案 |

- 如果 ego_obs_v2 的訓練是從原觀測的 checkpoint 接續，工具會沿著 `run_config.init`（frontier_ippo）或 `weights_from`（train_levels.py）往回找，列出從第幾步開始看到新觀測。
- 環境指紋（`workflow_utils.environment_fingerprint`）也會和現在的檔案比較，並列出不同的檔案。
- 回傳值：有檔案無法讀取，或 `--expect` 不符時回傳 1，否則回傳 0。

#### 在自己的程式裡使用 ego_obs_v2

```python
import ego_obs_v2
ego_obs_v2.install()   # 放在入口腳本的模組最上層

from ego_obs_v2 import LiveEgoEnv   # 或直接建立環境，參數和 FirewaterEnv 相同
env = LiveEgoEnv(page, level_path=path, action_repeat=8, max_steps=600)
```

- `install()` 讓 `team_ippo.games.Game` 改建 `LiveEgoEnv`。frontier_ippo 的訓練、探索和評估都透過它建立遊戲。
- `install()` 必須放在模組最上層：子程序會重新 import 主模組，這樣子程序也會一起換掉。
- 透過 `workflow_utils.game_environment` 建立遊戲的程式（`train_levels.py`、`evaluate_levels.py`、`vector_env` 的子程序），要在模組最上層、import 這些程式之前呼叫 `ego_obs_v2.levels.install()`。它只在執行中的程序裡替換四個名稱，不改任何檔案：
  - `firewater_env.FirewaterEnv` 換成 `LiveEgoEnv`；
  - `mirror.mirror_name` 讓鏡像時 `angle`、`turn`、氣流的 `across` 變號；
  - `features.observation_names('ego3')` 回傳 468 個名稱，`evaluate_levels.py` 才認得新的 checkpoint；
  - `ippo_core.IndependentPPO` 換成會轉換舊 ego3 checkpoint 的子類別。
- `ego_obs_v2.train_levels` 和 `ego_obs_v2.evaluate_levels` 就是這樣做的。
- 自己寫的訓練入口，請把 `ego_obs_v2.tag()` 的欄位寫進 run_config，check_checkpoint 才認得出來。
- `LiveEgoEnv` 的 `observation` 可以是 `'ego'`（預設值）或 `'ego3'`，其他值會丟出 ValueError。

#### ego_obs_v2 的限制

- **支援 ego 和 ego3，不支援 ego2。**
- **直接執行 `train_levels.py`、`evaluate_levels.py` 仍是原觀測。** 要改用 `ego_obs_v2.train_levels`、`ego_obs_v2.evaluate_levels`；`install()` 只換掉 team_ippo.games 建立的環境。
- **原本的 ego3（features.py）沒有改。** 它的 `travel` 仍是地圖屬性 dx/dy ÷ 8：方向和實際移動相反，旋轉平台也給了一個不會發生的平移。
- **`travel` 不知道路上有沒有東西擋著。** 它指向滑軌的另一端。forest_bonus_1、forest_bonus_2 有 25 個平台被箱子、重箱或其他平台擋住，實際只走了一部分。被擋住時，同一欄的速度 `vx`、`vy` 是 0，擋住它的箱子或平台也在欄位和射線裡。
- **`travel` 超過 8 格會被截斷。** forest_bonus_2 的平台 190、191 要往下移 19 格（608 px），`travel.dy` 停在 1，不是 2.375。平台移到剩 8 格以內後就是正確值。
- **`angle` 是相對開場姿勢的角度。** 開場時就斜放的機關（forest_bonus_3 斜 135° 的兩個平台、forest_24_1 靠在翹翹板上的箱子 106）開場是 0，斜的形狀要從射線看。翹翹板、吊台、滑輪和窗戶由關卡水平擺放，所以它們的 `angle` 就是相對水平的傾斜。
- **氣流只有 ego3 有，而且只給最近的 2 個風扇。** ego（354 維）仍然沒有風扇吹的方向和距離。forest_22、forest_26 各有 5 個風扇，較遠的要等角色靠近才會進到這 2 組。
- **`push` 是風扇本身的力，不是角色實際的加速度。** 角色沒按左右鍵時，遊戲會對水平速度施加 −7 × vx N 的阻力。所以被側吹時，從第二個物理步起，實際推力會少約八分之一，而且越快抵得越多；往上吹時沒有這個阻力。風扇另外每步把角色速度乘上 0.975，這些也都沒有輸入。
- **環境指紋分不出兩種觀測。** 環境指紋沒有包含 `ego_obs_v2/` 的檔案，所以其他訓練程式的續訓檢查分不出原觀測和 ego_obs_v2，要用 check_checkpoint 判斷。
- **拉桿的桿身不在射線裡。** 拉桿的狀態從機關欄位讀到，這點和原觀測相同。
- **還沒有用 ego_obs_v2（ego 或 ego3）實際訓練過，** 不知道它對通關率有沒有幫助。

#### ego_obs_v2 的速度

以下是加入快速步進之後的本機量測。每關各跑兩次，量測時沒有其他程式同時執行，單位是每步毫秒：

| 關卡 | 原觀測 | ego_obs_v2 |
|---|---|---|
| forest_01 | 38.7、35.4 | 37.2、37.1 |
| forest_03 | 36.0、34.4 | 37.8、36.2 |
| forest_14 | 76.3、73.7 | 75.9、78.0 |

多出的時間約 1–3 ms，在量測的雜訊範圍內。

#### 重跑逐關檢查

```powershell
# 先從網頁遊戲下載關卡到 map_check/web/（這個資料夾不在 git 裡）；只要幾關時加 --levels forest_14 forest_21
& $python map_check\collect_web.py

# 動態：逐一推動每個機關，確認觀測跟著變。加 --live 檢查 ego_obs_v2，不加則檢查原觀測
& $python map_check\observation_check.py --live forest_14 forest_21
& $python map_check\observation_check.py --live --summary

# 靜態：地形、液體、門、機關固定實心物、9×7 格子和射線
& $python map_check\static_check.py forest_14
& $python map_check\static_check.py --summary

# 被擋住的機關：移開擋住它的物體再推（預設 forest_24_1 的翹翹板 105 和箱子 106）
& $python map_check\blocked_check.py forest_24_1 105 106

# ego3：加 --live 檢查 ego_obs_v2 的 ego3，不加則檢查原本的 ego3；也可以給變體檔案或整組變體
& $python map_check\ego3_check.py --live forest_14 forest_21
& $python map_check\ego3_check.py --live variants/train_devices/droom_0001.json variants/train_mix/forest_07_e001.json
& $python map_check\ego3_check.py --live --summary
```

- 不給關卡名稱時跑全部 48 關。
- 每關的結果寫到 `map_check/results/observation_live/`（不加 `--live` 時是 `observation/`）和 `map_check/results/static/`；`--summary` 會重寫總表的 .md 和 .json。
- `blocked_check.py` 的結果寫到 `map_check/results/observation_live_blocked/<關卡>_<機關>.json`，總表不會改。
- 這些檢查都不會寫入 `parsed_level/`。例外是 `ego3_check.py` 檢查變體時，會像訓練一樣把擷取的變體地圖存到 `parsed_level/variants/`（這個資料夾不在 git 裡）。
- 動態檢查加 `--live` 時，也會用原觀測重新計算同一批狀態，並在每關的結果裡列出兩者不同的欄位（`identity`）。
- `ego3_check.py` 的結果寫到 `map_check/results/observation_ego3_live/`（不加 `--live` 時是 `observation_ego3/`），變體寫在其中的 `variants/<組名>__<檔名>.json`；總表是 `observation_ego3_live_summary.md`（`observation_ego3_summary.md`），變體排在 48 關後面。
- 同時開好幾個檢查程式時，遊戲偶爾會出現音效錯誤（`createBufferSource`）或逾時，該關會記成 error（5 組同時跑時 48 關錯了 29 關，2 組時偶爾錯 1、2 關；2 組再加 2 個測試用的遊戲時錯了 8 關）。單獨重跑那幾關即可。

### 推桿房間合作實驗（2026-12-25）

這組實驗回答兩個問題：純 IPPO 學不學得會「一人壓著推桿、另一人通過」這種合作，以及多給推桿手一份功勞（啟用獎勵）有沒有幫助。

- 仍是純 IPPO：每個角色有自己的 actor、critic 和 optimizer，沒有示範資料。腳本解法（`device_rooms.PlanPlayer`）只用在評估。
- 既有程式都沒改。新增的是 `level_evaluation/pushers/`、`ego_obs_v2/enabling.py`、`ego_obs_v2/train_enabling.py`，以及兩份關卡清單 `level_variants/train_pushers/`、`level_variants/probe_pushers/`。

#### 為什麼做：validation 的卡關診斷

只用現有資料分析：5 個模型（v2 到 1,500 萬步的 ego3）的 validation 評估、沒看過的帶機關 room 評估，以及關卡擷取檔。沒有重跑模型；停的位置是從「兩人離自己的門最近剩幾格」反推的。

- 5 個模型停的位置幾乎一樣，都在不用機關能走到的最遠處。下一步一定要替隊友做事：開關風扇、拉拉桿，或是壓推桿、推箱子把門撐開。
- forest_21、25、25_1 第一個擋路的是風扇氣流。原本的觀測沒有氣流的方向和推力，ego_obs_v2 的 ego3 已經補上。
- 需要一人壓著推桿讓另一人通過的合作完全沒學會，練過也一樣（見下面第二張表）。這和觀測無關。

| 關卡 | 停的位置（每個模型都一樣） | 要過去需要 |
|---|---|---|
| forest_21 | 火人停在往上吹的風扇 106 的氣流裡 | 水人拉桿 103 關掉風扇 106，火人才下得去；火人再拉桿 101 打開風扇 104，把水人吹上去。兩人要互相開路 |
| forest_25、25_1 | 兩人停在 (7,31) 一帶，在風扇 100 往左吹的氣流裡 | 多半要先用拉桿 101 關掉風扇；兩人的門在平台 104 下面，還要有人壓著推桿 103 |
| forest_13、13_1 | 兩人停在 (22,28)，緊貼直立平台 116（13_1 是 113） | 撐開平台的推桿 105、106 在平台另一側，要推箱子 |
| forest_05 | 火人停在出生區的頂端 | 擋住他的平台 100，只有水人拿得到它的拉桿 105 |

沒看過的帶機關 room（`probe_devices`，每間 2 局）的通關局數：

| 房間裡的機關 | v2 | 1,000 萬步 | 1,500 萬步 |
|---|---:|---:|---:|
| 拉桿開閘門 | 4/34 | 10/34 | 12/34 |
| 箱子壓推桿開閘門 | 4/36 | 0/36 | 2/36 |
| 拉桿放橋 | 0/30 | 0/30 | 0/30 |
| 推桿閘門（兩人輪流壓） | 0/34 | 0/34 | 0/34 |
| 升降梯（兩人輪流壓） | 0/36 | 0/36 | 0/36 |

- 推桿閘門和升降梯在 `train_devices` 裡各出現在 127–200 個房間，所以不是沒練過。
- 卡住的機關類型在 36 個訓練關裡很少：側吹的風扇只有 2 關（forest_26、28），一開始關著、要別人打開的往上吹風扇只有 3 關（forest_20、27、27_1）。帶機關 room 完全沒有風扇。
- 走路距離（`LevelGrid`）不考慮機關，會誤導模型：
  - forest_05 的水人找不到路，只能用直線距離，等於叫她往牆上走；
  - 關著的推桿閘門被當成通道，所以站在門前看起來已經很接近門。

所以先用最簡單、一定要合作才能過的推桿房間，確認純 IPPO 學不學得會。

#### 關卡清單與評估工具

`level_evaluation/pushers/make_sets.py` 從帶機關 room 挑出符合這些條件的房間：最多 2 層；謎題只有推桿閘門；樓層之間是樓梯或升降梯；至少有一個推桿閘門或升降梯。挑出的房間寫成兩份清單。房間本身沒有複製或修改，清單只指向原本的檔案：

| 清單 | 來源 | 房間 |
|---|---|---|
| `variants/train_pushers`（訓練） | `train_devices` | 56 間：1 層 1 道推桿閘門 29、2 層升降梯 8、2 層 1 道推桿閘門 8、2 層推桿閘門加升降梯 6、2 層 2 道推桿閘門加升降梯 3、2 層 2 道推桿閘門 2 |
| `variants/probe_pushers`（評估，沒練過） | `probe_devices` | 8 間：1 層 1 道推桿閘門 5（droom_0001、0022、0041、0047、0051）、2 層推桿閘門加升降梯 2（0012、0044）、2 層 2 道推桿閘門 1（0048） |

```powershell
# 評估：和 before.json 相同的設定（每間 5 局、最多 1,200 步）；加 --mirror 是左右翻轉
& $python -m ego_obs_v2.evaluate_levels <checkpoint.pt> 5 level_evaluation/pushers/<結果>.json variants/probe_pushers --max-steps 1200

# 依房間類型整理通關與合作指標，可以一次給好幾個結果
& $python level_evaluation/pushers/summary.py level_evaluation/pushers/before.json level_evaluation/pushers/<結果>.json --set variants/probe_pushers

# 腳本照解法玩（只用於評估）：預設是兩份清單共 64 間
& $python level_evaluation/pushers/plan_control.py level_evaluation/pushers/plan_control.json

# 把一個角色換成不動的隊友（每步都不按鍵）；亂動的隊友改用 ego_obs_v2.evaluate_levels 的 --watergirl random
& $python level_evaluation/pushers/evaluate_idle.py <checkpoint.pt> 5 <結果>.json variants/probe_pushers --max-steps 1200 --watergirl idle
```

- `summary.py` 的指標來自 `cooperation.CooperationTracker`：
  - 路徑進度：兩人合計，括號裡是火人／水人；
  - 啟動：推桿或拉桿控制的機關組被打開；
  - 協助：機關開著時，打開它的人的隊友走進平台範圍；
  - 回應：從打開到隊友進入的步數；
  - 等待：隊友在平台旁站著等的步數；
  - 提早放開：隊友還在平台範圍時就關掉；失敗：提早放開後 30 步內隊友死亡。
- 腳本照解法玩 64 間：64/64 通關、0 錯誤，中位數 86 步。測試的 8 間每局平均 1.62 次啟動、1.38 次協助；1 層的房間是 1 次啟動、1 次協助。這是完美合作時這些指標的參考值。
- 1 層推桿閘門的交接是兩人輪流壓，但門一直開著，所以追蹤器算成 1 次啟動、1 次協助；有升降梯的房間才會算出 2 次啟動、1 次協助。

#### 啟用獎勵（`ego_obs_v2.train_enabling`）

這是 `ego_obs_v2.train_levels` 加上 frontier_ippo 的啟用獎勵（`frontier_ippo/enabling.py`，沒改），用來做對照實驗：

| 項目 | 分數 | 說明 |
|---|---|---|
| 協助 | +2 | 自己打開推桿或拉桿後，隊友走進平台範圍；每組機關每局一次 |
| 頂住 | 每步 +0.05 | 隊友在平台範圍、機關開著，每組最多 +1 |
| 提早放開 | −2 | 提早放開後 30 步內隊友死亡 |
| 上限 | +6 | 每個角色每局 |

- 只加到打開機關的那個角色自己的獎勵；團隊獎勵（V8）兩人照樣共用。
- 加 `--enabling` 才會加進獎勵。不加時一樣計算並寫進訓練資料夾的 `enabling.csv`，只是不加進獎勵，所以對照組跑的是同一份程式。
- `config.json` 和每個 checkpoint 的 `run_config` 會多記 `enabling`：是否加入、各項分數，以及 4 個相關檔案的 sha256。
- 限制：1 層推桿閘門的交接是同一次啟動，所以只有第一個壓推桿的角色拿得到獎勵。第二輪之後的逐步追蹤發現，這常常把功勞算給路過推桿的人，真正頂住推桿的人反而拿不到（見[第二輪之後的檢查](#第二輪之後的檢查只評估)）。

```powershell
# 參數和 ego_obs_v2.train_levels 完全相同；加 --enabling 是有啟用獎勵的那組
& $python -m ego_obs_v2.train_enabling --levels variants/train_pushers --observation ego3 <其他參數> --enabling
```

#### 第一輪結果

兩組都從 1,500 萬步的 ego3 模型（`ippo_levels_run_20261223_205027_324751` 的 final）開始，各練 100 萬步，只差在有沒有 `--enabling`：

```powershell
& $python -m ego_obs_v2.train_enabling --levels variants/train_pushers --observation ego3 --envs 2 --rollout 256 --total-steps 1000000 --near-door-prob 0.2 --scatter-prob 0.1 --lr-final-fraction 0.3 --entropy-coef 0.01 --checkpoint-every 200 --seed 2032 --init-weights-from ippo_levels_run_20261223_205027_324751/checkpoints/step_005000000_u02442_final.pt --enabling
```

- 在記憶體 15.6 GB 的電腦上兩組同時跑。每組 2 個遊戲，每個遊戲 256 步更新一次，所以每次更新仍是 512 步。速度約每秒 50–63 步，各花約 5.5 小時，0 個 worker 錯誤。

沒練過的 8 間測試房間，每間 5 局：

| 模型 | 通關 | 路徑進度 | 每局啟動 | 每局協助 | 回應（步） | 等待（步） | 提早放開 |
|---|---|---|---|---|---|---|---|
| 訓練前（1,500 萬步） | 0/40 | 0.43 | 1.02 | 0.00 | – | – | 0 |
| 對照組 | 13/40 | 0.69 | 1.93 | 0.70 | 20.5 | 11.8 | 4 |
| 啟用獎勵組 | 15/40 | 0.66 | 2.55 | 0.62 | 7 | 1.8 | 2 |
| 腳本照解法（每間 1 局） | 8/8 | 1.00 | 1.62 | 1.38 | 16 | 8.6 | 0 |

| 房間 | 類型 | 門在 | 訓練前 | 對照組 | 啟用獎勵組 |
|---|---|---|---|---|---|
| droom_0001 | 1 層 | 左 | 0/5 | 5/5 | 5/5 |
| droom_0047 | 1 層 | 左 | 0/5 | 5/5 | 5/5 |
| droom_0051 | 1 層 | 左 | 0/5 | 3/5 | 5/5 |
| droom_0022 | 1 層 | 右 | 0/5 | 0/5 | 0/5 |
| droom_0041 | 1 層 | 右 | 0/5 | 0/5 | 0/5 |
| droom_0012、0044 | 2 層，推桿閘門加升降梯 | – | 0/10 | 0/10 | 0/10 |
| droom_0048 | 2 層，2 道推桿閘門 | – | 0/5 | 0/5 | 0/5 |

- 所有模型都是 0 死亡。
- **純 IPPO 學得會 1 層的推桿交接。** 沒練過的 1 層房間從 0/25 進步到 13–15/25，過關的局都有協助紀錄，大多是水人頂住、火人通過。
- **啟用獎勵沒有讓通關變多，但交接變快了。**
  - 通關數：15 對 13，只差在 droom_0051 的 2 局。訓練中從正常起點通關是 282/1,070 對 283/1,075。
  - 交接：過關的局裡，從打開推桿到隊友進入，啟用獎勵組每局約 6 步，對照組 43–82 步。過關步數是 57、73、135 對 88、97、214。
  - 每組只有一個種子。
- **兩組都只會往左邊的門走。**
  - 訓練後半段的 1 層房間、從正常起點：門在左 169/170（啟用獎勵組）、162/168（對照組）；門在右 40/114、30/112。
  - 左右翻轉評估（`--mirror`）證實是方向的問題，和房間本身無關：

    | | 原本門在左（翻轉後在右） | 原本門在右（翻轉後在左） |
    |---|---|---|
    | 啟用獎勵組 | 15/15 → 4/15 | 0/10 → 10/10 |
    | 對照組 | 13/15 → 4/15 | 0/10 → 5/10 |

  - 訓練清單裡 1 層的房間有 13 間門在右、16 間門在左，兩種都練過，所以這是起點模型的偏好，不是房間不夠。1,000 萬步和 1,500 萬步那兩輪都沒有開 `--mirror-prob`。
  - 翻轉評估有兩點還沒查清楚：
    - 啟用獎勵組翻轉後在 0022、0041 過關 10 局，卻沒有記到協助（第二輪之後查到原因：追蹤器把操作者算錯，見[第二輪之後的檢查](#第二輪之後的檢查只評估)）；
    - 對照組翻轉後的 0041，兩人都走到了門邊（3–11 px），卻沒有過關。
- **2 層房間仍然 0 通關，但有進展。**
  - 推桿閘門加升降梯的房間，路徑進度從 0.26 進步到約 0.49，每局約 1 次協助。
  - 2 道推桿閘門的 droom_0048，啟用獎勵組每局打開 9.2 次推桿，但 0 次協助。
- 結果檔都在 `level_evaluation/pushers/`：`before.json`、`after_control.json`、`after_enabling.json`、`after_control_mirror.json`、`after_enabling_mirror.json`、`plan_control.json`。
- 模型只在訓練用的那台電腦上，沒有放進 git：啟用獎勵組是 `ippo_levels_run_20261225_163820_022613`，對照組是 `ippo_levels_run_20261225_163843_598456`。

#### 第二輪：左右翻轉混練（2026-12-26）

兩組各從自己第一輪的 final 接著練 100 萬步，一半的局左右翻轉（`--mirror-prob 0.5`），種子 2034，其他參數和第一輪相同：

```powershell
& $python -m ego_obs_v2.train_enabling --levels variants/train_pushers --observation ego3 --envs 2 --rollout 256 --total-steps 1000000 --near-door-prob 0.2 --scatter-prob 0.1 --mirror-prob 0.5 --lr-final-fraction 0.3 --entropy-coef 0.01 --checkpoint-every 200 --seed 2034 --init-weights-from <第一輪的 final.pt> [--enabling]
```

- 開始前的檢查：
  - ego3 的 468 個輸入翻轉後是一一對應的重排，翻兩次會回到原樣；
  - 50 個輸入會變號（`dx` 27、`vx` 8、`angle` 6、`turn` 6、氣流 `across` 2、`waypoint_dx` 1），推力 `push`、沿氣流的位置 `along` 這類左右不變的輸入不變號；
  - 3,072 步的短測：兩組各約一半的局是翻轉的，翻轉的局也有過關，0 錯誤。
- 翻轉只發生在觀測和動作上，遊戲本身不變，所以啟用獎勵讀的是真實的遊戲狀態，不受影響。
- 兩組都練完 100 萬步，0 個 worker 錯誤。後段速度降到每秒約 34 步，各花約 8 小時。

訓練中的通關（「看到的門」：翻轉的局按翻轉後的方向算）：

| | 啟用獎勵組 | 對照組 |
|---|---|---|
| 局數／通關 | 1,910／916 | 2,112／1,118 |
| 從正常起點通關 | 560/1,332（42%） | 685/1,468（47%） |
| 1 層、看到的門在右（前半 → 後半） | 33/178 → 124/185 | 74/189 → 162/182 |
| 2 層 1 道推桿閘門（後半） | 25/106 | 15/98 |
| 2 層 2 道推桿閘門（後半） | 1/19 | 7/31 |
| 2 層升降梯（後半） | 0/78 | 0/107 |

沒練過的 8 間測試房間，每間 5 局，原樣和左右翻轉各評估一次：

| 模型 | 通關 | 死亡 | 路徑進度 | 每局啟動 | 每局協助 | 回應（步） | 提早放開 |
|---|---|---|---|---|---|---|---|
| 第一輪對照組 | 13/40 | 0 | 0.69 | 1.93 | 0.70 | 20.5 | 4 |
| 第一輪啟用獎勵組 | 15/40 | 0 | 0.66 | 2.55 | 0.62 | 7 | 2 |
| 第二輪對照組 | 28/40 | 1 | 0.88 | 2.33 | 0.95 | 7.5 | 7 |
| 第二輪啟用獎勵組 | 27/40 | 4 | 0.89 | 4.08 | 1.65 | 6.0 | 9 |
| 第二輪對照組，翻轉 | 25/40 | 0 | 0.84 | 2.40 | 0.78 | 8 | 1 |
| 第二輪啟用獎勵組，翻轉 | 25/40 | 0 | 0.81 | 4.03 | 0.68 | 9 | 0 |

各房間的通關局數（原樣／翻轉，各 5 局；升降梯那列是 2 間共 10 局）：

| 房間 | 類型 | 門在 | 第一輪對照組 | 第一輪啟用獎勵組 | 第二輪對照組 | 第二輪啟用獎勵組 |
|---|---|---|---|---|---|---|
| droom_0001 | 1 層 | 左 | 5／3 | 5／2 | 5／5 | 5／5 |
| droom_0047 | 1 層 | 左 | 5／1 | 5／1 | 5／5 | 5／5 |
| droom_0051 | 1 層 | 左 | 3／0 | 5／1 | 4／5 | 5／5 |
| droom_0022 | 1 層 | 右 | 0／5 | 0／5 | 5／5 | 5／5 |
| droom_0041 | 1 層 | 右 | 0／0 | 0／5 | 5／5 | 5／5 |
| droom_0012、0044 | 2 層，推桿閘門加升降梯 | – | 0／0 | 0／0 | 0／0 | 0／0 |
| droom_0048 | 2 層，2 道推桿閘門 | – | 0／0 | 0／0 | 4／0 | 2／0 |

- **方向的問題解決了。** 1 層房間按模型看到的門的方向分：門在左 24/25（對照組）、25/25（啟用獎勵組），門在右兩組都是 25/25。第一輪門在右只有 4/25。
- **droom_0048 第一次過關**（原樣 4/5、2/5），但翻轉後兩組都是 0/5，所以這間還跟方向有關。
- **推桿閘門加升降梯的房間仍然 0 通關**，原因見下一節。
- **啟用獎勵仍然沒有讓通關變多：** 原樣 27 對 28，翻轉 25 對 25。第一輪交接較快的差距也幾乎沒了（回應 6.0 對 7.5 步）。啟用獎勵組在升降梯房間每局 4.5 次協助（對照組 1.6），但提早放開 8 次，還有 4 局死亡，都在 droom_0012。
- 結果檔在 `level_evaluation/pushers/`：`round2_control.json`、`round2_enabling.json`、`round2_control_mirror.json`、`round2_enabling_mirror.json`。
- 模型只在訓練用的那台電腦上：啟用獎勵組是 `ippo_levels_run_20261225_234442_981390`，對照組是 `ippo_levels_run_20261225_234504_814827`。

#### 第二輪之後的檢查（只評估）

用第二輪的兩個 final 做了兩種檢查，都沒有訓練。

**換夥伴：** 把一個角色換成不動的隊友（`evaluate_idle.py`），5 間 1 層房間各 5 局。不動的隊友到不了門，所以一定不會過關；這裡看的是會動的那一方能不能走到自己的門：

| 模型 | 兩人都正常（通關） | 火人不動：水人到門 | 水人不動：火人到門 |
|---|---|---|---|
| 對照組 | 24/25 | 25/25 | 0/25 |
| 啟用獎勵組 | 25/25 | 25/25 | 0/25 |

- **火人真的靠水人。** 水人不動時，他每局都停在推桿閘門前 12–15 格。他會去壓推桿（啟用獎勵組每局 1 次，對照組 1–17 次），但不會自己衝過門。
- **水人不需要火人。** 她壓一下推桿就離開，趁門還沒關好自己衝過去，多半 40–200 步就到門口（最慢一局 540 步）。
- **正常玩的時候也一樣。** 逐步追蹤 droom_0022 的 15 局，都是水人先壓推桿開門讓火人過，再自己衝過正在關的門；火人過門後從來沒有停下來替她壓推桿。
- 所以合作是單向的，只有水人幫火人。1 層房間的門關得慢，一個人就衝得過去，所以測不到雙向的合作。

```powershell
# 水人不動；火人不動是把第一個參數換成 idle，--watergirl 換成 checkpoint
& $python level_evaluation/pushers/evaluate_idle.py <checkpoint.pt> 5 level_evaluation/pushers/round2_control_idle_water.json variants/probe_devices/droom_0001.json variants/probe_devices/droom_0047.json variants/probe_devices/droom_0051.json variants/probe_devices/droom_0022.json variants/probe_devices/droom_0041.json --max-steps 1200 --watergirl idle
```

結果檔：`round2_control_idle_water.json`、`round2_control_idle_fire.json`、`round2_enabling_idle_water.json`、`round2_enabling_idle_fire.json`（`water` 是水人不動，`fire` 是火人不動）。

**逐步追蹤：** 這是一次性的檢查，記錄每一步兩人的位置和每個機關的狀態；腳本和資料沒有放進 repo。

升降梯房間（droom_0012、0044，原樣各 5 局）：
- 啟用獎勵組：10 局裡有 9 局是水人在樓下壓推桿，讓火人坐升降梯上樓。火人上樓後直接走向自己的門：7 局走到後一直站到時間結束（最長 898 步），2 局在路上掉進 droom_0012 樓上的水池或綠色毒液。
- 對照組：10 局裡有 8 局沒人上樓：兩人大多待在升降梯附近，很少有人去壓樓下的推桿。另外 2 局是火人壓推桿讓水人上樓，她也一樣直接去門口等。
- 20 局裡，上樓的人從來沒有走回樓上的推桿（就在升降梯旁邊）讓隊友上來。訓練時只有升降梯的 2 層房間也是 0 通關，這個「回頭幫忙」的動作從來沒發生過，所以學不到。
- 所以 droom_0012 的死亡是火人走向門口時掉進樓上的水池或毒液，和提早放開無關。

droom_0048（2 道推桿閘門）：
- 對照組原樣：兩道門都是水人頂推桿讓火人過（下層 5/5 局、上層 4/5 局），她再自己衝過正在關的門。
- 啟用獎勵組原樣：失敗的 4 局都是火人已經在上層第二道門前等，水人卻一直待在第一道門的推桿上或旁邊，沒有衝過去。
- 對照組翻轉：水人 4/5 局到門口，火人都沒有上樓：3 局停在下層右邊，2 局連第一道門都沒過。
- 追蹤是用同一個種子重跑的，但通關局數和評估不完全一樣（對照組 5/5、啟用獎勵組 1/5），因為遊戲每次跑不會完全相同。

**追蹤器把操作者算錯（droom_0022 沒記到協助的原因）：**
1. 火人走在前面，第 11 步左右先踩過推桿 100，門開了一下；
2. 幾步後水人踩上同一個推桿，頂住讓火人過；
3. `cooperation.py` 把 30 步內再打開算成同一次啟動，操作者仍是火人；他自己就是過門的人，所以這次協助沒被算到。

- 評估裡 1 層房間的協助次數，因此少算了水人的協助。
- 啟用獎勵用的是同一個追蹤器，所以訓練時水人這樣頂門，很可能沒有拿到獎勵。這可能是啟用獎勵在 1 層房間沒效果的原因之一。droom_0022 原樣追蹤的 10 局每局都發生；訓練中有多常發生還沒查。
- 升降梯房間兩人離得遠，這種算錯比較少（重算結果見[下一節](#修正操作者判定後重算協助只評估)）。啟用獎勵組也正是在升降梯房間學會了第一次協助：水人送火人上樓 9/10 局，對照組 0/10。

#### 修正操作者判定後重算協助（只評估）

`level_evaluation/pushers/operator_fix.py` 是新的追蹤器，`cooperation.py` 沒改。上面各表的協助次數都是 `cooperation.py` 算的；這一節是兩種算法的對照。

- 操作者是正在壓推桿的人：每個被壓著（`raw_state` 為 1）的推桿，離它最近、96 px 以內、還活著的角色。
  - 門打開時判定，30 步內重新打開時也重新判定。
  - 門一直開著時，如果目前的操作者沒有在壓任何推桿、另一人在壓，就換人。
  - 沒有推桿被壓時（拉桿、箱子），照 `cooperation.py` 的規則：離開關最近的人。
- 協助改成每次啟動、每個操作者各最多一次，所以兩人輪流壓的交接算 2 次。回應從那個人成為操作者算起。
- 其他定義（啟動、30 步內再打開算同一次、平台範圍、等待、提早放開）都和 `cooperation.py` 相同。
- 評估時兩個追蹤器看同一局：`cooperation` 保留原本的數字，新的在 `cooperation` → `operator_fix`。

```powershell
# 評估，參數同 ego_obs_v2.evaluate_levels
& $python level_evaluation/pushers/operator_fix.py evaluate <checkpoint.pt> 5 level_evaluation/pushers/operators/<結果>.json variants/probe_pushers --max-steps 1200
# 腳本照解法，參數同 plan_control.py
& $python level_evaluation/pushers/operator_fix.py plan level_evaluation/pushers/operators/plan_control.json
# 依房間類型列出新舊對照
& $python level_evaluation/pushers/operator_fix.py summary level_evaluation/pushers/operators/<結果>.json --set variants/probe_pushers
```

- 驗證：把逐步追蹤記下的每一步重新餵給 `cooperation.py`，100 局的數字都和當時的評估完全一致，所以重算的方法沒問題。
- 重跑：原本的 10 個評估用相同設定重跑（每間 5 局、最多 1,200 步、種子 13026），0 錯誤：訓練前、第一輪和第二輪各兩組的原樣和翻轉，以及腳本照解法 64 間。結果在 `level_evaluation/pushers/operators/`，檔名和原本的評估相同。

8 間測試房間，每間 5 局；腳本照解法每間 1 局：

| 評估 | 過關（原本 → 重跑） | 每局協助（舊 → 新） | 火人／水人協助（舊 → 新） | 1 層過關局：水人有協助／火人有協助 |
|---|---|---|---|---|
| 腳本照解法 | 8/8 → 8/8 | 1.50 → 2.88 | 5/7 → 11/12 | 5/5／5/5 |
| 訓練前 | 0/40 → 0/40 | 0.00 → 0.03 | 0/0 → 0/1 | – |
| 第一輪對照組 | 13 → 18 | 0.72 → 1.43 | 6/23 → 21/36 | 18/18／14/18 |
| 第一輪啟用獎勵組 | 15 → 15 | 0.60 → 0.65 | 0/24 → 1/25 | 15/15／1/15 |
| 第一輪對照組，翻轉 | 9 → 9 | 0.38 → 0.93 | 5/10 → 7/30 | 9/9／5/9 |
| 第一輪啟用獎勵組，翻轉 | 14 → 18 | 0.25 → 0.65 | 1/9 → 3/23 | 18/18／3/18 |
| 第二輪對照組 | 28 → 30 | 0.97 → 1.48 | 9/30 → 15/44 | 25/25／4/25 |
| 第二輪啟用獎勵組 | 27 → 27 | 1.27 → 1.77 | 1/50 → 3/68 | 25/25／1/25 |
| 第二輪對照組，翻轉 | 25 → 25 | 0.75 → 1.10 | 2/28 → 4/40 | 24/25／4/25 |
| 第二輪啟用獎勵組，翻轉 | 25 → 25 | 0.65 → 1.12 | 5/21 → 5/40 | 25/25／5/25 |

- **水人的協助被少算了很多。**
  - 用新追蹤器，1 層房間每一局過關都有水人頂門，只有 1 局例外。
  - 第二輪的四個評估裡，舊追蹤器在 1 層房間只記到她 12–17 次，新的是 24–25 次。
  - 8 個模型評估合計漏算 69 次，其中 62 次在 0022、0041：這兩間是火人走在前面、先踩過推桿。舊追蹤器在這兩間幾乎記不到水人的協助（每間 0–1 次）；在這兩間有過關的評估裡，新的是每間 3–5 次。
- **火人記到的協助幾乎都是路過。**
  - 用逐步追蹤檢查推桿閘門房間裡的每一次火人協助：他只在推桿上 0–3 步，那一步還在以每步 18–38 px 前進，是剛好走過另一側的推桿。另外追蹤了第一輪對照組 1 層房間的 25 局，記到的 12 次火人協助也都是這樣。
  - 水人的協助大多是站著頂住，通常 5–45 步。
  - 火人真正停下來頂住的，只有第二輪對照組在升降梯房間壓樓下的推桿送水人上樓（7–96 步）。
  - 新追蹤器也會把路過算成協助；要排除路過，還得再加條件，例如站著頂住 5 步以上。
- **腳本照解法是雙向的，模型是單向的。** 腳本照解法在 1 層房間兩人各頂一次（5/5、5/5），每局 2 次協助；模型實際上只有水人會頂。
- **對啟用獎勵的影響：** 訓練用的是舊追蹤器。從評估中的行為推估，水人頂門的獎勵約有三到五成沒有發給她；訓練中實際漏了多少還沒量。
- **評估本身的誤差：** 同一個種子重跑，過關數最多差 5 局（第一輪對照組 13 → 18、第一輪啟用獎勵組翻轉 14 → 18），因為遊戲每次跑不會完全一樣。每間 5 局時，兩組只差一兩局（例如 27 對 28）不能當成真的差別。

**可能的下一步（還沒做）：**
- 新追蹤器再加一個條件：站著頂住 5 步以上才算協助，把路過排除。
- 啟用獎勵改用新追蹤器，重新跑對照訓練，仍然是純 IPPO。
- 新的 1 層房間把推桿和門的距離拉開，讓一個人衝不過去，才測得到雙向的合作。放在新資料夾，用 `plan_control.py` 確認可解。
- 升降梯：訓練時加入一人已經在樓上推桿旁的起點，讓「回頭幫忙」有機會發生，仍然是純 IPPO。
- 評估每間多跑幾局，或多跑幾個種子（任務 2），先把誤差弄清楚。

#### 接下來的實驗（兩台電腦分工）

`train_levels.py` 是單一程式，兩個角色的網路要在同一個程式裡更新，所以一個訓練沒辦法拆到兩台電腦。兩台電腦各自跑完整的實驗：

- 16 個遊戲的電腦（約每秒 170 步）：跑全部關卡的長訓練；
- 記憶體 15.6 GB 的電腦（最多兩組，每組約每秒 50 步）：跑推桿房間的小實驗和所有評估。

| 任務 | 在哪跑 | 什麼時候 | 回答的問題 |
|---|---|---|---|
| 1. 新觀測的對照續訓 | 16 個遊戲的電腦 | 現在就可以 | 只修正觀測，原版關卡會不會進步？特別是卡在風扇的 forest_21、25、25_1 |
| 2. 推桿實驗多跑兩個種子 | 16 個遊戲的電腦 | 任務 1 之後 | 啟用獎勵讓交接變快，是不是只是一個種子的運氣？ |
| 3. 全部關卡的翻轉混練 | 16 個遊戲的電腦 | 任務 1 之後（第二輪已證實翻轉有效） | 加了翻轉，全部關卡會不會進步？ |
| 更接近原版的機關房間 | 維護 `device_rooms.py` 的人 | 和任務 1 同時 | 練過風扇、滑輪、多組連動後，卡在這些機關的 validation 關能不能過？ |
| validation 的子目標評估 | 記憶體 15.6 GB 的電腦 | 現在 | 0 通關之外，看得出哪一關往前推進了嗎？ |

**任務 1：** 和 `ippo_levels_run_20261223_205027_324751`（500 萬步續訓）完全相同的指令和種子，只把入口換成 `ego_obs_v2.train_levels`，所以兩輪唯一的差別就是觀測。1,000 萬步的 checkpoint 是 436 維，載入時會自動轉成 468 維（見[接續現有的 ego3 模型](#接續現有的-ego3-模型)）。用 16 個遊戲約 8 小時。

```powershell
& $python -m ego_obs_v2.train_levels --levels train train train train train train train train train train variants/train_mix variants/train_devices variants/train_devices --observation ego3 --envs 16 --total-steps 5000000 --near-door-prob 0.2 --scatter-prob 0.1 --lr-final-fraction 0.3 --entropy-coef 0.01 --entropy-final 0.003 --checkpoint-every 100 --seed 2031 --init-weights-from ippo_levels_run_20261222_233653_731471/checkpoints/step_010000000_u04883_final.pt
```

- 要和原本那一輪比，所以訓練完成前不要改 `variants/train_devices`、`variants/train_mix`。
- 比較：從原本出生點的訓練關通關率、validation 的路徑進度，以及 `probe_devices`。

**任務 2：** 第一輪的指令，種子改成 2035 和 2036，每個種子各跑有、沒有 `--enabling` 兩組，共 4 組，可以同時跑。每組維持 2 個遊戲和 `--rollout 256`，才能和第一輪比。

```powershell
& $python -m ego_obs_v2.train_enabling --levels variants/train_pushers --observation ego3 --envs 2 --rollout 256 --total-steps 1000000 --near-door-prob 0.2 --scatter-prob 0.1 --lr-final-fraction 0.3 --entropy-coef 0.01 --checkpoint-every 200 --seed 2035 --init-weights-from ippo_levels_run_20261223_205027_324751/checkpoints/step_005000000_u02442_final.pt --enabling
# 同一個種子的對照組：同一行拿掉 --enabling。再用 --seed 2036 各跑一次
```

- 4 組同時跑、每組 2 個遊戲時，16 個遊戲的電腦上的速度還沒有實測。

**任務 3：** 任務 1 的指令加 `--mirror-prob 0.5`，和任務 1 比就是翻轉的效果。不要和任務 1 同時跑，因為各分 8 個遊戲就和原本那一輪不一樣了。

**更接近原版的機關房間：**
- 新房間放在新的資料夾（例如 `level_variants/train_devices2`），不要覆蓋 `train_devices`、`probe_devices`。推桿清單指向裡面的檔名，任務 1 也要用原本的房間。
- 優先補卡關診斷找到的類型：側吹的風扇、一開始關著要別人打開的往上吹風扇、只有一個角色拿得到但另一個角色需要的開關、一層 2–3 個串聯的機關、滑輪和吊台。
- 每間附解法（plan），用 `plan_control.py` 確認腳本照解法能過；新的房型用 `map_check/ego3_check.py --live` 檢查觀測。
- 從原版關卡切區段時只用訓練關，不用 validation 和 test。
- 門的方向不必另外補：訓練房間裡門在右的已經有 13 間，模型偏左要靠翻轉混練解決。

**兩台電腦共同的約定：**
- 從同一個 commit 開始，開始前用 `ego_obs_v2.check_checkpoint` 確認起點模型的環境指紋和目前相同。
- 對照組和實驗組在同一台電腦上同時跑。
- 評估集中在同一台電腦，用同一個指令和種子。
- 分享 checkpoint 和之前一樣，放在訓練資料夾原本的路徑（一個約 3.6 MB），只放 final 和需要的。
- 誰在跑什麼，記在 PR 說明裡。

### 其他關卡評估

- `level_capture.js`：在遊戲載入關卡後，從執行中的遊戲讀出寶石、門、機關、液體和地面多邊形，寫成與 `parsed_level/level_map.json` 相同格式的 `parsed_level/levels/<關卡名>.json`。forest_01 讀出的結果與原本的地圖檔一致。`workflow_utils.game_environment(level_file=...)` 會先讀取這個檔案，再把它交給環境。
- 觀測維度維持 108。機關欄位依類型對應（推桿、推桿、拉桿、平台、箱子、平台），依地圖順序填入；關卡沒有該類機關時填 0。寶石只取前 7 顆，不足時填 0。forest_01 的編碼與先前相同。
- `python evaluate_levels.py CHECKPOINT|random 5 OUT.json [關卡檔...]`：不指定關卡時，跑遊戲選單中森林神殿的全部 48 關。每關開新的瀏覽器，每局最多 2,000 步，seed 13026，記錄通關、死亡、步數、寶石，以及兩人與自己門口的最近距離。結果存在 [level_evaluation/](level_evaluation)。

## 動作、觀測與獎勵

每個聯合步會同時執行火人與水人的動作。逐步 IPPO 的每個模型各有 108 維觀測，含角色位置、速度、存活狀態、隊友相對位置、出口、機關、寶石、地形和危險區距離，以及回合剩餘步數比例。預設每次動作最多執行 8 個物理幀，每幀 1/60 秒。普通一步約 0.133 秒模擬時間，原版回合提早結束時可少於 8 幀。[觀測欄位](observation_spec.json) · [通關模型的分段控制與回報](#從出生點到雙門的訓練方法)

| ID | 動作 |
|---|---|
| 0 | 不動 |
| 1 | 往左 |
| 2 | 往右 |
| 3 | 跳躍 |
| 4 | 左跳 |
| 5 | 右跳 |

各版皆在成功通關時給 +20。每顆新寶石，以及編號 20、22、25 的機關首次啟動時各給 +0.2。每局會依物件 ID 去重。

| 版本和 `--reward-condition` | 每步 | 回合失敗 | 進度與過池 |
|---|---:|---:|---|
| V1 `shared_task_reward_v1` | −0.005 | −20 | 原始任務獎勵 |
| V2 `shared_progress_reward_v2` | −0.001 | −2 | 角色向右刷新當局最遠位置時逐步給分。到 x=320 為止，每個角色上限 +3。 |
| V3 `shared_pool_crossing_reward_v3` | −0.001 | −2 | 保留 V2。火人從下層左岸跳過藍色水池並安全落在右岸時，全隊 +3，每局一次。 |
| V4 `shared_dual_pool_crossing_reward_v4` | −0.001 | −2 | 保留 V3。水人從下層左岸跳過紅色岩漿池並安全落在右岸時，全隊另加 +3，每局一次。 |
| V5 `shared_switch_exit_route_reward_v5` | −0.001 | −2 | 保留 V4。機關 20、22、25 首次啟動改為各 +2。角色過完自己的池子後，站穩時（垂直速度 ≤30、正下方 36 px 內有地面）每刷新當局最高樓層就給分，從下層 y=864 爬到門口 y=160，每個角色上限 +4。站上頂層後，與自己出口的水平距離每刷新最近值就給分，每個角色上限 +2。 |
| V6 `shared_novelty_explore_reward_v6` | −0.001 | −2 | 保留 V4。機關 20、22、25 首次啟動各 +2。角色過完自己的池子且存活時，每走進一個 32 px 格子，給 0.05/√(該角色在此格的累計造訪次數)。造訪計數跨回合累積，不存進 checkpoint，續訓時會從零開始。 |
| V7 `shared_switch_exit_door_reward_v7` | −0.001 | −2 | 保留 V5。存活的角色站在自己門前（門口那層 y ≤ 168、與門的水平距離 ≤ 20 px）時 +1，離開時 −1，所以來回走過門口不會累積分數，只有停在門前才保留這 +1。回合結束當步不計。 |

過池事件使用逐物理幀的位置和垂直速度確認起跳、飛越和落地，再發放獎勵。V1～V4 標記獎勵版本，同一版本可以用純 RL 或 BC＋RL 訓練。新訓練省略版本且未加入示範時，預設 V2。示範火人時預設 V3，示範水人時預設 V4。

## 查找 checkpoint

共用 checkpoint 放在 `checkpoints/shared/`。表中路徑相對於專案根目錄。分段模型請依[機關與出口接力](#從機關或出口接力)、[毒池接力](#純-rl-毒池接力)或[下層過池接力](#純-rl-過池接力)選用，V1～V4 為逐步 IPPO 權重。表中步數以各存檔記錄為準，先前訓練另列於實測紀錄。

| 獎勵版本 | 訓練方法 | `.pt` 相對路徑 |
|---|---|---|
| 自訂機關與出口回報 | 純 RL，分段 PPO，24 段完成，123,994 步，可觀看通關與微調進門 | [pure_rl_forest01_step123994.pt](checkpoints/shared/pure_rl_forest01_step123994.pt) |
| 自訂機關回報 | 純 RL，分段 PPO，16 段完成，62,275 步，可從推箱接力 | [pure_rl_lift_step62275.pt](checkpoints/shared/pure_rl_lift_step62275.pt) |
| 自訂毒池回報 | 純 RL，分段 PPO 評估與續訓，14,304 步 | [pure_rl_goo_step14304.pt](checkpoints/shared/pure_rl_goo_step14304.pt) |
| 自訂過池回報 | 純 RL，分段 IPPO 續訓，9,693 步 | [pure_rl_pools_step9693_options.pt](checkpoints/shared/pure_rl_pools_step9693_options.pt) |
| 自訂過池回報 | 同輪匯出，逐步評估或初始化 | [pure_rl_pools_step9693.pt](checkpoints/shared/pure_rl_pools_step9693.pt) |
| V1 | 純 RL，2,048 步短跑 | [v1_pure_rl_step2048_final.pt](checkpoints/shared/v1_pure_rl_step2048_final.pt) |
| V1 | 純 RL，4,096 步 | [v1_pure_rl_step4096_final.pt](checkpoints/shared/v1_pure_rl_step4096_final.pt) |
| V1 | 純 RL，續訓至 20,000 步 | [v1_pure_rl_step20000_final.pt](checkpoints/shared/v1_pure_rl_step20000_final.pt) |
| V2 | 純 RL，4,096 步 | [v2_pure_rl_step4096_final.pt](checkpoints/shared/v2_pure_rl_step4096_final.pt) |
| V2 | 純 RL，續訓至 20,000 步 | [v2_pure_rl_step20000_final.pt](checkpoints/shared/v2_pure_rl_step20000_final.pt) |
| V3 | 純 RL，原版起點，4,096 步 | [v3_pure_rl_step4096_final.pt](checkpoints/shared/v3_pure_rl_step4096_final.pt) |
| V3 | 純 RL＋池前課程，4,096 步 | [v3_pure_rl_pool_practice_step4096_final.pt](checkpoints/shared/v3_pure_rl_pool_practice_step4096_final.pt) |
| V3 | BC＋RL，火人示範後再跑 1,024 步 | [v3_bc_rl_fireboy_step1024_final.pt](checkpoints/shared/v3_bc_rl_fireboy_step1024_final.pt) |
| V4 | BC＋RL，沿用火人 BC＋RL 權重，再加入水人示範和 1,024 步 PPO | [v4_bc_rl_step1024_final.pt](checkpoints/shared/v4_bc_rl_step1024_final.pt) |
| V4 | BC＋RL，從 1,024 步 `--resume` 續訓至 4,096 步 | [v4_bc_rl_ippo_run_20261208_234607_094063_step4096_final.pt](checkpoints/shared/v4_bc_rl_ippo_run_20261208_234607_094063_step4096_final.pt) |

要查自己剛用 `train_ippo.py` 跑完的本機訓練，將 `$run` 換成終端機顯示的輸出資料夾。這段會印出獎勵名稱與 checkpoint 的完整路徑，並設定評估用的 `$checkpoint`。

```powershell
$run = '.\ippo_run_日期時間'
$config = Get-Content -LiteralPath "$run\effective_config.json" -Raw | ConvertFrom-Json
$summary = Get-Content -LiteralPath "$run\training_summary.json" -Raw | ConvertFrom-Json
$config.reward_condition
$checkpoint = Join-Path "$run\checkpoints" (Split-Path -Leaf $summary.latest_checkpoint)
(Get-Item -LiteralPath $checkpoint).FullName
```

`effective_config.json` 的 `reward_condition` 對應 V1～V4。`training_summary.json` 的 `latest_checkpoint` 記錄最新存檔。用 `demonstration_pretraining` 查當輪是否做過 BC，再沿 `init_weights_from` 或 `resume` 回查來源的訓練記錄。若摘要記的是另一台電腦的絕對路徑，請用你電腦上實際取得的 `.pt` 路徑。

## 看模型玩與評估

分段模型請使用[觀看完整通關與評估](#看雙人通關與重測)、[毒池評估](#純-rl-毒池接力)或[下層過池評估](#純-rl-過池接力)。

以下 `evaluate_ippo.py` 指令適用於逐步 IPPO 的純 RL 和 BC＋RL 模型，先將 `$checkpoint` 指向要評估的檔案。報告沿用 checkpoint 的方法標記。

原始起點評估預設每局上限 2,000 步（2026-12-15 之前的結果為 1,200 步），Random 和 IPPO 使用相同條件。IPPO 預設選最高機率的動作，加 `--stochastic` 會依模型機率抽樣。[查找 checkpoint](#查找-checkpoint)

```powershell
# 有畫面觀看。進入 forest_01 後回終端機按 Enter，先播一局 Random，再播一局 IPPO。
& $python evaluate_ippo.py --checkpoint $checkpoint --episodes 1 --both-crossing-check

# 重現下表 BC＋RL 結果時，請指定該輪 V4 checkpoint
$checkpoint = '.\checkpoints\shared\v4_bc_rl_step1024_final.pt'
& $python evaluate_ippo.py --checkpoint $checkpoint --headless --episodes 20 --seed 13026 --stochastic --both-crossing-check

# 完整關卡評估
& $python evaluate_ippo.py --checkpoint $checkpoint --headless --episodes 20 --seed 13026 --stochastic
```

- `--both-crossing-check` 會在兩人都安全過池、原版回合結束或達 160 次模型決策時停止。看 `fireboy_water_crossing_rate`、`watergirl_lava_crossing_rate` 和 `both_pools_crossing_rate`。
- `--water-crossing-check` 只以火人的藍色水池為目標，同樣採 160 步上限。兩種過池檢查旗標擇一。
- 完整關卡評估會依原版回合結果統計通關率與機關啟動，成功完成時間只統計成功回合。若要從池前練習位置單獨測試，可加 `--start-near-water`。正式通關或過池比較沿用原始起點。
- Python、NumPy 和 PyTorch 有記錄 seed。原版遊戲的 JavaScript 隨機來源保有自身狀態。

### V1～V4 實測狀態

V1、V2 以角色向右到達第一個里程碑 **x=320** 作為離開起點區的判定。V3、V4 則記錄角色安全跳過對應池子的局數。表內的分數是達標局數／測試局數。

| 版本與訓練方法 | 評估起點 | 實測狀態 |
|---|---|---|
| V1 純 RL，4,096 步 | 原始起點 | 兩人都有向右移動。抵達 x=320 的局數為火人 **0/5**、水人 **0/5**、同局兩人 **0/5**。 |
| V1 純 RL，20,000 步 | 原始起點 | 兩次回放都卡在起點左牆，取最高機率動作與抽樣各一局。兩人在兩局都停在約 x=48，直到步數上限。 |
| V2 純 RL，4,096 步 | 原始起點 | 抵達 x=320 的局數為火人 **5/5**、水人 **3/5**、同局兩人 **3/5**。完整通關 **0/5**。 |
| V2 純 RL，20,000 步 | 原始起點 | 續訓後同局兩人到達 x=320 降為 **0/5**，個別也都是 **0/5**。火人最多往右移動約 91 px，水人往右移動 0 px。 |
| V3 純 RL，4,096 步 | 原始起點／池前 | 火人過藍色水池 **0/5／1/5**。從原始起點訓練的 4,096 步中，過池事件為 **0 次**。 |
| V3 純 RL＋池前課程，4,096 步 | 原始起點／池前 | 火人過藍色水池 **0/5／1/5**。訓練期間曾從池前成功 **1 次**。 |
| V3 BC＋RL，火人先做 BC | 原始起點 | 火人過藍色水池 **5/5**。完整回合評估的通關為 **0/5**。 |
| V4 BC＋RL，兩個角色皆做過 BC | 原始起點 | 火人過藍色水池 **19/20**，水人過紅色岩漿池 **17/20**，同局兩人過池 **16/20**。 |
| V4 BC＋RL，續訓至 4,096 步 | 原始起點 | 雙過池與 1,024 步相同：火人 **19/20**、水人 **17/20**、同局兩人 **16/20**。完整回合通關 **0/20**，機關啟動平均 0 個，80% 的回合到達 1,200 步上限。 |
| V5 BC＋RL，沿用上列 4,096 步權重，再跑 16,384 步 | 原始起點 | 火人 **20/20**、水人 **17/20**、同局兩人 **17/20**。完整回合通關 **0/20**，機關啟動仍為 0。兩人過池後只爬上最右側一階（約 100 px）就停住，85% 的回合到達 1,200 步上限。 |
| V5 BC＋RL＋樓梯起點 50%，沿用上列 V5 權重再跑 16,384 步 | 樓梯頂／原始起點 | 樓梯頂起點：爬上左上 704 平台 **1/20**，機關 0、通關 0/20（上列 V5 為 0/20 爬升）。原始起點：火人 **18/20**、水人 **17/20**、同局兩人 **15/20**，通關 **0/20**。 |
| V6 BC＋RL＋自動探索起點 60%＋樓梯起點 20%，沿用上列樓梯起點權重再跑 16,384 步 | 探索起點／原始起點 | 探索起點（12 個，各 2 局）：通關 **0/24**，機關平均 0.08 個（僅來自機關 25 已啟動的那個起點，不是 agent 觸發的），42% 的回合中途死亡。原始起點：火人 **15/20**、水人 **8/20**、同局兩人 **4/20**，通關 **0/20**，比上列 15/20 雙過池明顯退步。 |
| V6 BC＋RL，原始起點 50%＋探索起點 30%＋樓梯起點 20%，`--novelty-beta 0.02` | 探索起點／原始起點 | 探索起點：通關 **0/24**，機關平均 0.08 個（同樣只來自起點已啟動的機關 25），46% 的回合中途死亡。原始起點：火人 **20/20**、水人 **17/20**、同局兩人 **17/20**，通關 **0/20**，雙過池回到 V5 水準。 |
| V5 BC＋RL＋升降梯示範（兩種分工），沿用上列 V6 0.02 權重再跑 16,384 步 | 升降梯起點／原始起點 | 坐平台的人已站在降下的平台上時，推拉桿的人把平台推回、讓隊友站上 480 層：Fireboy 幫 Watergirl **1/5**、Watergirl 幫 Fireboy **4/5**（只做 BC 時為 3/5、1/5）。坐平台的人還在樓梯頂時 **0/10**，途中有人死亡。原始起點：火人 **20/20**、水人 **16/20**、同局兩人 **16/20**，通關 **0/20**，1 局自己拉下拉桿 25。 |
| V5＋升降梯中途練習起點，沿用上列權重再跑 32,768 步 | 升降梯起點／原始起點 | 坐平台的人已在降下的平台上：Fireboy 幫 Watergirl **1/5**、Watergirl 幫 Fireboy **5/5**（0 死亡）。坐平台的人還在樓梯頂時仍 **0/10**，但死亡從 10/10 降到 5/10，有人走到 640 樓層附近。原始起點：火人 **18/20**、水人 **16/20**、同局兩人 **16/20**，通關 **0/20**，機關 0，90% 的回合以死亡結束。 |
| V5＋由近到遠課程＋死亡懲罰 5，沿用上列權重再跑 32,768 步 | 升降梯起點／原始起點 | 坐平台的人已在平台上：Fireboy 幫 Watergirl **0/5**、Watergirl 幫 Fireboy **3/5**（上列為 1/5、5/5），10 局中 8 局有人死亡。從樓梯頂仍 **0/10**。原始起點：火人 **20/20**、水人 **13/20**、同局兩人 **13/20**，通關 **0/20**。死在綠色毒液從 13 次降到 5 次，但 Fireboy 掉進藍色水池從 2 次增加到 8 次。 |
| V5 BC＋RL＋升降梯與跳過綠色毒液示範，沿用中途起點權重再跑 32,768 步 | 原始起點／綠色毒液起點／升降梯起點 | 原始起點：同局兩人過池 **19/20**（中途起點權重為 16/20），20 局全部撐到時間上限，死亡診斷 20 局只死 **2** 局（原為 18 局），但這是因為兩人很少走到毒液通道（20 局中火人 0 局、水人 4 局走到，沒有人跳過去），不代表學會跳過毒液，通關 **0/20**。48 個綠色毒液前起點撐過 400 步 **29/48**（中途起點權重為 **0/48**，全部死亡）。但升降梯能力消失：4 個起點各 20 局共 **0/80**，多數是推拉桿的人死亡；中途起點權重同樣每組 20 局重測，Watergirl 幫 Fireboy **19/20**、Fireboy 幫 Watergirl 1/20、從樓梯頂 0/40。 |
| V5＋跳過綠色毒液示範＋保留原模型行為（`--preserve-init`），沿用中途起點權重再跑 32,768 步 | 升降梯起點／綠色毒液起點／原始起點 | 升降梯每個起點 20 局：Watergirl 幫 Fireboy **20/20**（中途起點權重 19/20、上列 0/20），從樓梯頂首次成功 **4/20**；Fireboy 幫 Watergirl 仍只有 **1/20**，從樓梯頂 0/20。48 個綠色毒液前起點撐過 400 步 **20/48**（中途起點權重 0/48、上列 29/48）。原始起點：同局兩人過池 **19/20**，火人 16 局走到毒液通道、5 局跳過，水人 7 局走到、3 局跳過（中途起點權重與上列都是 0 局跳過）；20 局死 **14** 局，其中 13 局死在綠色毒液，通關 **0/20**。 |
| V5＋接手式跳過毒液示範＋保留原模型行為，沿用上列權重再跑 32,768 步 | 樓梯起點／升降梯起點／原始起點 | 樓梯起點 40 局的跳躍嘗試：Fireboy 成功 **27/28**（上列 12/26）、Watergirl **30/31**（上列 16/19）。升降梯每個起點 20 局：Watergirl 幫 Fireboy **20/20**，從樓梯頂 **12/20**（上列 4/20）；Fireboy 幫 Watergirl 0/20，從樓梯頂 0/20。原始起點：火人 12 局走到毒液通道、11 局跳過（上列 16、5），水人 7 局走到、5 局跳過（上列 7、3）；同局兩人過池 **16/20**（上列 19/20）。死亡診斷 20 局死 **17** 局：綠色毒液 8、水人掉進岩漿池 6、火人掉進水池 3。通關 **0/20**。 |
| V5＋煞車版接手式示範＋過池保留，`--anchor-coef 2`，從「`--preserve-init`」那列的權重再跑 32,768 步 | 樓梯起點／升降梯起點／原始起點 | 開頭過池 400 局：Fireboy **392**、Watergirl **359**（起始權重 393、361；上列 376、373）。樓梯起點 80 局的跳躍嘗試：Fireboy 成功 **62/63**、Watergirl **44/45**。升降梯每個起點 40 局：Watergirl 幫 Fireboy **39/40**（起始權重 38/40），從樓梯頂 **12/40**（起始權重 1/40）；Fireboy 幫 Watergirl 5/40，從樓梯頂 0/40。完整回合 60 局死 **47** 局（起始權重 49、上列 35），綠色毒液 36 局，其中 Fireboy 的 23 局全部是跳過後又從左側走回毒液。沒有通關。 |
| V5＋折返示範（`--turn-back`），沿用上列權重再跑 32,768 步，`--anchor-coef 2` | 原始起點／樓梯起點／升降梯起點 | 完整回合 180 局：跳過後從左岸走回毒液而死 **5** 局（上列 80），有人死亡 **101** 局（上列 154）；Watergirl 跳過毒液 **85** 次（上列 41），Fireboy 118 次（上列 136）。開頭過池 400 局：Fireboy **393**、Watergirl **358**（上列 392、359）。樓梯起點 80 局的跳躍嘗試：Fireboy **61/63**、Watergirl **32/32**。升降梯每個起點 40 局：Watergirl 幫 Fireboy **38/40**，從樓梯頂 **15/40**（上列 39、12）；Fireboy 幫 Watergirl 2/40，從樓梯頂 0/40。沒有通關。 |
| V5＋過池後折返示範（`--pool-back`），沿用上列權重再跑 32,768 步，`--anchor-coef 2` | 原始起點／樓梯起點／升降梯起點 | 完整回合 180 局：有人死亡 **58** 局（上列 101），兩人都過池 **162** 局（152）；過池後走回危險池而死 Fireboy **8**、Watergirl **0**（16、21）；跳過毒液 Fireboy **141**、Watergirl **113** 次（118、85）。開頭過池 400 局：Fireboy 388、Watergirl 351（393、358）。樓梯起點 80 局的跳躍嘗試：Fireboy 68 次成功、3 次死亡；Watergirl 40 次、2 次死亡。升降梯：Watergirl 幫 Fireboy **38/40**，從樓梯頂 13/40；Fireboy 幫 Watergirl 3/40。沒有通關。 |
| V5＋爬升練習起點，沿用上列權重再跑 32,768 步 | 爬升起點／原始起點 | 兩人同時站上 480 層 **0/80**（上列 0/80）；推拉桿的人自己爬上去，Fireboy 推拉桿時 3、3 局（上列 8、9）。完整回合有人死亡 60 局、兩人都過池 156 局；開頭過池 392、352；升降梯 38/40、從樓梯頂 17/40。只給起點沒有學會爬升。 |
| V5＋升降梯後路線示範 BC＋後段起點，從「過池後折返」那列權重再跑 32,768 步 | 爬升起點／後段起點／原始起點 | 兩人同時站上 480 層 **4/80**（第一次不是 0）；Fireboy 推拉桿時自己爬上去 10、9 局。後段起點：從左上方平台走上門口那層 **2/22**（上列 0/22），384 層起點往上爬 21/24，沒有通關、沒有死亡。完整回合有人死亡 61 局、兩人都過池 **165** 局；跳過毒液 Fireboy 141、Watergirl **101** 次（上列 113），Fireboy 新增 8 局死在毒液左側。開頭過池 **392、361**。樓梯起點：Fireboy 77 次成功、1 次死亡；Watergirl 45 次、1 次死亡。升降梯 37/40、從樓梯頂 18/40。 |

V1、V2 的 4,096 步比較都使用 V2 作為評估獎勵，取樣種子 `12026–12030`，每局上限 1,200 步。V3 純 RL 的原始起點評估沿用這套設定，池前評估使用 V3 獎勵。V4 採用 160 步雙過池檢查，完整通關、機關合作和 V4 純 RL 對照待測。

本機評估紀錄可在各資料夾的 `evaluation_summary.json` 查閱。V1 的 20,000 步結果來自回放用的 `behavior_summary.json`。

- V1：`ippo_evaluation_20261125_232135_312637`（4,096 步）、`ippo_evaluation_watch_20261125_223132_377689`（20,000 步）。
- V2：`ippo_evaluation_20261125_230912_148441`（4,096 步）、`ippo_evaluation_20261126_000515_137335`（20,000 步）。
- V3 純 RL：`ippo_evaluation_20261126_005236_302736`（原始起點）、`ippo_evaluation_20261126_011000_938081`（池前）。
- V3 純 RL＋池前課程：`ippo_evaluation_20261126_012042_545854`（原始起點）、`ippo_evaluation_20261126_012042_541015`（池前）。
- V3 BC＋RL：`ippo_evaluation_20261126_025503_818914`（完整回合）。
- V4 BC＋RL：`ippo_evaluation_20261126_034723_248281`（雙過池）。
- V4 BC＋RL 續訓至 4,096 步：訓練 `ippo_run_20261208_234607_094063`（seed 2026，從 `v4_bc_rl_step1024_final.pt` 續訓 3,072 個 PPO 聯合步、6 次成對更新，無新示範），評估 `ippo_evaluation_20261208_234850_027888`（雙過池）、`ippo_evaluation_20261208_235256_801747`（完整回合）。兩者皆用種子 `13026–13045`、`--stochastic`。checkpoint SHA-256 `AA44EF115CDBB564887B1F209E2A23739E88A67A0D451049D8EF656C71448946`。
- V5 BC＋RL：訓練 `ippo_run_20261209_004510_012889`（seed 2026，`--init-weights-from` 上列 V4 4,096 步 checkpoint，16,384 個 PPO 聯合步、32 次成對更新，無新示範，完成 19 局），評估 `ippo_evaluation_20261209_005601_123713`（雙過池）、`ippo_evaluation_20261209_010008_409766`（完整回合），種子與抽樣方式同上。
- V5 BC＋RL＋樓梯起點：訓練 `ippo_run_20261211_133007_536802`（seed 2026，`--init-weights-from` 上列 V5 checkpoint，`--stair-start-prob 0.5`，16,384 個 PPO 聯合步、32 次成對更新，30 局中 20 局從樓梯開始，其中 3 局爬上 704 平台），評估 `ippo_evaluation_20261211_134159_105248`（樓梯起點）、`ippo_evaluation_20261211_135504_173771`（完整回合），種子與抽樣方式同上。
- V6 BC＋RL＋自動探索起點：Go-Explore `go_explore_20261211_154602_583059`（seed 2026，60 分鐘、452 輪、4,424 個 cell，沒有通關；機關 25 被觸發，水人最高站上 640 樓層，火人最高站在 704 通道，兩人都沒到 512 樓層以上；起點以 `--reselect --starts 12` 驗證）。訓練 `ippo_run_20261211_165145_930838`（seed 2026，`--init-weights-from` 上列樓梯起點 checkpoint，`--explore-start-prob 0.6 --stair-start-prob 0.2`，16,384 個 PPO 聯合步、32 次成對更新，45 局中 25 局從探索起點開始），評估 `ippo_evaluation_20261211_170221_528100`（探索起點，24 局）、`ippo_evaluation_20261211_170221_505806`（完整回合），種子與抽樣方式同上。
- V6 BC＋RL（原始起點 50%、`--novelty-beta 0.02`）：訓練 `ippo_run_20261211_171745_350897`（seed 2026，`--init-weights-from` 上列樓梯起點 checkpoint，`--explore-start-prob 0.3 --stair-start-prob 0.2`，16,384 個 PPO 聯合步、32 次成對更新，53 局），評估 `ippo_evaluation_20261211_174011_735853`（探索起點，24 局）、`ippo_evaluation_20261211_174011_694013`（完整回合），種子與抽樣方式同上。
- Go-Explore 續跑：`go_explore_20261211_171743_333453`（`--resume` 上列 archive，加上機關／平台／箱子狀態的偏好，120 分鐘、633 輪，共 8,998 個 cell，沒有通關）。機關 25 啟動狀態增加到 437 個 cell；水人在機關 25 壓下時站上左側升降平台 33（y≈543），但平台要等機關放開才會升到 480，兩人都沒到 512 樓層，機關 20、22 仍未觸發；火人站穩的最高點仍在 704 通道（y≈668）。
- 升降梯示範：`lift_demo_20261211_200735_885564`（seed 2026，第一、二段由上列 archive 的 Watergirl 路線組成，第三段搜尋 4 輪找到；結束時拉桿 25 復位，Watergirl 站在升起的平台上 y≈446，Fireboy 在 640 樓層）。從示範結尾的 Go-Explore：`go_explore_20261211_201154_288154`（60 分鐘、155 輪、3,073 個 cell，沒有通關）。兩人都站上 480 層（y≈444），水人走到 512 樓層（y≈476，最右到 x≈1200）；推桿 22 首次被觸發（190 個 cell），平台 30 隨之移動；推桿 20 與箱子 32 尚未動到。
- 反向升降梯示範：`lift_demo_20261211_212153_193101`（`--operator watergirl`，seed 2026，第三段搜尋 4 輪找到，453 步；結束時拉桿 25 復位，Fireboy 站在升起的平台上 y≈446，Watergirl 在 640 樓層）。
- V5 BC＋RL＋升降梯示範：訓練 `ippo_run_20261211_213307_482687`（seed 2026，`--init-weights-from` 上列 V6 0.02 checkpoint，`--reward-condition shared_switch_exit_route_reward_v5 --lift-demos` 兩段示範 `--explore-start-prob 0.5`，先對兩個角色各 546 個動作做 BC，準確率 92%／91%，再跑 16,384 個 PPO 聯合步、32 次成對更新，82 局，其中原始起點 3 局拉下拉桿 25）。升降梯評估 `evaluate_lift.py`（4 個起點各 5 局，結果存於該訓練資料夾 `lift_evaluation_bc.json`、`lift_evaluation_final.json`），完整回合評估 `ippo_evaluation_20261211_214851_161273`，種子與抽樣方式同上。
- V5＋升降梯中途練習起點：起點檔 [demonstrations/lift_practice_starts.json](demonstrations/lift_practice_starts.json)（`python lift_demonstrations.py 兩段示範 --every 24 --out ...`，兩段示範每 24 步切一個起點並保留分段點，回放後原地 10 步仍存活才收錄，36 個全部通過）。訓練 `ippo_run_20261211_224042_017590`（seed 2026，`--init-weights-from` 上列升降梯 checkpoint，V5，`--explore-archive` 起點檔 `--explore-start-prob 0.5`，32,768 個 PPO 聯合步、64 次成對更新，120 局），升降梯評估存於該訓練資料夾 `lift_evaluation_final.json`，完整回合評估 `ippo_evaluation_20261211_230423_543307`，種子與抽樣方式同上。
- 死亡診斷 `diagnose_deaths.py`：上列中途起點 checkpoint 從原始起點 20 局死亡 18 局、從 36 個中途起點 36 局死亡 20 局。38 次死亡中 26 次在 704 通道的綠色毒液（x≈808–910，幾乎都是直接往左走進去，示範則是往左跳過），10 次是 Watergirl 走回紅色岩漿池，2 次是 Fireboy 掉進藍色水池。紀錄存於該訓練資料夾 `death_diagnosis_normal.json`、`death_diagnosis_mid.json`。
- V5＋由近到遠課程：起點檔 [demonstrations/lift_practice_starts_dense.json](demonstrations/lift_practice_starts_dense.json)（`--every 8`，101 個全部通過）。訓練 `ippo_run_20261211_234840_316844`（seed 2026，`--init-weights-from` 上列中途起點 checkpoint，V5，`--death-penalty 5 --start-curriculum --explore-start-prob 0.5`，32,768 個 PPO 聯合步、64 次成對更新，122 局），升降梯評估與死亡診斷存於該訓練資料夾，完整回合評估 `ippo_evaluation_20261212_002019_731477`，種子與抽樣方式同上。
- 越過升降梯的 Go-Explore：`go_explore_20261211_233409_695934`（從上列 `go_explore_20261211_201154_288154` 續跑，`--root-demo demonstrations/lift_fireboy_operator.json --start-max-y 620 --starts 12`，120 分鐘、476 輪，cell 從 3,073 增至 9,627，12 個起點全部通過存活檢查，沒有通關）。新增的 cell 幾乎都在既有樓層內：兩人最高站立仍是 480 層（y≈444），推桿 22 的 cell 從 190 增至 668，平台 30 有下降狀態，但推桿 20 與箱子 32 仍未動到，沒有找到更高樓層或出口。
- 跳過綠色毒液示範：[demonstrations/goo_jumps.json](demonstrations/goo_jumps.json)（seed 2026，97 次嘗試保留 48 個，Fireboy 16、Watergirl 32；Watergirl 推拉桿那份示範中 Fireboy 第一次站上通道時已在 x≈980，低於隨機走動範圍，所以少一組）與跨越前起點 [demonstrations/goo_practice_starts.json](demonstrations/goo_practice_starts.json)。訓練 `ippo_run_20261212_021244_601471`（seed 2026，`--init-weights-from` 中途起點 checkpoint `ippo_run_20261211_224042_017590`，V5，`--lift-demos` 兩段示範 `--goo-demos demonstrations/goo_jumps.json --explore-archive demonstrations/lift_practice_starts.json demonstrations/goo_practice_starts.json --explore-start-prob 0.5`；BC 動作 Fireboy 700、Watergirl 846，準確率 94%／93%；32,768 個 PPO 聯合步、64 次成對更新，107 局）。升降梯評估與死亡診斷存於該訓練資料夾（`lift_evaluation_final.json` 每組 20 局），完整回合評估 `ippo_evaluation_20261212_024730_964451`，綠色毒液起點評估 `ippo_evaluation_20261212_030747_567804`（中途起點權重對照 `ippo_evaluation_20261212_033126_473757`），中途起點權重的 20 局升降梯重測存於 `ippo_run_20261211_224042_017590/lift_evaluation_final_20.json`，種子與抽樣方式同上。
- 升降梯能力流失的原因：`ippo_run_20261212_021244_601471` 各階段每個起點 10 局，Watergirl 幫 Fireboy（坐平台的人已在平台上）訓練前 10/10、重新做 BC 後 4/10、PPO 5,120 步 3/10、結束 0/10。升降梯示範的 BC 不收推拉桿的人在拉桿旁等待的約 230 步，重新 BC 後那個人會往回走，從左側掉進綠色毒液；之後 PPO 再把剩下的能力磨掉。
- V5＋保留原模型行為：訓練 `ippo_run_20261212_135009_852108`（seed 2026，`--init-weights-from` 中途起點 checkpoint `ippo_run_20261211_224042_017590`，`--preserve-init --goo-demos demonstrations/goo_jumps.json --explore-archive demonstrations/lift_practice_starts.json demonstrations/goo_practice_starts.json --explore-start-prob 0.5`，`--anchor-coef` 預設 0.5；記錄原模型 62 局，跳毒液動作準確率兩人約 96%，與原模型的 KL 為 0.017／0.009；32,768 個 PPO 聯合步、64 次成對更新，100 局）。PPO 前的 `goo_preserved` checkpoint：Watergirl 幫 Fireboy 16/20，綠色毒液起點 15/48。升降梯評估、死亡診斷與 `goo_crossing_normal.log` 存於該訓練資料夾，綠色毒液起點評估 `ippo_evaluation_20261212_144533_540389`，完整回合評估 `ippo_evaluation_20261212_150612_370403`。只跑了一個訓練種子。
- V5＋接手式示範：分析上列模型的跳躍嘗試，失敗多半是在 x≈930–968 還往左走（起跳太晚），其次是從樓梯斜坡跳上通道後在 x≈1000 又起跳（太早）。舊示範的起跳點是隨機的，同一狀態有時標成走、有時標成跳，也沒有從斜坡進入通道的情況。新示範 [demonstrations/goo_takeover.json](demonstrations/goo_takeover.json)（seed 2026，80 局，104 次嘗試收錄 99 次，Fireboy 55、Watergirl 44）與起點 [demonstrations/goo_takeover_starts.json](demonstrations/goo_takeover_starts.json)。訓練 `ippo_run_20261212_161216_267330`（seed 2026，`--init-weights-from ippo_run_20261212_135009_852108` 最終權重，`--preserve-init --goo-demos demonstrations/goo_takeover.json --explore-archive demonstrations/lift_practice_starts.json demonstrations/goo_takeover_starts.json --explore-start-prob 0.5`；跳毒液動作準確率兩人 100%，與原模型的 KL 為 0.006／0.005；32,768 個 PPO 聯合步、64 次成對更新，86 局）。PPO 前的 `goo_preserved` checkpoint：Watergirl 幫 Fireboy 20/20、從樓梯頂 10/20，Fireboy 幫 Watergirl 3/20。各項評估存於該訓練資料夾，完整回合評估 `ippo_evaluation_20261212_173033_581703`。只跑了一個訓練種子。
- V5＋過池能力流失與修正：60 局完整回合中，接手式示範那輪 `ippo_run_20261212_161216_267330` 兩人都過池 52 局，起始權重 `ippo_run_20261212_135009_852108` 是 58 局。改用 400 局開頭過池測試後，確定流失的只有 Fireboy（393 → 376）；Watergirl 是 361 → 373，沒有流失，60 局的差距是抽樣誤差。原因是過池狀態只占保留資料約 2%。修正後的示範 [demonstrations/goo_takeover_braking.json](demonstrations/goo_takeover_braking.json) 與起點 [demonstrations/goo_takeover_braking_starts.json](demonstrations/goo_takeover_braking_starts.json)（seed 2026，80 局，110 次跳躍全部成功）。兩輪訓練都用 seed 2026、`--init-weights-from ippo_run_20261212_135009_852108` 最終權重、`--preserve-init --goo-demos demonstrations/goo_takeover_braking.json --explore-archive demonstrations/lift_practice_starts.json demonstrations/goo_takeover_braking_starts.json --explore-start-prob 0.5`：
  - `ippo_run_20261212_183421_871444`（`--anchor-coef 0.5`）：過池恢復（Fireboy 395/400、Watergirl 368/400），但 Watergirl 從樓梯跳毒液由 PPO 前的 19/19 降到 21/25，完整回合有 24 局死在毒液；升降梯 Watergirl 幫 Fireboy 16/20、從樓梯頂 7/20。完整回合 60 局死 42 局。
  - `ippo_run_20261212_204353_691174`（`--anchor-coef 2`）：過池、跳毒液、升降梯都保住，即上表最後一列。從樓梯頂的升降梯成功率（12/40）仍低於接手式示範那輪（12/20）。
  - 各項評估 JSON 存於訓練資料夾。每種設定只跑了一個訓練種子。
- V5＋折返示範：上一輪的 Fireboy 毒液死亡幾乎都是跳過後在左岸來回跳動，再掉回毒液，而保留舊行為的 KL 也把這個習慣一起保留。折返示範 [demonstrations/goo_turn_back.json](demonstrations/goo_turn_back.json) 與起點 [demonstrations/goo_turn_back_starts.json](demonstrations/goo_turn_back_starts.json)（seed 2026，80 局，最多 800 步，475 次折返全部成功）。訓練 `ippo_run_20261213_004110_728794`（seed 2026，`--init-weights-from ippo_run_20261212_204353_691174` 最終權重，`--preserve-init --anchor-coef 2 --goo-demos demonstrations/goo_takeover_braking.json demonstrations/goo_turn_back.json --explore-archive demonstrations/lift_practice_starts.json demonstrations/goo_takeover_braking_starts.json demonstrations/goo_turn_back_starts.json --explore-start-prob 0.5`）。前 60 局中 Watergirl 過池後走回岩漿池而死由 3 局變 11 局，兩個模型各加測 120 局後都是 21/180，不是流失。剩下的主要死因：Watergirl 從右側跳毒液失敗 37 局、兩人過池後走回自己的危險池 37 局、第一次過池失敗 20 局。完整回合評估的 seed 為 1000、2000、4000、5000、6000、7000，各 30 局，JSON 存於各訓練資料夾。只跑了一個訓練種子。
- 推桿 22／平台 30 示範：[demonstrations/pusher_fireboy_operator.json](demonstrations/pusher_fireboy_operator.json)（`pusher_demo_20261212_030529_464616`，seed 2026，起點取自 `go_explore_20261211_233409_695934`，共 705 步，重播兩次結果相同）。Fireboy 在推桿 22 中央站穩到平台 30 降下，Watergirl 跳上平台，Fireboy 離開推桿讓平台把 Watergirl 送上 384 層（y≈350），Watergirl 再壓下推桿 20，這是推桿 20 第一次被觸發。前兩次搜尋失敗：Watergirl 站在平台正下方時平台降到 y≈440 就停住並壓住她；archive 狀態重播後 Fireboy 仍在滑動、會滑離推桿 22。
- 從推桿示範結尾的 Go-Explore：`go_explore_20261212_031349_755804`（`--root-demo demonstrations/pusher_fireboy_operator.json --start-max-y 400`，60 分鐘、170 輪、4,322 個 cell，沒有通關）。箱子 32 第一次被推動（x cell 從 22 推到 6），推桿 20 的 cell 共 267 個。Watergirl 最高站上左上方頂層（y≈188，x 0–256），也走遍 224–320 各層，但還沒到右上方的門（x 1136）；Fireboy 一直留在下方（最高 y≈444），所以沒有選出 y ≤ 400 的起點。
- V5＋過池後折返示範：折返模型 180 局中，37 局是過池後又走回自己的危險池而死。示範 [demonstrations/pool_back.json](demonstrations/pool_back.json) 與起點 [demonstrations/pool_back_starts.json](demonstrations/pool_back_starts.json)（從 `ippo_run_20261213_004110_728794`，seed 2026，80 局，最多 800 步，1,795 次折返全部成功；在 x≈1054 一帶模型與規則來回交替，重複的折返較多）。訓練 `ippo_run_20261213_153044_825107`（同上列參數，`--goo-demos` 多加 `demonstrations/pool_back.json`）。開頭過池 400 局少 5～7 局，樓梯與升降梯沒有下降，判斷不是流失。
- 操作者爬升：重播推桿示範發現，升降梯之後推拉桿的人要再拉一次拉桿、站上降下的平台 33，才能跳上 480 層；兩種分工的機制相同，模型只會 Watergirl 推拉桿、Fireboy 坐平台。爬升示範 [demonstrations/climb_fireboy_operator.json](demonstrations/climb_fireboy_operator.json)（A 489、B 670、C 701 步）、[demonstrations/climb_watergirl_operator.json](demonstrations/climb_watergirl_operator.json)（A 485、B 666、C 697 步），起點 [demonstrations/climb_practice_starts.json](demonstrations/climb_practice_starts.json)（32 個全部通過）。`ippo_run_20261213_004110_728794` 的爬升評估為 0/80。只加起點的訓練 `ippo_run_20261213_185603_678069`（從上列權重，`--explore-archive` 加 `climb_practice_starts.json`）仍是 0/80。
- 後段路線：Go-Explore 依序從推桿完整示範結尾（`go_explore_20261213_165328_839202`，90 分鐘、2,817 個 cell）、兩人都在 252 層（`go_explore_20261213_182953_820753`，90 分鐘、3,820 個 cell，root [demonstrations/top_level_both.json](demonstrations/top_level_both.json)）、兩人都在左上方平台（`go_explore_20261213_205451_620970`，60 分鐘、1,471 個 cell，root [demonstrations/box_climb_wf.json](demonstrations/box_climb_wf.json)）、Watergirl 在門口那層（`go_explore_20261213_220415_456888`，60 分鐘、2,387 個 cell，root [demonstrations/door_floor_watergirl.json](demonstrations/door_floor_watergirl.json)）、Fireboy 在左上方平台且 Watergirl 在上層（`go_explore_20261213_230454_817967`，60 分鐘、2,487 個 cell，root [demonstrations/door_floor_both.json](demonstrations/door_floor_both.json)）出發，都沒有通關。252 層（x 640–896，頂端 y 288）在門口那層地板正下方，是一條隧道。往上的路是把箱子 32 推到左邊（停在 x≈222，384 層），站上箱子跳上左上方平台（頂端 y 224），再往右越過凸台走上門口那層（站立 y≈160）。兩人在短的隨機搜尋中都能從箱子跳上平台；Watergirl 走到自己的門（x 1170），Fireboy 一直沒越過平台右邊的凸台（最遠 x≈190）。
- V5＋升降梯後路線示範：訓練 `ippo_run_20261213_230001_495817`（從 `ippo_run_20261213_153044_825107` 最終權重，`--goo-demos` 加 `demonstrations/route_after_lift.json`，`--explore-archive` 加 `climb_practice_starts.json` 與前三個後段 Go-Explore archive，其餘同上）。兩個角色各 2,796 個示範動作。對照的 `upper_evaluation.json` 也存於 `ippo_run_20261213_153044_825107`。毒液成績略降（Watergirl 113 → 101、Fireboy 毒液左側死亡 0 → 8），但過池、樓梯、升降梯都持平或上升，整體死亡 58 → 61，判斷在單一種子的誤差內，沒有另外修正。每種設定只跑了一個訓練種子。
- V5＋通關路線示範：訓練 `ippo_run_20261214_141450_260835`（從 `ippo_run_20261213_230001_495817` 最終權重，`--goo-demos` 加 `demonstrations/route_to_doors.json`，`--explore-archive` 加 `demonstrations/full_clear_starts.json`，其餘同上）。與起始權重相比：完整回合 180 局死亡 61 → 57、兩人都過池 165 → 162、跳過毒液 Fireboy 141 → 148／Watergirl 101 → 109；開頭過池 400 局 Fireboy 392 → 390、Watergirl 361 → 360；樓梯跳毒液 Fireboy 77 → 73、Watergirl 45 → 44；操作者爬升 4/80 → 10/80；升降梯 Watergirl 推拉桿 35/40（480 層起點）、23/40（192 層起點）。判斷沒有流失。後段起點（每個 2 局，`upper_evaluation_clear.json`，對照存於起始權重資料夾）：左上方平台起點站上門口那層 2/22 → 14/22，通關路線起點 15/50 → 26/50，但兩個模型都沒有通關。追蹤最接近門口的起點（Fireboy x 1041、Watergirl x 1125），兩人會走過自己的門、在門口那層來回，沒有停在門前。訓練時 298 個練習起點中只有 25 個在通關路線上，探索起點的局數又只有 32 局，靠近門口的練習幾乎沒有；出口獎勵也只在距離創新低時給分，站在門前沒有額外獎勵。只跑了一個訓練種子。
- V7 門口練習：訓練 `ippo_run_20261214_233813_817079`（從 `ippo_run_20261214_141450_260835` 最終權重，`--reward-condition shared_switch_exit_door_reward_v7`，`--explore-archive` 為 `lift_practice_starts.json`、Go-Explore archive 與 `full_clear_starts.json`，`--explore-start-prob 0.7`，32,768 步，seed 2026）。從通關路線起點出發（25 個起點各 4 局，`door_evaluation.json`）：**100 局中 4 局通關**，0 局死亡，50 局站上門口那層；上一版同樣起點 50 局中 0 局通關。4 局通關都從最靠近門口的第 23、24 號起點出發；第 20～22 號起點兩人能走到門口那層，但沒有停在門前。與起始權重相比：完整回合 180 局死亡 57 → 60、兩人都過池 162 → 162、跳過毒液 Fireboy 148 → 150／Watergirl 109 → 107；開頭過池 400 局 Fireboy 390 → 389、Watergirl 360 → 360；樓梯跳毒液 Fireboy 73 → 76、Watergirl 44 → 42；操作者爬升 10/80 → 10/80；升降梯 Watergirl 推拉桿 35/40 → 30/40（480 層起點）、23/40 → 21/40（192 層起點），Fireboy 推拉桿 0 → 1、5 → 1。升降梯合計 63/160 → 53/160，差異在 40 局抽樣誤差範圍內（z ≈ 1.2），判斷沒有明顯流失。從關卡起點一局最多 1,200 步，還不能完整通關。只跑了一個訓練種子。
- 其他關卡（overfitting 檢查）：森林神殿 48 關，每關 5 局，同一 V7 模型對照均勻亂按（`level_evaluation/v7_forest.json`、`level_evaluation/random_forest.json`）。兩者都是 240 局 0 通關。forest_01 以外的 47 關：與門口距離縮短的平均比例模型 0.174、亂按 0.247，模型只在 16 關較好；模型死亡 103 局、亂按 147 局，但模型多數未死亡的局是停在原地或來回走到 1,200 步，另有 77 局在 50 步內死亡（例如 forest_02、forest_14、forest_30 約 17 步就掉進液體），是照 forest_01 開頭的動作走。forest_01 本身模型 0 局死亡、距離縮短 0.605（亂按 0.341）。結論：模型只學會 forest_01 的路線，換關卡後表現不如亂按，屬於明顯的 overfitting；目前訓練只用 forest_01。
  - 2,000 步上限重測（2026-12-19，`level_evaluation/v7_2000_{train,validation}.json`）：上面是 1,200 步上限的舊評估，後來的模型與亂按都改用 2,000 步，所以用同樣條件補測同一個 V7 模型（forest01 觀測，訓練關卡每關 3 局、validation 每關 5 局，seed 13026），對照 `random_2000_*.json`：

    | | 訓練關卡通關 | 死亡率 | 路徑進度 | 寶石／局 | validation 通關 | 死亡率 | 路徑進度 | 寶石／局 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | 亂按 | 0/108 | 0.72 | 0.222 | 1.71 | 0/30 | 0.33 | 0.286 | 0.87 |
    | V7（forest_01 訓練） | 0/108 | 0.50 | 0.139 | 1.11 | 0/30 | 0.33 | 0.215 | 0.53 |

    步數放寬後結論不變：V7 在其他關卡比亂按差。forest_01 本身 3 局都沒通關，跑滿 2,000 步，兩人最近停在離門約 85～104 格（起點 168 格）；其他 35 關的 105 局中 37 局在 50 步內死亡（亂按 18 局），51 局停在原地或來回走到時間上限（亂按 30 局）。
- 多關卡訓練（V8＋ego 觀測）：`ippo_run_20261215_184032_594764`（seed 2026）與 `ippo_run_20261215_184032_633592`（seed 2027），從零開始、`--levels train`、每局最多 2,000 步。原定 327,680 步，因時間限制分別停在 312,320 與 299,520 步（各約 355 局，平均每關不到 10 局）。評估用最後的 checkpoint，訓練關卡每關 3 局、保留關卡每關 5 局，對照均勻亂按（`level_evaluation/random_2000_*.json`、`level_evaluation/v8_seed2026_*.json`、`level_evaluation/v8_seed2027_*.json`）。「路徑進度」是兩人到自己門口的走路距離縮短比例的平均。

  | | 訓練 36 關：路徑進度 | 訓練：死亡局數 | 保留 12 關：路徑進度 | 保留：死亡局數 |
  |---|---|---|---|---|
  | 亂按 | 0.222 | 78/108 | 0.303 | 25/60 |
  | seed 2026 | 0.307（25 關較好） | 53/108 | 0.280（6 關較好） | 25/60 |
  | seed 2027 | 0.291（23 關較好） | 60/108 | 0.258（7 關較好） | 25/60 |

  seed 2027 在 forest_12 **3 局全部通關**（692、822、960 步），是 forest_01 以外第一次通關；seed 2026 在同一關路徑進度 0.83。訓練關卡中 forest_07、08、20、26、27_1 進步最多，但 forest_16 兩個模型都不如亂按（0.18／0.56 對 0.96），forest_01 也只有 0.05／0.08（亂按 0.11）。保留關卡兩個模型和亂按差不多，多數關卡幾乎相同；較差主要來自 forest_05 與 forest_bonus_2（亂按 0.90）。結論：在訓練關卡上學到了往門口走和避開液體，但還沒有推廣到沒看過的關卡；每關的練習量太少，需要更多步數。每種設定兩個種子。
- 多關卡平行訓練＋加權抽關（seed 2028）：`ippo_levels_run_20261216_195654_620794`，`train_levels.py --levels train --envs 6 --total-steps 1000000 --entropy-coef 0.02 --weight-levels --init-weights-from` 上列 seed 2026 的 312,320 步 checkpoint，所以累計約 131 萬步，比上列兩個種子多了約 4 倍練習。4 小時 4 分、每秒約 68 步、1,224 局、瀏覽器錯誤 0。訓練中 21 局通關（forest_12、forest_06_1 各 8 局，forest_07 3 局，forest_26 2 局）；這些關卡的權重降到 0.25～0.37，forest_15、10、bonus_1、14、14_1、24 等走不動的關卡約 1.16～1.20，每關 9～66 局。兩個角色的 entropy 整段維持在 1.19～1.51（六個動作的上限 1.79），沒有塌掉。評估同上（`level_evaluation/v8_seed2028_weighted_*.json`），只列訓練關卡與 validation：

  | | 訓練 36 關：路徑進度 | 訓練：死亡局數 | validation 6 關：路徑進度 | validation：死亡局數 |
  |---|---|---|---|---|
  | 亂按 | 0.222 | 78/108 | 0.286 | 10/30 |
  | seed 2026 | 0.307（25 關較好） | 53/108 | 0.276（3 關較好） | 10/30 |
  | seed 2027 | 0.291（23 關較好） | 60/108 | 0.262（4 關較好） | 10/30 |
  | seed 2028 加權＋entropy 0.02 | **0.406**（31 關較好） | 52/108 | **0.318**（5 關較好） | **2/30** |

  訓練關卡明顯進步：forest_30（0.67，亂按 0.09）、forest_03_1（0.68）、forest_12_1（0.82）、forest_27（0.92）、forest_26 與 forest_06_1（1.00）。forest_12 與 forest_26 路徑進度 1.00，但評估 0 局通關（兩人都要同時站在門前），seed 2027 先前在 forest_12 通關 3/3。仍不如亂按的有 forest_16（0.66 對 0.96）與 forest_04_1（0.25 對 0.46）。validation 的路徑進度只比亂按多 0.03，逐關差距在 −0.06～+0.11 之間，forest_05 仍較差（0.19 對 0.25）；主要差別是死亡從 10 局降到 2 局。結論：更多練習＋加權抽關讓訓練關卡大幅進步，對沒看過的關卡只有小幅改善，主要是比較不會死。因為 seed 2028 從 seed 2026 的權重接著練、步數也多很多，進步不能只歸功於加權和 entropy；只跑了一個種子。test 6 關也已評估並存檔，但依上面的規則不在這裡比較。
- validation 卡關診斷（seed 2028 checkpoint，`diagnose_levels.py`，抽樣、每關 5 局）：validation 幾乎不會死，但兩人很早就停在最接近門口的位置，之後 65%～99% 的步數都在附近約 20 格內來回。卡住的原因各關不同：forest_13／13_1 卡在 (22,28)，旁邊是由推桿控制的直立平台，走路距離模型不考慮機關，所以認為路線是通的；forest_05、forest_21 最接近門口的格子不在模型路線上（連不到門口，改用一般距離），距離獎勵本身會誤導；forest_25／25_1 停在平台邊緣 (7,31)，原因不明。改用最高機率動作（argmax）時，最接近門口之後只再走 1～3 格，幾乎不動，所以評估維持抽樣。訓練關卡中 forest_15、24、22 也停在平台附近，forest_23、10、14 則每局都死。
- V9 新奇度獎勵對照實驗（seed 2029）：依上面的診斷，先試不靠關卡知識的單局新奇度獎勵。V9（`ippo_levels_run_20261217_094306_861360`）與 V8 對照組（`ippo_levels_run_20261217_094346_816328`）都從 seed 2028 的最終權重開始，`train_levels.py --levels train --envs 4 --total-steps 400000 --entropy-coef 0.02 --weight-levels --seed 2029`，兩個同時跑，唯一差別是獎勵。各約 6.5 小時、瀏覽器錯誤 0；前段電腦在「最佳能源效率」電源模式下每個訓練每秒只有約 10 步，改成「最佳效能」後約 42 步。訓練中 V9 通關 1 局（forest_03_1），V8 通關 4 局（forest_06_1 3 局、forest_07 1 局）。評估為訓練關卡每關 2 局、validation 每關 10 局（`level_evaluation/v{8,9}_seed2029_*.json`）；亂按與 seed 2028 是先前的結果（訓練每關 3 局、validation 每關 5 局）：

  | | 訓練 36 關：路徑進度 | 訓練：死亡局數 | validation 6 關：路徑進度 | validation：死亡局數 |
  |---|---|---|---|---|
  | 亂按 | 0.222 | 78/108 | 0.286 | 10/30 |
  | seed 2028（起點） | 0.406（31 關較好） | 52/108 | 0.318（5 關較好） | 2/30 |
  | V8 對照，再 40 萬步 | 0.396（29 關較好） | 35/72 | 0.320（5 關較好） | 8/60 |
  | V9 新奇度，再 40 萬步 | 0.406（29 關較好） | 35/72 | 0.318（5 關較好） | 9/60 |

  V9 與 V8 幾乎相同，也都和起點 seed 2028 差不多：validation 逐關差距在 ±0.01 內（forest_13／13_1 都停在 0.55、forest_21 都是 0.12），訓練關卡有幾關互有高低（V9 forest_03_1 1.00 對 0.70、forest_30 0.48 對 0.17；V8 forest_07 1.00 對 0.58、forest_02 0.28 對 0.17），但每關只有 2 局，平均起來沒有差別。validation 的死亡主要在 forest_25（V8 7/10、V9 8/10）。結論：再加 40 萬步不論有沒有新奇度獎勵，validation 都沒有進步；三個模型在 validation 停在同樣的位置，表示卡關的原因是關卡機制（推桿控制的平台、走路距離模型算錯的路線），單靠多走新格子的獎勵推不動。只跑了一個種子。
- V10 機關路線獎勵（seed 2029）：設定與上面的 V8 對照組完全相同，只把獎勵換成 V10（`ippo_levels_run_20261217_225118_080663`），單獨跑約 4.4 小時、平均每秒約 25 步、瀏覽器錯誤 0。訓練中通關 4 局（forest_07 2 局、forest_06_1、forest_03_1 各 1 局），和 V8 一樣多。評估同樣是訓練關卡每關 2 局、validation 每關 10 局（`level_evaluation/v10_seed2029_*.json`），沒有關卡逾時：

  | | 訓練 36 關：路徑進度 | 訓練：死亡局數 | validation 6 關：路徑進度 | validation：死亡局數 |
  |---|---|---|---|---|
  | V8 對照，再 40 萬步 | 0.396（29 關較好） | 35/72 | 0.320（5 關較好） | 8/60 |
  | V10 機關路線，再 40 萬步 | 0.351（28 關較好） | 39/72 | 0.315（5 關較好） | 0/60 |

  validation 的路徑進度沒有進步，逐關仍在 ±0.05 內（forest_13／13_1 0.55、forest_21 0.12）。唯一明顯的差別是 V10 在 validation 一局都沒死（V8 在 forest_25 死 7/10），但 60 局全部跑滿 2000 步，比較像變得保守，而不是更會走。訓練關卡平均下降 0.045，主要來自少數幾關：forest_26（1.00 → 0.10，兩局都死）、forest_07（1.00 → 0.54）、forest_08（0.88 → 0.39）、forest_30（0.17 → 0.03）；也有幾關上升，例如 forest_06（0.06 → 0.33）、forest_03（0.25 → 0.46）。要注意路徑進度是用舊的 `LevelGrid` 算的：像 forest_08 這種 V10 認為要先去拉下方拉桿的關卡，照新路線走反而會讓舊指標下降，所以訓練關卡的下降有一部分可能是指標和獎勵不一致，不全是退步。每關只有 2 局、只跑一個種子。結論：把走路距離改成考慮機關，並沒有讓 validation 前進；至少 forest_13 上半部需要推箱子，這是路線模型沒有涵蓋的。
- 多關 BC＋RL（seed 2029，每局上限 1,200 步）：示範為 `demonstrations/levels` 的 3 局通關（forest_01 重播截到 1,200 步、forest_14、forest_04，每個角色共 2,276 步）。預訓練後動作準確率火人 0.16 → 0.87、水人 0.13 → 0.88。因為上限改了，另外用 1,200 步重跑一個沒有示範的 V8 對照組，兩者同時訓練，其餘設定和上面的 V8 對照組相同（`ippo_levels_run_20261218_120820_916737` 是 BC，`ippo_levels_run_20261218_120922_773840` 是對照組）。訓練中 BC 通關 3 局（forest_06_1 2 局、forest_26 1 局），對照組 5 局（forest_26 3 局、forest_07 2 局）。評估同樣是訓練關卡每關 2 局、validation 每關 10 局，上限都是 1,200 步（`level_evaluation/{bc,v8}_seed2029_1200_*.json`）：

  | 方法 | 訓練關卡路徑進度 | 訓練關卡通關／死亡 | validation 路徑進度 | validation 死亡 |
  |---|---:|---:|---:|---:|
  | V8 對照組，1,200 步 | 0.408 | 3／33（共 72 局） | 0.313 | 8/60 |
  | BC＋RL，1,200 步 | 0.407 | 3／33（共 72 局） | 0.307 | 16/60 |

  兩者平均幾乎一樣，validation 都沒有通關。有示範的關卡裡，forest_04 0.34 → 0.60、forest_01 0.12 → 0.34 變好，但 forest_14 反而 0.18 → 0.07，兩局都死。validation 中，只有 forest_21（風＋滑輪）0.12 → 0.21 變好；吊掛平台的 forest_25／25_1 死亡從 5、3 局增加到 9、7 局，因為示範沒有吊掛平台。BC 模型在 forest_12（吊掛平台）兩局都通關，對照組沒有通關。每關只有 2 局、只跑一個種子。結論：3 局示範不足以改變 validation；示範需要涵蓋吊掛平台，也要更多局數。
- 四種模型、合作指標與交換隊友（2026-12-19，`level_evaluation/models_1200/火人模型_水人模型_{train,validation}.json`）：每局最多 1,200 步，訓練關卡每關 2 局、validation 每關 10 局，seed 13026，只看 train 與 validation。Random 是均勻亂按；BC only 是隨機初始化加 1,000 個 minibatch 模仿 forest_01／04／14 三份示範（`bc_only.py`，`ippo_levels_run_20261219_005314_755492`，準確率火人 0.06 → 0.86、水人 0.10 → 0.87）；IPPO only 與 BC＋IPPO 是上面的 V8 對照組與 BC＋RL。後兩者都從 seed 2028 的權重出發，BC＋IPPO 另外做了模仿預訓練，所以不是嚴格的消融比較。

  | 模型 | 訓練通關 | 通關步數 | V8 回報 | 寶石率 | 死亡率 | 路徑進度 | validation 通關 | V8 回報 | 寶石率 | 死亡率 | 路徑進度 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Random | 0/72 | – | −0.60 | 0.13 | 0.67 | 0.198 | 0/60 | 0.67 | 0.13 | 0.33 | 0.280 |
  | BC only | 0/72 | – | −0.43 | 0.11 | 0.53 | 0.138 | 0/60 | −0.16 | 0.07 | 0.33 | 0.165 |
  | IPPO only | 5/72 | 614 | 6.71 | 0.26 | 0.44 | 0.410 | 0/60 | 1.76 | 0.13 | 0.13 | 0.316 |
  | BC＋IPPO | 2/72 | 543 | 5.69 | 0.27 | 0.49 | 0.408 | 0/60 | 1.64 | 0.14 | 0.27 | 0.295 |

  IPPO only 的訓練通關 5/72 與上表同一模型的 3/72 不同，是同設定再評估一次的隨機差異，兩次的差距說明這種局數下通關數不能用來排名。BC only 在 validation 的路徑進度和寶石率都低於亂按：三份示範只讓它記住那三關的動作。

  合作指標由 `cooperation.py` 從每一步的遊戲狀態計算，只涵蓋拉桿／推桿 → 平台（滑輪、風扇、吊掛平台、箱子不算）。下表是 validation（6 關都有這類機關，50 局）：

  | 模型 | 有協助的局 | 協助次數 | 協助成功率（協助／有人操作的啟動） | 每局操作啟動 | 隊友等待步數 | 過早放開 | 雙人到門口 | 火人操作比例 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | Random | 6 | 6 | 0.12 | 1.04 | 2 | 0 | 0/60 | 0.42 |
  | BC only | 1 | 1 | 0.02 | 1.12 | 55 | 0 | 0/60 | 0.02 |
  | IPPO only | 8 | 8 | 0.32 | 0.50 | 1.9 | 0 | 0/60 | 0.88 |
  | BC＋IPPO | 7 | 7 | 0.05 | 2.74 | 23.7 | 0 | 0/60 | 0.05 |

  訓練關卡（54 局有這類機關）兩者都只有 2 局有協助；兩人都到門口 IPPO only 10/72、BC＋IPPO 7/72，抵達時間平均相差 213、216 步，沒有協調。BC＋IPPO 把操作者從火人換成水人（forest_04 示範裡是水人按按鈕），也更常碰機關、會等隊友，但多數啟動沒有接上隊友的動作。兩個模型都沒有過早放開或因此害死隊友的情況。

  交換隊友（列是火人的模型，欄是水人的模型；格內為 訓練／validation 路徑進度）：

  | 火人＼水人 | BC only | IPPO only | BC＋IPPO |
  |---|---:|---:|---:|
  | BC only | 0.138／0.165 | 0.307／0.173 | 0.298／0.168 |
  | IPPO only | 0.242／0.284 | 0.410／0.316 | 0.404／0.325 |
  | BC＋IPPO | 0.239／0.285 | 0.411／0.290 | 0.408／0.295 |

  IPPO only 與 BC＋IPPO 互換隊友幾乎不變，兩個角色大致各走各的路，沒有依賴對方特定的習慣；只要一方換成 BC only 就明顯下降。交換後 validation 都沒有通關，訓練關卡只有同模型或 IPPO／BC＋IPPO 互換時有 2～5 局。

  計數修正：最初的統計把反覆切換同一個開關算成多次啟動，訓練關卡 BC only 火人配 BC＋IPPO 水人在 forest_19 一局切換 69 次，被算成 64 次協助、64 次過早放開。`cooperation.py` 現在把關閉後 30 步內（`REOPEN_STEPS`）重新打開視為同一次啟動，並多記 `toggles`；上面這些結果是修正前跑的，所以協助一律用「有協助的局數」比較（各模型自身的協助本來就每局最多 1 次，不受影響），每局操作啟動數則含反覆切換，BC＋IPPO 的 2.74 可能偏高。

  學習速度（同樣從 seed 2028 權重再練 40 萬步，看訓練中的 `episodes.csv`）：BC＋IPPO 第一次通關在 58,292 步，IPPO only 在 233,984 步；最近 100 局平均路徑進度到 0.4 的時間 BC＋IPPO 351,931 步，IPPO only 沒有達到；30 萬步之後的平均進度 0.383 對 0.265。BC 主要讓訓練前期學得快，練完後的評估兩者差不多。
- ego2 子目標路點，以及 ego2＋BC（2026-12-19，`level_evaluation/models_1200/{ego2_ego2,ego2bc_ego2bc}_{train,validation}.json`）：兩者都從 seed 2028 權重再練 40 萬步，其他設定、局數與評估方式和上面的 IPPO only 相同；ego2＋BC 另外用 `demonstrations/levels_ego2` 預訓練（準確率火人 0.13 → 0.90、水人 0.18 → 0.86）。`ippo_levels_run_20261219_123913_294669`（ego2）、`ippo_levels_run_20261219_123928_017447`（ego2＋BC）。

  | 模型 | 訓練通關 | 訓練死亡率 | 訓練路徑進度 | validation 通關 | validation V8 回報 | validation 寶石率 | validation 死亡率 | validation 路徑進度 | validation 有協助的局 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Random | 0/72 | 0.67 | 0.198 | 0/60 | 0.67 | 0.13 | 0.33 | 0.280 | 6/50 |
  | IPPO only | 5/72 | 0.44 | 0.410 | 0/60 | 1.76 | 0.13 | 0.13 | 0.316 | 8/50 |
  | BC＋IPPO | 2/72 | 0.49 | 0.408 | 0/60 | 1.64 | 0.14 | 0.27 | 0.295 | 7/50 |
  | ego2 | 0/72 | 0.56 | 0.386 | 0/60 | 1.91 | 0.13 | 0.00 | 0.312 | 2/50 |
  | ego2＋BC | 3/72 | 0.51 | 0.409 | 0/60 | 1.32 | 0.18 | 0.33 | 0.309 | 10/50 |

  路點沒有讓平均路徑進度變好，四個模型的 validation 進度都在 0.295～0.316，只比亂按的 0.280 略高，也都沒有通關。ego2＋BC 在訓練過程中通關最多（11 次，IPPO only 5、BC＋IPPO 3、ego2 1），但驗證時沒有反映出來。每個模型只有一個種子，差距不足以排名；依事先定好的規則（validation 路徑進度，再看死亡率）選 IPPO only 繼續長時間訓練。
- 門口課程兩版與沒有課程的對照組（2026-12-20，`level_evaluation/models_1200/{curriculum_curriculum,curriculum2_curriculum2,plain_plain}_{train,validation}.json`）：兩者都從上面的 IPPO only 最終 checkpoint 再練 100 萬步，seed 2030、每局 1,200 步、熵係數 0.02、`--weight-levels`，第一版課程和對照組的差別只有加了 `--near-door-prob 0.5`（起始 8 格、過關 +4、失敗 −1）。`ippo_levels_run_20261219_220425_139364`（第一版課程）、`ippo_levels_run_20261220_024157_641975`（對照）。

  | 模型 | 訓練通關 | 訓練死亡率 | 訓練路徑進度 | validation 通關 | validation V8 回報 | validation 寶石率 | validation 死亡率 | validation 路徑進度 | validation 有協助的局 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | IPPO only（起點） | 5/72 | 0.44 | 0.410 | 0/60 | 1.76 | 0.13 | 0.13 | 0.316 | 8/50 |
  | 再練 100 萬步，第一版課程 | 6/72 | 0.51 | 0.389 | 0/60 | 1.95 | 0.12 | 0.07 | 0.309 | 5/50 |
  | 再練 100 萬步，沒有課程 | 0/72 | 0.44 | 0.417 | 0/60 | 1.46 | 0.14 | 0.23 | 0.311 | 4/50 |
  | 再練 100 萬步，改良版課程 | 10/72 | 0.43 | 0.423 | 0/60 | 2.44 | 0.15 | 0.00 | 0.324 | 9/50 |

  單純加長訓練沒有幫助：對照組的訓練關卡通關從 5 局變 0 局，validation 路徑進度也沒有變好。課程組在訓練關卡的通關比對照組多（分布在 forest_06_1、07、12、26），但和起點差不多，validation 仍是 0 通關。訓練中從原始起點出發的局，課程組通關 38／1,539，對照組 27／1,677。每組只有一個種子，同一關的兩局也不獨立，所以課程的好處還不能下定論。

  改良版課程（`ippo_levels_run_20261220_070526_734570`，`curriculum2_curriculum2_*.json`）從同一個 checkpoint、同樣 seed 與步數開始，改用 `--near-door-step 2 --near-door-back 2 --near-door-mix 0.5 --rollout 512 --lr-final-fraction 0.1 --entropy-final 0.003`。上表的每一項都是三組裡最好或並列，訓練通關分布在 forest_03_1、06_1、07、12、26；但 validation 仍是 0 通關，路徑進度也只多約 0.01。訓練中從原始起點出發的局通關 50／1,363。改良版一次改了多項設定，分不出是哪一項的效果，同樣只有一個種子。
- 換抽樣種子、動作隨機性與訓練中途版本（2026-12-20，同樣 1,200 步、訓練 36 關各 2 局、validation 6 關各 10 局；`level_evaluation/models_1200/` 中檔名帶 `seed7`、`temp05`、`temp0`、`491k`、`399k` 的檔案，其餘評估的種子是 13026）：

  | 模型 | 訓練通關 | 訓練死亡率 | 訓練路徑進度 | validation 通關 | validation V8 回報 | validation 死亡率 | validation 路徑進度 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | IPPO only（起點），種子 7 | 4/72 | 0.50 | 0.395 | 0/60 | 1.61 | 0.23 | 0.311 |
  | 改良版課程，種子 7 | 10/72 | 0.42 | 0.433 | 0/60 | 2.45 | 0.00 | 0.323 |
  | 改良版課程，`--temperature 0.5` | 7/72 | 0.40 | 0.391 | 0/60 | 2.35 | 0.00 | 0.307 |
  | 改良版課程，`--temperature 0` | 0/72 | 0.31 | 0.256 | 0/60 | 1.81 | 0.00 | 0.258 |
  | 改良版課程，訓練到約 49 萬步 | 8/72 | 0.50 | 0.412 | 0/60 | 2.29 | 0.00 | 0.320 |
  | 第一版課程，訓練到約 40 萬步 | 7/72 | 0.44 | 0.420 | 0/60 | 1.68 | 0.15 | 0.312 |

  兩個評估種子合計，改良版課程在訓練關卡通關 20/144，起點 9/144，所以訓練關卡的進步不太像評估時的運氣；但仍然只訓練過一次。降低動作隨機性反而變差，完全不隨機時一局都沒過。
- 鏡像關卡與隨機起點（2026-12-20，`mirror_mirror_{train,validation}.json` 與 `mirror_mirror_seed7_*.json`）：從改良版課程的最終 checkpoint 再練 200 萬步，seed 2031，`--near-door-prob 0.3 --near-door-start 12 --near-door-step 2 --near-door-back 2 --near-door-mix 0.5 --scatter-prob 0.3 --mirror-prob 0.5 --rollout 512 --entropy-coef 0.01 --entropy-final 0.003 --lr-final-fraction 0.1 --weight-levels`（`ippo_levels_run_20261220_142816_442509`）。下表的訓練通關是兩個種子合計，其他欄是種子 13026／7。

  | 模型 | 訓練通關 | 訓練死亡率 | 訓練路徑進度 | validation 通關 | validation V8 回報 | validation 死亡率 | validation 路徑進度 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | IPPO only（起點） | 9/144 | 0.44／0.50 | 0.410／0.395 | 0/120 | 1.76／1.61 | 0.13／0.23 | 0.316／0.311 |
  | 改良版課程 | 20/144 | 0.43／0.42 | 0.423／0.433 | 0/120 | 2.44／2.45 | 0.00／0.00 | 0.324／0.323 |
  | 再加鏡像與隨機起點 | 18/144 | 0.49／0.51 | 0.410／0.423 | 0/120 | 2.44／2.42 | 0.00／0.00 | 0.322／0.325 |

  鏡像與隨機起點沒有比改良版課程好，validation 仍是 0 通關，所以目前最好的版本仍是改良版課程。通關的關卡也相同（forest_03_1、06_1、07、12、26）。訓練中從門附近出發的局通關 794／1,316、隨機起點 139／1,334、原始起點 72／1,788（4.0%，改良版課程訓練時 3.7%）；隨機起點的通關率從前段約 5% 升到後段約 11%，但原始起點沒有跟著進步。這一輪沒有「同樣多練 200 萬步、不加鏡像與隨機起點」的對照組，也只有一個訓練種子。
- **多關卡最終評估（2026-12-21）**：先依訓練與 validation 結果選定改良版課程（`ippo_levels_run_20261220_070526_734570` 的最終 checkpoint），再評估 6 個 test 關卡。每關 10 局、上限 1,200 步，兩個 IPPO 模型各用評估種子 13026 和 7，隨機操作只用一個種子。test 結果不用來改選版本或調整設定。檔案是 `level_evaluation/models_1200/` 的 `*_test.json`。

  | 模型 | 訓練通關 | validation 通關 | test 通關 | 訓練路徑進度 | validation 路徑進度 | test 路徑進度 | test 死亡率 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | 隨機操作 | 0/72 | 0/60 | 0/60 | 0.198 | 0.280 | 0.289 | 0.50 |
  | IPPO only（起點） | 9/144 | 0/120 | 0/120 | 0.410／0.395 | 0.316／0.311 | 0.344／0.349 | 0.50／0.50 |
  | **改良版課程（最終版本）** | **20/144** | 0/120 | 0/120 | 0.423／0.433 | 0.324／0.323 | 0.336／0.327 | 0.50／0.50 |

  改良版課程讓訓練關卡的通關從 9/144 增加到 20/144，但沒看過的關卡一局都沒過。test 路徑進度比隨機操作多約 0.04，沒有比起點好，死亡率三者相同。也就是說，課程提升的是訓練關卡的表現，泛化仍未解決。每種方法只有一個訓練種子，test 也只有 6 關，小差距不足以排名。
- Windows 螢幕關閉後會進入新式待命（Modern Standby，事件記錄 Kernel-Power 506／507），訓練不會停，但兩組同時訓練時每組從約 36 步／秒掉到約 4 步／秒。長時間訓練前把插電時的「關閉螢幕」設成永不，只擋睡眠不夠。
- 評估時同時開 16 個 `evaluate_levels.py`（各自一個 Chrome）會讓大量關卡在載入頁面時逾時（`Page.goto`／`wait_for_function`），改成同時 6 個就沒有逾時。但 6 個評估同時開始時，V9 仍有 11 關在第一局前逾時，所以 `evaluate_levels.py` 現在遇到一局都沒跑完就出錯時，會重開瀏覽器再試，最多 3 次；之後的 V8 評估 0 關逾時。

### BC＋RL（V4）雙人過池結果

火人的 V3 模型沿用純 RL 的 4,096 步權重，接著以 10 局火人成功過池的示範（280 筆動作）做 BC，再跑 1,024 個 PPO 聯合步。V4 沿用這份 **BC＋RL** 權重，再以 10 局水人成功過池的示範（260 筆動作）做 BC，最後完成 1,024 個 PPO 聯合步和兩次成對更新。合計歷次訓練，V4 權重用過 **6,144 個 PPO 聯合步和 540 筆示範**。V4 checkpoint 的步數從這一輪重新起算，因此顯示 1,024 步。這輪在尚未結束的回合中記錄了一次雙人過池。

示範是訓練時提供的動作標籤，包含助跑、起跳和空中移動。下表來自 V4 最終權重在原版起點的抽樣評估，兩個模型各自依觀測選擇動作。兩種策略各用 20 組對應的評估種子 `13026–13045`。

| 方法 | 火人過藍色水池 | 水人過紅色岩漿池 | 同一回合兩人都過池 |
|---|---:|---:|---:|
| Random（無訓練） | 0/20 | 0/20 | 0/20 |
| **BC＋RL（V4）** | 19/20 | 17/20 | **16/20** |

這輪原始訓練輸出為 `ippo_run_20261126_033257_312960`，評估紀錄為 `ippo_evaluation_20261126_034723_248281`。重跑表格的評估可直接使用[共用的 V4 checkpoint](checkpoints/shared/v4_bc_rl_step1024_final.pt)。

## 檔案與輸出

| 檔案 | 用途 |
|---|---|
| `train_ippo.py` | 收集聯合步、更新模型、寫訓練紀錄和 checkpoint。[訓練入口](train_ippo.py) |
| `train_pools.py`、`pool_driver.js` | [分段 IPPO 訓練、續訓與匯出](train_pools.py)，使用[無頭瀏覽器固定步進](pool_driver.js)。 |
| `train_goo_rl.py` | [毒池分段 PPO 訓練、續訓與評估](train_goo_rl.py)，從原始出生點跑到兩人安全抵達毒池左岸。 |
| `train_lift_rl.py` | [機關、推箱與出口的分段 PPO](train_lift_rl.py)，負責訓練、接力及無視窗評估。 |
| `watch_win.py` | [觀看雙人完整通關](watch_win.py)，預設讀取共用通關檔。 |
| `experiments/pure_rl_*/` | 各里程碑的訓練與驗證紀錄。[高層存檔](experiments/pure_rl_lift_step62275/training_summary.json) · [通關存檔](experiments/pure_rl_forest01_step123994/training_summary.json) |
| `evaluate_pools.py` | [原始起點雙人過池評估](evaluate_pools.py)，加 `--options` 測分段策略，省略時測逐步模型。 |
| `evaluate_ippo.py` | 在同一套條件下執行 Random 和固定的 IPPO 模型。[評估入口](evaluate_ippo.py) |
| `ippo_core.py` | 兩套 actor、critic、optimizer、GAE 與 PPO 更新。[IPPO 核心](ippo_core.py) |
| `firewater_env.py`、`workflow_utils.py` | 用 Playwright 開啟 Chrome，控制起點、重置回合並把兩個動作送入環境。[環境](firewater_env.py) · [共用流程](workflow_utils.py) |
| `controlled_driver.js`、`firewater_state_reader.js` | 控制原版物理幀並讀取角色、物件和機關狀態。[固定步進](controlled_driver.js) · [狀態讀取](firewater_state_reader.js) |
| `features.py`、`parsed_level/level_map.json` | 編碼 108 維觀測，計算共享獎勵與過池事件。[觀測與獎勵](features.py) · [原版關卡地圖](parsed_level/level_map.json) |
| `ego_obs_v2/` | 看得到所有會動機關的 ego（354 維）和 ego3（468 維）觀測，含訓練、評估、接續舊 ego3 模型和 checkpoint 檢查入口。[說明](#ego_obs_v2-觀測與逐關檢查) |
| `map_check/` | 48 個森林關卡和網頁版的逐關比對，以及觀測的靜態和動態檢查。[總表](map_check/results/summary.md) · [說明](#ego_obs_v2-觀測與逐關檢查) |
| `level_evaluation/pushers/`、`level_variants/train_pushers/`、`level_variants/probe_pushers/` | 推桿房間合作實驗的關卡清單、評估工具（依房間類型整理、腳本解法參考、換成不動的隊友、修正操作者判定的追蹤器）和結果。[說明](#推桿房間合作實驗2026-12-25) |
| `ego_obs_v2/enabling.py`、`ego_obs_v2/train_enabling.py` | 啟用獎勵的對照訓練入口，仍是純 IPPO。[說明](#啟用獎勵ego_obs_v2train_enabling) |
| `pool_demonstrations.py` | 收集原始起點的成功過池示範，訓練指定角色的 actor。[過池示範](pool_demonstrations.py) |
| `plot_training.py` | 讀取訓練 CSV 並輸出曲線。[繪圖](plot_training.py) |
| `verify_env.py`、`environment_validation_summary.json` | 環境驗收入口與已保存的固定步進驗收摘要。[驗收入口](verify_env.py) · [驗收摘要](environment_validation_summary.json) |
| `observation_spec.json` | 記錄觀測欄位和順序。[觀測規格](observation_spec.json) |
| `requirements.txt`、`requirements_ippo.txt` | 分別列出瀏覽器環境依賴及訓練、繪圖依賴。[環境依賴](requirements.txt) · [訓練依賴](requirements_ippo.txt) |
| `README_IPPO.md` | 參數、環境驗收、checkpoint 與實驗細節。[技術說明](README_IPPO.md) |
| `.gitignore`、`.gitattributes` | 排除本機輸出並保留用於 checkpoint 指紋比對的檔案位元組。[忽略清單](.gitignore) · [Git 屬性](.gitattributes) |

每次執行 `train_ippo.py` 會在目前目錄建立 `ippo_run_日期時間`。`effective_config.json` 保存實際設定，`training_summary.json` 保存步數、更新數、事件數與最新 checkpoint 路徑。`episodes.csv` 每列是一個已結束回合，`updates.csv` 每列是一個角色在某次 PPO 更新的指標。若訓練在回合中間停止，摘要的 `episode_in_progress` 會保留當時的紀錄。

`training_curves.png` 包含回合和模型更新指標，`optimizer_diagnostics.png` 可查看 KL、梯度和參數變化。評估會另建 `ippo_evaluation_日期時間`，輸出 `evaluation_summary.json`、`episodes.csv` 和 `comparison.png`。若要看參數、固定步進驗收與詳細訓練紀錄，見 [IPPO 技術說明](README_IPPO.md)。
