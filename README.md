# Fireboy & Watergirl IPPO

本專案在原版瀏覽器遊戲的 `forest_01` 關卡訓練兩個獨立的 PPO 模型。火人、水人各自選擇動作，各自更新 actor、critic 和 Adam optimizer，並接收相同的團隊獎勵。專案以**純 RL**作為主實驗，檢驗兩個角色能否靠共享獎勵學會合作。目前 **V4 BC＋RL** 模型從原始出生點出發，在 20 局抽樣評估中有 **16 局兩人都安全過池**。

## 實驗方法與標記(BC: Behavior cloning模仿學習)

| 方法 | 訓練時用到的訊號 | 用途 |
|---|---|---|
| **純 RL（IPPO）** | 從隨機初始化的模型開始，讓角色在原版關卡自己選動作，再依共享獎勵和互動經驗做 PPO 更新。 | 主實驗，觀察只靠獎勵能學到哪些技能。 |
| **BC＋RL（行為模仿＋IPPO）** | 先用成功示範的動作標籤訓練指定角色的 actor，再用 PPO 讓兩個模型從遊戲互動中學習。 | 比較示範是否能幫助模型學會過池。評估時兩個模型依觀測自行選動作。 |
| **Random（無訓練）** | 每步隨機選動作。 | 評估基準。 |

發布訓練結果時，請標明方法、獎勵版本、訓練 seed、PPO 聯合步數、示範局數與動作筆數，以及初始化或續訓用的 checkpoint。使用做過 BC 的權重時，後續即使只跑 PPO，這份模型仍標為 **BC＋RL**。可用 `effective_config.json` 和 `training_summary.json` 核對當輪設定與示範紀錄，沿用隊友權重時也要查閱來源的紀錄。

要比較 BC 對 V4 的影響，兩組從同一份尚未做 BC 的權重出發，使用相同的 V4 獎勵、觀測、動作、原版出生點、回合步數上限和 PPO 聯合步數。用數個配對的訓練種子重跑，並用相同的評估種子、局數和選動作方式比較。兩組分別列出示範用量與任何先前的 PPO 步數。過池率用來衡量各角色的移動技能。要判定機關合作，可回看一個角色操作機關後，隊友是否實際利用機關通過障礙，並另列完整通關率。

## 組員安裝與共用

已在 Windows、Python 3.13.17、CPU 版 PyTorch 2.15 和 Google Chrome 上執行。請先安裝 Git、Python 和 Google Chrome，並確認可以連到原版遊戲網站。[原版森林冰火人](https://apps.ak-ioi.com/fireboy-and-watergirl/A/dist/gameIndex.html)

1. 接受 GitHub 私有儲存庫的協作者邀請，再用 PowerShell 下載專案。[GitHub 協作者設定](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)

   ```powershell
   git clone 'https://github.com/sunny0301040/fireboy-watergirl-ippo.git'
   Set-Location 'fireboy-watergirl-ippo'
   ```

2. 在有 `train_ippo.py` 的目錄建立自己的虛擬環境並安裝套件。已在專案目錄時可以直接執行。

   ```powershell
   python -m venv .venv
   $python = '.\.venv\Scripts\python.exe'
   & $python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   & $python -m pip install -r requirements_ippo.txt
   ```

   以下範例都使用 `$python`。每次開新的 PowerShell 可重新貼上 `$python = '.\.venv\Scripts\python.exe'`。

3. 各自開分支，以 Pull Request 合併改動。程式、依賴、文件、觀測規格、關卡地圖與選定的共用 checkpoint 隨 Git 交接。虛擬環境、快取和訓練時自動產生的輸出留在本機。[保存並分享最終 checkpoint](#保存並分享最終-checkpoint)

   ```powershell
   git switch main
   git pull --ff-only
   git switch -c experiment/pool-reward
   # 修改、檢查並提交後，推送分支以開啟 Pull Request
   git push -u origin experiment/pool-reward
   ```

## 純 RL（IPPO）從零訓練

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

取得包含模型檔的分支或提交後，在專案根目錄選擇 `checkpoints/shared/` 裡的 `.pt`。每份檔案同時包含火人與水人的模型。兩種接法用於不同的訓練目標。[查找 checkpoint](#查找-checkpoint)

| 選項 | 保存的訓練狀態 | `--total-steps` 的意義 |
|---|---|---|
| `--resume` | 恢復兩個模型、optimizer、Python 與 PyTorch 亂數狀態、累計步數和更新次數，從新遊戲回合繼續。保留原獎勵版本，`--max-steps` 和 `--action-repeat` 須與原輪相同。 | 累計目標，須大於存檔步數。從 1,024 步續訓到 4,096，會再跑 3,072 步。 |
| `--init-weights-from` | 用兩個模型的權重和 PPO 設定開新實驗，建立新的 optimizer 和步數計數。可改用另一版獎勵，也可加入示範。 | 這一輪從第 0 步開始累積。 |

### 沿用原設定續訓

以下從 V4 **BC＋RL** 的 1,024 步繼續到 4,096 步。`--resume` 會從 `.pt` 讀取 V4 獎勵，兩份模型的分類仍為 BC＋RL。共用表中的模型都使用每局 1,200 步、每次動作重複 8 幀。自訂 checkpoint 請以隊友提供的 `effective_config.json` 核對設定；若要維持原更新節奏，也沿用 `--rollout`。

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

訓練到達目標步數時會自動寫出 `*_final.pt`，終端機的 `Summary:` 會顯示當輪 `training_summary.json`。按一次 Ctrl+C 正常停下也會存 `*_final.pt`，此時摘要為 `stopped`，應記錄實際步數。若跑到錯誤或強制中斷，可從已寫好的存檔接續，分享時請註明它是中途存檔。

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
- `--levels train`（或 `heldout`、或關卡檔名清單）：[level_sets.json](level_sets.json) 把森林神殿分成訓練 36 關、保留 12 關（05、09、13、17、21、25、29、bonus_2，連同它們的 `_1` 變體），保留關卡完全不參與訓練，用來量測對沒看過的關卡的表現。每 `--level-switch-every` 局（預設 3）隨機換一關；換關會重新載入遊戲，約 5 秒。`--levels` 需要 `--observation ego` 與 `--headless`，獎勵預設 V8，不能和 forest_01 的練習起點或示範並用。`episodes.csv` 多了 `level` 欄。

```powershell
& $python train_ippo.py --headless --observation ego --levels train --total-steps 327680 --max-steps 2000
& $python evaluate_levels.py $checkpoint 5 level_evaluation\heldout.json heldout
```

### 其他關卡評估

- `level_capture.js`：在遊戲載入關卡後，從執行中的遊戲讀出寶石、門、機關、液體和地面多邊形，寫成與 `parsed_level/level_map.json` 相同格式的 `parsed_level/levels/<關卡名>.json`。forest_01 讀出的結果與原本的地圖檔一致。`workflow_utils.game_environment(level_file=...)` 會先讀取這個檔案，再把它交給環境。
- 觀測維度維持 108。機關欄位依類型對應（推桿、推桿、拉桿、平台、箱子、平台），依地圖順序填入；關卡沒有該類機關時填 0。寶石只取前 7 顆，不足時填 0。forest_01 的編碼與先前相同。
- `python evaluate_levels.py CHECKPOINT|random 5 OUT.json [關卡檔...]`：不指定關卡時，跑遊戲選單中森林神殿的全部 48 關。每關開新的瀏覽器，每局最多 2,000 步，seed 13026，記錄通關、死亡、步數、寶石，以及兩人與自己門口的最近距離。結果存在 [level_evaluation/](level_evaluation)。

## 動作、觀測與獎勵

每個聯合步會同時執行火人與水人各自選擇的動作。每個模型各有 108 維觀測，含角色位置、速度、存活狀態、隊友相對位置、出口、機關、寶石、地形和危險區距離，以及回合剩餘步數比例。預設每次動作最多執行 8 個物理幀，每幀 1/60 秒。普通一步約 0.133 秒模擬時間，原版回合提早結束時可少於 8 幀。[觀測欄位](observation_spec.json)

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

V1～V4 的共用最終 checkpoint 放在 `checkpoints/shared/`。下表是專案相對路徑，可直接用於 `--resume`、`--init-weights-from` 或 `evaluate_ippo.py --checkpoint`。表中的步數是該 `.pt` 記錄的步數。V3、V4 的 BC＋RL 另有較早階段的訓練，詳見下方實測紀錄。

| 獎勵版本 | 訓練方法 | `.pt` 相對路徑 |
|---|---|---|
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

要查自己剛跑完的本機訓練，將 `$run` 換成終端機顯示的輸出資料夾。這段會印出獎勵名稱與 checkpoint 的完整路徑，並設定評估用的 `$checkpoint`。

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

先將 `$checkpoint` 指向要評估的檔案。評估指令適用於純 RL 和 BC＋RL，報告沿用 checkpoint 的方法標記。原始起點評估預設每局上限 2,000 步（2026-12-15 之前的結果為 1,200 步），Random 和 IPPO 使用相同條件。IPPO 預設選最高機率的動作，加 `--stochastic` 會依模型機率抽樣。[查找 checkpoint](#查找-checkpoint)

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
- 多關卡訓練（V8＋ego 觀測）：`ippo_run_20261215_184032_594764`（seed 2026）與 `ippo_run_20261215_184032_633592`（seed 2027），從零開始、`--levels train`、每局最多 2,000 步。原定 327,680 步，因時間限制分別停在 312,320 與 299,520 步（各約 355 局，平均每關不到 10 局）。評估用最後的 checkpoint，訓練關卡每關 3 局、保留關卡每關 5 局，對照均勻亂按（`level_evaluation/random_2000_*.json`、`level_evaluation/v8_seed2026_*.json`、`level_evaluation/v8_seed2027_*.json`）。「路徑進度」是兩人到自己門口的走路距離縮短比例的平均。

  | | 訓練 36 關：路徑進度 | 訓練：死亡局數 | 保留 12 關：路徑進度 | 保留：死亡局數 |
  |---|---|---|---|---|
  | 亂按 | 0.222 | 78/108 | 0.303 | 25/60 |
  | seed 2026 | 0.307（25 關較好） | 53/108 | 0.280（6 關較好） | 25/60 |
  | seed 2027 | 0.291（23 關較好） | 60/108 | 0.258（7 關較好） | 25/60 |

  seed 2027 在 forest_12 **3 局全部通關**（692、822、960 步），是 forest_01 以外第一次通關；seed 2026 在同一關路徑進度 0.83。訓練關卡中 forest_07、08、20、26、27_1 進步最多，但 forest_16 兩個模型都不如亂按（0.18／0.56 對 0.96），forest_01 也只有 0.05／0.08（亂按 0.11）。保留關卡兩個模型和亂按差不多，多數關卡幾乎相同；較差主要來自 forest_05 與 forest_bonus_2（亂按 0.90）。結論：在訓練關卡上學到了往門口走和避開液體，但還沒有推廣到沒看過的關卡；每關的練習量太少，需要更多步數。每種設定兩個種子。
- 評估時同時開 16 個 `evaluate_levels.py`（各自一個 Chrome）會讓大量關卡在載入頁面時逾時（`Page.goto`／`wait_for_function`），改成同時 6 個就沒有逾時。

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
| `evaluate_ippo.py` | 在同一套條件下執行 Random 和固定的 IPPO 模型。[評估入口](evaluate_ippo.py) |
| `ippo_core.py` | 兩套 actor、critic、optimizer、GAE 與 PPO 更新。[IPPO 核心](ippo_core.py) |
| `firewater_env.py`、`workflow_utils.py` | 用 Playwright 開啟 Chrome，控制起點、重置回合並把兩個動作送入環境。[環境](firewater_env.py) · [共用流程](workflow_utils.py) |
| `controlled_driver.js`、`firewater_state_reader.js` | 控制原版物理幀並讀取角色、物件和機關狀態。[固定步進](controlled_driver.js) · [狀態讀取](firewater_state_reader.js) |
| `features.py`、`parsed_level/level_map.json` | 編碼 108 維觀測，計算共享獎勵與過池事件。[觀測與獎勵](features.py) · [原版關卡地圖](parsed_level/level_map.json) |
| `pool_demonstrations.py` | 收集原始起點的成功過池示範，訓練指定角色的 actor。[過池示範](pool_demonstrations.py) |
| `plot_training.py` | 讀取訓練 CSV 並輸出曲線。[繪圖](plot_training.py) |
| `verify_env.py`、`environment_validation_summary.json` | 環境驗收入口與已保存的固定步進驗收摘要。[驗收入口](verify_env.py) · [驗收摘要](environment_validation_summary.json) |
| `observation_spec.json` | 記錄觀測欄位和順序。[觀測規格](observation_spec.json) |
| `requirements.txt`、`requirements_ippo.txt` | 分別列出瀏覽器環境依賴及訓練、繪圖依賴。[環境依賴](requirements.txt) · [訓練依賴](requirements_ippo.txt) |
| `README_IPPO.md` | 參數、環境驗收、checkpoint 與實驗細節。[技術說明](README_IPPO.md) |
| `.gitignore`、`.gitattributes` | 排除本機輸出並保留用於 checkpoint 指紋比對的檔案位元組。[忽略清單](.gitignore) · [Git 屬性](.gitattributes) |

每次訓練會在目前目錄建立 `ippo_run_日期時間`。`effective_config.json` 保存實際設定，`training_summary.json` 保存步數、更新數、事件數與最新 checkpoint 路徑。`episodes.csv` 每列是一個已結束回合，`updates.csv` 每列是一個角色在某次 PPO 更新的指標。若訓練在回合中間停止，摘要的 `episode_in_progress` 會保留當時的紀錄。

`training_curves.png` 包含回合和模型更新指標，`optimizer_diagnostics.png` 可查看 KL、梯度和參數變化。評估會另建 `ippo_evaluation_日期時間`，輸出 `evaluation_summary.json`、`episodes.csv` 和 `comparison.png`。若要看參數、固定步進驗收與詳細訓練紀錄，見 [IPPO 技術說明](README_IPPO.md)。
