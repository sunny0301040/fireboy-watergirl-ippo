# Fireboy & Watergirl IPPO

本專案在原版瀏覽器遊戲的 `forest_01` 關卡訓練兩個獨立的 PPO 模型。火人、水人各自選擇動作，各自更新 actor、critic 和 Adam optimizer，並接收相同的團隊獎勵。最新 V4 模型從原始出生點出發，在 20 局抽樣評估中有 **16 局兩人都安全過池**。完整關卡的通關與機關合作另有評估流程。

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

3. 各自開分支，以 Pull Request 合併程式改動。共用程式、依賴、文件、觀測規格和 `parsed_level/level_map.json`。虛擬環境、快取和各輪輸出留在本機。要分享模型時，可將選定的 `.pt`、`effective_config.json`、摘要與圖表附在同一 Git commit 的 Release，並在說明寫下 seed、獎勵版本與累計步數。[GitHub Releases](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)

   ```powershell
   git switch main
   git pull --ff-only
   git switch -c experiment/pool-reward
   # 修改、檢查並提交後，推送分支以開啟 Pull Request
   git push -u origin experiment/pool-reward
   ```

## 直接開始訓練

在專案根目錄執行下列任一指令。兩者都以新模型和 V4 獎勵開始，跑 2,048 個聯合步。預設每 512 步更新兩個模型一次，這個短跑會有四次成對更新，可用來確認環境、更新與檔案輸出。

| 模式 | 操作 |
|---|---|
| 無視窗訓練 | 加 `--headless`，Chrome 會自動進入 `forest_01`。進度顯示在目前終端機。 |
| 有畫面訓練 | Chrome 開啟後手動進入 `forest_01`。兩個角色出現後回終端機按 Enter，程式就會接管遊戲。 |

```powershell
# 無視窗
& $python train_ippo.py --total-steps 2048 --headless --reward-condition shared_dual_pool_crossing_reward_v4

# 有畫面
& $python train_ippo.py --total-steps 2048 --reward-condition shared_dual_pool_crossing_reward_v4
```

訓練會在回合結束後自動 Retry。在終端機前景執行時，按一次 Ctrl+C，程式會完成當前安全的更新並存檔。第二次 Ctrl+C 會立即中止，此時請使用已完成的 checkpoint。

### Windows 背景訓練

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

### 從隊友的 checkpoint 開始

將隊友提供的 `.pt` 放在本機，並將下列變數改成實際路徑。每個範例用於不同目的。

```powershell
$checkpoint = '.\checkpoints\team_v4.pt'
```

| 選項 | 保存的訓練狀態 | `--total-steps` 的意義 |
|---|---|---|
| `--resume` | 恢復兩個模型、optimizer、亂數狀態與累計步數，從新遊戲回合繼續。沿用 checkpoint 的獎勵版本，保持相同的 `--max-steps` 和 `--action-repeat`。 | 包含既有步數的目標。例如從 1,024 步續訓到 4,096，會再跑 3,072 步。 |
| `--init-weights-from` | 複製兩個模型的權重，以初始狀態的 optimizer 開一個新實驗。可選擇新的獎勵版本，也可加入示範。 | 這個新實驗從第 0 步開始累積。 |

```powershell
# 從已完成 1,024 步的 V4 模型續訓
& $python train_ippo.py --total-steps 4096 --headless --resume $checkpoint

# 用隊友權重初始化新的 V4 實驗
& $python train_ippo.py --total-steps 2048 --headless --reward-condition shared_dual_pool_crossing_reward_v4 --init-weights-from $checkpoint
```

### 可選的過池示範與池前練習

- `--pool-demo-episodes 10` 在 PPO 開始前以 10 個成功示範為收集目標，再以行為模仿更新指定角色的 actor。示範動作、模仿更新和 PPO 步數各自記錄。預設角色是火人，加 `--pool-demo-role watergirl` 則改為水人。收集時從原始起點出發，另一個角色由其模型控制。示範使用 `--action-repeat 8`，回合上限至少 36 步。
- 下列指令適用於已有會過藍色水池的火人 checkpoint。先把 `$fireboyCheckpoint` 改成該檔案的實際路徑。水人模仿完成後輸出 `_demo_pretrained.pt`，接著跑 1,024 個 PPO 聯合步並輸出 `_final.pt`。

  ```powershell
  $fireboyCheckpoint = '.\checkpoints\team_fireboy_v3.pt'
  & $python train_ippo.py --total-steps 1024 --headless --init-weights-from $fireboyCheckpoint --reward-condition shared_dual_pool_crossing_reward_v4 --pool-demo-role watergirl --pool-demo-episodes 10
  ```

- `--pool-practice-steps 1536` 可在前段讓火人先到藍色水池附近，水人仍由原始位置開始。每個練習回合最多 48 步。達到累計步數門檻後，下一回合恢復正常起點。`training_summary.json` 的 `start_modes` 可分開讀取兩種起點的紀錄。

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

過池事件使用逐物理幀的位置和垂直速度確認起跳、飛越和落地。新訓練省略版本且未加入示範時，預設 V2。示範火人時預設 V3，示範水人時預設 V4。

## 看模型玩與評估

先在該輪 `training_summary.json` 找 `latest_checkpoint`。組員在其他電腦上請改用下載後的實際路徑。原始起點評估預設每局上限 1,200 步，Random 和 IPPO 使用相同條件。IPPO 預設選最高機率的動作，加 `--stochastic` 會依模型機率抽樣。

```powershell
# 有畫面觀看。進入 forest_01 後回終端機按 Enter，先播一局 Random，再播一局 IPPO。
& $python evaluate_ippo.py --checkpoint $checkpoint --episodes 1 --both-crossing-check

# 重現 V4 雙過池比較的評估設定
& $python evaluate_ippo.py --checkpoint $checkpoint --headless --episodes 20 --seed 13026 --stochastic --both-crossing-check

# 完整關卡評估
& $python evaluate_ippo.py --checkpoint $checkpoint --headless --episodes 20 --seed 13026 --stochastic
```

- `--both-crossing-check` 會在兩人都安全過池、原版回合結束或達 160 次模型決策時停止。看 `fireboy_water_crossing_rate`、`watergirl_lava_crossing_rate` 和 `both_pools_crossing_rate`。
- `--water-crossing-check` 只以火人的藍色水池為目標，同樣採 160 步上限。兩種過池檢查旗標擇一。
- 完整關卡評估會依原版回合結果統計通關率與機關啟動，成功完成時間只統計成功回合。若要從池前練習位置單獨測試，可加 `--start-near-water`。正式通關或過池比較沿用原始起點。
- Python、NumPy 和 PyTorch 有記錄 seed。原版遊戲的 JavaScript 隨機來源保有自身狀態。

### 最新實測

以火人 V3 checkpoint 初始化 V4 後，水人收集 10 個成功示範，共 260 筆動作，接著完成 1,024 個 PPO 聯合步和兩次成對更新。這 1,024 步落在一個尚未結束的訓練回合，已記錄一次雙過池。

下表來自 V4 最終權重在原版起點的抽樣評估。兩種策略各用 20 組對應的評估種子 `13026–13045`。

| 策略 | 火人過藍色水池 | 水人過紅色岩漿池 | 同一回合兩人都過池 |
|---|---:|---:|---:|
| Random | 0/20 | 0/20 | 0/20 |
| V4 IPPO | 19/20 | 17/20 | **16/20** |

這次評估的目標是雙過池。完整通關用完整回合的成功旗標統計，機關合作還要觀察角色是否透過操作幫助隊友。原始工作區的本機輸出名稱為 `ippo_run_20261126_033257_312960` 和 `ippo_evaluation_20261126_034723_248281`。要重跑表格中的同一個模型，請向執行者取得這輪的 `step_000001024_u00002_final.pt`，再把 `$checkpoint` 指向下載位置。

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
