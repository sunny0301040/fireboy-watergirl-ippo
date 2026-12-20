# 森林神殿純 IPPO 訓練紀錄

**V8 · seed 2029 · 1,000,000 聯合步 · 2026-12-17 至 2026-12-18（台北）**

[最終模型](checkpoints/step_001000000_u01303_final.pt) 已完成預定訓練。用固定權重在 6 個驗證關卡各跑 5 局，全部在第 2,000 步超時，未觀察到通關。這是單一訓練種子的結果，無法據此判定模型已收斂。

## 固定權重驗證

| 關卡 | 局數 | 通關 | 死亡 | 超時 | 平均路徑進度 |
|---|---:|---:|---:|---:|---:|
| `forest_05` | 5 | 0 | 0 | 5 | 21.12% |
| `forest_13` | 5 | 0 | 0 | 5 | 54.74% |
| `forest_13_1` | 5 | 0 | 0 | 5 | 54.74% |
| `forest_21` | 5 | 0 | 0 | 5 | 10.77% |
| `forest_25` | 5 | 0 | 0 | 5 | 24.41% |
| `forest_25_1` | 5 | 0 | 0 | 5 | 24.54% |
| **合計** | **30** | **0** | **0** | **30** | **31.72%** |

路徑進度取兩名角色各自到出口的最短格數，計算相對於起點的縮短比例後平均。兩人最接近門口的時間可能不同。通關以遊戲回傳的成功訊號為準。

專案既有的隨機策略紀錄在相同 6 關的平均路徑進度為 28.58%，死亡 10/30 局，通關 0/30 局。本次模型的平均路徑進度高 3.14 個百分點，死亡局數較少，但仍未完成雙人進門。兩份紀錄的抽樣序列不保證相同。隨機結果取自專案 `level_evaluation/random_2000_heldout.json` 中的驗證關卡。

[逐局驗證資料](validation.json) 採專案 `evaluate_levels.py` 的抽樣策略和評估 seed 13026。本次沒有使用測試集評分或選模型。

## 訓練方法

- 從隨機權重開始，示範 0 局、0 筆，沒有載入既有 checkpoint。已用 seed 2029 重建模型，確認兩名角色的初始參數逐項吻合。兩人各有獨立的策略網路、價值網路和最佳化器。
- 依相對座標需求選用 V8 的 354 維 `ego` 觀測與 `generic_door_distance_reward_v8` 獎勵。舊版單關 BC＋IPPO 採 108 維觀測，因此本次與舊實驗的差異也包含觀測、關卡及獎勵，無法單獨估計 BC 的影響。
- 6 個環境合計 1,000,000 聯合步。每步最多 8 個物理幀，單局遇到通關、失敗或達 2,000 步便結束。訓練按步數停止，無通關率門檻。每 3 局依近期路徑進度加權抽關，權重下限 0.25，熵係數 0.02。
- 36 個訓練關卡均有完整回合，每關 6 至 60 局。全程 1,144 局、0 次通關、0 次環境錯誤，耗時 8 小時 23 分 18 秒。兩人各完成 1,303 次 PPO 更新。訓練時策略持續改變，這些局數與固定權重驗證分開統計。
- 32 局訓練紀錄的路徑進度為 100%，分布在 `forest_12`（11）、`forest_06_1`（8）、`forest_07`（8）和 `forest_26`（5）。這些回合都沒有觸發遊戲通關。
- 最終權重已重新載入並完成推論檢查。兩名角色的策略和價值參數均有更新。最終檔案 SHA-256 為 `f3f84cdf81bc46bb81e69007c13da78735f8db8dc6f8a7edf40478085fa2cf45`。

## 重現與檔案

在專案版本 `84eb898` 的根目錄執行以下指令。相同種子會固定初始權重，瀏覽器隨機性和平行環境完成順序仍可能改變結果。

```powershell
.\.venv\Scripts\python.exe -u train_levels.py --levels train --envs 6 --total-steps 1000000 --max-steps 2000 --rollout 128 --action-repeat 8 --level-switch-every 3 --weight-levels --weight-floor 0.25 --reward-condition generic_door_distance_reward_v8 --entropy-coef 0.02 --seed 2029 --checkpoint-every 10
```

若要重測這份模型，請將實驗資料夾放在專案根目錄，使用新檔名保存評估結果。

```powershell
.\.venv\Scripts\python.exe evaluate_levels.py ippo_levels_run_20261217_213957_902102/checkpoints/step_001000000_u01303_final.pt 5 ippo_levels_run_20261217_213957_902102/validation_repeat.json validation
```

[實際設定](config.json) · [訓練來源](provenance.json) · [訓練摘要](training_summary.json) · [每局紀錄](episodes.csv) · [更新紀錄](updates.csv) · [訓練曲線](training_curves.png) · [最佳化器診斷圖](optimizer_diagnostics.png)
