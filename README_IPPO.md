# Fireboy & Watergirl：雙獨立 PPO v1

你的 Windows Chrome 環境驗收已通過。這個資料夾包含相同的環境 1.0.1，以及新的 PyTorch IPPO 訓練、續訓、曲線與 Random 比較工具。使用原版瀏覽器遊戲與現有 forest_01 地圖。

## 2,048 步訓練短跑

解壓縮，在包含 train_ippo.py 的資料夾開啟 Terminal。先使用 CPU 版 PyTorch：

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements_ippo.txt
python train_ippo.py --total-steps 2048
```

Chrome 開啟後，進入同一個 forest_01。角色出現後回 Terminal 按 Enter，程式會等待開場完成，再自動操作、Reset、收集 rollout 與更新模型。

若要自動選關，可執行 `python train_ippo.py --total-steps 2048 --headless`。程式會在無視窗的 Chrome 透過原版遊戲選單進入 forest_01。

預設每 512 個 joint steps 更新一次。這次短跑通常會有 4 次 paired update，兩個 Agent 各更新 4 次。更新時遊戲會短暫停止，因為物理世界只在 env.step() 內前進。Terminal 會印出 Update、steps/s、entropy 與 checkpoint 路徑。

這一步的目標是確認**兩個模型有參數更新、能存檔與繪圖**。通關能力需要後續較長訓練與量化評估。若很早停止、最後不足兩筆 transition，該尾段不執行 PPO 更新，摘要會標示未訓練的步數。

完成後提供新資料夾內的 **training_summary.json**；若方便，再提供 training_curves.png。不必重跑機關擷取或原環境驗收。

## 這次已通過的環境項目

- 108 維 Observation 空間檢查。
- 停止 step 700 ms：最大漂移 0，物理與 Game.Time 都停止。
- 同一組動作使火人右移約 5.976 px、水人左移約 5.976 px。
- 每步 8 次物理更新，每次 dt=1/60 秒。
- 連續 5 個 40-step 回合及 Reset；全部以 truncated 結束。
- 報告測得約 19.01 joint steps/s，這是環境驗收速度，不含新加入的 PPO 更新成本。

五回合都沒有成功、死亡或寶石事件，這是短程驗收結果。正式比較使用較長且相同的回合上限。

## 模型與資料流

兩個 Agent 各有自己的 actor、critic、Adam optimizer、rollout buffer，沒有共享網路參數。每個 Agent 都使用環境提供的內部狀態特徵，依自己的角色視角排列，共 108 維。

Actor 與 critic 分別為兩層 128-unit Tanh MLP。Actor 輸出六個離散動作的 Categorical 分布。兩個模型先從同一時間點選動作，再執行一次：

```python
actions, log_probs, values = pair.act(obs)
next_obs, reward, terminated, truncated, info = env.step(actions)
```

相同的團隊 reward 各存進兩個 buffer，但 action、log probability、value 與 Observation 各自保存。收集結束後各自執行 PPO 更新；更新期間沒有額外 env.step()。

| 參數 | 預設 |
|---|---:|
| Learning rate | 0.0003 |
| Rollout length | 512 joint steps |
| Minibatch | 128 |
| PPO epochs | 4 |
| Gamma | 0.99 |
| GAE lambda | 0.95 |
| Clip range | 0.2 |
| Entropy coefficient | 0.01 |
| Value coefficient | 0.5 |
| Gradient norm limit | 0.5 |
| Target KL | 0.03；超過 1.5 倍時提早停止該 policy 更新 |
| Episode 上限 | 2,000 joint steps，約 267 秒物理時間（2026-12-15 之前為 1,200） |
| Action repeat | 8 |
| Device | CPU |

GAE 的 TD target 只在真正 terminated 時關閉 bootstrap。Truncated 使用 reset 前的最後 Observation 計算 next value；兩種 Episode 邊界都切斷 GAE 遞推，避免把下一回合的 advantage 傳回上一回合。

## Reward：起始路段進度

新訓練預設使用 `shared_progress_reward_v2`。每個角色從出生點 x≈96 到安全路段的 x=320，按當回合新達到的最遠向右距離逐步給分，每個角色上限 +3。往回走、原地跳或重複經過同一位置都不會增加進度獎勵。獎勵由兩個角色共享。

通關 +20、失敗 −2、每步 −0.001。新寶石與首次啟動開關各 +0.2，按 ID 去重。沒有事件並走滿 2,000 步的回報為 −2.0。

使用 `--reward-condition shared_task_reward_v1` 可重現原始基準。v1 在失敗時扣 20、每步扣 0.005，只對通關、寶石和開關給正獎勵。比較不同版本時，使用相同關卡及步數上限，觀察兩角色情況、寶石、開關與通關率。到達 x=320 衡量的是起始路段進展，合作任務另外評估。

使用 `--reward-condition shared_pool_crossing_reward_v3` 可在 v2 的共同獎勵上加一項安全過池獎勵。火人須依序從下層左岸出發、在水池上方飛過，並存活落在右岸，才給兩個角色共享的 +3。每局只給一次。判定使用逐物理幀的角色位置和垂直速度。上層路線、池中或池邊停滯以及終止步都不會觸發獎勵。六個動作照常使用。

```powershell
python train_ippo.py --total-steps 4096 --headless --reward-condition shared_pool_crossing_reward_v3
```

比較不同版本時可共同使用 `fireboy_water_crossed` 和安全過池率。有過池紀錄的回合仍需分別檢查水人進度與通關結果。

使用 `--reward-condition shared_dual_pool_crossing_reward_v4` 可加上水人的安全過池獎勵。她從下層左岸跳過紅色岩漿池並存活落在右岸時，兩個模型共享 +3，每局只發一次。V4 保留火人跨藍色水池的 +3。評估會分開記錄兩個池和同回合兩人都過池的結果。

## 池前練習

`--pool-practice-steps` 設定前段的練習步數。每局用 168 個原版物理幀的右移鍵送火人到池前 x≈792，水人留在原始起點，接著由兩個模型選擇動作。助跑幀、寶石和獎勵不計入訓練。練習局在安全落地、原版回合結束或累積 48 步時結束。達到設定步數後，下一局從原版起點開始。

```powershell
python train_ippo.py --total-steps 4096 --seed 2026 --headless --reward-condition shared_pool_crossing_reward_v3 --pool-practice-steps 1536
```

`training_summary.json` 的 `start_modes` 分別統計池前練習和原始起點。評估預設從原始起點開始。加 `--start-near-water` 可以單獨驗證池前起跳與落地，原版通關仍用完整關卡的評估結果。

## 從原版起點學習過池

`--pool-demo-episodes` 會在 PPO 前收集成功示範，再以行為模仿更新指定角色的 actor。預設示範火人從原版出生點走 21 步後右跳。可用 `--pool-demo-role watergirl` 示範水人走出上層、等待下落、助跑和右跳，火人由既有模型控制。示範幀和行為模仿更新另行記錄，`--total-steps` 為之後的 PPO 步數。評估時兩個模型各自選擇每個動作。

```powershell
python train_ippo.py --total-steps 1024 --seed 2026 --headless --reward-condition shared_pool_crossing_reward_v3 --init-weights-from "v3的checkpoint.pt" --pool-demo-episodes 10
```

```powershell
python train_ippo.py --total-steps 1024 --seed 2026 --headless --reward-condition shared_dual_pool_crossing_reward_v4 --init-weights-from "火人已會過池的checkpoint.pt" --pool-demo-role watergirl --pool-demo-episodes 10
```

`--init-weights-from` 以舊模型權重初始化一個新實驗，重新建立 PPO optimizer 並從第 0 步計算。示範完成後的存檔以 `_demo_pretrained.pt` 結尾，PPO 後的存檔以 `_final.pt` 結尾。

`evaluate_ippo.py --water-crossing-check` 可單獨驗證過池。從原版起點開始，成功落岸、遊戲結束或達到 160 個模型決策後停止，觀測仍沿用原本的回合上限。過池測試使用 `fireboy_water_crossing_rate`，通關率由完整回合評估。

`evaluate_ippo.py --both-crossing-check` 會等火人和水人都安全越過各自的池，或等遊戲結束、達到 160 步。看 `fireboy_water_crossing_rate`、`watergirl_lava_crossing_rate` 和 `both_pools_crossing_rate`。

## 輸出與判讀

輸出到新的 ippo_run_日期時間 資料夾：

| 檔案 | 用途 |
|---|---|
| config.json / effective_config.json | 指令、實際 PPO 設定、環境檔案 hash、套件版本 |
| episodes.csv | 各完整回合的 reward、成功、寶石、開關、火人安全過池、物理時間及兩角色各自的最遠向右距離 |
| updates.csv | 每次更新、每個 Agent 的 loss、entropy、KL、梯度與參數變動量 |
| training_curves.png | Return、success rate、寶石、policy/value loss、entropy |
| optimizer_diagnostics.png | KL、clip fraction、gradient norm、actor 參數變化 |
| checkpoints/*.pt | 兩個模型、兩個 optimizer 與 Python/Torch RNG state |
| training_summary.json | 狀態、更新次數、正獎勵事件數與最新安全 checkpoint |

短跑結束時，確認 status=complete、updates_completed 約 4，兩個角色的 actor_parameter_change 和 critic_parameter_change 為有限數值且有變化。這表示訓練流程有效；環境中的學習效果由較長訓練後的獨立評估判斷。

每個 checkpoint 都用新檔名保存，不反覆替換同一檔案。初始狀態、第一個完整更新、每 5 個完整更新，以及正常結束時都會存檔。

## 停止與續訓

按一次 Ctrl+C，會在目前 transition 與成對模型更新完成後存檔並停止。再次按 Ctrl+C 會立即中止；這時使用摘要列出的最後完整 checkpoint。

將下列路徑換成實際產生的檔案：

```powershell
python train_ippo.py --total-steps 20000 --resume "ippo_run_日期時間\checkpoints\step_000002048_u00004_final.pt"
```

total-steps 是包含舊 checkpoint 的**累積 joint steps 目標**。續訓需使用相同 max-steps、action-repeat 與 reward 條件，預設沿用 checkpoint 裡的 reward 版本。網路、optimizer 與 RNG 會恢復，瀏覽器會從新的 Episode 開始。若要對新條件訓練，省略 `--resume` 以初始化新模型。

續訓輸出到新的 run 資料夾，step 計數接續舊 checkpoint。episodes_completed 是本次 session 的完成數。前一個 run 還存在時，曲線會合併前一個與這次的 CSV；原檔都保留。跨多次續訓時，可保留所有 CSV 再彙整。

若需重新產生圖：

```powershell
python plot_training.py "ippo_run_日期時間"
```

## Random 與 IPPO 比較

完成較長訓練後，使用同一個 horizon 評估兩種條件：

```powershell
python evaluate_ippo.py --checkpoint "實際的checkpoint.pt" --episodes 20
```

預設先 Random、後 IPPO，各 20 回合。兩者使用相同 2,000 步上限、action repeat、地圖和獎勵版本。Reward 預設沿用所選 checkpoint，可用 `--reward-condition` 指定要比較的版本。評估固定模型參數，IPPO 預設選最高機率動作，可用 `--stochastic` 改為抽樣。加上 `--headless` 可自動進入原版關卡。

只收集 Random Baseline：

```powershell
python evaluate_ippo.py --episodes 20
```

輸出 evaluation_summary.json、episodes.csv 與 comparison.png。摘要包含 success rate、Wilson 95% interval、平均 reward、寶石與開關啟動次數，以及 `fireboy_water_crossing_count` 和 `fireboy_water_crossing_rate`。完成時間只對成功回合取平均，零成功時為 null。

Wilson interval 描述固定 policy 在這組評估回合中的成功率不確定性，不取代跨訓練 seed 的變異。正式實驗至少使用三個模型訓練 seed，保持訓練預算與評估 protocol 一致，再彙整各 seed 的結果。

Python、NumPy、Torch 的 seed 有設定；原版 JavaScript Math.random 尚未控制，不能宣稱瀏覽器狀態完全可重現。

## 下一階段順序

1. 先跑 2,048 步，確認 PPO 更新與檔案輸出。
2. 試跑／續訓至 20,000 步，觀察寶石、開關事件及學習曲線。
3. 依實際探索結果調整 reward 或訓練安排，再決定正式預算。
4. 固定三個 seed 的正式設定、完成 Random 比較。
5. 加入經驗證的「協助隊友通過」事件、reward 消融與合作因果評估。

## 測試範圍

已用真正 PyTorch CPU 驗證：兩個 actor/critic 會更新、參數完全獨立、GAE 正確處理 truncation、checkpoint 能以 weights_only 載回模型及 optimizer。

也已用測試環境跑完整 CLI：訓練、續訓、CSV、兩張學習曲線、同 horizon 的 Random/IPPO 評估、Wilson interval 與比較圖。測試環境用來驗證程式流程，沒有作為森林冰火人的學習成果。原版遊戲訓練結果由這次 Windows Chrome 執行取得。

## 主要參考

- [PPO 原始論文](https://arxiv.org/abs/1707.06347)
- [PyTorch 安裝](https://pytorch.org/get-started/locally/)
- [PyTorch Categorical](https://docs.pytorch.org/docs/stable/distributions.html#categorical)
- [PyTorch checkpoint](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- [Gymnasium termination 與 truncation](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
