# Pure IPPO｜局部合作與原始出生點轉移

這組單種子探索實驗測試兩個獨立角色能否學會等待、搭乘升降台，以及能否把局部能力帶回森林第一關。每個角色各自維護 Actor、Critic、Adam 和 rollout。訓練動作只由 PPO 取樣，沒有 BC 或示範標籤。兩種展示的起點不同。

| 任務 | 使用的模型 | 結果與限制 |
|---|---|---|
| 局部升降台 S2 | Wait9 U007 | 從火人已踩住踏板、水人在地面的起點出發。確定性 2/3，抽樣 2/30 完成。初始化已提供機關操作，不能計為完整自主協助。 |
| 從出生點出發 | Run10 U016、Run11 U008 | 使用第二輪相同 30 組保留種子。水人右岸落地 6/30 → 9/30，嚴格過池 2/30 → 6/30。兩組火人右岸落地、雙人過池、通關皆為 0/30。 |
| 第 113 局診斷 | Run11 U013 | 重用訓練抽樣狀態，一次凍結重跑中雙人都曾在右岸站穩並到達上層，嚴格判定未過，最後火人死亡。這局不計入獨立評估。 |

原始出生點兩輪共 12,288 個 joint steps。水人過池與火人等待仍不穩定。這組實驗與隊友的分段 PPO 通關模型分開計算。

## 驗證和展示

需要包含 `b0c8fa5` 的 Git 歷史、Python 3.11 和專案的 [IPPO 依賴](../requirements_ippo.txt)，包括 PyTorch。瀏覽器模式另需 Chrome、Playwright 和原遊戲網路連線。在儲存庫根目錄執行。請勿用 Python 最佳化模式停用斷言。

```powershell
# 離線核對原始碼指紋、四份模型、保留種子與評估數字
.\.venv\Scripts\python.exe pure_ippo_transfer\pilot.py verify

# 用無頭 Chrome 比對三個固定 S2 測例，預期依序成功、成功、失敗
.\.venv\Scripts\python.exe pure_ippo_transfer\pilot.py check-lift

# 可見 Chrome，選擇 S2 案例 0、1 或 2
.\.venv\Scripts\python.exe pure_ippo_transfer\pilot.py lift --variant 0

# 可見 Chrome，重抽第 113 局的訓練亂數，需 Chrome 159.0.8154.112
.\.venv\Scripts\python.exe pure_ippo_transfer\pilot.py spawn
```

入口會在暫存目錄展開訓練當時的相依程式，依 SHA-256 還原 Git 換行差異。找不到相符來源就停止。保留原始檔案、環境指紋檢查與各模型的溫度設定。展示以凍結模型即時推論，不會更新權重。S2 的原生遊戲按鍵序列只用於設定局部起點，歷史測試動作只在決策結束後比對。出生點重跑沒有初始化移動。

## 研究資料

- 等待與舊技能保留見 [Wait5](reports/pure_ippo_wait5_s2033.md)、[Wait6](reports/pure_ippo_wait6_s2034.md)、[Wait7](reports/pure_ippo_wait7_s2035.md)、[Wait8](reports/pure_ippo_wait8_s2036.md)。
- [Wait9 報告](reports/pure_ippo_wait9_s2037.md) 與 [起跳複核](results/wait9/analysis/jump_summary.csv) 區分平台移動造成的離地與自主起跳。
- [Run10 / Run11 報告](reports/pure_ippo_full_return_s2038_s2039.md)、[配對測試](results/run11/test/episodes.csv)、[第 113 局重跑](results/run11/case113/audit.json)。
- [archive](archive) 保留訓練及分析時的程式版本。Wait9 正式入口是 `wait9b_train.py`，Run11 是 `run11_b.py`。原檔包含當時的執行時限、資料路徑及前輪模型依賴，供審核方法，重現選定模型請使用上面的入口。
- [models](models) 僅收錄四個模型。[results](results) 保留選定評估、設定和圖表。歷史報告中的其他中途權重、逐幀原始資料、前期測試資料、舊展示指令和日誌仍留在實驗機。舊版 32 項專案測試有部分依賴這些資料，上方驗證指令不依賴實驗機。
