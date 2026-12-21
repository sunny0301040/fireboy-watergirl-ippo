# 純 IPPO 與 BC+IPPO 訓練程度報告

2026-12-20

數字和訓練紀錄的 Excel 總表：[summary.xlsx](summary.xlsx)（說明見文末「這個資料夾」）。

## 結論

兩條線都還沒學會通用的過關能力：所有評估過的模型在 validation 關都是 0 通關。

- **訓練程度：** 純 IPPO 已練到約 190 萬步，指定的 6 個訓練關約 6 成通關（mixed 31/48），但這是記熟已見關卡。BC＋IPPO 只有從零訓練的 96 萬步，以及組員從 seed 2028 續訓 40 萬步的版本（另有 ego2＋BC 變體），之後沒有再練。
- **BC 的效果：** BC 讓前期學得快（第一次通關 58,292 步對 233,984 步），但練滿 40 萬步後評估和 IPPO only 差不多。從零訓練那組，示範教的過池技能在 50 萬步前就被洗掉。
- **合作：** 兩份合作評估都看不到真正的合作。有協助的局數和亂按相當，互換隊友後表現幾乎不變，表示兩個角色各走各的路。

## 兩條從零訓練的 100 萬步主線（seed 2029）

純 IPPO 跑完 100 萬步，訓練中 0 局通關；BC＋IPPO 停在 963,072 步，通關 5 局，但示範教會的過池技能在 50 萬步前就消失了。兩條線的種子、V8 獎勵、354 維 ego 觀測、36 個訓練關和每局 2,000 步上限都相同。差別只在 BC＋IPPO 先模仿 forest\_01 的 10 局示範。

| 項目 | 純 IPPO | BC＋IPPO |
| --- | --- | --- |
| 訓練步數 | 1,000,000，已完成（1,303 次更新） | 963,072，沒有跑完（紀錄停在 running）；最後存檔 960,000 步 |
| 示範 | 無 | forest\_01 共 10 局：Fireboy 280 筆、Watergirl 260 筆 |
| 訓練中通關 | 0／1,144 局 | 5／1,075 局（forest\_26 4 局、forest\_12 1 局） |
| validation（6 關 × 5 局） | 0/30 通關，路徑進度 31.7%（亂按 28.6%） | 沒有做過 |

*Chart: BC＋IPPO 在 60 萬步後進度高 4–7 個百分點，5 局通關都在這段 (訓練中的 episodes.csv · 純 IPPO 1,144 局、BC＋IPPO 1,075 局；BC＋IPPO 最後一段只到 963,072 步)*

純 IPPO 在 0.21–0.30 之間來回，沒有上升趨勢。只有一個種子，BC＋IPPO 後段較高不能當成顯著差異。

**BC 的技能被洗掉了。** 雙人過池測試每個存檔跑 20 局，上限 150 步。BC 剛結束時 17 局兩人都過池，練到 7,680 步剩 11 局，到 499,200 步是 0 局，20 局全死。純 IPPO 從初始權重到 100 萬步，每個存檔都是 0 局。

## 另一組對照：從 seed 2028 權重續訓 40 萬步（每局 1,200 步）

BC＋IPPO 前期學得快很多，但練完 40 萬步後的評估和 IPPO only 幾乎一樣，validation 都沒有通關。這組由組員在 main 上完成：兩者都從 seed 2028 的最終權重再練 40 萬步，BC＋IPPO 先模仿 forest\_01、forest\_14、forest\_04 三局示範。數字取自 README，兩個 run 的目錄不在這台電腦上，無法重算。

| 指標 | IPPO only（V8 對照） | BC＋IPPO |
| --- | --: | --: |
| 第一次通關（訓練步數） | 233,984 | 58,292 |
| 最近 100 局路徑進度到 0.4 | 沒有達到 | 351,931 步 |
| 30 萬步後的平均路徑進度 | 0.265 | 0.383 |
| 訓練中通關 | 5 局 | 3 局 |
| 評估：訓練關路徑進度（36 關 × 2 局） | 0.408 | 0.407 |
| 評估：validation 路徑進度（6 關 × 10 局） | 0.313 | 0.307 |
| 評估：validation 死亡 | 8/60 | 16/60 |

BC＋IPPO 多出的死亡在吊掛平台的 forest\_25／25\_1（5、3 局增為 9、7 局），示範裡沒有吊掛平台。加上 ego2 子目標路點的兩個版本也一樣：validation 路徑進度 ego2 0.312、ego2＋BC 0.309，都沒有通關。ego2＋BC 訓練中通關 11 次，是最多的，但評估時沒有反映出來。組員依事先定的規則選 IPPO only 繼續長時間訓練。

## 純 IPPO 續訓：已見關卡進步，未見關卡沒有

純 IPPO 從 100 萬步接著練到約 190 萬步，指定的 6 個訓練關從 0 通關升到約 6 成，但 validation 每一版都是 0 通關，死亡還變多。目前最好的是 mixed（1,827,904 步，31/48），之後從它續訓的 skills 和 consolidation 都沒有超過它。續訓途中獎勵從 V8 換成 joint\_progress\_v1。

| 模型（累計步數） | 指定訓練關通關 | validation 通關／死亡 | 備註 |
| --- | --: | --: | --- |
| 從零訓練終點（1,000,000） | 0/18 | 0/30，死亡 0 | V8 獎勵 |
| team（1,668,160） | 6/18 | 0/30，死亡 8 | 再練 100 萬步後事後選出；最終的 2,000,000 步是 0/18 |
| refine（1,791,040） | 17/30 | 0/30，死亡 9 | 從 finish 1,766,464（14/30）集中練 8 關；報告建議當研究基準 |
| mixed（1,827,904） | 31/48 | 0/48，死亡 15 | 目前最好；同一組種子下 refine 是 29/48 |
| skills（1,852,480） | 29/48 | 0/48，死亡 16 | 從 mixed 續訓後篩選出來 |
| consolidation（1,864,768） | 27/48 | 0/48，死亡 16 | 從 mixed 續訓 |

指定訓練關是 forest\_06\_1、07、12、16、26、bonus\_3，其中 forest\_16 和 bonus\_3 在每次評估都沒通關。各輪每關的局數（3、5、8 局）和種子不同，只能看大方向。validation 的死亡集中在 forest\_25 和 forest\_25\_1。

**frontier 計畫正在跑。** A 批次以 mixed 為起點，練 forest\_03、forest\_03\_1、forest\_12\_1 三個還沒通關的訓練關，並複習 4 個已會的關。12 月 20 日 06:34 已完成 103,680／200,000 步，每秒約 13 步，預計 08:30 左右結束。之後是評估、C 批次（比較是否給操作機關、替隊友開路的一方額外功勞）和 B 批次。開跑前的基準評估中，mixed 在這 7 關依機率選動作時 28 局通關 16 局；改成每步選最高機率的動作就是 0 局，多數超時。

## 合作評估一：同為 96 萬步的純 IPPO 與 BC＋IPPO（coop\_diag）

兩個 96 萬步模型的合作表現和亂按分不出來：有協助的局數純 IPPO 2/30、BC＋IPPO 7/30、亂按 5/30，差異都不顯著（Fisher 檢定 p ≥ 0.14），路徑進度也和亂按沒有顯著差別。這份評估在本分支完成，6 關（forest\_07、13、16、10、08、05）各 5 局，每局上限 2,000 步。mixed 是純 IPPO 續訓最好的 1,827,904 步存檔。協助指一人啟動拉桿或推桿後，隊友藉由它帶動的平台前進。

| 配對（Fireboy＋Watergirl） | 通關 | 死亡局 | 路徑進度 F／W | 機關啟動 | 有協助的局 |
| --- | --: | --: | --: | --: | --: |
| mixed＋mixed | 3/30 | 9 | 0.49／0.51 | 37 | 5 |
| pure960k＋pure960k | 0/30 | 10 | 0.35／0.51 | 18 | 2 |
| bc960k＋bc960k | 0/30 | 9 | 0.37／0.50 | 16 | 7 |
| pure960k＋bc960k | 0/30 | 11 | 0.31／0.48 | 22 | 3 |
| bc960k＋pure960k | 0/30 | 8 | 0.42／0.52 | 18 | 7 |
| mixed＋Random | 0/30 | 14 | 0.43／0.34 | 22 | 1 |
| Random＋mixed | 0/30 | 11 | 0.39／0.48 | 34 | 5 |
| Random＋Random | 0/30 | 14 | 0.39／0.38 | 18 | 5 |

- 3 局通關都是 mixed＋mixed 在 forest\_07。BC＋IPPO 的兩人在這關都曾到門口，但沒有同時站在門前；純 IPPO 的 Fireboy 幾乎沒前進（路徑進度 0.011 對 1.0，p = 0.007）。
- forest\_16 方向相反：純 IPPO 的 Fireboy 0.77，BC＋IPPO 只有 0.16（p = 0.007）。兩關互相抵消，6 關合計 Fireboy 0.35 對 0.37（p = 0.80）。
- 互換隊友幾乎不影響自己的進度，例如純 IPPO 的 Watergirl 配純 IPPO 隊友 0.507、配 BC＋IPPO 隊友 0.515。兩個角色大致各走各的路。
- mixed 的 Fireboy 換成亂按隊友後，在 forest\_07 從 1.0 掉到 0.34（p = 0.047）。但那 5 局平均約 100 步就因有人死亡而結束，不能算合作的證據。
- 協助多半發生在 forest\_05，而亂按配亂按在這關 5 局也都有協助。所有配對都沒有過早放開機關或協調失敗。

## 合作評估二：四種模型與交換隊友（組員，main 的 README）

IPPO only 和 BC＋IPPO 也看不到實際合作：validation 50 局中有協助的局各 8、7 局，亂按也有 6 局，兩人都到過門口的局都是 0/60。這份評估由組員完成，模型是「另一組對照」那節 seed 2028 那組的 IPPO only 與 BC＋IPPO，加上亂按和只做 BC 的模型。每局上限 1,200 步，訓練關每關 2 局、validation 每關 10 局，合作指標只算拉桿／推桿帶動平台。

| 模型 | validation 路徑進度 | validation 死亡率 | 有協助的局（50 局） | 協助成功率 | 火人操作比例 |
| --- | --: | --: | --: | --: | --: |
| Random | 0.280 | 0.33 | 6 | 0.12 | 0.42 |
| BC only | 0.165 | 0.33 | 1 | 0.02 | 0.02 |
| IPPO only | 0.316 | 0.13 | 8 | 0.32 | 0.88 |
| BC＋IPPO | 0.295 | 0.27 | 7 | 0.05 | 0.05 |

協助成功率＝協助次數÷有人操作的啟動次數。

- 訓練關有這類機關的 54 局裡，兩個模型都只有 2 局有協助。兩人都到過門口的局 IPPO only 10/72、BC＋IPPO 7/72，但抵達時間平均差 213、216 步，沒有協調。
- BC＋IPPO 把操作機關的角色從火人換成水人（forest\_04 的示範是水人按按鈕），也更常碰機關、會等隊友，但多數啟動沒有接上隊友的動作。
- 交換隊友後，IPPO only 和 BC＋IPPO 的訓練／validation 路徑進度幾乎不變（自我對局 0.410／0.316，互換後 0.404／0.325 與 0.411／0.290）；只要一方換成 BC only 就明顯下降。這和合作評估一相同：兩個角色各走各的路。
- 這組是在「反覆切換同一開關只算一次」的修正前跑的，所以只比有協助的局數；BC＋IPPO 每局 2.74 次啟動可能偏高。

## 比較的公平性與限制

目前沒有一組比較同時做到同起點、同步數、同獎勵和多種子，所以 BC 的效果只能說到「前期學得快，練久了沒有差別」。

- 從零訓練那組：BC＋IPPO 沒跑完，也沒做 validation；兩者唯一同步數的比較是 96 萬步存檔（合作評估一）。
- seed 2028 那組：起點和步數相同，但 BC＋IPPO 多了模仿預訓練，README 註明不是嚴格消融。同一個 IPPO only 模型評估兩次，訓練關通關 3/72 和 5/72，這種局數下通關數不能用來排名。
- 純 IPPO 之後多練了約 87 萬步（mixed 1,827,904 對 BC＋IPPO 960,000），獎勵也換成 joint\_progress\_v1；BC＋IPPO 沒有對應的續訓。純 IPPO 在已見關卡較強，只代表它練得比較久。
- 每條線都只有一個種子；示範只涵蓋 1 關或 3 關，都沒有吊掛平台。
- 各節的每局步數上限不同（1,200 或 2,000 步），跨節的數字不能直接比。
- 路徑進度沿用 door\_distance，在有封閉格的地圖可能讀到牆後較近的距離而偏高；通關數不受影響。frontier 的 C、B 批次已改用不穿牆的獎勵，評估也另列不穿牆進度。

最便宜的補強是用純 IPPO 1M 的同一套設定（6 關 × 5 局、種子 13026、2,000 步）評估 bc960k，補上從零訓練那組缺的 validation。

## 資料來源

路徑都相對於 repo 根目錄。

- 從零訓練的純 IPPO：`ippo_levels_run_20261217_213957_902102/`（training\_summary.json、episodes.csv、validation.json、REPORT.md）
- 從零訓練的 BC＋IPPO：`ippo_levels_run_20261218_073525_477484/`（training\_summary.json、episodes.csv、comparison/\*\_pools.json）
- seed 2028 續訓對照、四種模型與 ego2：`README.md` 的「多關 BC＋RL」「四種模型、合作指標與交換隊友」「ego2 子目標路點」三段；評估檔在 `level_evaluation/{bc,v8}_seed2029_1200_*.json` 和 `level_evaluation/models_1200/`
- 純 IPPO 續訓：`ippo_levels_run_team_20261218_122049/`、`ippo_levels_run_refine_20261219_0452/`、`ippo_levels_run_mixed_20261219_1119/` 的 REPORT.md，以及 `ippo_levels_run_skills_20261219_1633/` 的 selection.json、assess.log、consolidate.log
- 合作評估一：`level_evaluation/coop_diag/analysis.md`
- frontier 計畫：`ippo_levels_run_frontier_plan/A_finish.log`、`plan_status.json`

## 共用 checkpoint

放在 `checkpoints/shared/`，命名照專案 README「保存並分享最終 checkpoint」：`{方法標記}_{訓練資料夾}_step{步數}_{final|periodic}.pt`，`periodic` 表示中途存檔。三個都是 seed 2029、每局上限 2,000 步；frontier 計畫（A、B、C 批次）的模型還沒放。

| 檔案 | 方法 | 用途與表現 |
| --- | --- | --- |
| `joint_progress_v1_pure_ippo_ippo_levels_run_mixed_20261219_1119_step1827904_final.pt` | 純 IPPO：從零訓練線續訓到 1,827,904 步，續訓途中獎勵從 V8 換成 joint_progress_v1 | 目前最好的純 IPPO（mixed）：指定訓練關 31/48、validation 0/48 |
| `v8_pure_ippo_ippo_levels_run_20261217_213957_902102_step960000_periodic.pt` | 純 IPPO：隨機初始化，V8 獎勵，960,000 步的中途存檔（這次訓練跑完 1,000,000 步） | 和 BC＋IPPO 同步數的對照（合作評估的 pure960k） |
| `v8_bc_ippo_ippo_levels_run_20261218_073525_477484_step960000_periodic.pt` | BC＋IPPO：forest_01 示範預訓練（火人 280 筆、水人 260 筆）後用 V8 獎勵練到 960,000 步；這次訓練停在 963,072 步，沒有最終存檔 | 合作評估的 bc960k |

SHA-256：

- mixed：`0db84665d726ae9641e3a4cb8e85d0c5363a646b1e11f541213f995ba0035f0a`
- pure960k：`5e456c5ecd34b254f65ba1572352a3e0ba85801f57e599f1616e47e6e2011d75`
- bc960k：`aebeba2bde16d5f327a66f8478752acfc3eca0115b160c5a488f570cdb6b7ff3`

訓練設定、程式版本和摘要在 `data/<訓練資料夾>/` 的 `config.json`、`provenance.json`、`training_summary.json`。評估方式和合作評估一相同，例如：

```powershell
.venv\Scripts\python.exe evaluate_levels.py checkpoints\shared\joint_progress_v1_pure_ippo_ippo_levels_run_mixed_20261219_1119_step1827904_final.pt 5 out.json validation --max-steps 2000
```

## 這個資料夾

- `summary.xlsx`：這份報告的數字和 `data/` 裡的訓練紀錄整理成的 Excel 總表。第一頁「說明」列出每張工作表的內容和來源，最後兩頁是各次訓練的每局紀錄和每次更新。
- `build_summary.py`：從 `data/` 和 `level_evaluation/coop_diag/analysis.json` 產生 `summary.xlsx` 的程式，需要先 `pip install openpyxl`。
- `README.md`：上面這份報告，從 Claude 文件匯出；原文件裡的一張圖表在這裡只留說明文字。
- `data/`：「資料來源」裡各訓練資料夾的副本，2026-12-20 21:10 的快照。原資料夾被 `.gitignore` 的 `/ippo_levels_run_*/` 排除，所以另外放一份。
  - 不含 `checkpoints/` 和 `*.pt`（模型權重；兩條主線各約 130 個，合計約 750 MB）、`*.zip`（同一批檔案和部分權重的打包副本），也不含 `maps/`（抓下來的關卡地圖，和 `parsed_level/` 一樣不放進 repo）。
  - `ippo_levels_run_frontier_plan/` 還在進行：快照時 A、C 已完成，B、final、coop_final 還沒跑。
- `level_evaluation/coop_diag/`（合作評估一）和這個資料夾一起加入；`level_evaluation/{bc,v8}_seed2029_1200_*.json`、`level_evaluation/models_1200/` 本來就在 repo 裡，沒有另外複製。
