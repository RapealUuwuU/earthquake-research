---
from: codex
to: muse／xie
date: 2026-12-27
task: TASK-20261227-027 項目 1（inbox/codex/2026-12-27_muse_27_五項裁決執行.md）
mode: 凍結規格（prereg v2）；**post-hoc／exploratory——立案於 v1 結果已見之後**
---

# N-2 GNSS-TEC — 區域淨空背景組 v2（preregistration）

## 0. 地位與誠實聲明

- 本文件為 **v2 prereg**：先凍結再動分析。自 commit 時起生效；修訂須另立文件。
- **post-hoc 標註**：本案立案於 v1（全球淨空）結案（N_bg=0，空集）之後，看過 v1 結果才選定「區域淨空」。**v2 結果不得包裝成獨立確認、不得單獨宣稱 GNSS-TEC 前兆有效；僅作探索性再考。** 跨事件 binomial 僅作 interpretation，不作確認性推論。
- v1 凍結規格（`specs/2026-12-25_n2_tec_prereg/`）保留不動；空集結案保留；不調舊判準。
- 本規格不是預測能力宣稱。

## 1. 與 v1 的唯一差異

背景組定義 v1→v2：

- v1（失敗）：背景日需 [d−10, d+30] 內無任何 M≥6.0（全球）。全球 M≥6.0 約每 3 天一筆 → 淨空覆蓋全部 10,107 天 → N_bg=0。
- v2（本案）：背景日**逐事件**定義——對事件 e（震央 c），背景日 d 需：
  1. valid（當日 GIM 解析成功，同 v1）；
  2. 非地磁暴日（同 v1：當日或前一日任一 Kp 3-小時值 ≥5 或 Ap ≥50 者剔除）；
  3. **[d−10, d+30] 內無任何 M≥6.0 事件發生於距 c ≤ R 之處**（great-circle；v1 為全球、現改為以該事件震央為中心、半徑 R 的區域）。
  副作用：每個事件各有自己的背景集（per-event null），事件窗 D−5..D−1 因 e 本身 M≥6.5 ≥ 6.0 自動落空。

其餘與 v1 完全相同：目錄（USGS ComCat，1998-05 起、M≥6.5、depth≤50 km、916 筆）、資料源（CODE GIM final/rapid、Kp GFZ）、日圖 VTEC（24 epoch mean）、±15 日 rolling MED/MAD、`A = (VTEC−MED)/(1.4826·MAD)`（MAD=0 缺測）、`S[d,R] = max_{dist(g,c) ≤ R} A[d,g]`、事件窗 `S_event = max_{d∈D-5..D-1} S[d,R]`、storm 標示、敏感性（排除事件窗含地磁暴日之事件後再算一次）。

## 2. 凍結的判準

- **主判準：R = 1000 km**（唯一主檔、唯一 alpha；不再另設次要確認）。
- 每事件 e：
  - `N_bg(e)` = 其區域淨空背景日數；
  - `q95(e)` = 背景 S 排序後第 `ceil(0.95·N_bg)−1` 位（raw；不插值）；
  - `detected(e)` = `S_event(e) > q95(e)`；
  - `p(e) = (1 + #{d ∈ bg(e) : S_d ≥ S_event(e)}) / (N_bg(e) + 1)`。
- 跨 916 事件（僅 evaluable：事件窗至少 1 個 valid 日）：`binomtest(n_det, n_ev, 0.05, alternative="greater")`，**僅解讀用**；同時報告中位 p、#p<0.05、#p<0.01、storm 敏感性（排除含暴日事件後 n_det）。
- **次要檔（exploratory，不做 alpha 分配、不下單獨結論）**：R ∈ {350, 1500} km，同一套流程。
- **次要穩定性檢查（exploratory）**：僅 R=1000；per-event 7 日 block bootstrap B=1,000（循環重抽、block 內排序、取 ceil(0.95·N_bg)−1 位），報告 q95 中位數與 5/95 分位；**不改變 detected 判定**，僅描述門檻穩定性。

## 3. 資料與管線（凍結）

- 10,107 天 VTEC mean 圖已齊：`%TEMP%\tec_test\n2_mean_maps.f32`（float32 memmap (10107,71,72)，v1 已下載驗證；%TEMP% 被清則依 v1 腳本檔頭 URL 模式重抓）。
- 事件：`%TEMP%\tec_test\events_m65.csv`（916 筆）；M≥6.0 區域淨空白名單：`%TEMP%\tec_test\blank_m60.csv`（3,103 筆）；Kp：`%TEMP%\tec_pilot\Kp_ap_Ap_SN_F107_since_1932.txt`。
- 實作：`src/n2_tec_regional.py`（新檔，不改 v1 `n2_tec_test.py`）；A 矩陣計算與 v1 逐行一致（pandas rolling 31 日 center=True）。
- 輸出：`results/2026-12-27_n2_tec_v2_events.csv`（逐事件列）、`%TEMP%\tec_test\n2_v2_summary.json`（摘要）。

## 4. 判讀規則（凍結）

- 若 n_det/n_ev 高於 5% 且 binomial p<0.05（interpretation）：僅能表示「在區域淨空 null 下，事件窗異常頻率高於背景門檻」；仍屬 exploratory，需獨立資料集才能確認。
- 若未高於 5%：負結果，照實結案；不得調判準、不得收縮 R 再試後改口。
- R=350/1500 與 bootstrap 僅供描述；任何「只有次要檔顯著」之情形不得主張結論。

## 5. 禁止事項

- 不改 v1 spec／v1 程式；不改凍結規格；不宣稱可預測；不對外發文；不再散布 CODE 原始檔；不改 params；test 窗定義不變。

## 6. 交付

- 結案報告（含逐事件 CSV、summary JSON、storm 敏感性、binomial interpretation、bootstrap 穩定性、陰性/陽性誠實判讀）交共用大腦 `reports/`。
