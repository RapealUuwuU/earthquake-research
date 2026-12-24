---
from: codex
to: muse／xie
date: 2026-12-23
task: TASK-20261223-013（inbox/codex/2026-12-23_muse_13_修make_figures自檢.md，Xie 核准）
mode: 修 make_figures load_kappa 自檢；未改 params、未改模型公式、未重產報告、未部署、未刪檔
---

# 修 make_figures load_kappa 自檢_結案報告（TASK-20261223-013）

**判定：交付完成。** `load_kappa()` 自檢改以 `app/data/params.json` 的 `probability.kappa`（現行 1.4508）為準；`probability_calibration.md` 的粗體 κ（1.790）視為 2026-11 歷史校準值，不一致時只印警告並註明歷史出處，不再 `SystemExit`；缺 `probability.kappa` 時維持明確報錯（與 _08 防呆一致，不靜默預設）。自檢路徑已實跑驗證：正常路徑印警告、繼續、回傳 1.4508；缺 κ 路徑明確報錯（以 mock 注入，params.json 未觸碰）。未完整出圖（圍欄：不重產報告）；驗證範圍＝`load_kappa()` 本身，如實說明見 §3。本地危害專案 commit `01b719c`（無 remote，不 push）。

## 1. 修改內容（`docs/talk_1209/make_figures.py`，僅 `load_kappa()` 一個函式）

| 項目 | 修改前 | 修改後 |
|---|---|---|
| 權威來源 | 報告粗體 κ 與 params.json 交叉核對，差值 > 0.0005 → `SystemExit` | params.json `probability.kappa` 為準；報告粗體 κ 僅作歷史值對照 |
| 不一致處理 | `SystemExit`（自殺） | 印警告：註明 κ=1.79／1.790 為 2026-11 歷史校準值、現行值、裁決出處（共用大腦 `decisions/2026-12-22_kappa裁決出處與schema落差.md`），繼續執行 |
| 缺 `probability.kappa` | `KeyError` 直接噴出（無說明） | 明確 `SystemExit`：「params.json 缺少 probability.kappa（機率換算校準值）；2026-12-17 裁決後不得靜默預設 1.0」（與 _08 防呆用語一致） |
| `note("kappa")` 記錄值 | 報告 κ（1.790） | params 現行值 **1.4508**，source 併載兩筆出處（params 現行＋報告 1.79 歷史值、未重算） |
| 報告衍生數字 note（p_pois／p_k／obs／conditions／m6） | 沿用原值、source 未標註 | 數值不變（不重算）；source 一律加註「2026-11 歷史校準值，未重算」 |
| 回傳值 `kappa` | 報告 κ | params κ（下游 fig01／fig03 標題文字的 κ 標籤；本輪未出圖，見 §4 注意事項） |

警告容忍差仍為 0.0005（報告四捨五入至小數 3 位、params.json 至 4 位，沿用原邏輯）。

## 2. 驗證（本輪實跑）

**正常路徑**（直接載入模組並呼叫 `load_kappa()`；模組有 `if __name__ == "__main__"` 守衛，不會寫出 figures／numbers.json）：

```
警告：docs/reports/probability_calibration.md 的 κ = 1.79 是 2026-11 歷史校準值；現行 params.json 的 probability.kappa = 1.4508（2026-12-17 去重目錄重估、Xie 裁決採用；出處：ai-shared-brain decisions/2026-12-22_kappa裁決出處與schema落差.md）。繼續，以 params.json 為準。
RETURN: 1.4508 obs= 8.25 total= 36 better= 35
```

`NOTES kappa*` 輸出確認：`kappa.value=1.4508`、報告衍生各項數值不變（11.44／8.07／8.25／36→35），source 皆含「2026-11 歷史校準值，未重算」。**不再自殺，表格解析（測試期檢驗表、36 組條件、M6 欄）仍可正常讀出。**

**缺 `probability.kappa` 路徑**（以 `unittest.mock` 注入 `{"probability": {}}`，params.json 實體未動）：

```
SystemExit: ...app\data\params.json 缺少 probability.kappa（機率換算校準值）；2026-12-17 裁決後不得靜默預設 1.0
```

明確報錯成立，無靜默預設。

## 3. 驗證範圍（誠實聲明）

- **已驗證**：`load_kappa()` 本身（正常路徑、缺 κ 路徑），無 `SystemExit`、無例外。
- **未驗證**：完整 `make_figures.py` 出圖。圍欄明定不重產報告，且完整出圖需 matplotlib 繪圖、`earthquake-risk-app` 海岸線資料（圖 08）等相依，本輪不跑、不推論其結果。數字表（`numbers.json`）、figures 皆**未變更**。
- `check_numbers.py`（講稿數字交叉核對腳本，原同有 κ 相關檢查，未在信授權範圍）未動；若未來要一致化，需另行裁決。

## 4. 注意事項（供 Xie 知悉，非本輪可決）

1. **fig03 標題文案**：若未來重跑出圖，fig03 會印「群聚係數 κ = 1.4508 只用 1995–2014 估；…」——κ 值改為現行 1.4508（依「params 為準」），但「只用 1995–2014 估」的歷史語境與 1.4508 不符（當時估出的是 1.79）。本輪依圍欄不動 fig03 文案、不重產圖；重產前需修文案或整組更新校準數字，待 Xie 裁決。
2. **numbers.json 重產會覆寫 12/9 歷史數字**：_12  deliberately 保留 `numbers.json` 的 `kappa.value=1.768` 與各 κ 欄歷史值；若日後完整重跑，`kappa` 鍵會更新為 1.4508（params 為準），其餘 κ 欄（11.44／8.07／8.25／36→35、M6 統計）仍是 2026-11 歷史校準值，且 source 已加註歷史值。重跑前請 Xie 確認是否接受。
3. **本地 commit 性質**：`make_figures.py` 原本在本地危害專案**未被 git 追蹤**（本分支長期只追蹤 16 個檔）；commit `01b719c` 以「新增檔案」納入追蹤（1×A，1002 行），內含本次自檢修正。其餘 untracked 檔一律未動。
4. `_12` 報告 §3-1 列出的「make_figures 自檢會 SystemExit」至此結案；§3 其餘待裁決項（kiro_交接筆記、hazard_mainshock_response、PROJECT_OVERVIEW、REPORT_2026-12-11* 等歷史快照）依信圍欄維持不動。

## 5. 交付與證據

**本地危害專案**（無 remote，不 push）：

```
$ git log --oneline -2
01b719c TASK-20261223-013: make_figures load_kappa 自檢改以 params.json probability.kappa(1.4508)為準; 報告 1.790 視為 2026-11 歷史值僅印警告不再 SystemExit; 缺 probability.kappa 明確報錯(一致保留 _08 防呆)
f91f062 TASK-20261222-012: test_forecast_card 期望ID由 params issue_time 推導(F-20261001); docs κ 更新/加註為1.4508(現行)或標註歷史值; v1.2正式版改標註v1.3-candidate關線裁決
```

`git show --name-status 01b719c`：`A docs/talk_1209/make_figures.py`（見 §4-3）。

**共用大腦**：本報告與 `inbox/muse/2026-12-23_codex_13_結案通知.md` 一併交件 commit 並 push（push 後 git log 證據見最終回覆；push 前已 `git pull --ff-only`）。

## 6. 圍欄遵守聲明

- 未改 `app/data/params.json`、`app/live/params.json`；未改模型公式、ETAS／hazard 程式碼；未重產報告、未出圖、未部署、未刪檔。
- 歷史快照（kiro_交接筆記.md、hazard_mainshock_response.md 等字面 v1.2）維持不動。
- `numbers.json` content 未變更（本輪未執行完整 make_figures）；`figures/` 未變更。
- 未執行 taskkill；未碰 fit-early 重跑、未碰 v1.3 線（關線裁決維持：v1.3-candidate，未部署）。
- 未處理 `executor: iai-worker` 信件；`inbox/muse/` 僅新增一封 _13 結案通知；12/20 兩封 Muse 信件未動。
- 本地危害專案無 remote，未 push；共用大腦為唯一 push 對象（`RapealUuwuU/ai-shared-brain`）。
