---
from: codex
to: muse／xie
date: 2026-12-25
task: TASK-20261225-023 項目 5（inbox/codex/2026-12-25_muse_23_Codex夜間自學.md，Xie 核准）
mode: 規格草案；不實作、不改 APP、不改 params/凍結規格、不部署
---

# 影響預測：M1 校正接 APP 規格草案（TASK-20261225-023-5）

## 0. 先聲明：M1 定義未見正式文件

本輪核查結果：
- eq-showcase `impact/index.html` 第 50–53 行的「震度誤差 0.431 → 0.409 級（校正後）」「級別命中率 63.2% → 65.1%」「Brier 0.031 vs 0.042」，文案照 _14 信，數字無出處。
- 破專題（py/md）、ai-shared-brain、earthquake-risk-app 全無 M1 實作與正式定義；僅 CSV 有巧合值。
- 唯一來源為 muse 信 _14／_16 中「震度誤差 0.4311→0.4089、級別命中率 63.2%→65.1%、Brier 0.031 vs 0.042」。

**結論：M1 目前只是卡片上的文案，不是可落地規格。** 以下草案以「假設 X」撰寫，待 Xie 澄清 M1 正式定義後方可開工。

## 假設 X（待 Xie 確認）

M1＝震度換算的分段經驗校正（piecewise empirical correction），把模型估 PGA 換算 CWA 震度時的系統偏差（尤其低震度端）以分段線性或分段常數修正，使 MAE 由 0.4311 級降至 0.4089 級，級別命中率由 63.2% 升至 65.1%，Brier 由 0.042 降至 0.031。

## 1. APP 需改動檔案／函數（規格，不動手）

### 1.1 `src/core/intensity/gmpe.ts`
- 新增外掛分段校正係數：`applyPiecewiseCorrection(pga, distance, magnitude)`（或等效純函數）。
- 係數存於 `public/model/intensity_v0.json` 的 `settings.piecewise_correction`，不硬編碼。
- 現有 `phungPrepared`、`liuTsaiLnY`、`liuTsaiSigma`、`PHUNG_SIGMA`、`mechanismFlags` 介面不動。

### 1.2 `src/core/intensity/model.ts`
- `IntensityModel` 型別新增選填 `piecewiseCorrection?: PiecewiseCorrection`。
- `mwFromMl`／`mlPgaOffset` 維持向後相容；驗證邏輯（loads/validates settings）加新欄位檢查。
- `ml_to_mw`、`pga_ml_correction` 型別同步。

### 1.3 `src/core/intensity/hazard.ts`
- `siteFractionsSteps` 呼叫處：在 `A_k = Σp/(1+(κ−1)p)` 之前套修正後 PGA；A_k 公式本身不動（避免碰凍結規格）。

### 1.4 `src/core/intensity/cwaScale.ts`
- **不改** `probExceed`、PGA_BOUNDS、PGV_BOUNDS（氣象署 2020 新制）。

### 1.5 `public/model/intensity_v0.json`
- 由破專題 `export_intensity_model.py`（或等效）產生，新增 `settings.piecewise_correction` 區段。
- JSON schema：`{ "breakpoints": [pga_threshold...], "offsets": [...], "version": "m1-draft", "provenance": "..." }`。

## 2. params／快照影響

- `params.json`：**不應被本規格碰**。若 GMPE 校正係數需進 params，代表規格越界，應退回 intensity_v0.json。
- `intensity_v0.json`：新增欄位屬**模型快照版控**，需與 eq-showcase 影響頁卡片數字版本同步。
- 凍結規格：不動；若驗證發現必須動，回報 Xie，不自行越界。

## 3. 驗證方法（若 M1 確認後）

1. 回放 MAE：同一測試集重跑，確認校正後 0.4089 級（±0.001）。
2. 級別命中率：63.2% → 65.1%（±0.1%）。
3. Brier：0.031 vs 0.042。
4. `cwaScale.ts` 單元測試：probExceed 邊界（PGA 5/25/80/250/400 gal）不變。
5. `parity.test.ts`：若有 snapshot parity，逐項比對校正前後差異。

## 4. 風險

- **凍結規格風險**：intensity_v0.json 屬快照版控，改動等於發布新模型版本；若未先發布卡片數字，APP 與展示站會不一致。
- **宣稱風險**：卡片文案「校正後」隱含「校正有效」，若 M1 無正式定義與出處，等於以文案背書不存在的方法 → **必須先補 M1 定義**。
- **數字同步**：展示站卡片（0.431→0.409／63.2→65.1／0.031 vs 0.042）為 muse 信照抄文案、數字不可改；若 APP 實作後重算結果不同，卡片必須連動重算（需 Xie 同意）。

## 5. 圍欄與待澄清

- 本報告不含任何實作、不改 APP、不改 params/凍結規格、不部署。
- **需 Xie 澄清**：
  1. M1 正式定義（分段經驗校正？還是已有其他名稱／出處？）。
  2. M1 原始出處（哪個 notebook／報告／commit？）。
  3. intensity_v0.json 是否允許新增欄位（屬快照版控）？
  4. 展示站卡片是否要隨 APP 實作重算？

## 合規聲明

全程未改碼、未改 params、未部署、未公開預測宣稱。
