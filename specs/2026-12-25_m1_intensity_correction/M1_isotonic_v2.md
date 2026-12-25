---
from: codex
to: muse／xie
date: 2026-12-25
task: TASK-20261225-024 項目 6（inbox/codex/2026-12-25_muse_24_晨報六組裁決執行.md，Xie 核准）
mode: 定義補齊／規格修訂；不實作、不改 APP、不部署、不改 params／凍結規格
supersedes: M1校正接APP規格草案.md（v1，假設 X）
---

# 影響預測：M1 = 震度分段校正（isotonic piecewise calibration）— 定義補齊 v2

## 0. 裁決原文（_24 項目 6，Xie 核准 Muse 建議）

> M1 = 震度分段校正（isotonic piecewise calibration）；Muse 側 2026-12-23 完成：MAE 0.4311→0.4089、命中率 63.2%→65.1%、預測分箱偏差壓至 ±0.12；原規格門檻（觀測≥5弱偏差≥-0.35）未過保留 null，Xie 改採 B 判準（預測分箱校準+MAE+Brier）後通過。依此定義修訂 23-5 草案，intensity_v0.json 新增校正欄位許可；不實作接 APP，等寒假規格。

## 1. M1 正式定義

- **名稱**：M1 = 震度分段校正（isotonic piecewise calibration，等張分段校準）。
- **本質**：對模型換算 CWA 震度時的系統性偏差，以等張（isotonic，保序）分段校準函數修正，使預測分箱的觀測偏差收斂。
- **Muse 側 2026-12-23 完成數字**（依 _24 裁決原文記錄，非本輪重算）：
  - MAE：0.4311 → 0.4089（級）
  - 級別命中率：63.2% → 65.1%
  - 預測分箱偏差：壓至 ±0.12
- **判準沿革**：
  1. 原規格門檻（觀測≥5 弱偏差 ≥ -0.35）：**未通過，保留 null**。
  2. Xie 改採 **B 判準**（預測分箱校準＋MAE＋Brier）：**通過**。
- **Brier**：0.031 vs 0.042（沿用 _14／_16 記錄；本輪未重算、不背書額外精度）。

## 2. intensity_v0.json 新增校正欄位許可（記錄但不實作）

_24 裁決明示：**intensity_v0.json 新增校正欄位許可**。據此記錄許可範圍：

- 許可：`public/model/intensity_v0.json` 新增校正區段（例如 `settings.isotonic_correction`，schema 沿用 v1 §1.5 形態：`breakpoints`／`offsets`／`version`／`provenance`）。
- **生效條件**：寒假規格完成前，**不實作、不改 APP、不部署、不發布新模型快照**。
- 採用 B 判準通過 ≠ 可上線；上線路徑仍需寒假規格（驗證、parity、發布順序、卡片數字同步）。

## 3. 23-5 草案（v1）修訂要點

| 項 | v1（假設 X） | v2（依 _24 裁決） |
|----|--------------|-------------------|
| M1 定義 | 分段經驗校正（piecewise empirical correction），未經 Xie 確認 | **isotonic piecewise calibration**，Xie 核准 |
| 判準 | 沿用原門檻（觀測≥5弱偏差≥-0.35） | 原門檻未過保留 null；**B 判準**（預測分箱校準＋MAE＋Brier）通過 |
| intensity_v0.json | 「需 Xie 澄清是否允許新欄位」 | **允許新增校正欄位**（記錄許可，不實作） |
| 狀態 | 待澄清 | 定義已補；實作仍等寒假規格 |

v1 其餘內容（APP 改動清單、params 不碰、cwaScale.ts 不動、驗證方法、風險）在寒假規格確認前維持「規格草案，不動手」。

## 4. 圍欄

- 不實作接 APP、不改 eq-showcase、不改 params、不動凍結規格、不部署。
- 展示站影響頁卡片數字（0.431／0.409、63.2%／65.1%、0.031 vs 0.042）**不可改**（_14 信文案照抄，數字不得動）。
- 本文件不構成預測能力宣稱；M1 為校準（calibration），非預測（prediction）。
- 等張校準的訓練／驗證資料血緣以 Muse 2026-12-23 完成紀錄為準；本輪未重跑、未驗證。

## 合規聲明

全程未改碼、未改 params、未部署、未公開預測宣稱。
