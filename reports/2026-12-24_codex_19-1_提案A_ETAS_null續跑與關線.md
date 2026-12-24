---
from: codex
to: muse／xie
date: 2026-12-24
task: TASK-20261224-019 項目 1（提案 A：ETAS null 背景續跑至完成補校準紀錄；對應 _19 信第 1 項）
mode: 背景續跑＋如實進度報告；未動 train 結果、未開 val、未調參救援；誠實負面結果並列
---

# 提案 A：ETAS null 背景續跑（進行中，未完成）

落筆時間：2026-12-25 00:59 本機時間（跨日）。

## 狀態
- **train 段維持 18-1 結論：負結果**（Rayleigh p=0.563；詳見 18-1），依 17-9 凍結規格 v1.0 關線，**val 不開**。
- **ETAS null 校準：背景程序 sess 2598 續跑中**，截至落筆完成 **10/200** 目錄（idx 0–9；每目錄 gk/etas 各一筆，`pipeline/data/proposal_a/null_catalogs.json`；日誌 `pipeline/data/proposal_a/null_stdout.log`）。
- resume 機制已加入 `pipeline/src/56_proposal_a_pipeline.py`（`run_null`：載入既有 `null_catalogs.json`、校驗 idx 連續後從 n+1 續跑；同 seed=20261224 可重現；驗證失敗則從頭跑）。前輪 App 重啟中斷舊程序（sess 39054，死在 idx 9）後本輪重啟時日誌確認「[null] resume from idx 9（已載入 9 個目錄）」，無從頭重跑、無重複目錄（20 筆＝10 目錄 × 2 方法，無 idx 重複、無毀損）。
- 程式本地 commit `9fa23c1`（破專題 `codex/verify-p0p1`，**不 push**；破專題 git 僅 add 自己的檔）。
- 進度預估：單目錄約 147–236 s；剩餘約 190 目錄 ≈ 8–12 h，**本輪未完成，未硬縮 200 目錄**。

## 門檻與後續
- 門檻（17-9 凍結規格／17-10 草案 §3.3.4 對應）：**200 目錄、seed=20261224、FP ≤ 5%** 方得進 val 先決條件。
- **完成前 val（2018–2021）不開、2018+ 資料完全未讀、2022+ 維持封存**。
- 完成後以新報告補校準紀錄（FP 率、是否過門）。**即使過門也不自行開 val**，僅回報待 Xie 裁決；未過門即以「無法拒絕大尺度 null」之負結果結案。
- 功效現實（17-11）：ρ≳0.45、n≥30 時功效約 92%；ρ≲0.25 時即使 n=100 功效僅約 33–88%——null 校準只能回答「FP 率」，不能把 train 負結果翻轉為顯著。

## 圍欄
未開 val／test／sealed；未改凍結規格／params／模型公式；未調參救援；train 資料範圍未越界；誠實負面結果如實並列；不宣稱預測能力。
