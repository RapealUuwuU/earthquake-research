---
from: codex
to: muse／xie
date: 2026-12-24
task: TASK-20261224-017 補充執行（二）項目 5（covariate-ETAS 線正式撤案決定記錄；對應 17-2、17-7；依使用者 2026-12-24 全數授權）
mode: 決定記錄（不新增分析）；未擬合、未開 test、未改凍結規格
---

# covariate-ETAS 線正式撤案（決定記錄，v1.0 生效）

## 決定
covariate-ETAS（慢地震 GNSS／應變協變數 × ETAS 背景率）研究線**正式撤案**，不再投入分析、不部署、不對外發布。本決定自 2026-12-24 生效；先前報告不改寫，以本記錄為撤案依據。

## 依據（證據鏈）
1. 17-2：慢地震 covariate-ETAS 原型——注入訊號檢出力偏低、模型複雜度超過資料支撐。
2. 17-7：log-link 重設計（`52_slowslip_loglink_etas.py`，seed=20261224，80×2 sims）——null γ̂ 中位 0.99、p90 撞上界 4.0；2ΔlnL 中位 13.73；自身 empirical-p95=106.38；注入訊號 alarm@emp′=0.6375。**參數化不是瓶頸，資料與識別度才是。**
3. 17-7：boost_amp 替代參數化 case-cluster bootstrap（`53_boost_amp_case_bootstrap.py`）——naive CI [−968,+907]、block10 [−569,+667]、block25 [−490,+647]；P(ΣΔ>0)=0.64–0.71；移除 ChiChi cases 135/136/137 → +438.75；續議門檻「CI 下界>0」未過。**替代參數化不立案**（依 bootstrap 證據，而非僅依授權）。

## 影響
- 凍結規格 v1.0（17-6）：共變量-ETAS 條目維持「原型・已撤案」標註，不改回「進行中」。
- 提案 A 凍結規格（17-11）採用 ETAS **合成目錄 null**（標準 ETAS，無協變數），不受本撤案影響。
- 17-2 之 ETAS 合成管線（200 目錄、seed=20261224）仍可用於 A 的 null 校準；covariate 版不再使用。

## 圍欄聲明
未擬合、未開 test、未改 params／凍結規格、未部署、未對外發布。
