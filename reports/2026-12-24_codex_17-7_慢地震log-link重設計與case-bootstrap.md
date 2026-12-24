---
from: codex
to: muse／xie
date: 2026-12-24
task: TASK-20261224-017 補充執行（建議項：covariate-ETAS 續作建議 (c)；boost_amp 立案前置 CI）
mode: 合成實驗＋唯讀 case-level bootstrap；未擬合實測目錄、未開 test、未改 params／凍結規格模型公式、未宣稱預測能力
---

# covariate-ETAS log-link 重設計＋boost_amp case-block bootstrap（2026-12-24 補充執行）

**判定：兩項各自給出一致的負面結論。(i) log-link 單參數重設計後，γ 仍不可辨識——參數化不是瓶頸，資訊量才是；covariate-ETAS 線建議撤案。(ii) boost_amp 邊界解（選定點 vs 現候選）之 case-block bootstrap CI 全部跨 0——不滿足「CI 下界 >0」之續議門檻；替代參數化建議不立案。**

## 1. covariate-ETAS log-link 單參數重設計（建議項 (c)）

腳本：`破專題/pipeline/src/52_slowslip_loglink_etas.py`（新增；與 51 同 seed=`20261224`、同模擬過程、同 80×2 sims；僅推論參數化改為 μ(t)=μ0·exp(γ·S(t))，γ 連續最佳化、bounded 於 [−4, 4]、grid 掃＋refine）。輸出 JSON：`pipeline/data/precursor_triad/slowslip_loglink_etas.json`（gitignored）。

**注意**：推論在加性真值世界（生成端為 1+β·active）下以 log-link 進行，屬輕微 mismatch——如實標示；但 null 下無訊號之 γ̂ 應以 0 為中心之直覺不變。

| 情境 | γ̂ 中位 [p10, p90] | mult_at_peak 中位 | 2ΔlnL 中位 [p10, p90] | alarm@自身 emp-p95′ |
|---|---|---|---|---|
| β_true=0（null） | **0.99** [0.26, 4.00] | 2.68 | 13.73 [0.90, 84.62] | 0.05（=p95′ 定義） |
| β_true=1.5（注入訊號） | **2.16** [1.46, 4.00] | 8.64 | 131.56 [37.09, 285.20] | **0.6375** |

經驗 null p95′ = **106.38**（本檔自身 null 重跑值；依 _17-7 採納規格不援用 118.81，兩值僅為同一退化族之不同抽樣實現）。γ̂ 在 null 下中位 0.99、p90 撞上界 4.0；注入訊號下貼上界。**與洗牌診斷（_17-2 §2，seed 777）一致：改參數化救不回可辨識性。**

解讀：
1. null 下 γ̂ 系統性偏離 0 ⇒ 估計量無一致性（profile 似然平坦，maximizer 隨機遊走並撞界），檢出只能當弱證據；與 51 的 grid 結果（β̂ 中位 2.0、真值 1.5 時 8.0 撞頂）同型失敗。
2. 2ΔlnL 之 null 中位（13.7）略升於 51（12.8），alarm@emp 0.6375（信號端）亦未優於 51 的 0.5375 之量級；沒有實質增益。
3. **建議：covariate-ETAS 線撤案**。若日後欲重啟，最低條件：(a) 取得台灣 SSE/tremor 實測目錄（需中研院／NTNU 授權）；(b) 先做 power analysis（目標：β_true=0.5、80% power 之所需年數）；(c) null 一律同管線重跑；(d) 不得援用本輪任何數字。

## 2. boost_amp 選定點 vs 現候選之 case-block bootstrap（續議門檻檢查）

腳本：`破專題/pipeline/src/53_boost_amp_case_bootstrap.py`（新增；唯讀分析 `pipeline/data/fit_early_expanded/` 之既有輸出；row 對齊逐列校驗 passed；未重跑擬合、未改任何檔案）。比較組：選定 (α=1.2, yd=1.0, A=0.03, ll=23,651.43) vs 現候選 (α=1.2, yd=0.1, A=0.1, ll=23,520.19)；Δ=**+131.24 lnL**（283 正／290 負；mean +0.229/case）。ChiChi 敏感度：移除 cases 135／136／137（主震 idx 45）後淨值 **= +438.75**（與 _17-3 之 +438.7 一致）。

| bootstrap | 中位 ΔlnL | 95% CI | P(ΣΔ>0) |
|---|---|---|---|
| naive resample | 181.59 | [−967.75, +906.58] | 0.642 |
| block=10 | 171.47 | [−568.77, +666.54] | 0.704 |
| block=25 | 162.36 | [−489.84, +647.02] | 0.712 |

10,000 次 resample（seed 20261224）；case 序即時間序（case_0..case_572），故採 moving-block bootstrap 保留局部時間相依。

解讀：
1. 三種 bootstrap 之 CI **全部跨 0**，不符續議門檻「bootstrap CI 下界 >0」；移除 ChiChi 後之微增益（+0.77 lnL/case）仍在雜訊層級。
2. **boost_amp 替代參數化不建議立案**——前置 CI 檢查未過；log A／固定 α／乘積化等建議保留於 _17-3 作為文件記錄，不啟動工作流。
3. _10／_17-3 已指出 CV 兩輪 Δval 皆負（−41.6／−138.5）；bootstrap 結果與之方向一致。

## 3. 圍欄聲明

未開 test；未改 params／凍結規格／模型公式；未擬合實測目錄；未對外發布；未宣稱預測能力；破專題本輪新增 `52_slowslip_loglink_etas.py`、`53_boost_amp_case_bootstrap.py`、`54_parse_cwa_disaster_table.py`，local commit `547274e`（分支 `codex/verify-p0p1`，無 remote、不 push）；pipeline/data 全 gitignore。
