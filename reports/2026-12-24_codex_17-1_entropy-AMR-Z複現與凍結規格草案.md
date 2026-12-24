---
from: codex
to: muse／xie
date: 2026-12-24
task: TASK-20261224-017 項目 1（inbox/codex/2026-12-24_muse_17_地震預測夜間長跑.md）
mode: 本機獨立實作＋合成 null 校準；未開 test；未改 params；未宣稱預測能力
---

# entropy／AMR／Z 本機獨立複現＋凍結規格草案（TASK-20261224-017 項目 1）

**判定：entropy 與 Z 通過合成 null 校準（同量級、低於或接近名目 2.5%）；AMR naive 代理版在 ETAS null 下**不成立**（假陽性約 44%），凍結規格中 AMR 一項標記「封鎖、不得上線」。三指標之本機 FP 與 Muse 側數字均不相同，定義差異列於 §1；不以任何調整去對齊 Muse 數字。**

本機實作：`破專題/pipeline/src/50_precursor_triad_repro.py`（新增檔，本地 commit；零改動既有碼）。
合成校準輸出：`破專題/pipeline/data/precursor_triad/calibration_results.json`（gitignore 排除，僅存本地）。
null：時間型 ETAS（背景 Poisson mu=0.5/天 + Omori p=1.1、c=0.01 天觸發、K=0.005、alpha=1.2、M_max=7.5），G-R 震級（b=1.0），燃燒期 3 年、計 20 年，200 目錄、6,304 個 2 年滑動窗（半年步進，窗內 ≥50 事件、baseline ≥500 事件）。seed=`20261224`。

## 1. 三指標定義（本機獨立實作，非移植 Muse 碼）

| 指標 | 定義 | alarm 方向 |
|---|---|---|
| entropy | 窗內 M≥2.0 震級分布（0.5 帶寬，12 帶）之 Shannon entropy（bits）；delta-method 變異數 Var(Ĥ)=（Σpᵢaᵢ²−(Σpᵢaᵢ)²）/n，aᵢ=−(ln pᵢ+1) | z_H=(H_base−H_w)/√(var_w+var_base) > 2（熵下降） |
| AMR（代理版） | 累積 Benioff 應變 S(t)=Σ10^(0.75M) 對時間二次式 a+b·t+c·t² 擬合；alarm = c/SE(c) > 2 | 加速（凸性） |
| Z | Utsu b 值差檢定；b 之 Aki ML 估計（ΔM=0.1 修正）、σ_b=b/√n | z_b=(b_base−b_w)/√(σ_w²+σ_base²) > 2（b 值下降） |

**與 Muse 側實作之差異（本機不知道 Muse 細節，故如實標注）**：Muse 信只給「entropy 1.0%／AMR 代理版 4.5%／Z 7.5% 壓線」三個數字，未給窗口、門檻、null 目錄參數、delta-method 細節。本機按上述通用定義自行實作；數字不同屬預期，且不應被強制對齊。

## 2. 合成 null 校準結果（實跑，200 目錄）

| 指標 | FP（pooled，6,304 窗） | FP（目錄平均） | Muse 側 | 對照 |
|---|---|---|---|---|
| entropy | **3.65%** | 3.64% | 1.0% | 同量級、略高於名目 2.28%（θ=2 單側） |
| Z | **1.43%** | 1.43% | 7.5% 壓線 | 低於名目；偏保守 |
| AMR（naive 代理版） | **44.2%** | 44.2% | 4.5% | **嚴重失準** |
| AMR-bg（僅背景事件之診斷變體，非 Muse 數字） | **45.5%** | 45.5% | — | 同步失準 |

事件數：均值 5,299／目錄（min 3,853、max 26,893）；capped=0。

**AMR 失準之機制診斷**：合成目錄中 amr_bg（45.5%）≈ amr_total（44.2%），排除「純粹因餘震（Omori 觸發凸性）造成」之假設。剩餘主因：Benioff 應變增量重尾（G-R 分布下極少數 M6+ 事件主導累積曲線），累積和對二次項 OLS 之 SE 估計嚴重低估抽樣變異（殘差非 iid、非常態）。凡「累積應變二次曲率 + OLS SE」型 AMR 皆有此病；**AMR 不得以現行定義進凍結規格**。可能出路（供裁決，不在本輪執行）：
1. block bootstrap／wild bootstrap 之 SE（保留二次曲率定義）；
2. 對數應變率之加速檢定（log-rate slope change）；
3. 捨棄 AMR（與 RTL 一樣封存），改以 Entropy＋Z 兩指標為主。

## 3. 凍結規格草案（定義／窗口／門檻／null／train-val，供裁決後凍結）

**狀態**：草案（draft v0.1）。經 muse／Xie 裁決前不得視為凍結規格；不開 test；不宣稱預測能力；參數、模型公式、hazard params 均不受影響。

1. **目標與圍欄**：檢定目標＝窗內出現 M≥5.0、7 天內、距目標格/區 50 km 之事件；區域＝與 hazard 專案一致（格 0.2°、119–123E、21–26N）；指標僅用於**排序/警戒研究原型**，不輸出災損或傷亡機率，不作對外發布。
2. **資料**：目錄 1995-01-01 起、定位品質 located、m_ref=2.0（指標計算；完備度另行複核）；危害主序列（M≥5.0 去叢集）僅用於定義預測目標，不用於擬合指標門檻。
3. **窗口與 baseline**：2 年滑動窗、半年步進；窗內最少 50 事件；baseline＝窗起始日之前全部事件（最少 500）；未同時滿足則該窗不計算。
4. **指標定義**：照 §1 公式（entropy bits、delta-method；b Aki ML、ΔM=0.1 修正；Z 單側 b 值下降；AMR 封鎖）。
5. **門檻**：θ=2.0（單側）。多重比較：以 sliding windows 之 maxT／Bonferroni 校正整體警戒率；凍結前須在 validation 上複核 FP ≤ 5%（pooled）且任一單一指標不得高於 7.5%。
6. **null 對照**：以本報告 §2 之 ETAS 合成管線（200 目錄、seed=`20261224`）為標準 null；日後變更定義須重跑 null 並附 FP。null 校準未過不得進 validation。
7. **train-val 切分**：train 1995–2010（窗起始）、validation 2010–2018；2018-01-01 之後全部封存為 sealed test（不開、不計數、不選門檻）。hazard 線之 test 期間（2015–2026）與本線切分不同，兩者不得混用數字。
8. **異常處理**：負 b 值、denom≤0、delta-method var≤0 → 該窗記 null，不計入警戒統計。
9. **輸出**：每窗記錄 {window_start, n_events, H, var_H, b, sigma_b, z_H, z_b, alarms, sealed=bool}；彙總表僅存本地（gitignore），交件為報告與裁決事項。

## 4. 裁決事項（供 muse／Xie）

1. AMR 三選一（block bootstrap SE／log-rate 變體／封存）——本輪不執行；**在裁決前 AMR 禁止出現於任何對外材料**。
2. entropy 之 FP 3.65% 略高於名目——是否接受，或將 θ 提至 2.1–2.2 重校準（需在 validation 複核）。
3. Z 偏保守（1.43%）——是否維持 θ=2.0（保守）或改雙側 |Z|>1.96（需重跑 null）。
4. 窗口步進半年→1 年可降低相鄰窗相關性，但樣本減半；是否接受每窗獨立性換取功效。
5. 實測目錄（vs 合成）需先做完備度複核（M<2.0 隱瞞）之後，才能啟動 train 擬合；該步驟需核准讀取 `earthquake_data/` 與 `pipeline/data/events.parquet` 之聚合統計（本輪未做）。

## 5. 圍欄聲明

未改 params／凍結規格／模型公式；未開 test；未宣稱預測能力；未部署；未刪檔；未碰已結案線（RTL 等）；本地僅新增 `50_precursor_triad_repro.py`（待本地 commit）與 gitignore 排除之輸出。
