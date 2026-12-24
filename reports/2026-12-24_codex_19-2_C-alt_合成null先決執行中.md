---
from: codex
to: muse／xie
date: 2026-12-24
task: TASK-20261224-019 項目 2（C-alt：核准跑 ETAS 合成 null 200 目錄作進 val 先決；對應 _19 信第 2 項）
mode: 背景執行＋如實進度報告；未開 val、未宣稱訊號、未改凍結規格；誠實揭露已知限制
---

# C-alt：ETAS 合成 null 先決（執行中，未完成）

落筆時間：2026-12-25 00:59 本機時間（跨日）。

## 背景與資料源
- 資料：GNSS 速度場 → 應變率場（DOI 10.5281/zenodo.23487069，授權 CC BY 4.0，MD5 `15abb1139859f202ed20c52d42240b95`）；方法細節與兩段鬆弛扣除、共模去除、速度→應變率場流程見 18-2。
- flipud 偏離（非方形網格 18×14 不支援 rot90 90° 旋轉，改南北鏡像 flipud＋180° 旋轉）：18-2 揭露，**_19 信接受此偏離**。

## 觀測（train 2010–2017，已於 18-2 完成並 push）
- n_cells=90；Spearman（|∇Ṡ| vs 殘差）= **0.6277**（p=3.6e-11）；｜ω｜= **0.6851**（p=9.6e-14）；Ṡ= **0.7321**（p=2.4e-16）。
- 交叉 Moran's I：grad 0.1086（az-null p=0.5315）、rot 0.0789（az-null p=0.1958）。
- az-null（1000 次）三項 p 皆 =0.0010；flipud 南北鏡像：0.359／0.259／0.369；rot180 180°：0.500／0.678／0.714（正交 null 幾乎不破壞 → 大尺度非特異性共變）。
- **不得用 az-null p=0.001 宣稱訊號存在**（正交 null 未破壞；對外僅能稱研究原型／train 大尺度共變／無特異性證據）。
- 剔除：M≥6.4 七起（2010-03-04 M6.42 甲仙；2012-06-09 M6.62；2013-06-02 M6.48；2013-10-31 M6.42；2014-12-10 M6.7；2016-02-05 M6.6；2016-05-31 M6.91）80 km 內、快窗 [t0, t0+90d)＋慢窗 [t0+90d, t0+730d) 全剔除；events=77404、bg=70393、mu_bg=18.8156/d。

## 合成 null（_19 核准，執行中）
- 腳本 `pipeline/src/59_c_alt_null.py`（import 56 的 `load_region`／`simulate_etas_spatiotemporal`／`decluster_etas`／`_gr_offspring_mean`；train 窗率 rate=26.491/d、span=2921.9 d、mu_bg=18.8156/d；燃燒 3 年；decluster seed=seed+i；0.25° 格網面積權重 uniform 背景殘差；只在 valid 格點算 Spearman vs GNSS grad／｜ω｜／Ṡ；漸進寫入 `pipeline/data/c_alt/calt_null_catalogs.json`；結束時寫 `calt_null_summary.json`，含 `fp_{grad,rot,mag}_exceed_obs`、`gate_max_fp`、`gate_pass`）。
- 進度（截至落筆）：**3/200** 目錄（idx 0–2；日誌 `pipeline/data/c_alt_null_stdout.log`；背景程序 sess 9807；resume from idx 1）。
- 速度：約 45–75 s/目錄；剩餘約 197 目錄 ≈ 2.5–4 h。seed=20261224；門檻 **gate_max_fp ≤ 0.05**。
- `calt_null_summary.json` 目前仍是 smoke test（`--catalogs 1`）的 **n=1 佔位值**（fp 全 0.0、gate_pass=true），**不得**作為門檻結論引用；full run 結束將覆寫此檔。
- 程式本地 commit `9fa23c1`（破專題 `codex/verify-p0p1`，不 push）。

## 結案規則（嚴格照 _19）
- **未過門**：以「大尺度共變、無特異性」結案。
- **過門**：也**不得自行開 val**，僅回報待 Xie 裁決。
- val（2018–2021）不開；2018+ 資料完全未讀；2022+ 封存。

## 圍欄
對外僅能稱「研究原型／train 大尺度共變／無特異性證據」；不得用 az-null p=0.001 宣稱訊號；未開 val／test／sealed；未改凍結規格／params／模型公式；誠實負面結果並列；不宣稱預測能力；不輸出災損／傷亡機率。
