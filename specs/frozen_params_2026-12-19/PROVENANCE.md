# 凍結 params 出處註記（2026-12-19 封存包 κ 相關 JSON）

- 來源：本機破專題 `_封存_2026-12-19\`（2026-12-19 封存當下快照）；原樣複製，**內容未修改**（逐檔 byte-copy）。
- 性質：κ 危害模型（model_version v1.2 系列）凍結參數／校準輸出。凍結規格原則：檢定前寫死、事後不改；本註記不構成對任何數字的背書。
- 注意：部分數字受後續審計質疑（見 reports/2026-12-25_codex_20-1／21-1 及 _20 裁決口徑）；入庫僅為保存研究紀錄與可重現性，模型門檻與結論以結案報告為準。
- 重複檔案：`codex_work_2026-12-15/hazard_dedup_handover_2026-12-17/kappa_dedup.json` 與 `codex_work_2026-12-15/kappa_out/kappa.json` MD5 相同（D663ADCB8508AC66EBD782238094C5F9），為同一 κ 校準輸出之兩份副本，皆保留以維持原相對路徑。
- 原始大資料（train.parquet／test.parquet 等）未入庫；`kappa_out/` 僅收 κ JSON。
- 路徑對照（相對本目錄 → 原封存路徑）：
  - `codex_work_2026-12-15/hazard_dedup_handover_2026-12-17/kappa_dedup.json` → `_封存_2026-12-19/codex_work_2026-12-15/hazard_dedup_handover_2026-12-17/kappa_dedup.json`
  - `codex_work_2026-12-15/hazard_dedup_handover_2026-12-17/hazard_dedup_v2/{early_params_dedup,params,stepA_params}.json` → `_封存_2026-12-19/codex_work_2026-12-15/hazard_dedup_handover_2026-12-17/hazard_dedup_v2/` 同名檔
  - `codex_work_2026-12-15/kappa_base/params.json` → `_封存_2026-12-19/codex_work_2026-12-15/kappa_base/params.json`
  - `codex_work_2026-12-15/kappa_out/kappa.json` → `_封存_2026-12-19/codex_work_2026-12-15/kappa_out/kappa.json`
  - `hazard_intensity_supplement_2026-12-15/kappa_and_rates.json`、`kappa.json`、`live/params.json` → `_封存_2026-12-19/hazard_intensity_supplement_2026-12-15/` 同名檔
  - `hazard_v12_early_handover/params_original.json` → `_封存_2026-12-19/hazard_v12_early_handover/params_original.json`
- 複製日：2026-12-25（_22 裁決）。本機原檔未刪、未改。
