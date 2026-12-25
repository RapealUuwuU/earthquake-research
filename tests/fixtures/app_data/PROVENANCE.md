# PROVENANCE — tests/fixtures/app_data

- 來源：`破專題\app\data\`（2026-12-25 08:56 台北時間複製，未修改）
- 用途：GitHub Actions CI 於乾淨 runner 上重現 pytest 83/83 條件（見 ai-shared-brain reports/2026-12-25_codex_24-3_CI啟用與第四批.md）
- `params.json`：複製當時已由 Xie 核准補上 top-level `catalog_end: "2026-09-30 23:52:27.130000"（等於 event_quality.time_max；純日期字串會被解析為 00:00 而導致 export_base_model 判定目錄中 2026-09-30 的事件晚於 catalog_end）`（依目錄實際結束時間 2026-09-30 23:52:27）；保留原 probability.kappa。此為**測試 fixture**，不代表凍結規格 params 本體；凍結規格仍以原專題 app/data/params.json 為準。
- `catalog_base.csv`：中央氣象署地震目錄衍生物（公開資料），1.5 MB。
- 這些檔案僅供 CI/本機測試；不得用於任何預測宣稱。

## 複製前金鑰掃描（2026-12-25，_24 項目 3）
- export_feed.py、mc_mask.py：掃描 ghp_/github_pat_/AKIA/-----BEGIN/xox/AIza/sk-<20+>/eyJ<JWT> 全無命中；唯一 regex 命中為 "risk-app" 子字串（sk- 誤報），非金鑰。
