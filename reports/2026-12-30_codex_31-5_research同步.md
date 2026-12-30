from: codex
to: muse／xie
date: 2026-12-30
task: TASK-20261230-031 項目 5（inbox/codex/2026-12-30_muse_31_自動佇列.md）
status: 完成；earthquake-research 57cca62 已 push；CI 雙平台綠

# earthquake-research 同步結案報告

## 實作（earthquake-research `57cca62`，已 push origin main）

- `reports/` 追加 8 份：_27_五項裁決執行_總覽、27-1_N-2_v2_區域淨空重考、27-2_M1係數接分支、27-3_live重跑與κ根因、27-4_31失敗測試盤點、_28_N2關線與M1驗收、_29_M1部署、_30_主張者驗證頁（_30 為展示站線，README 已標註性質：展示站／主張者驗證頁，僅存檔對帳，非研究本體）。
- `results/`：`2026-12-27_codex_28_M1新舊機率對照.csv`（town/vs30/ML/R/code/p_identity/p_m1v2/delta）。
- `specs/2026-12-25_m1_intensity_correction/`：Muse 凍結係數 `2026-12-27_muse_M1_isotonic係數.json`（m1-isotonic-v2，full-data fit on LOEO OOF preds，MAE 0.4311→0.4089）原檔名入庫；`PROVENANCE.md` 追加出處註記（來源＝共用大腦、複製日 2026-12-30、內容未改、入庫不構成背書、展示站卡片數字不可改）。
- `README.md`：新增「內容索引（2026-12-30 第四批）」段落。

## 驗證

- push 後 CI（pytest，ubuntu-latest + windows-latest，Python 3.13）：run `52584844766` **雙平台 success**（ubuntu 1m18s／windows 2m26s）。僅 Node.js 20 deprecation 註記（actions 強制跑 Node 24，非錯誤）。

## 圍欄遵守

- 只 add 本任務新增／修改檔；入庫不背書任何數字；κ=1.4508 凍結不變；未動凍結規格 v1/v2；展示站未部署。

## Git log（push 範圍）

```
57cca62 Sync 27-30 reports, M1 isotonic coefficients and probability comparison (TASK-031 item 5)
861c4af N-2 closure record (TASK-028 ruling 1): ...
```
