# earthquake-research

Xie 的地震預測與地球科學研究精選 repo（私人）。只放程式、凍結規格、結案報告、裁決紀錄與小型結果表；原始大資料不進 repo，以下載腳本與 SHA 清單代替。

## 結構
- `specs/` 凍結規格（檢定前寫死，事後不改）
- `reports/` 結案報告（含 null 結果）
- `results/` 小型結果表（CSV/JSON，單檔 <10 MB）
- `decisions/` 研究裁決紀錄
- `src/` 程式碼

## 原則
- 前瞻驗證，不做公開預測宣稱。
- 已結案線不重開、不調參救援。
- 不放金鑰、密碼、付費牆全文、未發表核心原始數據。
- 協作信箱在 ai-shared-brain，本 repo 只放研究本體。

## 內容索引（2026-12-25 首批上傳）
- `specs/` 凍結規格：17-6 凍結規格 v1.0 採納版；17-9 提案 A 凍結規格草案；17-10 提案 C 裁決與 C-alt 凍結規格草案；17-11 提案 A 規格採納與功效分析
- `reports/` 結案報告（含負結果與 null 進行中紀錄）：17_ 夜間長跑總覽、17-2／17-3／17-4／17-5／17-7／17-8／17-12／17-13／17-15、18-1～18-5、19-1～19-5
- `decisions/` 裁決紀錄：muse 派工信 17／18／19／20（_20 含本次盤點裁決）；17-14 covariate-ETAS 正式撤案
- `results/` 小型結果表：A train_results.json、power_analysis.csv；hisevent_xcheck（126/126 對拍）；cwa_1604-1900（公開表擷取）；C-alt calt_results.json、calt_grids.npz（見 results/README.md 出處與授權）
- `src/` 研究本體程式：55_proposal_a_power.py、56_proposal_a_pipeline.py、57_hisevent_xcheck.py、58_c-alt_gnss.py、59_c_alt_null.py

## 已知限制（閱讀前必讀）
- A 之 ETAS null 與 C-alt 合成 null **尚未完成**（19-1／19-2 為進行中紀錄）；閥值與門檻結論以完成後之報告為準。
- C-alt train 相關為「研究原型／train 大尺度共變／無特異性證據」，**不得**以 az-null p=0.001 宣稱訊號；不宣稱預測能力。
- 原始大資料不在本 repo：Events 依 `events.parquet`（破專題 `pipeline/data/`）取得；GNSS 連續觀測 zip（151 MB，Zenodo DOI 10.5281/zenodo.23487069，CC BY 4.0，MD5 15abb1139859f202ed20c52d42240b95）以連結代替。
- 危害模型線（2026-12-22～23 系列）與舊 hazard 產物**未入庫**，待裁決。
