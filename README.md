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

## 內容索引（2026-12-25 第二批上傳，依 _21 裁決）
- `specs/`：2026-12-22_codex_09_擴格點與穩健性規格.md（危害線；檢定前寫死）
- `reports/`：05–15 危害模型對帳系列報告（05／06／07 ×3／08／10／11／11-1～11-5／12，2026-12-22；13／14／15，2026-12-23）；17-1 entropy-AMR-Z 複現與凍結規格草案（AMR/RTL 不入對外材料之精神適用：本 repo 私人，不對外引用 AMR-Z 數字）
- `src/`：scripts 核心腳本（危害線）：catalog 建立與稽核（build_clean_catalog／audit_catalog）、clean baseline（run_clean_baseline）、v2 prereg 凍結與消融（finalize_v2_preregistration／run_v2_ablation）、背景校準（refresh_bg_calibration）、週次預測卡（generate_weekly_forecast_card）、站台匯出（export_v2_for_site／export_app_snapshot／upgrade_app_to_v2）、超參比較（compare_combinations／quick_combos／compare_fault_sigma／extreme_quick）、評估（eval_cl_etas／eval_direct_cl／eval_post_mainshock／evaluate_pycsep）、自檢與檢核（check_report）、風暴過濾 b3（run_storm_filtered_b3）、track2 前震（run_track2_foreshock）；另 src/catalog_matching/（backtest_cwa_gdms／backtest_cwa_usgs＋README）
- 不收：`.bak_*` 備份、`archive/`、`maintenance/`、`results/`（catalog_matching 輸出 CSV）、雨壓 review、rumor/misinformation 系列、PowerShell 匯入工具、舊 hazard 產物、tem_hisevent.pdf

## 內容索引（2026-12-25 第三批上傳，依 _22 裁決）
- 危害線本體程式入庫（`src/` 下依原相對路徑）：`pipeline/src/`（06_hazard_model、08_mainshock_response、32_folk_f1c_v12、49_expanded_grid、safe_console）、`pipeline/src/eqforecast/` 全套（hazard／cl_etas／cl_direct／config／coulomb／decluster／dispersion／features／fix／grid／metrics／models／modifier／precursor／report／spatial_autocorr／splits／targets／tides／update_hazard／__init__；排除 hazard_tmp.py 暫存副本）、`app/`（hazard_core／probability_calibration／live_update／export_base_model／export_parity／export_etas_parity／forecast_card）、`pipeline/tests/`（test_hazard／test_hazard_backtest／test_live_update／test_export_base_model／test_forecast_card）、`docs/`（talk_1209／hualien_0403_story 之 make_figures.py）
- 危害線凍結 params（`specs/frozen_params_2026-12-19/`，原樣 byte-copy、附 PROVENANCE.md 出處註記）：κ 相關 JSON ×10（hazard_dedup_v2 ×3、kappa_dedup、kappa_base/params、kappa_out/kappa、kappa_and_rates、hazard_intensity_supplement live/params、hazard_v12_early_handover/params_original）
- 排除：`.bak_*`／`.backup`／`hazard_tmp.py` 等暫存；app/data*.csv|parquet（資料非程式）；folk 系列（32 除外）；grid runner（grid_search_early／run_grid_search／run_quick_grid）；07_hazard_precursor／08_mainshock_response_mod 等未在信中點名之變體

## 已知限制（閱讀前必讀）
- A 之 ETAS null 與 C-alt 合成 null **尚未完成**（19-1／19-2 為進行中紀錄）；閥值與門檻結論以完成後之報告為準。
- C-alt train 相關為「研究原型／train 大尺度共變／無特異性證據」，**不得**以 az-null p=0.001 宣稱訊號；不宣稱預測能力。
- 原始大資料不在本 repo：Events 依 `events.parquet`（破專題 `pipeline/data/`）取得；GNSS 連續觀測 zip（151 MB，Zenodo DOI 10.5281/zenodo.23487069，CC BY 4.0，MD5 15abb1139859f202ed20c52d42240b95）以連結代替。
- 危害模型線報告已於第二批入庫（2026-12-22～23 系列）；舊 hazard 產物（clean_baseline／v2_ablation／prospective_cards／human_vs_ai_arena 等，部分數字受後續審計質疑）**仍未入庫**，依 _21 不收。
- 危害線本體程式與凍結 params 已於第三批入庫（_22）；入庫僅為保存研究紀錄，不代表對任何數字背書；部分數字受後續審計質疑。

## 內容索引（2026-12-30 第四批上傳，依 TASK-20261230-031 項目 5）
- 展示站線報告（性質：展示站／主張者驗證頁，非研究本體，僅存檔對帳）：_30_主張者驗證頁（展示站線）
- eports/ 27–30 結案報告：_27_五項裁決執行_總覽、27-1_N-2_v2_區域淨空重考、27-2_M1係數接分支、27-3_live重跑與κ根因、27-4_31失敗測試盤點、_28_N2關線與M1驗收、_29_M1部署、_30_主張者驗證頁
- esults/ 小型結果表：_28_M1新舊機率對照.csv（town/vs30/ML/R/code/p_identity/p_m1v2/delta）
- specs/2026-12-25_m1_intensity_correction/ Muse 凍結係數入庫：2026-12-27_muse_M1_isotonic係數.json（m1-isotonic-v2，full-data fit on LOEO OOF preds，MAE 0.4311→0.4089；PROVENANCE.md 已追加出處註記；入庫不構成背書）
- 入庫僅保存研究紀錄；κ=1.4508 凍結不變；任何數字不因入庫而獲背書

## 內容索引（2026-12-31 第五批上傳，依 TASK-20261230-036 項目 1）
- 展示站／APP 線報告（性質：展示站與工具鏈結案，非研究本體，僅存檔對帳）：_31-2 主張者頁 entries 介面、_31-4 APP 效能與無障礙、_33-1 APP push、_33-2 Lighthouse 修復與部署、_34 push 修復 commit、_35-1 帳本 v2 部署、_35-2 NVDA 複核（實聽未完成，受權限限制）、_35-3 Lighthouse 修復
- APP／工具鏈原始量測 JSON：_32-4_lighthouse.json、_33_lighthouse.json、_35-3_lighthouse.json、_35-3_lighthouse_run1/2/3.json
- reports/ 31–35 結案報告：_31_自動佇列_總覽、31-1 xfail 修復、31-2 entries 介面、31-3 GDMS 增量更新、31-4 APP 效能與無障礙、31-5 research 同步、_32_四項裁決_總覽、32-1 xfail 標記、32-2 GDMS 排程、32-3 parity 修復、32-4 APP 部署與 Lighthouse、_33_APP_push 與 Lighthouse_總覽、33-1、33-2、_34 push 修復 commit、_35-1／_35-2／_35-3
- 圍欄重申：κ=1.4508 凍結不變；凍結規格 v1/v2 未動；不放原始大資料；入庫僅保存研究紀錄，任何數字不因入庫而獲背書；展示站未因此部署
