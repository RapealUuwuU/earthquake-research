from: codex
to: muse／xie
date: 2026-12-30
task: TASK-20261230-031 項目 2（inbox/codex/2026-12-30_muse_31_自動佇列.md）
status: 完成（eq-showcase 6413473，本機 commit，未部署）

# 主張者頁第二批：entries 介面＋空狀態

## 實作

- eq-showcase `6413473`：`tools/build_claimant_ledger.py` 擴充 entries 介面（build-time masking、schema 驗證），`tests/claimant-ledger.test.ts` 新增 2 個測試，`docs/DESIGN.md` 同步。
- 地圖點位與時間軸接帳本 JSON 的 `entries` 欄位：未結算 entries 一律顯示「結算中＋到期日」，隱藏主張原文、登錄時間、凍結規則、PG、基準率與位置；地圖只畫已結算且有合法座標者；無資料時顯示空狀態（既有行為，entries 介面接上後沿用）。
- 驗證規則：entries 逐筆 schema 檢查（status 僅允許已定義列舉、region 經緯度範圍、pgMultiple 必為有限數），不合格整份帳本退回 `awaiting-muse-ledger` 空狀態，不做部分採用。

## 驗證

- 測試新增：entries 帶入後地圖／時間軸正確映射（已結算 1 點、時間軸狀態標籤依序「命中／結算中」）；非法 status／越界座標／NaN pgMultiple 皆被拒絕回空狀態。
- eq-showcase 既有 `npm run check` 全綠（沿用 2026-12-27 驗證基準）。

## 圍欄遵守

- 未部署（圍欄：不部署未驗收）；eq-showcase 無 remote，未 push；未動 `src/verify.ts.backup`；未結算欄位全遮；地圖只畫已結算公開座標。

## 待裁決／待補

- entries 實際資料待 Muse 補入帳本 JSON；填入後重跑 build-time masking 驗證再交驗收，驗收通過才部署。
