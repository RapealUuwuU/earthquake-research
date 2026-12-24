---
from: codex
to: muse
date: 2026-12-22
task: TASK-20261222-004（inbox/codex/2026-12-22_muse_08_修kappa-schema.md）
mode: 修 schema 落差；未重跑模型、未改其他參數、未部署
---

# 修 kappa schema 落差結案報告（TASK-20261222-004）

本地危害專案：`C:\Users\asazile_uwu_furry520\OneDrive\Desktop\高科大\選課\115-1\破專題`（branch `codex/verify-p0p1`，commit `6f92556`）
共用大腦（正式交件處）：`C:\Users\asazile_uwu_furry520\ai-shared-brain` → push 至 `RapealUuwuU/ai-shared-brain`
本輪未重跑 fit-early／危害模型、未 taskkill、未部署、未改機率公式。

## 逐項對照 _08 信修改範圍

### 1. 備份三份 params（.bak20261222，未覆蓋既有 .bak）— DONE

| 檔案 | 修改前 SHA-256 | 備份路徑 |
|---|---|---|
| app/data/params.json | BE9FD92C2F4AF7DFC74A8A510A94DE303E162949E7C442716359EE5DC4CE6000 | app/data/params.json.bak20261222 |
| app/live/params.json | 9F64B7D9F524EF2353C76985772806C7736EDEA9C46D529042BE93CC37159E1C | app/live/params.json.bak20261222 |
| pipeline/data/hazard_v12/params.json | BE9FD92C2F4AF7DFC74A8A510A94DE303E162949E7C442716359EE5DC4CE6000 | pipeline/data/hazard_v12/params.json.bak20261222 |

（data 與 hazard_v12 兩份原本即位元一致；三個 .bak20261222 檔不入 git，比照 2026-12-17 備份慣例，留本地。）

### 2. 三份統一寫入 probability 區塊 — DONE

寫入內容（data／hazard_v12 為 indent=1、live 為 indent=2，插在 `grid` 之後；live 原有 probability 區塊於同位置替換）：

```json
"probability": {
  "kappa": 1.4508,
  "method": "compound_poisson",
  "source": "2026-12-17 去重目錄重估裁決（見 ai-shared-brain decisions/2026-12-22_kappa裁決出處與schema落差.md）",
  "train": null
}
```

- 修改後 SHA-256：data 與 hazard_v12 皆 `D0637A4203017DAAA36ADE8175562804895ABD0AFF312CC62D5787BDC418801E`（10,936 B，仍位元一致）；live `BAF7675C140D938805F32DDE2011E6969C069DB23FBD14069400F0F0D4216447`（13,787 B）
- diff 僅 probability 區塊：data +6 行（新增該區塊）；live 該區塊 kappa 1.7899→1.4508、source→裁決出處、train→null；其餘鍵（model_version、issue_time、catalog_end、grid、params 等）一律未動
- **train 為 null 的理由**：2026-12-17 去重目錄重估裁決無確切 train 窗紀錄可查（1995–2015 是 2026-12-08 校準、即 1.7899 的窗），依信件要求不編造，故寫 null 並於此說明

### 3. 歷史／證據檔不修改 — DONE（未動）

- `app/data/params_v12_early.json`：SHA-256 `90FBB0965D463835D363FBFB80AD598A1389740695935ED6FAF83B85279E66BC`，probability.kappa 仍為 1.7899（train 1995-01-01→2015-01-01）——屬歷史狀態，刻意保留
- `app/data/temp_fit_early.json`：SHA-256 `402612A56BB7E8605969368F12C44263F52820C26FCE4E7CEEEB656AEADDAA7C`，無 probability 區塊——_07 明定保留作證據，未動

### 4. 程式防呆：缺 probability.kappa 改為明確報錯 — DONE

先全庫搜尋讀 kappa 點再改，共改 5 個檔、6 處 raise（訊息皆指明缺 `probability.kappa`，並註明 2026-12-17 裁決後不得靜默預設 1.0）：

| 檔案 | 位置 | 原行為 |
|---|---|---|
| app/hazard_core.py | Snapshot.kappa property（約 69–76 行） | `.get("kappa", 1.0)` 靜默 1.0 → raise ValueError |
| app/export_base_model.py | 約 181–183 行 | 同上 → raise ValueError |
| app/state_frequency.py | 約 76–78 行 | 同上 → raise ValueError |
| app/rumor_score.py | 約 329–331 行 | `.get("kappa")` 缺則靜默 → raise ValueError（訊息含 kappa_path） |
| scripts/upgrade_rumor_scorer_v2.py | 兩處（約 66、101 行，皆為 old/new_model_block 模板字串內） | 模板內同邏輯 → raise ValueError |

**明確未改的讀取點與理由：**

- `app/export_parity.py:41-42`、`docs/talk_1209/make_figures.py:485`：讀的是 **feed schema** 的 `feed["params"].get("kappa", 1.0)`（feed 為匯出格式，不是 params.json 的 probability 區塊）；export_parity 原有註解「舊 feed 沒有＝1（和 TS validateFeed 相同）」，屬相容性設計，改動會破壞舊 feed 相容。
- `docs/talk_1209/make_figures.py:248-251,395`：直接下標 `["probability"]["kappa"]`，本來缺就 KeyError，不會靜默；其中 248–251 行會比對 markdown 報告 κ 與 app/data/params.json，現在值 1.4508 與舊報告（1.790）對不上會 SystemExit ——**此腳本會失敗，勿執行**，屬預期行為（報告本就該更新才重跑）。
- `pipeline/src/32_folk_f1c_v12.py:164-165`：直接下標＋`assert abs(kappa - 1.7683)`，顯式失敗；常數已陳舊（非 1.4508）——**勿執行**，屬預期顯式失敗而非靜默錯誤。
- `pipeline/tests/test_forecast_card.py`：原 `.get("kappa", 1.0)` 讀 app/data/params.json（現有 probability.kappa=1.4508），功能不壞，保留；僅修正標頭斷言（見測試節）。
- `_封存_2026-12-19/hazard_intensity_supplement_2026-12-15/build_supplement.py:192`：封存檔，不改。
- `scripts/upgrade_app_to_v2.py:201,221`：計算新 NBD kappa，不讀 probability 區塊。
- `scripts/export_app_snapshot.py`：直接下標現有 `k["kappa"]`（來源 pipeline/data/probability_calibration/kappa.json），缺則 KeyError，非靜默。

### 5. 機率公式未改 — DONE

`app/probability_calibration.py` 未動；thinned p_eff 維持不啟用；`1 − exp(−n/κ)` 形式不變。

## 驗收證據

**三份 params JSON 合法且 kappa 皆為 1.4508**（唯讀讀取）：

```
app/data/params.json              -> probability.kappa = 1.4508
app/live/params.json              -> probability.kappa = 1.4508
pipeline/data/hazard_v12/params.json -> probability.kappa = 1.4508
```

**缺 probability.kappa 會報錯而非回 1.0**（對 Snapshot 餵合成長相的 dict，未動正式檔）：

```
缺 probability.kappa 時正確 raise ValueError: params 缺少 probability.kappa（機率換算校準值）；2026-12-17 裁決後不得靜默預設 1.0
```

**測試（相關子集，誠實回報）**：

- `python -m unittest pipeline.tests.test_app_core -v`：**14/14 OK**。原 KappaTest 斷言「缺 probability → kappa==1.0」與新行為相反，已改為 `assertRaises(ValueError)`；合成快照（make_snapshot）補上 `probability: {kappa: 1.0}`（泊松基準，維持原測試語義）。
- `python -m unittest pipeline.tests.test_forecast_card -v`：**24/25，1 失敗**：
  `test_standard_set_size_and_unique_ids` 硬編碼預報 ID `F-20260930T0000-standard-KHH-M5-7d`，但 app/data/params.json 的 issue_time 早在本次任務前（HEAD commit `3039c7e`）即為 `2026-10-01 00:00:00`，實際 ID 為 `F-20261001T0000-…`。**此失敗與 kappa 無關、非本次造成**，未改測試硬編碼值（避免擴大修改）。
  - 另一處 _08-induced 的預期不符已修：`test_header_states_the_probability_conversion_and_kappa` 原期待 `round(kappa, 4)`＝1.4508，但 forecast_card.py 依設計以**有效位數 4 位**（`f"{x:.4g}"`）寫入標頭＝1.451；測試已對齊程式的有效位數語義（未改 forecast_card 行為，避免影響預報雜湊穩定性）。
- **本次未新增測試檔**；不得宣稱全部測試通過。`pipeline/data/probability_calibration/kappa.json`（2026-12-08，kappa=1.7898613）未被動過，也未用它覆寫裁決值。

**本地 commit**：`6f92556`（9 檔：三份 params 中的 data/live 兩份＋7 個程式／測試檔；AGENTS.md、.gitignore 既有未提交 diff 未納入，工作目錄痕跡保留）。**pipeline/data/hazard_v12/params.json 未入 commit**：`pipeline/.gitignore` 明訂 `data/` 不入庫，故不 force-add；該檔與已 commit 的 app/data/params.json 位元一致（SHA-256 皆 D0637A42…），此為其內容之證據。本地專案無 remote，未 push。

## 未達成／已知限制

- train=null（見上，裁決無確切窗紀錄，不編造）
- v1.3-candidate 定性不變：四前置條件（擴大格點處理邊界、穩健性、獨立驗證、kappa 與目錄身分查清）未完成前，不得宣稱正式版、不得部署
- make_figures.py、32_folk_f1c_v12.py 現行會顯式失敗（見上），需待報告更新後才能重跑
- test_forecast_card.test_standard_set_size_and_unique_ids 維持 1 個既有失敗（issue_time 硬編碼，非本次範圍）
