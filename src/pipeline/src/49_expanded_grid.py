"""TASK-20261222-010（_10 信）：擴格點執行器。只做算力面，不改 params、不部署。

方法（避免逐次重跑格點）：先把每個（主震 × 延遲）case 的逐格點泊松對數概似
寫成 case-level 矩陣（573 cases × 126 評估點，含每案例所屬主震序列 id），
drop / LOO / bootstrap / 滾動 CV 全部由矩陣加總重抽。矩陣與 seed 一併保存。

階段：
- --phase time    ：計時 2 個已知點（候選 / 最差），外推 126 點所需牆鐘（不落盤）
- --phase grid    ：平行跑 125 格點 + A=0 對照（不參與選點），逐點落 CSV，最後組 ll 矩陣
- --phase analysis：由矩陣做選點 / drop / LOO / bootstrap / 滾動 CV，寫 selected.json 等
- --phase test    ：test 終審一次（只讀，不選點），寫 test_final.json

輸出目錄：pipeline/data/fit_early_expanded/（受 pipeline/.gitignore 的 data/ 排除，不入庫）
"""
import argparse
import json
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import safe_console  # noqa: E402,F401
import importlib
_m08 = importlib.import_module("08_mainshock_response")
from eqforecast import hazard as hz  # noqa: E402

BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "pipeline" / "data" / "fit_early_expanded"
PARAMS_JSON = BASE_DIR / "app" / "data" / "temp_fit_early.json"  # v1.2 候選 params（alpha=1.2, yd=0.1, A=0.1）
EVENTS = BASE_DIR / "pipeline" / "data" / "events.parquet"

ALPHAS = [0.8, 1.0, 1.2, 1.4, 1.6]
YOUNG = [0.05, 0.1, 0.2, 0.5, 1.0]
AMPS = [0.03, 0.1, 0.2, 0.5, 1.0]
GRID = [(a, y, A) for a in ALPHAS for y in YOUNG for A in AMPS]  # 125
CONTROL = (1.0, 0.5, 0.0)      # A=0 單點對照，不參與選點
POINTS = GRID + [CONTROL]      # 126 評估點
OLD = (1.0, 0.5, 0.1)          # 舊值（v1.2 繼承組）
CAND = (1.2, 0.1, 0.1)         # 現候選（v1.3-candidate）
DEEPEST_OLD_LL = 22369.964559995777  # temp_fit_early.json 27 點中舊值 lnL（對帳用）
BOOT_SEED = 20261222
N_BOOT = 1000

_G = {}


def log_pid(msg):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "pids.log", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} pid={os.getpid()} {msg}\n")


def load_train_cases(events_path=EVENTS):
    events, _ = hz.load_events(str(events_path))
    grid = hz.Grid()
    base = json.loads(PARAMS_JSON.read_text(encoding="utf-8"))
    mains = _m08.select_mainshocks(events, grid, "1995-01-01",
                                    pd.Timestamp("2015-01-01") - pd.Timedelta(days=7),
                                    min_m=5.0, shallow_only=True)
    cat = hz.Catalog(events, grid, base["params"]["m_ref"])
    cases = _m08.build_cases(cat, grid, mains)
    return events, grid, base, mains, cat, cases


def _init(events_path, m_ref, cases):
    events, _ = hz.load_events(events_path)
    _G["cat"] = hz.Catalog(events, hz.Grid(), m_ref)
    _G["cases"] = cases
    log_pid("worker init done")


def _point(args):
    base, alpha, yd, amp = args
    prm = hz.HazardParams(**{**base, "alpha": alpha, "young_days": yd,
                             "deep_km": _m08.DEEP_KM, "boost_amp": amp})
    pred = _m08.predict_cases(_G["cat"], _G["cases"], prm)
    return alpha, yd, amp, pred


def phase_time():
    t0 = time.perf_counter()
    events, grid, base, mains, cat, cases = load_train_cases()
    t_load = time.perf_counter() - t0
    obs = np.array([c["obs"] for c in cases])
    print(f"load+build：{t_load:.1f}s；訓練期淺層主震 {len(mains)} 個、case {len(cases)} 個；obs 總和 {obs.sum():.0f}")
    for label, pt in (("候選(1.2,0.1,0.1)", CAND), ("最差(0.8,0.1,0.1)", (0.8, 0.1, 0.1))):
        prm = hz.HazardParams(**{**base["params"], "alpha": pt[0], "young_days": pt[1],
                                  "deep_km": _m08.DEEP_KM, "boost_amp": pt[2]})
        t = time.perf_counter()
        pred = _m08.predict_cases(cat, cases, prm)
        el = time.perf_counter() - t
        ll = float(_m08.case_ll(pred, obs).sum())
        print(f"{label}：{el:.1f}s  ll={ll:.2f}  pred/obs={pred.sum()/obs.sum():.3f}")


def phase_grid():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_pid("phase grid start")
    events, grid, base, mains, cat, cases = load_train_cases()
    mains.to_csv(OUT_DIR / "train_mains.csv", encoding="utf-8-sig")
    obs = np.array([c["obs"] for c in cases])
    np.save(OUT_DIR / "obs.npy", obs)
    np.save(OUT_DIR / "case_seq.npy", np.array([c["main"] for c in cases]))
    jobs = [(base["params"], a, y, A) for (a, y, A) in POINTS]
    print(f"評估點 {len(jobs)} 個（含 A=0 對照 1），workers=6", flush=True)
    csv_path = OUT_DIR / "expanded_grid_results.csv"
    preds = {}
    done = 0
    with ProcessPoolExecutor(max_workers=6, initializer=_init,
                             initargs=(str(EVENTS), base["params"]["m_ref"], cases)) as ex:
        futs = {ex.submit(_point, j): j for j in jobs}
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            f.write("alpha,young_days,boost_amp,ll,pred_over_obs,median_log2_ratio,control_no_boost\n")
            for fut in as_completed(futs):
                try:
                    a, y, A, pred = fut.result()
                except Exception:
                    log_pid("WORKER FAILED:\n" + traceback.format_exc())
                    raise
                preds[(a, y, A)] = pred
                ll_cases = _m08.case_ll(pred, obs)
                row = (f"{a},{y},{A},{ll_cases.sum():.6f},{pred.sum()/obs.sum():.6f},"
                       f"{np.median(np.log2((pred + 1) / (obs + 1))):.6f},{int((a, y, A) == CONTROL)}\n")
                f.write(row)
                f.flush()
                done += 1
                print(f"[{done}/{len(jobs)}] alpha={a} yd={y} A={A} ll={ll_cases.sum():.2f}", flush=True)
    wall = time.perf_counter() - t0
    print(f"grid 牆鐘：{wall:.1f}s")
    log_pid(f"phase grid done wall={wall:.1f}s")
    # 組 case-level 矩陣（POINTS 固定順序）
    ll_mat = np.empty((len(POINTS), len(cases)))
    pred_mat = np.empty((len(POINTS), len(cases), 2))
    for i, pt in enumerate(POINTS):
        pred = preds[pt]
        pred_mat[i] = pred
        ll_mat[i] = _m08.case_ll(pred, obs)
    np.savez(OUT_DIR / "case_ll_matrix.npz", ll=ll_mat, pred=pred_mat, obs=obs,
             case_seq=np.array([c["main"] for c in cases]),
             points=np.array(POINTS, dtype=float))
    pts = pd.DataFrame(POINTS, columns=["alpha", "young_days", "boost_amp"])
    pd.DataFrame(ll_mat, columns=[f"case_{i}" for i in range(ll_mat.shape[1])]).assign(
        alpha=pts.alpha, young_days=pts.young_days, boost_amp=pts.boost_amp).to_csv(
        OUT_DIR / "case_ll_matrix.csv", index=False, encoding="utf-8-sig")
    seq = np.array([c["main"] for c in cases])
    seq_ll = np.vstack([ll_mat[:, seq == i].sum(axis=1) for i in range(len(mains))]).T  # (126, 191)
    seq_df = pts.copy()
    for i in range(len(mains)):
        seq_df[f"seq_{i}"] = seq_ll[:, i]
    seq_df.to_csv(OUT_DIR / "sequence_ll_matrix.csv", index=False, encoding="utf-8-sig")
    print(f"矩陣已保存：case_ll_matrix.npz / case_ll_matrix.csv / sequence_ll_matrix.csv")


def cell_index(value, grid_values):
    return int(np.where(np.isclose(grid_values, value))[0][0])


def phase_analysis():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_pid("phase analysis start")
    d = np.load(OUT_DIR / "case_ll_matrix.npz")
    ll, pred, obs, seq, points = d["ll"], d["pred"], d["obs"], d["case_seq"], d["points"]
    mains = pd.read_csv(OUT_DIR / "train_mains.csv")
    n_mains = len(mains)
    obs_sum = float(obs.sum())
    is_control = np.array([tuple(p) == CONTROL for p in points])
    # 每點 train 指標
    metrics = []
    for i, p in enumerate(points):
        preds_i = pred[i]
        metrics.append({
            "alpha": p[0], "young_days": p[1], "boost_amp": p[2],
            "ll": float(ll[i].sum()),
            "pred_over_obs": float(preds_i.sum() / obs_sum),
            "median_log2_ratio": float(np.median(np.log2((preds_i + 1) / (obs + 1)))),
            "control_no_boost": bool(is_control[i]),
        })
    res = pd.DataFrame(metrics)
    # 邊界旗標（新格點邊界）
    edge = {"alpha": (ALPHAS[0], ALPHAS[-1]), "young_days": (YOUNG[0], YOUNG[-1]),
            "boost_amp": (AMPS[0], AMPS[-1])}

    def boundary_hit(row):
        return (row.alpha in edge["alpha"] or row.young_days in edge["young_days"]
                or row.boost_amp in edge["boost_amp"])

    res["boundary_hit"] = res.apply(boundary_hit, axis=1)
    sel_pool = res[~res.control_no_boost]
    ranked = sel_pool.sort_values("ll", ascending=False).reset_index(drop=True)
    best = ranked.iloc[0]
    best_idx = int(np.where((points == [best.alpha, best.young_days, best.boost_amp]).all(axis=1))[0][0])
    old_idx = int(np.where((points == list(OLD)).all(axis=1))[0][0])
    cand_idx = int(np.where((points == list(CAND)).all(axis=1))[0][0])
    old_ll = float(ll[old_idx].sum())
    cand_ll = float(ll[cand_idx].sum())
    delta_old = float(best.ll - old_ll)
    print(f"舊值(1.0,0.5,0.1) ll={old_ll:.2f}（對照 temp_fit_early.json {DEEPEST_OLD_LL:.2f}）")
    print(f"候選(1.2,0.1,0.1) ll={cand_ll:.2f}")
    print(f"最佳（排除對照）：alpha={best.alpha} yd={best.young_days} A={best.boost_amp} ll={best.ll:.2f} "
          f"pred/obs={best.pred_over_obs:.3f} boundary={best.boundary_hit} ΔlnL對舊值={delta_old:+.1f}")
    res.to_csv(OUT_DIR / "expanded_grid_results.csv", index=False, encoding="utf-8-sig")
    # 序列層級矩陣
    seq_ll = np.vstack([ll[:, seq == i].sum(axis=1) for i in range(n_mains)]).T  # (126, n_mains)
    per_main_obs = np.bincount(seq, weights=obs.sum(axis=1), minlength=n_mains)
    order = np.argsort(-per_main_obs)
    grid_idx = {p: i for i, p in enumerate(map(tuple, points))}

    def argmax_excluding_control(score):
        s = score.copy()
        s[-1] = -np.inf  # 最後一列是 A=0 對照
        return int(np.argmax(s))

    # drop 0/1/2/3/5（依 obs 總和排序，與 08 相同規則）
    drop_rows = []
    for n_drop in (0, 1, 2, 3, 5):
        keep = np.ones(n_mains, bool)
        keep[order[:n_drop]] = False
        sc = seq_ll[:, keep].sum(axis=1)
        bi = argmax_excluding_control(sc)
        p = points[bi]
        dropped = "、".join(f"{pd.Timestamp(mains.iloc[i]['time']):%Y-%m-%d} M{mains.iloc[i]['ml']:.1f}"
                            for i in order[:n_drop]) or "—"
        drift = [cell_index(p[0], ALPHAS) - cell_index(points[best_idx][0], ALPHAS),
                 cell_index(p[1], YOUNG) - cell_index(points[best_idx][1], YOUNG),
                 cell_index(p[2], AMPS) - cell_index(points[best_idx][2], AMPS)]
        drop_rows.append({"dropped": n_drop, "which": dropped, "alpha": p[0], "young_days": p[1],
                          "boost_amp": p[2], "ll": float(sc[bi]),
                          "drift_cells_a": drift[0], "drift_cells_yd": drift[1], "drift_cells_A": drift[2],
                          "within_1_cell": bool(all(abs(x) <= 1 for x in drift))})
    drop_df = pd.DataFrame(drop_rows)
    drop_df.to_csv(OUT_DIR / "robustness_drop.csv", index=False, encoding="utf-8-sig")
    # LOO（191 次）
    loo_rows = []
    within = 0
    for i in range(n_mains):
        keep = np.ones(n_mains, bool)
        keep[i] = False
        sc = seq_ll[:, keep].sum(axis=1)
        bi = argmax_excluding_control(sc)
        p = points[bi]
        drift = [cell_index(p[0], ALPHAS) - cell_index(points[best_idx][0], ALPHAS),
                 cell_index(p[1], YOUNG) - cell_index(points[best_idx][1], YOUNG),
                 cell_index(p[2], AMPS) - cell_index(points[best_idx][2], AMPS)]
        ok = all(abs(x) <= 1 for x in drift)
        within += int(ok)
        loo_rows.append({"left_out": i, "time": mains.iloc[i]["time"], "ml": mains.iloc[i]["ml"],
                         "alpha": p[0], "young_days": p[1], "boost_amp": p[2],
                         "drift_cells_a": drift[0], "drift_cells_yd": drift[1], "drift_cells_A": drift[2],
                         "within_1_cell": bool(ok)})
    loo_df = pd.DataFrame(loo_rows)
    loo_df.to_csv(OUT_DIR / "robustness_loo.csv", index=False, encoding="utf-8-sig")
    loo_frac = within / n_mains
    print(f"LOO：{within}/{n_mains} = {loo_frac:.1%} 落在 ±1 格內")
    # bootstrap（B=1000，序列區塊重抽，seed 固定）
    rng = np.random.default_rng(BOOT_SEED)
    counts = rng.integers(0, n_mains, size=(N_BOOT, n_mains))
    W = np.zeros((N_BOOT, n_mains))
    for b in range(N_BOOT):
        W[b] = np.bincount(counts[b], minlength=n_mains)
    boot_scores = W @ seq_ll.T   # (B, 126)
    boot_scores[:, -1] = -np.inf  # 排除對照
    boot_pick = boot_scores.argmax(axis=1)
    freq = np.bincount(boot_pick, minlength=len(POINTS))
    modal_idx = int(freq.argmax())
    modal_freq = freq[modal_idx] / N_BOOT
    # 每維中位數格（對被選中的格點取各維 grid cell index 中位數）
    sel_pts = points[boot_pick]
    med_cells = [int(np.median([cell_index(v, g) for v in sel_pts[:, k]]))
                 for k, g in enumerate((ALPHAS, YOUNG, AMPS))]
    best_cells = [cell_index(points[best_idx][k], g) for k, g in enumerate((ALPHAS, YOUNG, AMPS))]
    boot_delta = boot_scores[:, best_idx] - boot_scores[:, old_idx]
    delta_ci = (float(np.quantile(boot_delta, 0.025)), float(np.quantile(boot_delta, 0.5)),
                float(np.quantile(boot_delta, 0.975)))
    boot_rows = [{"pick": f"a={points[i][0]}_yd={points[i][1]}_A={points[i][2]}",
                  "count": int(freq[i]), "freq": float(freq[i] / N_BOOT)}
                 for i in np.argsort(-freq) if freq[i] > 0]
    pd.DataFrame(boot_rows).to_csv(OUT_DIR / "robustness_boot.csv", index=False, encoding="utf-8-sig")
    boot_summary = {"seed": BOOT_SEED, "B": N_BOOT,
                    "modal": {"alpha": float(points[modal_idx][0]), "young_days": float(points[modal_idx][1]),
                              "boost_amp": float(points[modal_idx][2]), "freq": float(modal_freq)},
                    "median_cells": med_cells, "best_cells": best_cells,
                    "median_equals_best": bool(med_cells == best_cells),
                    "delta_lnL_vs_old_ci95": {"lo": delta_ci[0], "median": delta_ci[1], "hi": delta_ci[2]}}
    (OUT_DIR / "robustness_boot_summary.json").write_text(
        json.dumps(boot_summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"bootstrap：眾數 {boot_summary['modal']}；中位數格 {med_cells} vs 最佳格 {best_cells}；"
          f"ΔlnL CI95 [{delta_ci[0]:.1f}, {delta_ci[2]:.1f}]")
    # 滾動 CV（train 內；只用矩陣，不選點進 test）
    main_time = pd.to_datetime(mains["time"])
    seq_of_case = seq
    cv_rows = []
    for fit_end, val_start, val_end in (("2005-01-01", "2005-01-01", "2010-01-01"),
                                         ("2010-01-01", "2010-01-01", "2015-01-01")):
        fit_mask = (main_time < fit_end).to_numpy()
        val_mask = ((main_time >= val_start) & (main_time < val_end)).to_numpy()
        fit_cases = np.isin(seq_of_case, np.where(fit_mask)[0])
        val_cases = np.isin(seq_of_case, np.where(val_mask)[0])
        sc = ll[:, fit_cases].sum(axis=1)
        bi = argmax_excluding_control(sc)
        p = points[bi]
        val_ll_sel = float(ll[bi][val_cases].sum())
        val_ll_old = float(ll[old_idx][val_cases].sum())
        pv = pred[bi][val_cases]
        ov = obs[val_cases]
        # M≥5.5 淺層 val 主震的中位 log2（系統性低估檢查）
        hi_mains = [i for i in np.where(val_mask)[0]
                    if mains.iloc[i]["ml"] >= 5.5 and not mains.iloc[i].get("depth", 0) > _m08.DEEP_KM] \
            if "depth" in mains.columns else list(np.where(val_mask)[0])
        hi_cases = np.isin(seq_of_case, hi_mains)
        med_hi = float(np.median(np.log2((pred[bi][hi_cases] + 1) / (obs[hi_cases] + 1)))) if hi_cases.any() else np.nan
        cv_rows.append({"fit": f"1995-01-01→{fit_end}", "validate": f"{val_start}→{val_end}",
                        "n_fit_mains": int(fit_mask.sum()), "n_val_mains": int(val_mask.sum()),
                        "sel_alpha": float(p[0]), "sel_young_days": float(p[1]), "sel_boost_amp": float(p[2]),
                        "val_ll_selected": val_ll_sel, "val_ll_old": val_ll_old,
                        "val_ll_delta": val_ll_sel - val_ll_old,
                        "val_pred_over_obs": float(pv.sum() / ov.sum()) if ov.sum() else np.nan,
                        "val_median_log2_m55plus": med_hi})
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(OUT_DIR / "cv_rolling.csv", index=False, encoding="utf-8-sig")
    print(cv_df.to_string(index=False))
    selected = {
        "selected": {"alpha": float(best.alpha), "young_days": float(best.young_days),
                     "boost_amp": float(best.boost_amp)},
        "train": {"ll": float(best.ll), "pred_over_obs": float(best.pred_over_obs),
                  "median_log2_ratio": float(best.median_log2_ratio),
                  "boundary_hit": bool(best.boundary_hit)},
        "old_1.0_0.5_0.1": {"ll": old_ll, "pred_over_obs": float(res.loc[res.apply(
            lambda r: (r.alpha, r.young_days, r.boost_amp) == OLD, axis=1), "pred_over_obs"].iloc[0])},
        "candidate_1.2_0.1_0.1": {"ll": cand_ll},
        "delta_lnL_vs_old": delta_old,
        "top10": ranked.head(10).to_dict("records"),
        "robustness": {"drop": drop_rows, "loo_frac_within_1_cell": float(loo_frac),
                       "bootstrap": boot_summary},
        "cv": cv_rows,
    }
    (OUT_DIR / "selected.json").write_text(json.dumps(selected, ensure_ascii=False, indent=1, default=float),
                                            encoding="utf-8")
    log_pid("phase analysis done")


def phase_test():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_pid("phase test start")
    sel = json.loads((OUT_DIR / "selected.json").read_text(encoding="utf-8"))
    spt = (sel["selected"]["alpha"], sel["selected"]["young_days"], sel["selected"]["boost_amp"])
    events, _ = hz.load_events(str(EVENTS))
    grid = hz.Grid()
    base = json.loads(PARAMS_JSON.read_text(encoding="utf-8"))
    cat = hz.Catalog(events, grid, base["params"]["m_ref"])
    test_end = pd.Timestamp("2026-10-01")
    mains = _m08.select_mainshocks(events, grid, "2015-01-01", test_end, min_m=5.0, shallow_only=False)
    cases = _m08.build_cases(cat, grid, mains)
    obs = np.array([c["obs"] for c in cases])
    out = {"test_range": ["2015-01-01", "2026-10-01"], "n_mainshocks": int(len(mains)),
           "population": "M>=5.0 去叢集（未限淺層，與 08 evaluate 一致）", "points": {}}
    for label, pt in (("selected", spt), ("old_1.0_0.5_0.1", OLD), ("candidate_1.2_0.1_0.1", CAND)):
        prm = hz.HazardParams(**{**base["params"], "alpha": pt[0], "young_days": pt[1],
                                  "deep_km": _m08.DEEP_KM, "boost_amp": pt[2]})
        pred = _m08.predict_cases(cat, cases, prm)
        ll_cases = _m08.case_ll(pred, obs)
        per_delay = {}
        for dlabel, _ in _m08.DELAYS:
            m = np.array([c["delay"] == dlabel for c in cases])
            per_delay[dlabel] = {"ll": float(ll_cases[m].sum()),
                                  "pred_over_obs": float(pred[m].sum() / obs[m].sum()) if obs[m].sum() else np.nan}
        out["points"][label] = {"alpha": pt[0], "young_days": pt[1], "boost_amp": pt[2],
                                "ll": float(ll_cases.sum()),
                                "pred_over_obs": float(pred.sum() / obs.sum()) if obs.sum() else np.nan,
                                "median_log2_ratio": float(np.median(np.log2((pred + 1) / (obs + 1)))),
                                "per_delay": per_delay}
        print(label, json.dumps(out["points"][label], ensure_ascii=False, default=float), flush=True)
    (OUT_DIR / "test_final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                              encoding="utf-8")
    log_pid("phase test done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["time", "grid", "analysis", "test"])
    args = ap.parse_args()
    {"time": phase_time, "grid": phase_grid, "analysis": phase_analysis, "test": phase_test}[args.phase]()


if __name__ == "__main__":
    main()
