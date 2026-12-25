#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P-1 Mc 時變偵測功效 simulation（_24 項目 7；只做合成資料，不開任何真實目錄/val）。

合成區域目錄：1996-2025（~11,000 天），GR b=1.0，Mmin=2.0 模擬本體。
完整性規模 Mc(t) 分段漂移（2005 起儀器升級 2.0 -> 2.5）：小於當時 Mc 的事件漏失。
前兆情境：合成 M>=5 mainshock 前 180 天背景率下降 QUIESCENCE_DROP。
偵測：滾動 1000 事件窗、Maximum Curvature 估 Mc(t)；比較 naive（Mc 固定 2.5）
      與 debiased（M >= Mc_est(t) + ALPHA_CUT）的平靜偵測功效（單側 5%）。
      虛無 FPR 未估（僅功效）；base-rate std 以 Poisson 近似（理想化，真實資料會更差）。

這是理想化功效上限估計（GR 完全成立、b 不變、Mc 漂移已知型態）；真實目錄會更差。
"""
import numpy as np

RNG_SEED = 20261225
N_CATALOGS = 60
SPAN_DAYS = 11000
RATE = 3.0           # events/day above true Mmin=2.0 (synthetic)
B = 1.0
BETA = B * np.log(10)
MMIN = 2.0
MC_BREAK_DAY = 3300  # ~2005 instrument upgrade
MC_PRE, MC_POST = 2.0, 2.5
MAINSHOCK_EVERY = 1800  # days (~5 yr); 6 mainshocks per catalog
PRE_DAYS = 180
QUIESCENCE_DROP = 0.35  # 35% rate reduction in pre-window
WINDOW_EVENTS = 1000
STEP_DAYS = 30
ALPHA_CUT = 0.2         # only count events >= Mc_est + ALPHA_CUT
BLOCK = 365             # reserved（真實資料 block bootstrap 用）

def simulate_catalog(rng):
    t = np.arange(SPAN_DAYS, dtype=float)
    # background rate with quiescence before mainshocks
    mainshocks = np.arange(1500, SPAN_DAYS - 200, MAINSHOCK_EVERY)
    rate = np.full(SPAN_DAYS, RATE)
    for ms in mainshocks:
        rate[max(0, ms - PRE_DAYS):ms] *= (1.0 - QUIESCENCE_DROP)
    lam = rate.mean() * SPAN_DAYS
    n = rng.poisson(lam)
    # time distribution proportional to rate (rejection-free: sample then accept)
    t_ev = rng.uniform(0, SPAN_DAYS, n * 3)
    p_acc = RATE / rate[np.minimum(t_ev.astype(int), SPAN_DAYS - 1)] if False else None
    # simpler: thin by rate ratio
    keep = rng.uniform(0, 1, t_ev.size) < (rate[t_ev.astype(int)] / RATE)
    t_ev = t_ev[keep][:n]
    m_ev = MMIN + rng.exponential(1.0 / BETA, t_ev.size)
    mc_t = np.where(t_ev < MC_BREAK_DAY, MC_PRE, MC_POST)
    complete = m_ev >= mc_t
    return t_ev[complete], m_ev[complete], mainshocks

def mc_maxcurv(m_window):
    bins = np.arange(1.5, 6.0 + 0.1, 0.1)
    counts, edges = np.histogram(m_window, bins=bins)
    if counts.sum() == 0:
        return np.nan
    return edges[np.argmax(counts)] + 0.05

def small_rates(t, m, mc_est_at, alpha_cut):
    keep = m >= mc_est_at + alpha_cut
    return t[keep], m[keep]

def window_stat(t, m, t0, span, mc_est_t, use_debias, alpha_cut=ALPHA_CUT):
    i0, i1 = np.searchsorted(t, t0 - span), np.searchsorted(t, t0)
    if use_debias:
        keep = m[i0:i1] >= mc_est_t + alpha_cut
        cnt = keep.sum()
    else:
        cnt = (m[i0:i1] >= MC_POST).sum()  # naive: assume 2.5 completeness
    return cnt / span

def analyze(t, m, mainshocks, use_debias):
    order = np.argsort(t); t, m = t[order], m[order]
    # rolling Mc estimate every STEP_DAYS, using WINDOW_EVENTS before that time
    eval_times = np.arange(WINDOW_EVENTS, len(t), 200)
    mc_times = t[eval_times]
    mc_vals = np.array([mc_maxcurv(m[max(0, i - WINDOW_EVENTS):i]) for i in eval_times])
    # rate baseline excluding ±(PRE_DAYS+365) around mainshocks
    excl = np.zeros(SPAN_DAYS, dtype=bool)
    for ms in mainshocks:
        excl[max(0, ms - PRE_DAYS - BLOCK):ms + BLOCK] = True
    base_mask = ~excl[np.minimum(t.astype(int), SPAN_DAYS - 1)]
    det_pre, det_all = 0, 0
    hits_pre = 0
    for ms in mainshocks:
        i0, i1 = np.searchsorted(t, ms - PRE_DAYS), np.searchsorted(t, ms)
        if i1 - i0 < 30:
            continue
        if use_debias:
            mc_at = np.interp(ms - PRE_DAYS / 2, mc_times, mc_vals,
                              left=mc_vals[0] if len(mc_vals) else np.nan,
                              right=mc_vals[-1] if len(mc_vals) else np.nan)
            keep = m[i0:i1] >= mc_at + ALPHA_CUT
            base = m[base_mask] >= mc_at + ALPHA_CUT  # same absolute cut for fairness
            base_rate = base.sum() / max(t[base_mask].span() if False else (SPAN_DAYS - excl.sum()), 1)
            pre_rate = keep.sum() / PRE_DAYS
        else:
            base = m[base_mask] >= MC_POST
            base_rate = base.sum() / max(SPAN_DAYS - excl.sum(), 1)
            pre_rate = (m[i0:i1] >= MC_POST).sum() / PRE_DAYS
        # block bootstrap std of base rate is approximated by Poisson std (idealized)
        sd = np.sqrt(max(base_rate * PRE_DAYS, 1e-9)) / PRE_DAYS
        z = (pre_rate - base_rate) / sd if sd > 0 else 0.0
        det_all += 1
        if z < -1.645:  # one-sided 5%
            det_pre += 1
    return det_pre, det_all

def main():
    rng = np.random.default_rng(RNG_SEED)
    res = {'naive': [0, 0], 'debias': [0, 0]}
    for k in range(N_CATALOGS):
        t, m, ms = simulate_catalog(rng)
        for mode in ('naive', 'debias'):
            d, n = analyze(t, m, ms, use_debias=(mode == 'debias'))
            res[mode][0] += d; res[mode][1] += n
        if (k + 1) % 10 == 0:
            print(f'[p1-sim] {k + 1}/{N_CATALOGS} catalogs done', flush=True)
    for mode, (d, n) in res.items():
        print(f'[p1-sim] mode={mode}  detected={d}/{n}  power={d / max(n,1):.3f}')

if __name__ == '__main__':
    main()
