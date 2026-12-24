"""過度分散檢驗工具（給 meta_spatial_residual_dispersion 用）。

只做通用的統計工具，不依賴任何前兆或風險模型的細節：
    pearson_dispersion   Pearson 分散指數 D（卜瓦松假設下期望值為 1）
    binned_permutation_null  依期望值分箱、箱內打亂觀測值配對的虛無分布
"""
from __future__ import annotations

import numpy as np


def pearson_dispersion(obs, exp, min_exp=0.01):
    """D = mean[(obs-exp)^2 / exp]，只用 exp >= min_exp 的組合；卜瓦松假設下 D 的期望值是 1。"""
    obs = np.asarray(obs, dtype=float)
    exp = np.asarray(exp, dtype=float)
    mask = exp >= min_exp
    if mask.sum() == 0:
        return float("nan"), 0
    d = np.mean((obs[mask] - exp[mask]) ** 2 / exp[mask])
    return float(d), int(mask.sum())


def poisson_simulation_null(obs, exp, min_exp=0.01, rng=None, n_perm=10000):
    """虛無假設：如果每格每窗的觀測值真的是從 Poisson(exp) 抽出來的，D 的分布會是什麼樣子。

    做法：固定每個（格,窗）組合自己的期望值 exp，重新從 Poisson(exp) 模擬抽樣，重算 D，
    重複 n_perm 次。這是參數模擬（parametric bootstrap），不是打亂已有觀測值的配對——
    打亂配對（之前版本的做法）無法測出超散度，因為 Pearson 分散指數只取決於每筆
    (obs_i, exp_i) 自己的配對關係，跟 obs 被指派到哪一個 exp 無關，打亂配對不會改變
    統計量的分布，是分析過程中發現並修正的設計錯誤（原始版本、修正記錄見
    docs/reports/meta_spatial_residual/DISPERSION.md）。
    """
    rng = rng or np.random.default_rng(0)
    obs = np.asarray(obs, dtype=float)
    exp = np.asarray(exp, dtype=float)
    mask = exp >= min_exp
    exp_m = exp[mask]
    n = len(exp_m)
    if n == 0:
        return np.full(n_perm, np.nan)

    null_d = np.empty(n_perm)
    for k in range(n_perm):
        sim_obs = rng.poisson(exp_m).astype(float)
        null_d[k] = np.mean((sim_obs - exp_m) ** 2 / exp_m)
    return null_d
