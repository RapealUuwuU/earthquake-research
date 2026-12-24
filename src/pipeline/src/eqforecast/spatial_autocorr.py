"""規則網格的空間自相關工具（給 meta_spatial_residual 用，也可供其他空間診斷重用）。

只做通用的空間統計，不依賴任何前兆或風險模型的細節：
    rook_adjacency   規則網格的上下左右鄰接（稀疏表示）
    morans_i         全域 Moran's I
    permutation_null 固定鄰接、打亂格位指派的虛無分布
"""
from __future__ import annotations

import numpy as np


def rook_adjacency(ni, nj):
    """回傳 (ni*nj, ni*nj) 的鄰接表示：list of (idx_a, idx_b) pairs，上下左右相鄰（不含對角）。

    格位展平順序和 eqforecast.hazard.Grid.frame()、Catalog.counts() 一致：C-order
    （ravel 時 i 是外層、j 是內層，即 idx = i*nj + j）。
    """
    pairs = []
    for i in range(ni):
        for j in range(nj):
            idx = i * nj + j
            if j + 1 < nj:
                pairs.append((idx, i * nj + (j + 1)))
            if i + 1 < ni:
                pairs.append((idx, (i + 1) * nj + j))
    return np.array(pairs, dtype=int)


def morans_i(values, pairs, valid_mask=None):
    """全域 Moran's I。

    values：長度 n 的格值（已展平）。
    pairs：(m, 2) 的鄰接對索引（rook_adjacency 的輸出）。
    valid_mask：長度 n 的布林遮罩，False 的格不納入計算（也排除涉及它的鄰接對）。
    """
    values = np.asarray(values, dtype=float)
    n_total = len(values)
    if valid_mask is None:
        valid_mask = np.ones(n_total, dtype=bool)
    valid_mask = np.asarray(valid_mask, dtype=bool)

    keep = valid_mask[pairs[:, 0]] & valid_mask[pairs[:, 1]]
    p = pairs[keep]
    n = int(valid_mask.sum())
    if n < 2 or len(p) == 0:
        return float("nan")

    x = values.copy()
    xbar = x[valid_mask].mean()
    dev = np.where(valid_mask, x - xbar, 0.0)

    s0 = 2 * len(p)  # 對稱權重 w_ij=w_ji=1，每對算兩次
    numerator = 2 * np.sum(dev[p[:, 0]] * dev[p[:, 1]])
    denominator = np.sum(dev[valid_mask] ** 2)
    if denominator == 0:
        return float("nan")
    return float((n / s0) * (numerator / denominator))


def permutation_null(values, pairs, valid_mask, rng, n_perm=10000):
    """固定鄰接結構，把有效格的值隨機打亂重新指派到格位上，重算 Moran's I，回傳虛無分布。"""
    values = np.asarray(values, dtype=float)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    valid_idx = np.flatnonzero(valid_mask)
    valid_values = values[valid_idx]

    null_i = np.empty(n_perm)
    shuffled = values.copy()
    for k in range(n_perm):
        perm = rng.permutation(valid_values)
        shuffled[valid_idx] = perm
        null_i[k] = morans_i(shuffled, pairs, valid_mask)
    return null_i
