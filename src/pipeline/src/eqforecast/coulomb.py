"""庫侖應力變化（ΔCFS）：用 cutde（Nikkhoo & Walter 2015 三角形位錯，半無限彈性空間）。

座標：x = 東、y = 北、z = 上（地表 z = 0，地下 z < 0），單位公尺。
震源機制用 Aki & Richards 慣例：走向 φ（由北順時針）、傾角 δ、滑動角 λ。
- 走向向量 s = (sin φ, cos φ, 0)
- 下傾向量 dd = cos δ·(cos φ, −sin φ, 0) + (0, 0, −sin δ)
- 上盤法向量 n = dd × s（指向上盤）
- 滑動向量 d = cos λ·s − sin λ·dd（上盤相對下盤）
接收斷層的剪應力 τ = (σ·n)·d、正應力 σn = (σ·n)·n（張為正）；ΔCFS = τ + μ'·σn。

cutde 的滑動分量是三角形局部座標（走向、傾向、張開），而且局部座標由頂點順序決定；
這裡不去猜它的慣例，而是投影到局部座標後，乘上由「斷層中心必須應力降」決定的符號（見 tests）。
"""
from __future__ import annotations

import numpy as np

MU = 3.0e10      # 剪力模數（Pa）
NU = 0.25        # 帕松比
FRICTION = 0.4   # 有效摩擦係數 μ'（常用值）


def frame(strike, dip, rake):
    f, d, r = np.radians(strike), np.radians(dip), np.radians(rake)
    s = np.array([np.sin(f), np.cos(f), 0.0])
    dd = np.cos(d) * np.array([np.cos(f), -np.sin(f), 0.0]) + np.array([0.0, 0.0, -np.sin(d)])
    n = np.cross(dd, s)
    slip = np.cos(r) * s - np.sin(r) * dd
    return s, dd, n, slip


def rupture_size(m):
    """Wells & Coppersmith (1994) 全部類型：地下破裂長 log L = −2.44 + 0.59 M，寬 log W = −1.01 + 0.32 M（km）。"""
    return 10 ** (-2.44 + 0.59 * m) * 1e3, 10 ** (-1.01 + 0.32 * m) * 1e3


def source_tris(x, y, z, strike, dip, rake, m):
    """以震源為中心的矩形斷層（兩個三角形）與每個三角形在局部座標的滑動量。z 為負（地下）。"""
    s, dd, n, slip = frame(strike, dip, rake)
    L, W = rupture_size(m)
    c = np.array([x, y, z], float)
    top = c - 0.5 * W * dd
    if top[2] > -500.0:                       # 斷層頂不能露出地表：整片往下移
        c = c + np.array([0, 0, -500.0 - top[2]])
    p = [c - L / 2 * s - W / 2 * dd, c + L / 2 * s - W / 2 * dd, c + L / 2 * s + W / 2 * dd, c - L / 2 * s + W / 2 * dd]
    tris = np.array([[p[0], p[1], p[2]], [p[0], p[2], p[3]]])
    m0 = 10 ** (1.5 * m + 9.1)
    D = m0 / (MU * L * W)
    slips = np.array([_local(t, slip * D) for t in tris])
    return tris, slips


def _local(tri, vec):
    """把地理座標向量投影到 cutde 三角形局部座標（走向、傾向、法向）。"""
    nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    nrm /= np.linalg.norm(nrm)
    ez = np.array([0.0, 0.0, 1.0])
    vs = np.cross(ez, nrm)
    if np.linalg.norm(vs) < 1e-12:
        vs = np.array([0.0, 1.0, 0.0]) * nrm[2]
    vs /= np.linalg.norm(vs)
    vd = np.cross(nrm, vs)
    return SIGN * np.array([vec @ vs, vec @ vd, vec @ nrm])


SIGN = -1.0   # 由 tests/test_coulomb.py 的「中心應力降」條件決定；改了測試會失敗


def stress(obs, tris, slips):
    """obs (n,3) 的應力張量 (n,6)：xx, yy, zz, xy, xz, yz（Pa）。"""
    import cutde.halfspace as hs
    strain = np.einsum("oitj,tj->oi", hs.strain_matrix(np.asarray(obs, float), tris, NU), slips)
    return hs.strain_to_stress(strain, MU, NU)


def resolve(st, strike, dip, rake, friction=FRICTION):
    """把應力張量投影到接收斷層：回傳 (ΔCFS, Δτ, Δσn)。"""
    _, _, n, d = frame(strike, dip, rake)
    S = np.array([[st[:, 0], st[:, 3], st[:, 4]], [st[:, 3], st[:, 1], st[:, 5]], [st[:, 4], st[:, 5], st[:, 2]]])
    t = np.einsum("ijk,j->ik", S, n).T
    tau, sn = t @ d, t @ n
    return tau + friction * sn, tau, sn
