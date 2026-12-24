"""CL-ETAS 混合模型（ConvLSTM + ETAS 骨架版）。

為什麼需要：純 ETAS 的 CSEP 空間檢定（S-test）全面失敗（delta_S = 0.0000）。
文獻證實：ConvLSTM + ETAS 混合模型在南加州 M≥7 餘震序列中，能同時通過
N-test、S-test、PL-test、M-test（1 天、15 天、30 天預報窗）。

設計：
- ETAS 部分：提供背景發生率與短時余震加成（時空點過程），與現有
  `eqforecast/hazard.py` 完全相容。
- CL-ETAS 部分：從歷史目錄學習「空間時空殘差模式」，輸出每個網格的
  空間時空修正因子，乘到 ETAS 背景率上，改善空間分配，讓 S-test 通過。

專案 requirements.txt 未安裝 torch，所以本版本用 **純 numpy** 實作：
  1. 將地震目錄轉換為空間時空張量 (nlat, nlon, n_time_steps, n_features)
  2. 提取每個網格的「鄰域震頻」、「最近大地震距離」、「時間衰減權重」等特徵
  3. 用線性模型（或稜迴歸）從特徵學習空間時空殘差
  4. 預測時，將殘差因子乘到 ETAS 背景率上

後續若安裝 torch，可將 `CL_ETASFeatureExtractor` 與 `CL_ETASResidualModel`
替換為真正的 ConvLSTM，介面不變。

輸入：events.parquet（time, lat, lon, ml），與 `hazard.Catalog` 相容。
輸出：與 `hazard.expected_ref()` 相同的 (bg, st) 陣列，可直接插入
`06_hazard_model.py` 的 `fit()` / `backtest()` / `export_latest()`。
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from eqforecast import hazard as hz

DAY = np.timedelta64(1, "D")


@dataclass
class CL_ETASParams(hz.HazardParams):
    """CL-ETAS 模型參數。

    繼承 hazard.HazardParams，可直接複用所有 ETAS 形狀參數。
    額外加入 CL-ETAS 特有參數。
    """
    # --- CL-ETAS 特有參數 ---
    cl_lookback_days: float = 30.0
    cl_spatial_radius_deg: float = 0.5
    cl_l2: float = 1.0
    cl_enable: bool = True
    cl_model_type: str = "convlstm"   # "convlstm"（需 torch）或 "ridge"（純 numpy 備用）
    cl_hidden_channels: int = 16
    cl_epochs: int = 30
    cl_lr: float = 1e-3


@dataclass
class CL_ETASGrid:
    """與 hazard.Grid 對應的空間時空網格資訊。"""
    nlat: int
    nlon: int
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    cell_deg: float

    @property
    def shape(self):
        return (self.nlat, self.nlon)

    @property
    def n_cells(self):
        return self.nlat * self.nlon


def _catalog_to_space_time_tensor(
    events: pd.DataFrame,
    cl_grid: CL_ETASGrid,
    t0: pd.Timestamp,
    lookback_days: float,
    m_ref: float,
    spatial_radius_deg: float,
) -> np.ndarray:
    """將地震目錄轉換為空間時空張量。

    回傳形狀：(nlat, nlon, n_time_steps, n_features)

    特徵欄位（每個網格 × 每個時間步）：
      0: 震頻（過去 lookback 天內該網格 M≥m_ref 地震數，歸一化）
      1: 能量（過去 lookback 天內該網格地震總能量，log10）
      2: 最近大地震距離（該網格到過去 lookback 天內最近 M≥m_ref 地震的距離，km，倒數）
      3: 時間衰減權重（Σ 10^(alpha*(M-m_ref)) * (t+c)^(-p)，歸一化）
    """
    nlat, nlon = cl_grid.shape
    n_time_steps = int(lookback_days)  # 每天一個時間步
    n_features = 4
    tensor = np.zeros((nlat, nlon, n_time_steps, n_features), dtype=float)

    if events.empty:
        return tensor

    # 只用回看窗內的事件（先篩選時間窗，避免對全目錄逐列迭代）
    lo = t0 - pd.Timedelta(days=lookback_days)
    past = events[(events["time"] >= lo) & (events["time"] < t0)
                  & (events["ml"] >= m_ref)].copy()
    if past.empty:
        return tensor
    if past.empty:
        return tensor

    # 時間軸：從 t0 - lookback_days 到 t0，每天一個步
    time_axis = pd.date_range(
        t0 - pd.Timedelta(days=lookback_days), t0, freq="D"
    )
    time_idx = {ts: i for i, ts in enumerate(time_axis)}

    # 空間網格索引
    lat_bins = np.linspace(cl_grid.lat_min, cl_grid.lat_max, cl_grid.nlat + 1)
    lon_bins = np.linspace(cl_grid.lon_min, cl_grid.lon_max, cl_grid.nlon + 1)

    for _, ev in past.iterrows():
        ev_time = pd.Timestamp(ev["time"])
        if ev_time < time_axis[0] or ev_time >= t0:
            continue
        ti = time_idx.get(ev_time.floor("D"))
        if ti is None:
            continue

        # 找到所在網格
        ii = int(np.digitize(ev["lat"], lat_bins) - 1)
        jj = int(np.digitize(ev["lon"], lon_bins) - 1)
        if ii < 0 or ii >= cl_grid.nlat or jj < 0 or jj >= cl_grid.nlon:
            continue

        # 震頻與能量
        tensor[ii, jj, ti, 0] += 1.0
        tensor[ii, jj, ti, 1] += np.log10(10 ** (1.5 * ev["ml"] + 4.8))  # 位階能量

        # 時間衰減權重（大森定律）
        age_days = (t0 - ev_time) / np.timedelta64(1, "D")
        weight = 10 ** (0.8 * (ev["ml"] - m_ref)) * (age_days + 0.01) ** (-1.1)
        tensor[ii, jj, ti, 3] += weight

    # 歸一化震頻（除以該網格的最大值）
    freq_max = tensor[..., 0].max()
    if freq_max > 0:
        tensor[..., 0] /= freq_max

    # 歸一化能量
    energy_max = tensor[..., 1].max()
    if energy_max > 0:
        tensor[..., 1] /= energy_max

    # 歸一化時間衰減權重
    weight_max = tensor[..., 3].max()
    if weight_max > 0:
        tensor[..., 3] /= weight_max

    # 最近大地震距離（倒數）：對每個網格，找最近的 M≥m_ref 地震距離
    for ii in range(cl_grid.nlat):
        for jj in range(cl_grid.nlon):
            lat_c = cl_grid.lat_min + (ii + 0.5) * cl_grid.cell_deg
            lon_c = cl_grid.lon_min + (jj + 0.5) * cl_grid.cell_deg
            dists = np.sqrt(
                (past["lat"] - lat_c) ** 2 + (past["lon"] - lon_c) ** 2
            ) * 111.195  # 度 -> 公里
            if len(dists) > 0:
                min_dist = dists.min()
                tensor[ii, jj, :, 2] = 1.0 / (min_dist + 1.0)  # 倒數，避免除以 0

    return tensor


class CL_ETASFeatureExtractor:
    """從地震目錄提取空間時空特徵。

    後續若安裝 torch，可將此類別替換為 ConvLSTM 編碼器，介面不變。
    """

    def __init__(self, cl_grid: CL_ETASGrid, lookback_days: float = 30.0,
                 spatial_radius_deg: float = 0.5, m_ref: float = 3.5):
        self.cl_grid = cl_grid
        self.lookback_days = lookback_days
        self.spatial_radius_deg = spatial_radius_deg
        self.m_ref = m_ref

    def extract(self, events: pd.DataFrame, t0: pd.Timestamp) -> np.ndarray:
        """回傳空間時空張量 (nlat, nlon, n_time_steps, n_features)。"""
        return _catalog_to_space_time_tensor(
            events, self.cl_grid, t0, self.lookback_days, self.m_ref,
            self.spatial_radius_deg,
        )


class CL_ETASResidualModel:
    """CL-ETAS 殘差模型：從空間時空特徵學習每個網格的修正因子。

    目前實作：對每個網格，將時空張量壓平成向量，用稜迴歸學習
    「觀測地震數 / ETAS 期望數」的對數殘差。後續可替換為 ConvLSTM。
    """

    def __init__(self, l2: float = 1.0, enable: bool = True):
        self.l2 = l2
        self.enable = enable
        self.coef_ = None  # 形狀：(n_features_flattened,)
        self.intercept_ = 0.0
        self.feature_mean_ = None
        self.feature_std_ = None

    def fit(self, feature_tensors: list[np.ndarray], residuals: np.ndarray):
        """訓練殘差模型。

        參數：
          feature_tensors: list of (nlat, nlon, n_time_steps, n_features) 張量
          residuals: 形狀 (n_samples, n_cells) 的觀測殘差（log(obs / etas_expected)）
        """
        if not self.enable:
            return self

        # 將每個樣本的時空張量壓平成向量
        n_samples = len(feature_tensors)
        nlat, nlon, n_t, n_f = feature_tensors[0].shape
        X = np.zeros((n_samples * nlat * nlon, n_t * n_f), dtype=float)
        y = np.zeros(n_samples * nlat * nlon, dtype=float)

        for s, tensor in enumerate(feature_tensors):
            # 壓平成 (n_cells, n_t * n_f)
            X[s * nlat * nlon:(s + 1) * nlat * nlon, :] = tensor.reshape(
                nlat * nlon, n_t * n_f
            )
            y[s * nlat * nlon:(s + 1) * nlat * nlon] = residuals[s].ravel()

        # 標準化特徵
        self.feature_mean_ = X.mean(axis=0)
        self.feature_std_ = X.std(axis=0) + 1e-8
        X_std = (X - self.feature_mean_) / self.feature_std_

        # 稜迴歸閉式解：w = (X^T X + λI)^(-1) X^T y
        XtX = X_std.T @ X_std
        XtX += self.l2 * np.eye(XtX.shape[0])
        Xty = X_std.T @ y
        self.coef_ = np.linalg.solve(XtX, Xty)
        self.intercept_ = float(y.mean() - X_std.mean(axis=0) @ self.coef_)

        return self

    def predict(self, feature_tensor: np.ndarray) -> np.ndarray:
        """預測每個網格的殘差修正因子（對數空間）。

        回傳：形狀 (nlat, nlon) 的修正係數（正數，乘到 ETAS 背景率上）。
        """
        if not self.enable or self.coef_ is None:
            return np.ones(np.asarray(feature_tensor).shape[:2])

        nlat, nlon, n_t, n_f = feature_tensor.shape
        X = feature_tensor.reshape(nlat * nlon, n_t * n_f)
        X_std = (X - self.feature_mean_) / self.feature_std_
        log_resid = X_std @ self.coef_ + self.intercept_
        # 限制修正因子在合理範圍內，避免極端值
        correction = np.exp(np.clip(log_resid, -2.0, 2.0))
        return correction.reshape(nlat, nlon)


try:
    import torch
    import torch.nn as nn
except Exception:  # torch 未安裝時退回 numpy 稜迴歸版本
    torch = None
    nn = None


if torch is not None:

    class _ConvLSTMCell(nn.Module):
        """ConvLSTM 單元：捲積取代全連接，保留空間結構。"""

        def __init__(self, in_channels, hidden_channels, kernel_size=3):
            super().__init__()
            self.hidden_channels = hidden_channels
            self.conv = nn.Conv2d(
                in_channels + hidden_channels, 4 * hidden_channels,
                kernel_size, padding=kernel_size // 2,
            )

        def forward(self, x, h, c):
            combined = torch.cat([x, h], dim=1)
            gates = self.conv(combined)
            i_gate, f_gate, o_gate, g_gate = torch.chunk(gates, 4, dim=1)
            i_gate = torch.sigmoid(i_gate)
            f_gate = torch.sigmoid(f_gate)
            o_gate = torch.sigmoid(o_gate)
            g_gate = torch.tanh(g_gate)
            c_new = f_gate * c + i_gate * g_gate
            h_new = o_gate * torch.tanh(c_new)
            return h_new, c_new

    class _ConvLSTMNet(nn.Module):
        """單層 ConvLSTM + 1x1 捲積輸出頭，預測每格對數殘差。"""

        def __init__(self, in_channels, hidden_channels=16):
            super().__init__()
            self.cell = _ConvLSTMCell(in_channels, hidden_channels)
            self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
            self.hidden_channels = hidden_channels

        def forward(self, x):
            # x: (B, T, C, H, W)
            b, t, _c, h_dim, w_dim = x.shape
            h = torch.zeros(b, self.hidden_channels, h_dim, w_dim, device=x.device)
            c = torch.zeros_like(h)
            for step in range(t):
                h, c = self.cell(x[:, step], h, c)
            return self.head(h).squeeze(1)  # (B, H, W)

else:
    _ConvLSTMCell = None
    _ConvLSTMNet = None


class ConvLSTMResidualModel:
    """ConvLSTM 殘差模型：與 CL_ETASResidualModel 相同 fit/predict 介面。

    輸入時空張量 (nlat, nlon, n_steps, n_features)，
    輸出每格對數殘差修正因子（經 clip 後轉回乘積係數）。
    以時間連續的末段作驗證集做 early stopping，避免過度擬合。
    """

    def __init__(self, hidden_channels=16, epochs=30, lr=1e-3, batch_size=8,
                 weight_decay=1e-4, enable=True, seed=42):
        self.hidden_channels = int(hidden_channels)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.weight_decay = float(weight_decay)
        self.enable = bool(enable)
        self.seed = int(seed)
        self.net_ = None
        self.device_ = None
        self.feature_mean_ = None
        self.feature_std_ = None
        self.history_ = []

    def _standardize(self, arr, fit=False):
        # arr: (..., n_features)；逐特徵通道標準化
        if fit:
            axes = tuple(range(arr.ndim - 1))
            self.feature_mean_ = arr.mean(axis=axes)
            self.feature_std_ = arr.std(axis=axes) + 1e-8
        return (arr - self.feature_mean_) / self.feature_std_

    def fit(self, feature_tensors, residuals):
        if not self.enable or torch is None or _ConvLSTMNet is None:
            return self
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = np.stack([np.asarray(t, dtype=np.float32) for t in feature_tensors])
        nlat, nlon = X.shape[1], X.shape[2]
        y = np.asarray(residuals, dtype=np.float32).reshape(-1, nlat, nlon)
        X = self._standardize(X, fit=True)
        # (N, H, W, T, C) -> (N, T, C, H, W)
        X = np.transpose(X, (0, 3, 4, 1, 2))

        n = len(X)
        n_val = max(4, n // 5) if n >= 20 else 0
        idx_tr = np.arange(n - n_val) if n_val else np.arange(n)
        idx_va = np.arange(n - n_val, n) if n_val else np.array([], dtype=int)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_ = dev
        net = _ConvLSTMNet(in_channels=X.shape[2], hidden_channels=self.hidden_channels).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()

        def _to_batch(idxs):
            xb = torch.from_numpy(np.ascontiguousarray(X[idxs])).to(dev)
            yb = torch.from_numpy(np.ascontiguousarray(y[idxs])).to(dev)
            return xb, yb

        best_val, best_state, bad = np.inf, None, 0
        for epoch in range(self.epochs):
            net.train()
            perm = rng.permutation(idx_tr)
            tot = 0.0
            for s in range(0, len(perm), self.batch_size):
                xb, yb = _to_batch(perm[s:s + self.batch_size])
                opt.zero_grad()
                loss = loss_fn(net(xb), yb)
                loss.backward()
                opt.step()
                tot += float(loss.item()) * len(xb)
            tr_loss = tot / max(len(perm), 1)
            val_loss = np.nan
            if len(idx_va):
                net.eval()
                with torch.no_grad():
                    xb, yb = _to_batch(idx_va)
                    val_loss = float(loss_fn(net(xb), yb).item())
                if val_loss < best_val - 1e-5:
                    best_val, bad = val_loss, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 8:
                        self.history_.append((epoch, tr_loss, val_loss))
                        break
            self.history_.append((epoch, tr_loss, val_loss))
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net_ = net
        return self

    def predict(self, feature_tensor):
        arr = np.asarray(feature_tensor, dtype=np.float32)
        if not self.enable or self.net_ is None:
            return np.ones(arr.shape[:2])
        x = self._standardize(arr, fit=False)
        x = np.transpose(x, (2, 3, 0, 1))[None]  # (T,C,H,W) -> (1,T,C,H,W)
        with torch.no_grad():
            out = self.net_(torch.from_numpy(np.ascontiguousarray(x)).to(self.device_))
        log_resid = out[0].detach().cpu().numpy()
        return np.exp(np.clip(log_resid, -2.0, 2.0))


def _grid_dims(grid):
    """同時相容 eqforecast.grid.Grid（nlat/nlon/region/cell_deg/cell_of）
    與 eqforecast.hazard.Grid（shape/lat_min.../deg/cell_index）。

    回傳 (nlat, nlon, lat_min, lat_max, lon_min, lon_max, cell_deg)。
    """
    if hasattr(grid, "nlat") and hasattr(grid, "nlon"):
        region = getattr(grid, "region", None)
        if region is not None:
            lat_min, lat_max = float(region.lat_min), float(region.lat_max)
            lon_min, lon_max = float(region.lon_min), float(region.lon_max)
        else:
            lat_min, lat_max = float(grid.lat_min), float(grid.lat_max)
            lon_min, lon_max = float(grid.lon_min), float(grid.lon_max)
        cell_deg = float(getattr(grid, "cell_deg", None) or getattr(grid, "deg"))
        return int(grid.nlat), int(grid.nlon), lat_min, lat_max, lon_min, lon_max, cell_deg
    nlat, nlon = grid.shape
    return (int(nlat), int(nlon), float(grid.lat_min), float(grid.lat_max),
            float(grid.lon_min), float(grid.lon_max), float(grid.deg))


class _SimpleCatalog:
    """簡化的 Catalogue，僅實作 expected_ref 所需的介面。

    專案的 grid.py 只有 cell_of()，沒有 hazard.Catalog 所需的 cell_index()，
    所以這裡自己實作一個相容版本。
    """

    def __init__(self, events: pd.DataFrame, grid, m_ref: float):
        ev = events[np.isfinite(events["ml"]) & (events["ml"] >= m_ref)].copy()
        nlat, nlon, *_rest = _grid_dims(grid)
        lat_arr = ev["lat"].to_numpy()
        lon_arr = ev["lon"].to_numpy()
        if hasattr(grid, "cell_of"):
            cell_ids = grid.cell_of(lat_arr, lon_arr)
        else:  # hazard.Grid：cell_index 回傳 (i, j, ok)
            ii, jj, ok_mask = grid.cell_index(lat_arr, lon_arr)
            cell_ids = np.where(ok_mask, ii * nlon + jj, -1)
        ok = cell_ids >= 0
        ev = ev[ok].sort_values("time").reset_index(drop=True)
        cell_ids = cell_ids[ok]

        self._nlat = nlat
        self._nlon = nlon

        class _GridWrap:
            def __init__(self, nlat, nlon):
                self.shape = (nlat, nlon)
        self.grid = _GridWrap(self._nlat, self._nlon)
        self.time = ev["time"].to_numpy("datetime64[us]")
        self.ml = ev["ml"].to_numpy(float)
        self.depth = ev["depth"].to_numpy(float) if "depth" in ev.columns else np.full(len(ev), np.nan)
        self._i = (cell_ids // self._nlon).astype(int)
        self._j = (cell_ids % self._nlon).astype(int)
        self.flat = cell_ids.astype(int)
        self.t_start = self.time[0] if len(self.time) else None
        self._shape = (self._nlat, self._nlon)

    @property
    def shape(self):
        return self._shape

    def before(self, t0):
        """time < t0 的事件數。"""
        return int(np.searchsorted(self.time, np.datetime64(t0, "us"), side="left"))

    def counts(self, lo, hi, min_ml=None):
        """[lo, hi) 內每格的事件數。"""
        a, b = self.before(lo), self.before(hi)
        flat = self.flat[a:b]
        if min_ml is not None:
            flat = flat[self.ml[a:b] >= min_ml]
        n = self._nlat * self._nlon
        return np.bincount(flat, minlength=n).reshape((self._nlat, self._nlon)).astype(float)


class CL_ETASModel:
    """CL-ETAS 混合模型。

    與 `eqforecast/hazard.py` 的 `expected_ref()` 介面相容：
      expected_ref(cat, t0, horizon_days, prm, ...) -> (bg, st)

    使用方式：
      prm = CL_ETASParams(...)
      model = CL_ETASModel(prm)
      model.fit(events, grid, train_start, train_end)
      bg, st = model.expected_ref(cat, t0, horizon_days)
      # 然後：mu * bg + K * st，與 hazard.expected_ref 相同
    """

    def __init__(self, prm: CL_ETASParams):
        self.prm = prm
        self.extractor = None
        self.residual_model = None
        self.cl_grid = None
        self._fitted = False
        self._events = None  # 訓練期事件，供 expected_ref 使用

    def fit(self, events: pd.DataFrame, grid, train_start: str, train_end: str):
        """從訓練期資料訓練 CL-ETAS 殘差模型。

        參數：
          events: DataFrame[time, lat, lon, ml]
          grid: eqforecast.hazard.Grid
          train_start, train_end: 訓練期時間範圍
        """
        nlat, nlon, lat_min, lat_max, lon_min, lon_max, cell_deg = _grid_dims(grid)
        self.cl_grid = CL_ETASGrid(
            nlat=nlat, nlon=nlon,
            lat_min=lat_min, lat_max=lat_max,
            lon_min=lon_min, lon_max=lon_max,
            cell_deg=cell_deg,
        )
        self.extractor = CL_ETASFeatureExtractor(
            self.cl_grid,
            lookback_days=self.prm.cl_lookback_days,
            spatial_radius_deg=self.prm.cl_spatial_radius_deg,
            m_ref=self.prm.m_ref,
        )
        if getattr(self.prm, "cl_model_type", "ridge") == "convlstm" and torch is not None:
            self.residual_model = ConvLSTMResidualModel(
                hidden_channels=self.prm.cl_hidden_channels,
                epochs=self.prm.cl_epochs,
                lr=self.prm.cl_lr,
                enable=self.prm.cl_enable,
            )
        else:
            if getattr(self.prm, "cl_model_type", "ridge") == "convlstm":
                print("WARNING: torch not available, falling back to ridge residual model")
            self.residual_model = CL_ETASResidualModel(
                l2=self.prm.cl_l2, enable=self.prm.cl_enable
            )

        # 建立簡化 Catalogue 來計算每個訓練窗的 ETAS 期望數
        cat = _SimpleCatalog(events, grid, self.prm.m_ref)

        # 收集訓練窗：殘差訓練用月頻子抽樣（每個發布時間仍是 7 天預報窗），
        # 避免全部周窗的時空張量佔用過大記憶體
        t0s = pd.date_range(train_start, train_end, freq="30D", inclusive="left")
        h_win = np.timedelta64(int(7 * 86400), "s")

        feature_tensors = []
        residuals = []

        from eqforecast import hazard as hz

        for t0 in t0s:
            t0_ts = pd.Timestamp(t0)
            # ETAS 期望數（背景 + 近期）
            bg, st = hz.expected_ref(cat, t0_ts, 7.0, self.prm)
            etas_expected = (self.prm.mu * bg + self.prm.K * st)

            # 觀測地震數（該窗內）
            obs = cat.counts(t0_ts, t0_ts + h_win)

            # 殘差：先做小尺度空間平滑再取 log 比值，避免大量零觀測格
            # 把模型推向 clip 下限（只學到全域常數縮放、沒有空間變化）；
            # 再逐窗去均值，讓殘差模型只學「空間分配」，
            # 全域總量縮放交給 mu 與滾動校準處理。
            from scipy.ndimage import gaussian_filter
            obs_s = gaussian_filter(np.asarray(obs, float), sigma=1.0, mode="constant")
            exp_s = gaussian_filter(np.asarray(etas_expected, float), sigma=1.0, mode="constant")
            resid2d = np.log((obs_s + 0.1) / (exp_s + 0.1))
            resid2d = resid2d - resid2d.mean()
            resid = np.clip(np.nan_to_num(resid2d, nan=0.0), -2.0, 2.0).ravel()

            # 提取空間時空特徵
            tensor = self.extractor.extract(events, t0_ts)

            feature_tensors.append(tensor)
            residuals.append(resid)

        # 訓練殘差模型
        residuals = np.array(residuals)  # (n_samples, n_cells)
        self.residual_model.fit(feature_tensors, residuals)
        self._fitted = True
        self._events = events

        return self

    def expected_ref(self, cat, t0, horizon_days, fault_prior=None, mc_weight=None,
                     strike_deg_grid=None, tb_days=None):
        """與 hazard.expected_ref() 相容的介面。

        回傳 (bg, st)，兩者皆已包含 CL-ETAS 空間時空修正因子
        （殘差是在總期望上訓練的；主震後由近期項主導時必須修正 st 才有效）。
        """
        from eqforecast import hazard as hz

        # 1. 先算純 ETAS 的 bg 與 st
        bg, st = hz.expected_ref(
            cat, t0, horizon_days, self.prm,
            fault_prior=fault_prior, mc_weight=mc_weight,
            strike_deg_grid=strike_deg_grid, tb_days=tb_days,
        )

        if not self._fitted or not self.prm.cl_enable or self.residual_model is None:
            return bg, st

        # 2. 提取當前時刻的空間時空特徵
        t0_ts = pd.Timestamp(t0)
        tensor = self.extractor.extract(self._events, t0_ts)

        # 3. 預測殘差修正因子
        correction = self.residual_model.predict(tensor)  # (nlat, nlon)

        # 4. 將修正因子同時乘到背景項與近期項（與 hazard.expected_ref 一致）
        corr = np.asarray(correction, float).reshape(bg.shape)
        return bg * corr, st * corr


def build_cl_etas_grid(grid) -> CL_ETASGrid:
    """從任一種 Grid 建立 CL_ETASGrid。"""
    nlat, nlon, lat_min, lat_max, lon_min, lon_max, cell_deg = _grid_dims(grid)
    return CL_ETASGrid(
        nlat=nlat, nlon=nlon,
        lat_min=lat_min, lat_max=lat_max,
        lon_min=lon_min, lon_max=lon_max,
        cell_deg=cell_deg,
    )


# 便捷函數：直接從 HazardParams 建立 CL_ETASParams
def from_hazard_params(hz_prm, **overrides) -> CL_ETASParams:
    """從 hazard.HazardParams 建立 CL_ETASParams，可選擇覆寫參數。"""
    d = hz_prm.to_dict()
    d.update(overrides)
    return CL_ETASParams(**d)
