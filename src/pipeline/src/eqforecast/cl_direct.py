"""Direct ConvLSTM count model (A2).

Unlike the residual-correction prototype in cl_etas.py, this model
directly predicts next-7-day ML>=m_ref counts per cell from the past
30 days of space-time catalog features, trained with Poisson loss.
This matches the formulation used by literature CL-ETAS models that
passed CSEP tests on aftershock sequences.

Dataset: daily/stride issue times in the training period; each sample
is a (nlat, nlon, 30, 4) tensor (freq/energy/distance/Omori weight),
target is (nlat, nlon) counts in [t0, t0+7d). Stored as float16 memmap
on disk to bound memory. Training is chronological split (last 20% val).
"""

from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None
    nn = None
    F = None

DAY_NS = 86_400_000_000_000


def _prep_arrays(events, dims, m_ref):
    """Prefilter to ML>=m_ref in-region events; return numpy arrays."""
    nlat, nlon, lat_min, lat_max, lon_min, lon_max, cell_deg = dims
    ev = events[np.isfinite(events["ml"]) & (events["ml"] >= m_ref)].copy()
    ev = ev.sort_values("time").reset_index(drop=True)
    lat = ev["lat"].to_numpy(float)
    lon = ev["lon"].to_numpy(float)
    ii = np.floor((lat - lat_min) / cell_deg + 1e-9).astype(int)
    jj = np.floor((lon - lon_min) / cell_deg + 1e-9).astype(int)
    ok = (ii >= 0) & (ii < nlat) & (jj >= 0) & (jj < nlon)
    times_ns = ev["time"].to_numpy("datetime64[ns]").astype(np.int64)
    centers_lon = lon_min + (np.arange(nlon) + 0.5) * cell_deg
    centers_lat = lat_min + (np.arange(nlat) + 0.5) * cell_deg
    cc_lon, cc_lat = np.meshgrid(centers_lon, centers_lat)
    return {
        "times_ns": times_ns[ok], "lat": lat[ok], "lon": lon[ok],
        "ml": ev["ml"].to_numpy(float)[ok], "i": ii[ok], "j": jj[ok],
        "flat": (ii[ok] * nlon + jj[ok]).astype(int),
        "centers": np.column_stack([cc_lon.ravel(), cc_lat.ravel()]),
    }


def _sample_tensor(arrays, dims, t0_ns, lookback_days=30, m_ref=3.5):
    """Build one (nlat, nlon, lookback, 4) float32 sample ending at t0 (exclusive)."""
    from scipy.spatial import cKDTree
    nlat, nlon = dims[0], dims[1]
    tensor = np.zeros((nlat, nlon, int(lookback_days), 4), dtype=np.float32)
    lo_ns = t0_ns - int(lookback_days) * DAY_NS
    a = int(np.searchsorted(arrays["times_ns"], lo_ns, side="left"))
    b = int(np.searchsorted(arrays["times_ns"], t0_ns, side="left"))
    if b <= a:
        return tensor
    day_idx = ((arrays["times_ns"][a:b] - lo_ns) // DAY_NS).astype(int)
    day_idx = np.clip(day_idx, 0, int(lookback_days) - 1)
    ii, jj = arrays["i"][a:b], arrays["j"][a:b]
    ml = arrays["ml"][a:b]
    np.add.at(tensor, (ii, jj, day_idx, 0), 1.0)
    np.add.at(tensor, (ii, jj, day_idx, 1), 1.5 * ml + 4.8)
    age = (t0_ns - arrays["times_ns"][a:b]) / DAY_NS
    w = 10 ** (0.8 * (ml - m_ref)) * (age + 0.01) ** (-1.1)
    np.add.at(tensor, (ii, jj, day_idx, 3), w.astype(np.float32))
    for ch in (0, 1, 3):
        mx = tensor[..., ch].max()
        if mx > 0:
            tensor[..., ch] /= mx
    tree = cKDTree(np.column_stack([arrays["lon"][a:b], arrays["lat"][a:b]]))
    dist_deg, _ = tree.query(arrays["centers"], k=1)
    dist_km = dist_deg * 111.195
    tensor[..., 2] = (1.0 / (dist_km + 1.0)).reshape(nlat, nlon, 1).astype(np.float32)
    return tensor


def _target_counts(arrays, dims, t0_ns, horizon_days=7):
    nlat, nlon = dims[0], dims[1]
    a = int(np.searchsorted(arrays["times_ns"], t0_ns, side="left"))
    b = int(np.searchsorted(arrays["times_ns"], t0_ns + int(horizon_days) * DAY_NS, side="left"))
    if b <= a:
        return np.zeros((nlat, nlon), dtype=np.float32)
    return np.bincount(arrays["flat"][a:b], minlength=nlat * nlon).reshape(nlat, nlon).astype(np.float32)


if torch is not None:
    from eqforecast.cl_etas import _ConvLSTMCell

    class _DirectNet(nn.Module):
        """2-layer ConvLSTM direct count predictor: (B,T,C,H,W) -> (B,H,W) log-rate."""

        def __init__(self, in_channels=4, hidden1=32, hidden2=16):
            super().__init__()
            self.cell1 = _ConvLSTMCell(in_channels, hidden1)
            self.cell2 = _ConvLSTMCell(hidden1, hidden2)
            self.head = nn.Conv2d(hidden2, 1, kernel_size=1)
            with torch.no_grad():
                self.head.bias.fill_(-3.0)  # softplus(-3) ~= 0.049 counts/cell/7d

        def forward(self, x):
            b, t, _c, hh, ww = x.shape
            h1 = torch.zeros(b, self.cell1.hidden_channels, hh, ww, device=x.device)
            c1 = torch.zeros_like(h1)
            h2 = torch.zeros(b, self.cell2.hidden_channels, hh, ww, device=x.device)
            c2 = torch.zeros_like(h2)
            for step in range(t):
                h1, c1 = self.cell1(x[:, step], h1, c1)
                h2, c2 = self.cell2(h1, h2, c2)
            return self.head(h2).squeeze(1)
else:
    _DirectNet = None


class DirectCLModel:
    """Direct ConvLSTM count model. predict_rate(t0) -> (nlat, nlon) expected ML>=m_ref counts in next 7d."""

    def __init__(self, m_ref=3.5, lookback_days=30, horizon_days=7, stride_days=3,
                 hidden1=32, hidden2=16, epochs=12, lr=1e-3, batch_size=16,
                 weight_decay=1e-4, seed=42, cache_dir=None):
        self.m_ref = float(m_ref)
        self.lookback_days = int(lookback_days)
        self.horizon_days = int(horizon_days)
        self.stride_days = int(stride_days)
        self.hidden1 = int(hidden1)
        self.hidden2 = int(hidden2)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.cache_dir = Path(cache_dir) if cache_dir else Path("pipeline/data/cl_direct_cache")
        self.net_ = None
        self.device_ = None
        self._arrays = None
        self._dims = None
        self._feat_mean = None
        self._feat_std = None
        self.history_ = []

    def _dataset_paths(self, train_start, train_end):
        tag = f"direct_{train_start}_{train_end}_s{self.stride_days}_lb{self.lookback_days}_h{self.horizon_days}_m{self.m_ref}"
        return self.cache_dir / f"{tag}_X.npy", self.cache_dir / f"{tag}_y.npy"

    def _build_dataset(self, events, dims, train_start, train_end):
        x_path, y_path = self._dataset_paths(train_start, train_end)
        nlat, nlon = dims[0], dims[1]
        t0s = pd.date_range(pd.Timestamp(train_start) + pd.Timedelta(days=self.lookback_days),
                            pd.Timestamp(train_end) - pd.Timedelta(days=self.horizon_days),
                            freq=f"{self.stride_days}D")
        if x_path.exists() and y_path.exists():
            X = np.load(x_path, mmap_mode="r")
            y = np.load(y_path)
            if X.shape[0] == len(t0s):
                return X, y, t0s
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        arrays = self._arrays
        X = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float16,
                                      shape=(len(t0s), nlat, nlon, self.lookback_days, 4))
        y = np.zeros((len(t0s), nlat, nlon), dtype=np.float32)
        for k, t0 in enumerate(t0s):
            t0_ns = np.datetime64(t0, "ns").astype(np.int64).item()
            X[k] = _sample_tensor(arrays, dims, t0_ns, self.lookback_days, self.m_ref).astype(np.float16)
            y[k] = _target_counts(arrays, dims, t0_ns, self.horizon_days)
            if k % 500 == 0:
                print(f"  dataset {k}/{len(t0s)}")
        X.flush()
        np.save(y_path, y)
        return np.load(x_path, mmap_mode="r"), y, t0s

    def fit(self, events, grid, train_start, train_end):
        from eqforecast.cl_etas import _grid_dims
        if torch is None or _DirectNet is None:
            raise RuntimeError("torch is required for DirectCLModel")
        self._dims = _grid_dims(grid)
        self._arrays = _prep_arrays(events, self._dims, self.m_ref)
        X, y, _t0s = self._build_dataset(events, self._dims, train_start, train_end)
        n = X.shape[0]
        print(f"Direct dataset: {n} samples, X={X.shape}, mean counts/cell={y.mean():.4f}")

        # per-channel standardization stats from an even subsample
        sub_idx = np.linspace(0, n - 1, min(n, 1000)).astype(int)
        sub = np.asarray(X[sub_idx], dtype=np.float32)
        axes = (0, 1, 2, 3)
        self._feat_mean = sub.mean(axis=axes)
        self._feat_std = sub.std(axis=axes) + 1e-8

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        n_val = max(8, n // 5)
        idx_tr = np.arange(n - n_val)
        idx_va = np.arange(n - n_val, n)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_ = dev
        net = _DirectNet(in_channels=4, hidden1=self.hidden1, hidden2=self.hidden2).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        def batch_tensor(idxs):
            arr = np.asarray(X[idxs], dtype=np.float32)
            arr = (arr - self._feat_mean) / self._feat_std
            arr = np.transpose(arr, (0, 3, 4, 1, 2))
            return torch.from_numpy(np.ascontiguousarray(arr)).to(dev)

        def poisson_loss(pred_raw, target):
            lam = F.softplus(pred_raw) + 1e-6
            return (lam - target * torch.log(lam)).mean()

        best_val, best_state, bad = np.inf, None, 0
        for epoch in range(self.epochs):
            net.train()
            perm = rng.permutation(idx_tr)
            tot = 0.0
            for s in range(0, len(perm), self.batch_size):
                idxs = perm[s:s + self.batch_size]
                xb = batch_tensor(idxs)
                yb = torch.from_numpy(np.ascontiguousarray(y[idxs])).to(dev)
                opt.zero_grad()
                loss = poisson_loss(net(xb), yb)
                loss.backward()
                opt.step()
                tot += float(loss.item()) * len(idxs)
            tr_loss = tot / max(len(idx_tr), 1)
            net.eval()
            with torch.no_grad():
                vals = []
                for s in range(0, len(idx_va), self.batch_size):
                    idxs = idx_va[s:s + self.batch_size]
                    vals.append(float(poisson_loss(net(batch_tensor(idxs)),
                                                   torch.from_numpy(np.ascontiguousarray(y[idxs])).to(dev)).item()) * len(idxs))
                val_loss = sum(vals) / max(len(idx_va), 1)
            act_val = val_loss
            if val_loss < best_val - 1e-5:
                best_val, bad = val_loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
            self.history_.append((epoch, tr_loss, val_loss))
            print(f"  epoch {epoch}: train PoissonNLL={tr_loss:.4f} val={val_loss:.4f}", flush=True)
            if bad >= 4:
                print("  early stop")
                break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net_ = net
        return self

    def predict_rate(self, t0, horizon_days=None):
        """Expected ML>=m_ref counts per cell in [t0, t0+horizon). Horizon!=7 scaled linearly."""
        if self.net_ is None:
            raise RuntimeError("DirectCLModel is not fitted")
        hz_days = self.horizon_days if horizon_days is None else int(horizon_days)
        t0_ns = np.datetime64(pd.Timestamp(t0), "ns").astype(np.int64).item()
        sample = _sample_tensor(self._arrays, self._dims, t0_ns, self.lookback_days, self.m_ref)
        arr = (sample - self._feat_mean) / self._feat_std
        x = np.transpose(arr, (2, 3, 0, 1))[None].astype(np.float32)
        with torch.no_grad():
            raw = self.net_(torch.from_numpy(np.ascontiguousarray(x)).to(self.device_))
            rate = F.softplus(raw)[0].detach().cpu().numpy()
        if hz_days != self.horizon_days:
            rate = rate * (hz_days / self.horizon_days)
        return rate
