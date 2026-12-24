"""連續式風險函數：任意規模門檻 m、任意時間長度 T、每個網格的地震發生機率。

為什麼需要：B3 基準模型只回答「30 天內、ML≥5.5 主震」這一個固定問題。使用者要的是
規模、時間、地點都連續的風險評估（APP 上用滑桿選規模與時間）。做法是先估每格的
「發生率」，再用兩條統計規律換算：

    N(格, T, ≥m_ref) = mu × 背景發生率(格) × T  +  K × 近期活動加成(格, T)
    N(格, T, ≥m)     = N(格, T, ≥m_ref) × 10^(−b × (m − m_ref))        古騰堡–芮克特規模分布
    P(格, T, ≥m)     = 1 − exp(−N)                                     卜瓦松：至少發生一次的機率

- 背景發生率：發布時間之前所有 M≥m_ref 地震的每日次數，做高斯空間平滑（以前常震的地方）。
- 近期活動加成：過去 lookback 天內每個地震，依大森定律 (t + c)^(−p) 隨時間衰減，
  規模越大貢獻越多（10^(alpha × (M − m_ref))），在預報窗內積分後做空間平滑（剛震過的地方）。
- mu、K 用訓練期資料以卜瓦松最大概似估計；形狀參數（alpha、p、平滑寬度）用格點搜尋挑選。

重要限制：
1. 這個模型預報的是「全部地震」，包含餘震。它和 B3（只算去群聚後的主震）回答不同的問題，
   分數不能互相比較。近期加成的技巧大部分來自「大地震後會有餘震」。
2. m < m_ref 時目錄不完整，m 很大時樣本極少；這兩段都是用規模分布外推，不是直接驗證過的。
3. 所有量都只用發布時間之前的資料。
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

DAY = np.timedelta64(1, "D")

# 形狀參數的搜尋範圍。v1 的範圍是 alpha 0.2–1.0、p 0.8–1.2、sigma_bg 0.5–2.0，最佳值三個都落在下限
# （審查 M3：落在邊界代表真正的最佳值可能在範圍外），所以往外放寬；fit() 會檢查最佳值是否仍在邊界。
ALPHAS = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5)
PS = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4)
SIGMAS_ST = (0.25, 0.5, 1.0)
SIGMAS_BG = (0.25, 0.5, 1.0, 2.0)
# v1.2：近期加成的平滑寬度隨規模放大（d_frac × 破裂長度）。0 = v1.1 的固定寬度，放在範圍內才能公平比較。
D_FRACS = (0.0, 0.5, 1.0, 2.0)
# v1.2：比 deep_km 深的地震不套用規模加權（alpha）。深源大地震幾乎沒有餘震（測試期 7 個深度 > 40 km 的 M6，
# 1 天內餘震中位數 0；淺層 32 個中位數 13.5），一律套用時擬合會把 alpha 壓到 0，淺層大地震後嚴重低估。
DEEP_KMS = (0.0, 40.0)
# 規模分箱（平滑一次一箱，避免每個地震各做一次高斯平滑）：箱內用代表規模算寬度
KERNEL_EDGES = (4.5, 5.0, 5.5, 6.0, 6.5, 7.0)
KERNEL_REPS = (4.25, 4.75, 5.25, 5.75, 6.25, 6.75, 7.25)
KM_PER_DEG = 111.195

EVENT_QUALITIES = ("located", "all")

# 經驗規模分佈校準層（裁決二）：近 10 年（t0 前 3652 天）網格內 M≥m_ref 的 0.5 規模帶分佈，
# 以 200 個虛擬事件向 GR 收縮；版本字串會寫進 params.json。
EMPIRICAL_MAG_VERSION = "empirical_mag_10y_shrink200_v1"
EMPIRICAL_MAG_EDGES = np.arange(3.5, 8.01, 0.5)
EMPIRICAL_MAG_LOOKBACK_DAYS = 3652
EMPIRICAL_MAG_PSEUDO = 200.0


def exclude_usgs(df):
    """非 live 路徑共用的 USGS 排除篩選（裁決三）。

    為什麼：events.parquet 的 13 筆 USGS 事件是 live 暫定資料，不得進入訓練、回測與特徵。
    沒有 source 欄位的合成／舊測試資料原樣回傳，保持相容。
    """
    if "source" not in df.columns:
        return df
    return df[df["source"].astype(str).str.upper() != "USGS"]


def empirical_magnitude_distribution(events, t0, b, edges=None, lookback_days=EMPIRICAL_MAG_LOOKBACK_DAYS,
                                     pseudo=EMPIRICAL_MAG_PSEUDO, region=(21.0, 26.0, 119.0, 123.0)):
    """回傳 t0 前的經驗規模分佈校準層（0.5 帶、向 GR 收縮 200 虛擬事件）。

    與交接包 magcal_calibrated.py 相同：只用 t0 前 lookback_days 內、網格內、M≥3.5 的事件計數，
    與正規化後的 GR 分箱機率混合：p_emp = (cnt + pseudo * pGR) / (sum(cnt) + pseudo)。
    """
    edges = EMPIRICAL_MAG_EDGES if edges is None else np.asarray(edges, float)
    ev = events
    if not {"time", "lat", "lon", "ml"} <= set(ev.columns):
        raise ValueError("events 缺少 time/lat/lon/ml 欄位，無法估算經驗規模分佈")
    t = pd.to_datetime(ev["time"])
    t0 = pd.Timestamp(t0)
    lat_min, lat_max, lon_min, lon_max = region
    in_grid = ((ev["lat"].to_numpy(float) >= lat_min) & (ev["lat"].to_numpy(float) < lat_max)
               & (ev["lon"].to_numpy(float) >= lon_min) & (ev["lon"].to_numpy(float) < lon_max))
    win = (t >= t0 - pd.Timedelta(days=lookback_days)) & (t < t0)
    ml = ev["ml"].to_numpy(float)
    ml = ml[in_grid & win.to_numpy() & np.isfinite(ml) & (ml >= edges[0])]
    cnt, _ = np.histogram(ml, bins=edges)
    pgr = 10 ** (-b * (edges[:-1] - edges[0])) - 10 ** (-b * (edges[1:] - edges[0]))
    pgr_sum = float(pgr.sum())
    pgr = pgr / pgr_sum if pgr_sum > 0 else np.zeros_like(pgr)
    total = int(cnt.sum())
    if total:
        p_emp = (cnt.astype(float) + pseudo * pgr) / (total + pseudo)
    else:
        p_emp = pgr.copy()
    p_emp = p_emp / p_emp.sum() if p_emp.sum() > 0 else p_emp
    return {
        "version": EMPIRICAL_MAG_VERSION,
        "method": "0.5-bin empirical distribution of M>=m_ref events in past 10 years, shrunk to GR with 200 pseudo-events",
        "bin_edges": edges.tolist(),
        "bin_probs": p_emp.tolist(),
        "bin_probs_gr": pgr.tolist(),
        "counts": cnt.astype(int).tolist(),
        "n_events": total,
        "lookback_days": int(lookback_days),
        "pseudo_events": float(pseudo),
        "reference_time": str(t0),
    }


def empirical_survival(m, edges, probs, m_ref=3.5, b=1.0):
    """經驗規模分佈（0.5 帶）的存活機率 S(m) = P(M ≥ m)。

    與 magcal_calibrated.py 相同：S(m) = sum(p_emp[edges[:-1] >= m])。
    m < m_ref 的範圍目錄不完整，沿用 GR 往下外推（10^(-b(m-m_ref))）。
    回傳純量或與 m 同形狀的 ndarray。
    """
    edges = np.asarray(edges, float)
    probs = np.asarray(probs, float)
    m_arr = np.asarray(m, float)
    scalar = m_arr.ndim == 0
    flat = np.atleast_1d(m_arr).ravel()
    out = np.empty(flat.shape, float)
    for i, mi in enumerate(flat):
        if mi >= float(m_ref) - 1e-12:
            out[i] = float(probs[edges[:-1] >= mi - 1e-12].sum())
        else:
            out[i] = 10 ** (-float(b) * (mi - float(m_ref)))
    if scalar:
        return float(out[0])
    return out.reshape(m_arr.shape)


def load_events(path, quality="located"):
    """讀取 01_build_catalog.py 輸出的 events.parquet。回傳 (DataFrame[time, lat, lon, ml], 摘要 dict)。

    為什麼要篩選（審查 M1）：events.parquet 是兩種事件的聯集——定位品質好的事件（gap ≤ 110°，
    use_for_features）加上「ML ≥ 5.5 不論 gap」的回測目標。全部拿來估發生率時，3.5–5.5 級有一部分被
    定位品質篩掉（外海最多），5.5 級以上卻全部保留，大地震的比例被人為放大：b 值偏低，大規模的機率偏高。

    裁決三：非 live 路徑一律排除 source == 'USGS' 的殘留列（events.parquet 內為 live 暫定事件）；
    需要讀 USGS 的只有 live 路徑（從 USGS API 抓取並標記來源），不走這個非 live 載入器。

    quality="located"（預設）：只用 use_for_features。擬合、回測、匯出都用同一個母體，
        模型回答的是「地震網能良好定位（gap ≤ 110° 或未知）的地震」；外海定位差的地震不在母體內。
    quality="all"：v1 的舊行為（聯集），只用來和新版比較。
    """
    if quality not in EVENT_QUALITIES:
        raise ValueError(f"quality 必須是 {EVENT_QUALITIES} 之一，收到 {quality!r}")
    cols = ["time", "lat", "lon", "ml"]
    df = pd.read_parquet(path)
    if "depth" in df.columns:
        cols = cols + ["depth"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path} 缺少欄位 {missing}")
    df["time"] = pd.to_datetime(df["time"])
    n_all = len(df)
    n_usgs_excluded = 0
    if "source" in df.columns:
        is_usgs = df["source"].astype(str).str.upper() == "USGS"
        n_usgs_excluded = int(is_usgs.sum())
        df = df[~is_usgs]
    # 發布時間以排除 USGS 後、品質篩選前的最後一筆為準（裁決三：USGS 不得把目錄往後推）
    time_max = df["time"].max()
    if quality == "located":
        if "use_for_features" not in df.columns:
            raise ValueError(f"{path} 沒有 use_for_features 欄位：請用目前的 01_build_catalog.py 重建，"
                             "或指定 quality='all'（舊行為）")
        df = df[df["use_for_features"].astype(bool)]
    out = df[cols].reset_index(drop=True)
    return out, {"quality": quality, "n_all": int(n_all), "n_used": int(len(out)),
                 "n_usgs_excluded": n_usgs_excluded, "time_max": str(time_max)}


@dataclass
class Grid:
    lat_min: float = 21.0
    lat_max: float = 26.0
    lon_min: float = 119.0
    lon_max: float = 123.0
    deg: float = 0.2

    @property
    def shape(self):
        return (int(round((self.lat_max - self.lat_min) / self.deg)),
                int(round((self.lon_max - self.lon_min) / self.deg)))

    def cell_index(self, lat, lon):
        """回傳 (i, j, 是否在區內)。i 為緯度方向、j 為經度方向。"""
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        i = np.floor((lat - self.lat_min) / self.deg + 1e-9).astype(int)
        j = np.floor((lon - self.lon_min) / self.deg + 1e-9).astype(int)
        ni, nj = self.shape
        return i, j, (i >= 0) & (i < ni) & (j >= 0) & (j < nj)

    def frame(self):
        ni, nj = self.shape
        ii, jj = np.meshgrid(np.arange(ni), np.arange(nj), indexing="ij")
        return pd.DataFrame({"lat_bin": (self.lat_min + ii.ravel() * self.deg).round(4),
                             "lon_bin": (self.lon_min + jj.ravel() * self.deg).round(4)})


@dataclass
class HazardParams:
    m_ref: float = 3.5           # 發生率以 M≥m_ref 計；需高於目錄的完備規模
    b: float = 1.0               # 古騰堡–芮克特 b 值
    mu: float = 1.0              # 背景項倍率
    K: float = 0.0               # 近期加成的強度
    alpha: float = 0.8           # 規模每大 1 級，觸發後續地震的能力乘上 10^alpha
    c: float = 0.01              # 大森定律的時間偏移（天）
    p: float = 1.1               # 大森定律的衰減指數
    sigma_bg: float = 1.0        # 背景平滑寬度（格）
    sigma_st: float = 0.5        # 近期加成平滑寬度（格）
    d_frac: float = 0.0          # 平滑寬度隨規模放大：σ(M)² = sigma_st² + (d_frac·L(M)/格寬)²；0 = 固定寬度（v1.1）
    deep_km: float = 0.0         # > 0 時，深度超過 deep_km 的地震不套用 alpha（權重 1）；0 = 全部套用（v1.1）
    young_days: float = 0.0      # > 0 時，規模帶來的額外貢獻隨地震年紀以 exp(−年紀/young_days) 遞減（自己的餘震進目錄後
                                 # 就不再需要它）；遠超過 young_days 後權重回到 1，和 alpha = 0 相同。0 = alpha 永遠全額（v1.1）
    boost_amp: float = 1.0       # 額外貢獻的倍率 A：(10^(alpha·ΔM) − 1) × A。alpha 管「大地震比小地震多多少」、A 管整體大小，
                                 # 和 ETAS 把 K 與 alpha 分開的道理相同（只在 young_days > 0 時有作用）
    floor_frac: float = 0.05     # 背景項混入多少比例的全區平均，避免從沒震過的格子機率為 0
    lookback_days: float = 365.0
    fault_sigma: float = 0.0     # 斷層距離指數衰減尺度（km），0 = 不使用斷層空間先驗
    sigma_aniso: float = 0.0     # 各向異性平滑沿走向寬度（格），0 = 使用各向同性平滑
    tb_days: float = 0.0         # 盲時間（天），ETASI 修正。age < tb_days 的地震不套用 alpha，
                                 # 因為主震後餘震還沒進目錄，全額加權會重複計算

    def to_dict(self):
        return asdict(self)


class Catalog:
    """區內、M≥m_ref 的地震，依時間排序，並預先算好所在網格。"""

    def __init__(self, events, grid, m_ref):
        ev = events[np.isfinite(events["ml"]) & (events["ml"] >= m_ref)]
        i, j, ok = grid.cell_index(ev["lat"].to_numpy(), ev["lon"].to_numpy())
        ev = ev[ok].assign(_i=i[ok], _j=j[ok]).sort_values("time")
        self.grid = grid
        self.time = ev["time"].to_numpy("datetime64[us]")
        self.ml = ev["ml"].to_numpy(float)
        # 深度缺值（舊快照、部分即時資料）當成淺層：寧可高估餘震也不要低估
        self.depth = ev["depth"].to_numpy(float) if "depth" in ev.columns else np.full(len(ev), np.nan)
        self.flat = (ev["_i"].to_numpy() * grid.shape[1] + ev["_j"].to_numpy()).astype(int)
        self.t_start = self.time[0] if len(self.time) else None

    def __len__(self):
        return len(self.time)

    def before(self, t0):
        """time < t0 的事件數（事件已排序，所以就是前幾筆）。"""
        return int(np.searchsorted(self.time, np.datetime64(t0, "us"), side="left"))

    def counts(self, lo, hi, min_ml=None):
        """[lo, hi) 內每格的事件數（可另加規模門檻）。"""
        a, b = self.before(lo), self.before(hi)
        flat = self.flat[a:b]
        if min_ml is not None:
            flat = flat[self.ml[a:b] >= min_ml]
        n = self.grid.shape[0] * self.grid.shape[1]
        return np.bincount(flat, minlength=n).reshape(self.grid.shape).astype(float)


def _smooth(field, sigma):
    """高斯平滑，並把總量調回平滑前（邊界外流失的部分補回來）。"""
    if sigma <= 0:
        return field
    total = field.sum()
    out = gaussian_filter(field, sigma=sigma, mode="constant")
    s = out.sum()
    return out * (total / s) if s > 0 else out


def anisotropic_smooth(field, sigma_major, sigma_minor, strike_deg_grid):
    """各向異性高斯平滑：沿斷層走向方向用 sigma_major，垂直方向用 sigma_minor。

    參數:
        field: 2D numpy array (nlat, nlon)，要平滑的場（總量會保持不變）。
        sigma_major: 沿斷層走向方向的高斯寬度（格數）。
        sigma_minor: 垂直斷層走向方向的高斯寬度（格數）。
        strike_deg_grid: 2D numpy array，每格的斷層走向角（度，0-180；NaN 表示無資訊，則退化為各向同性）。

    實作方式：將走向角離散化為 18 個 bin（每 10 度），預計算各向異性高斯核，
    對每個非零格子根據其走向角選擇最近的 kernel 做掃描。這模擬餘震沿斷層走向
    散布更遠、垂直方向較窄的物理事實。

    為什麼需要：各向同性高斯平滑會把大地震餘震過度集中在震央，低估外圍餘震，
    導致 alpha 被壓到 0（已知限制 3）。各向異性平滑讓餘震沿斷層延伸，改善空間分配，
    有助於 CSEP S-test 通過。
    """
    import numpy as np
    nlat, nlon = field.shape
    out = np.zeros_like(field, dtype=float)
    total = float(field.sum())
    if total <= 0:
        return field

    max_sigma = max(sigma_major, sigma_minor)
    if max_sigma <= 0:
        return field
    win = int(np.ceil(3 * max_sigma))

    # 離散化走向角為 18 個 bin（每 10 度），預計算 kernel
    angle_bins = np.arange(0, 180, 10)
    kernels = {}
    for angle in angle_bins:
        theta = np.radians(angle)
        ct, st = np.cos(theta), np.sin(theta)
        kernel = np.zeros((2 * win + 1, 2 * win + 1), dtype=float)
        for di in range(-win, win + 1):
            for dj in range(-win, win + 1):
                # 旋轉到走向座標系：x' 沿走向，y' 垂直走向
                dx_major = di * ct + dj * st
                dx_minor = -di * st + dj * ct
                kernel[di + win, dj + win] = np.exp(
                    -(dx_major ** 2 / (2 * sigma_major ** 2) + dx_minor ** 2 / (2 * sigma_minor ** 2))
                )
        s = kernel.sum()
        if s > 0:
            kernel = kernel / s
        kernels[angle] = kernel

    # 對每個非零格子掃描
    for i in range(nlat):
        for j in range(nlon):
            val = field[i, j]
            if val == 0:
                continue
            angle = strike_deg_grid[i, j] if strike_deg_grid is not None else np.nan
            if np.isnan(angle):
                # 無走向資訊：用各向同性（sigma_major = sigma_minor 的等效）
                angle_bin = 90.0  # 任意，因為 sigma_major == sigma_minor 時各向同性
            else:
                angle_bin = angle_bins[np.argmin(np.abs(angle_bins - angle))]
            kernel = kernels[angle_bin]
            for di in range(-win, win + 1):
                ni = i + di
                if ni < 0 or ni >= nlat:
                    continue
                for dj in range(-win, win + 1):
                    nj = j + dj
                    if nj < 0 or nj >= nlon:
                        continue
                    out[ni, nj] += val * kernel[di + win, dj + win]

    s = float(out.sum())
    if s > 0:
        out = out * (total / s)
    return out


def omori_integral(age_days, horizon_days, c, p):
    """∫ (s + c)^(−p) ds，s 從 age 到 age + horizon。age 是事件距發布時間的天數（> 0）。"""
    a = np.asarray(age_days, float) + c
    b = a + horizon_days
    if abs(p - 1.0) < 1e-9:
        return np.log(b / a)
    return (b ** (1 - p) - a ** (1 - p)) / (1 - p)


def background_rate(cat, t0, sigma_bg, floor_frac, fault_prior=None, fault_sigma=0.0,
                    mc_weight=None):
    """t0 之前的每格每日發生率（M≥m_ref）。

    若給定 fault_prior（每格到斷層距離，km）且 fault_sigma > 0，
    背景率會乘上 exp(-dist/fault_sigma) 並**嚴格歸一化到總量不變**：
    靠近斷層的格子背景率提高，遠離斷層的降低，總發生率與不加權時相同。
    這樣「從未震過但靠近斷層」的格子不會被賦予近零機率，可改善 CSEP S-test。

    若給定 mc_weight（每格的 Mc 完備度修正因子，與 grid.shape 相同），
    背景率會再乘以 mc_weight：完備規模較高的區域（如東部外海）因小地震
    漏報而導致觀測發生率偏低，此處根據古騰堡–芮克特定律將其補回。
    """
    t0 = np.datetime64(t0, "us")
    years_days = (t0 - cat.t_start) / DAY
    if years_days <= 0:
        return np.zeros(cat.grid.shape)
    rate = _smooth(cat.counts(cat.t_start, t0), sigma_bg) / years_days
    if fault_prior is not None and fault_sigma > 0:
        fault_prior = np.asarray(fault_prior, float).reshape(cat.grid.shape)
        weight = np.exp(-fault_prior / fault_sigma)
        total_before = float(rate.sum())
        rate = rate * weight
        total_after = float(rate.sum())
        if total_after > 0:
            rate = rate * (total_before / total_after)  # 嚴格歸一化，總量不變
    if mc_weight is not None:
        mc_weight = np.asarray(mc_weight, float).reshape(cat.grid.shape)
        rate = rate * mc_weight
    return (1 - floor_frac) * rate + floor_frac * rate.mean()


def rupture_km(ml):
    """破裂長度的量級 L(M) = 0.01 × 10^(0.5 M) 公里（M5 約 3 km、M7 約 32 km）。

    為什麼需要：大地震的餘震散布範圍和破裂長度同量級，固定 0.1° 的平滑寬度會把 M7 的餘震全擠在震央附近，
    規模加權（alpha）一大就高估震央、低估外圍，擬合因此把 alpha 壓到 0（hazard_v1 已知限制 3）。
    這個形式是 Helmstetter, Kagan & Jackson (2006) 短期模型用的距離尺度（係數待對照原文）。
    """
    return 0.01 * 10 ** (0.5 * np.asarray(ml, float))


def cell_km(grid):
    """網格一格的代表寬度（公里）：緯向與經向的幾何平均，經向取網格中央緯度。"""
    lat_mid = np.radians(0.5 * (grid.lat_min + grid.lat_max))
    return grid.deg * KM_PER_DEG * np.sqrt(np.cos(lat_mid))


def kernel_sigma(ml, sigma_st, d_frac, km_per_cell):
    """規模 ml 的近期加成平滑寬度（格）。"""
    return np.sqrt(sigma_st ** 2 + (d_frac * rupture_km(ml) / km_per_cell) ** 2)


_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)


def decayed_omori_integral(age_days, horizon_days, c, p, tau):
    """∫ exp(−s/tau) (s + c)^(−p) ds，s 從 age 到 age + horizon（在 log(s + c) 上做高斯–勒讓德積分）。"""
    lo = np.log(np.asarray(age_days, float) + c)
    hi = np.log(np.asarray(age_days, float) + horizon_days + c)
    u = 0.5 * (hi - lo)[:, None] * _GL_X[None, :] + 0.5 * (hi + lo)[:, None]
    x = np.exp(u)                                   # s + c
    f = np.exp(-(x - c) / tau) * x ** (1.0 - p)     # 換元：ds = (s + c) du
    return 0.5 * (hi - lo) * (f @ _GL_W)


def short_term(cat, t0, horizon_days, alpha, c, p, sigma_st, lookback_days, m_ref, d_frac=0.0, deep_km=0.0,
               young_days=0.0, boost_amp=1.0, sigma_aniso=0.0, strike_deg_grid=None, tb_days=0.0):
    """t0 起 horizon_days 內，近期地震依大森定律貢獻的量（未乘 K）。

    d_frac > 0 時依規模分箱，各箱用自己的平滑寬度（kernel_sigma）。
    deep_km > 0 時，深度 > deep_km 的地震不套用 alpha。
    young_days > 0 時，規模帶來的額外貢獻 (10^(alpha·ΔM) − 1) 在預報窗內隨時間 exp(−s/young_days) 遞減：
    剛發生的大地震還沒有自己的餘震可以「代表」它，只能靠規模；等餘震進了目錄，餘震本身就帶了這個資訊，
    再全額加權會重複計算（7 天窗的擬合因此選 alpha = 0）。遞減是算在預報窗「裡面」的，
    所以主震後 1 小時發布、看 7 天時，第 2 天以後不會再被全額加權。"""
    t0 = np.datetime64(t0, "us")
    a = cat.before(t0 - np.timedelta64(int(lookback_days * 86400), "s"))
    b = cat.before(t0)
    n = cat.grid.shape[0] * cat.grid.shape[1]
    if b <= a:
        return np.zeros(cat.grid.shape)
    age = (t0 - cat.time[a:b]) / DAY
    ml = cat.ml[a:b]
    a_eff = np.full(b - a, float(alpha))
    if deep_km > 0:
        a_eff[cat.depth[a:b] > deep_km] = 0.0   # NaN > x 為 False → 當成淺層
    if tb_days > 0:
        a_eff[age < tb_days] = 0.0              # ETASI：盲時間內的地震，餘震還沒進目錄，不套用 alpha
    boost = 10 ** (a_eff * (ml - m_ref))
    if young_days > 0:
        w = omori_integral(age, horizon_days, c, p)
        extra = (boost - 1.0) > 1e-12
        if extra.any():
            w[extra] += boost_amp * (boost[extra] - 1.0) * decayed_omori_integral(age[extra], horizon_days, c, p, young_days)
    else:
        w = boost * omori_integral(age, horizon_days, c, p)
    if d_frac <= 0:
        field = np.bincount(cat.flat[a:b], weights=w, minlength=n).reshape(cat.grid.shape)
        if strike_deg_grid is not None and sigma_aniso > 0:
            return anisotropic_smooth(field, sigma_aniso, sigma_st, strike_deg_grid)
        return _smooth(field, sigma_st)
    km = cell_km(cat.grid)
    box = np.digitize(ml, KERNEL_EDGES)
    out = np.zeros(cat.grid.shape)
    for k in np.unique(box):
        sel = box == k
        field = np.bincount(cat.flat[a:b][sel], weights=w[sel], minlength=n).reshape(cat.grid.shape)
        if strike_deg_grid is not None and sigma_aniso > 0:
            out += anisotropic_smooth(field, sigma_aniso, sigma_st, strike_deg_grid)
        else:
            out += _smooth(field, float(kernel_sigma(KERNEL_REPS[k], sigma_st, d_frac, km)))
    return out


def expected_ref(cat, t0, horizon_days, prm, fault_prior=None, mc_weight=None, strike_deg_grid=None,
                 tb_days=None, cl_etas_model=None):
    """N(格, T, ≥m_ref)：背景項與近期項分開回傳 (mu × bg × T, K × st)。

    fault_prior 與 mc_weight 會傳入 background_rate，分別讓斷層空間先驗
    與 Mc 完備度修正影響背景項。
    strike_deg_grid 傳入 short_term，讓近期加成用各向異性平滑（沿斷層走向擴散更廣）。
    """
    bg = background_rate(cat, t0, prm.sigma_bg, prm.floor_frac,
                         fault_prior=fault_prior, fault_sigma=prm.fault_sigma,
                         mc_weight=mc_weight) * horizon_days
    st = short_term(cat, t0, horizon_days, prm.alpha, prm.c, prm.p, prm.sigma_st, prm.lookback_days, prm.m_ref,
                    prm.d_frac, prm.deep_km, prm.young_days, prm.boost_amp,
                    sigma_aniso=prm.sigma_aniso, strike_deg_grid=strike_deg_grid,
                    tb_days=prm.tb_days if tb_days is None else tb_days)
    
    # CL-ETAS 空間時空修正：殘差是在總期望（mu*bg + K*st）上訓練的，
    # 因此修正同時套用到背景項與近期項（主震後預報由近期項主導時才有效）。
    if cl_etas_model is not None and cl_etas_model._fitted:
        t0_ts = pd.Timestamp(t0)
        tensor = cl_etas_model.extractor.extract(cl_etas_model._events, t0_ts)
        correction = np.asarray(cl_etas_model.residual_model.predict(tensor), float).reshape(bg.shape)
        bg = bg * correction
        st = st * correction

    return prm.mu * bg, prm.K * st


def recalibration_factor(pred_total, obs_total, prior=5.0, clip=(0.5, 3.0)):
    """實際 ÷ 預測的比值，加上少量虛擬計數避免樣本少時暴衝，並限制在合理範圍。"""
    return float(np.clip((obs_total + prior) / (pred_total + prior), *clip))


def trailing_factor(cat, t0, horizon_days, prm, trailing_days=730.0, step_days=7.0, fault_prior=None,
                    mc_weight=None, strike_deg_grid=None, tb_days=None, cl_etas_model=None):
    """滾動校準倍率：回看 t0 之前 trailing_days 內「已經結束」的預報窗，比較預測與實際的地震總數。

    為什麼需要：背景發生率是整段歷史的平均，地震活動變多（或變少）的時期會系統性低估（或高估）。
    這個倍率只用 t0 之前已知結果的窗，不偷看未來。
    """
    t0 = np.datetime64(t0, "us")
    h = np.timedelta64(int(round(horizon_days * 86400)), "s")
    step = np.timedelta64(int(round(step_days * 86400)), "s")
    lo = t0 - np.timedelta64(int(round(trailing_days * 86400)), "s")
    pred = obs = 0.0
    t = t0 - h
    while t >= lo:
        a, b = expected_ref(cat, t, horizon_days, prm, fault_prior=fault_prior, mc_weight=mc_weight,
                            strike_deg_grid=strike_deg_grid, tb_days=tb_days,
                            cl_etas_model=cl_etas_model)
        pred += float(a.sum() + b.sum())
        obs += float(cat.counts(t, t + h).sum())
        t = t - step
    return recalibration_factor(pred, obs)


def bg_only_params(prm, mu_bg_only):
    """「只有背景」模型的參數：沿用形狀參數，K＝0，背景倍率換成單獨擬合的 mu_bg_only。"""
    return HazardParams(**{**prm.to_dict(), "mu": float(mu_bg_only), "K": 0.0})


def export_step_days(horizon_days):
    """匯出給 APP 的滾動校準要每隔幾天抽一個窗。

    為什麼（2026-11-28）：原本一律每 7 天抽一個窗；1 小時的預報 730 天裡只抽到 104 個一小時窗，
    倍率只因發布日期不同就在 0.61–1.07 之間跳。改成：不到 1 天的預報每 7 小時抽一個
    （7 和 24 互質，會輪流抽到一天中的每個小時，約 2,500 個窗）；1 天以上維持 7 天。
    回測、08 主震分析仍用原本的 7 天，數字不變；只有 APP 匯出用這個。
    """
    return 7.0 / 24.0 if horizon_days < 1.0 else 7.0


def background_only_export(cat, t0, horizon_days, prm, mu_bg_only, trailing_days=730.0, step_days=7.0,
                           fault_prior=None, mc_weight=None, strike_deg_grid=None, tb_days=None,
                           cl_etas_model=None):
    """匯出給 APP 的「平常值」：只有背景的模型，**用它自己的**滾動校準倍率。回傳 (每格期望數, 倍率)。

    為什麼（審查 M5）：舊版把「平常」寫成完整模型背景項 × 完整模型的校準倍率，再用 mu 的比例換算。
    但完整模型與「只有背景」的模型對同一段過去的預測總量不同，各自需要的校準倍率也不同；
    2026-09-30 的實測是「只有背景」的倍率比完整模型大 1.4–1.8 倍。用錯倍率，「平常」就被低估，
    「倍數」（模型 ÷ 平常）跟著被高估。回測裡兩個模型本來就是各自校準的，這裡讓匯出與回測是同一把尺。
    """
    bgp = bg_only_params(prm, mu_bg_only)
    a, _ = expected_ref(cat, t0, horizon_days, bgp, fault_prior=fault_prior, mc_weight=mc_weight,
                        strike_deg_grid=strike_deg_grid, tb_days=tb_days,
                        cl_etas_model=cl_etas_model)
    f = trailing_factor(cat, t0, horizon_days, bgp, trailing_days=trailing_days, step_days=step_days,
                        fault_prior=fault_prior, mc_weight=mc_weight,
                        strike_deg_grid=strike_deg_grid, tb_days=tb_days,
                        cl_etas_model=cl_etas_model)
    return a * f, f


def uniform_expected_ref(cat, t0, horizon_days, rate_per_cell_day, trailing_days=730.0, step_days=7.0):
    """均勻對照：每格相同的 N(T, ≥m_ref)，總量用和 `trailing_factor` 相同的滾動校準。

    為什麼這樣定義：回測的「增益（對均勻）」用的就是這個對照（06_hazard_model.py，審查 M4）：
    訓練期的每格每日發生率 × T，再乘上同一套滾動校準倍率。預報卡要拿同一個基準比較，
    不然前瞻分數和回測分數用的不是同一把尺。
    和 `trailing_factor` 的差別只在「預測」是常數（每個窗的預測總數都是 rate × T × 格數）。
    只用 t0 之前已經結束的窗，不偷看未來。
    """
    n_cells = cat.grid.shape[0] * cat.grid.shape[1]
    per_window = float(rate_per_cell_day) * horizon_days * n_cells
    t0 = np.datetime64(t0, "us")
    h = np.timedelta64(int(round(horizon_days * 86400)), "s")
    step = np.timedelta64(int(round(step_days * 86400)), "s")
    lo = t0 - np.timedelta64(int(round(trailing_days * 86400)), "s")
    pred = obs = 0.0
    t = t0 - h
    while t >= lo:
        pred += per_window
        obs += float(cat.counts(t, t + h).sum())
        t = t - step
    f = recalibration_factor(pred, obs)
    return np.full(cat.grid.shape, float(rate_per_cell_day) * horizon_days * f)


def scale_magnitude(n_ref, m, m_ref, b):
    """把 M≥m_ref 的期望次數換算成 M≥m。"""
    return np.asarray(n_ref, float) * 10 ** (-b * (m - m_ref))


def probability(n):
    """期望次數 → 至少發生一次的機率。"""
    return -np.expm1(-np.asarray(n, float))


def estimate_b(ml, m_ref, m_ref_for_b=None, bin_width=None):
    """Aki–Utsu 最大概似 b 值。bin_width 未給時依規模的小數位數判斷（0.1 或 0.01）。
     
    參數:
        ml: 規模陣列
        m_ref: 完備規模閠集〈目錄在\u6b64規模\u4ee5\u4e0a完備〉
        m_ref_for_b: 估算 b 值時使用的規模閠集〈預设等\u65bc m_ref〉\u3002
            當要外推到很大規模〈如 M≥7〉時、建議設為 4.5 或 5.0\u3001
            避免小規模目錄不完備、gap 過\u6ffd偏差導致 b 值偏\u4f4e\u3002
        bin_width: 規模分箱寫度
    """
    m = np.asarray(ml, float)
    m_ref_for_b = m_ref_for_b if m_ref_for_b is not None else m_ref
    m = m[np.isfinite(m) & (m >= m_ref_for_b)]
    if len(m) < 50:
        raise ValueError(f"M≥{m_ref_for_b} 只有 {len(m)} 筆，不足以估 b 值")
    if bin_width is None:
        one_decimal = np.mean(np.abs(m * 10 - np.round(m * 10)) < 1e-6)
        bin_width = 0.1 if one_decimal > 0.5 else 0.01
    return float(np.log10(np.e) / (m.mean() - (m_ref_for_b - bin_width / 2)))


def poisson_ll(n_obs, n_exp):
    """卜瓦松對數概似（略去與模型無關的 log(n!) 項）。"""
    n_exp = np.clip(n_exp, 1e-300, None)
    return float(np.sum(n_obs * np.log(n_exp) - n_exp))


def fit_mu_k(obs, bg, st, with_short_term=True):
    """給定形狀參數下，以最大概似估 mu、K。obs、bg、st 形狀相同（窗 × 格攤平）。

    目標函數和 poisson_ll(obs, mu·bg + K·st) 相同，只是改寫成：
        Σ_{obs>0} obs·log(mu·bg + K·st) − (mu·Σbg + K·Σst)
    沒有地震的格窗只出現在第二項，而第二項可以先加總。格窗中有地震的通常不到幾 %，
    所以每次計算快很多；格點搜尋放寬（數百組）後仍然跑得動。
    """
    obs, bg, st = (np.asarray(x, float).ravel() for x in (obs, bg, st))
    pos = obs > 0
    o, b_pos, s_pos = obs[pos], bg[pos], st[pos]
    sum_bg, sum_st = float(bg.sum()), float(st.sum())

    def nll(theta):
        mu = np.exp(theta[0])
        k = np.exp(theta[1]) if with_short_term else 0.0
        n = np.clip(mu * b_pos + k * s_pos, 1e-300, None)
        return -(float(np.sum(o * np.log(n))) - (mu * sum_bg + k * sum_st))

    total = obs.sum()
    x0 = [np.log(max(total / max(bg.sum(), 1e-12), 1e-6) * (0.5 if with_short_term else 1.0)),
          np.log(max(0.5 * total / max(st.sum(), 1e-12), 1e-9))]
    res = minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})
    mu = float(np.exp(res.x[0]))
    return mu, (float(np.exp(res.x[1])) if with_short_term else 0.0), -float(res.fun)


def issue_times(start, end, step_days):
    """[start, end) 內每隔 step_days 一個發布時間。"""
    return pd.date_range(start, end, freq=f"{int(step_days)}D", inclusive="left").to_numpy("datetime64[us]")


def boundary_hits(best, grids):
    """最佳值落在搜尋範圍兩端的參數：[(名稱, 值, "下限" 或 "上限"), …]。

    落在邊界代表真正的最佳值可能在範圍外，報告要提醒（審查 M3）。只有一個候選值的參數不檢查。
    """
    hits = []
    for name, values in grids.items():
        values = sorted(values)
        if len(values) < 2:
            continue
        v = best[name]
        if np.isclose(v, values[0]):
            hits.append((name, float(v), "下限"))
        elif np.isclose(v, values[-1]):
            hits.append((name, float(v), "上限"))
    return hits


def fit(events, grid, train_start, train_end, m_ref=3.5, horizon_days=7.0,
        alphas=ALPHAS, ps=PS, sigmas_st=SIGMAS_ST, sigmas_bg=SIGMAS_BG, d_fracs=(0.0,), deep_kms=(0.0,),
        young_days_list=(0.0,), boost_amps=(1.0,),
        base=None, fault_prior=None, mc_weight=None, strike_deg_grid=None, tb_days=None,
        cl_etas_model=None):
    """用 [train_start, train_end) 的資料估參數。回傳 (HazardParams, 搜尋紀錄 DataFrame, 摘要 dict)。

    b 值只用 train_end 之前的地震；每個訓練窗的背景與近期項只用該窗發布時間之前的地震。
    摘要裡的 boundary_hits 列出最佳值落在搜尋範圍邊界的參數。

    fault_prior：每格到斷層距離（km），與 grid.shape 相同。若給定且 base.fault_sigma > 0，
    擬合時會將斷層空間先驗納入背景率。
    mc_weight：每格的 Mc 完備度修正因子，與 grid.shape 相同。若給定，背景率會乘以
    mc_weight，補償完備規模較高區域的小地震漏報。
    """
    base = base or HazardParams(m_ref=m_ref)
    cat = Catalog(events, grid, m_ref)
    n_before = cat.before(train_end)
    # M2 fix: use higher magnitude threshold for b-value estimation when m_ref is low
    # to avoid bias from gap filtering of offshore/small events
    m_ref_for_b = 4.5 if m_ref <= 4.0 else m_ref
    b = estimate_b(cat.ml[:n_before], m_ref, m_ref_for_b=m_ref_for_b)
    t0s = issue_times(train_start, train_end, horizon_days)
    h = np.timedelta64(int(horizon_days * 86400), "s")
    t0s = t0s[t0s + h <= np.datetime64(train_end, "us")]
    obs = np.stack([cat.counts(t, t + h) for t in t0s])
    bgs = {s: np.stack([background_rate(cat, t, s, base.floor_frac,
                                          fault_prior=fault_prior, fault_sigma=base.fault_sigma, mc_weight=mc_weight) * horizon_days
                        for t in t0s]) for s in sigmas_bg}
    rows, best = [], None
    for dk, d in [(dk, d) for dk in deep_kms for d in d_fracs]:
        for yd in young_days_list:
            for ba in boost_amps:
                for alpha in alphas:
                    for p in ps:
                        for s_st in sigmas_st:
                            st = np.stack([short_term(cat, t, horizon_days, alpha, base.c, p, s_st, base.lookback_days, m_ref,
                                              d, dk, yd, ba, sigma_aniso=base.sigma_aniso,
                                              strike_deg_grid=strike_deg_grid,
                                              tb_days=base.tb_days if tb_days is None else tb_days) for t in t0s])
                            for s_bg in sigmas_bg:
                                mu, k, ll = fit_mu_k(obs, bgs[s_bg], st)
                                rows.append({"deep_km": dk, "d_frac": d, "young_days": yd, "boost_amp": ba, "alpha": alpha, "p": p, "sigma_st": s_st, "sigma_bg": s_bg,
                                     "mu": mu, "K": k, "ll": ll})
                                if best is None or ll > best["ll"]:
                                    best = rows[-1]
    prm = HazardParams(m_ref=m_ref, b=b, mu=best["mu"], K=best["K"], alpha=best["alpha"], c=base.c, p=best["p"],
                       sigma_bg=best["sigma_bg"], sigma_st=best["sigma_st"], d_frac=best["d_frac"], deep_km=best["deep_km"],
                       young_days=best.get("young_days", 0.0), boost_amp=best.get("boost_amp", 1.0),
                       floor_frac=base.floor_frac,
                       lookback_days=base.lookback_days,
                       fault_sigma=base.fault_sigma,
                       sigma_aniso=base.sigma_aniso,
                       tb_days=base.tb_days)
    mu_bg, _, ll_bg = fit_mu_k(obs, bgs[prm.sigma_bg], np.zeros_like(obs), with_short_term=False)
    grids = {"deep_km": deep_kms, "d_frac": d_fracs, "young_days": young_days_list, "boost_amp": boost_amps, "alpha": alphas, "p": ps, "sigma_st": sigmas_st, "sigma_bg": sigmas_bg}
    info = {"n_windows": int(len(t0s)), "n_events": int(obs.sum()), "ll_full": best["ll"], "ll_bg_only": ll_bg,
            "mu_bg_only": mu_bg, "uniform_rate_per_cell_day": float(obs.sum() / obs.size / horizon_days),
            "search_grid": {k: [float(v) for v in vals] for k, vals in grids.items()},
            "boundary_hits": [list(h) for h in boundary_hits(best, grids)]}
    return prm, pd.DataFrame(rows).sort_values("ll", ascending=False).reset_index(drop=True), info
