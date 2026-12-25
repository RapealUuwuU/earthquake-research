"""Mc 空間變異遮罩：依區域與年份決定每格的完備規模門檻，並計算背景率修正因子。

為什麼：海域目錄的完備規模 Mc 通常比陸域高（Wiemer & Wyss 2000）。若某區域
Mc > 評估規模 m_ref，該區域 M>=m_ref 的地震會漏報，導致背景率被低估、機率
被壓到接近零，進而使 CSEP S-test 失敗（delta_S = 0.0000）。

做法：
1. 依經緯度將網格劃分為區域（本島、東部外海、西部外海、南部外海），
   邏輯與 `04_estimate_mc.py` 的 `zone_of` 一致。
2. 讀取 `feature_min_ml_by_year.csv`（04_estimate_mc.py 產出），取各區域各年份的
   特徵門檻（threshold）。
3. 對每格，根據「參考日期」所屬年份，查出該區域的 Mc 門檻（不偷看未來：
   第 Y 年用第 Y−1 年的門檻）。
4. 若 mc > m_ref，背景率修正因子 = 10^(b × (mc − m_ref))，根據古騰堡–芮克特
   定律外推，把 Mc 以上的觀測發生率補回到 m_ref。

輸出：pipeline/data/mc_mask.parquet（lat, lon, zone, mc_threshold, mc_weight）

用法：
  python pipeline/src/mc_mask.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
BASE_DIR = SRC.parents[1]  # 專案根目錄
DATA = BASE_DIR / "pipeline" / "data"
CONFIG = BASE_DIR / "pipeline" / "configs"
MC_CSV = CONFIG / "feature_min_ml_by_year.csv"
OUT = DATA / "mc_mask.parquet"

# 研究區（與 eqforecast.hazard.Grid 一致）
LAT_MIN, LAT_MAX = 21.0, 26.0
LON_MIN, LON_MAX = 119.0, 123.0
DEG = 0.2

# 區域劃分邏輯（與 04_estimate_mc.py zone_of 一致）
ZONE_LON_EAST = 121.8   # 東部外海：lon >= 121.8
ZONE_LON_WEST = 120.2   # 西部外海：lon < 120.2
ZONE_LAT_SOUTH = 21.9   # 南部外海：lat < 21.9
FLOOR_MC = 3.0          # Mc 不會低於 3.0（與 04_estimate_mc.py FLOOR 一致）


def zone_of(lat, lon):
    """依經緯度劃分區域，回傳 '本島'、'東部外海'、'西部外海'、'南部外海'。"""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    return np.where(
        lon >= ZONE_LON_EAST, "東部外海",
        np.where(
            lon < ZONE_LON_WEST, "西部外海",
            np.where(lat < ZONE_LAT_SOUTH, "南部外海", "本島")
        )
    )


def load_mc_table(path=MC_CSV):
    """讀取 feature_min_ml_by_year.csv，回傳 DataFrame。"""
    if not path.exists():
        raise SystemExit(f"找不到 {path}，請先跑 pipeline/src/04_estimate_mc.py")
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df[df["zone"] != "全區"].copy()  # 去掉彙總列
    return df


def grid_cells():
    """研究區所有網格左下角座標（與 eqforecast.hazard.Grid.frame 對齊）。"""
    nlat = int(round((LAT_MAX - LAT_MIN) / DEG))
    nlon = int(round((LON_MAX - LON_MIN) / DEG))
    ii, jj = np.meshgrid(np.arange(nlat), np.arange(nlon), indexing="ij")
    lat = LAT_MIN + ii.ravel() * DEG
    lon = LON_MIN + jj.ravel() * DEG
    return pd.DataFrame({"lat": lat.round(4), "lon": lon.round(4)})


def mc_for_year_zone(tab, year, zone):
    """查出指定年份、指定區域的 Mc 門檻。

    不偷看未來：第 Y 年用第 Y−1 年的門檻（與 04_estimate_mc.py thresholds() 一致）。
    若該年份無該區域資料，回傳 FLOOR_MC。
    """
    years = sorted(tab["year"].unique())
    src = year - 1 if (year - 1) in years else year
    win = tab[(tab["year"] == src) & (tab["zone"] == zone)]
    if win.empty or win["threshold"].isna().all():
        return FLOOR_MC
    return float(win["threshold"].max())


def build_mc_mask(ref_date, grid, tab, b_value=1.0, m_ref=3.5):
    """建立每格的 Mc 遮罩與背景率修正因子。

    參數:
        ref_date: 參考日期（pd.Timestamp），用來決定適用哪一年的 Mc 門檻。
        grid: eqforecast.hazard.Grid 物件。
        tab: load_mc_table() 回傳的 DataFrame。
        b_value: 古騰堡–芮克特 b 值，用於 GR 外推修正。
        m_ref: 評估規模門檻。

    回傳: DataFrame(lat, lon, zone, mc_threshold, mc_weight)
    """
    cells = grid.frame().rename(columns={"lat_bin": "lat", "lon_bin": "lon"})
    cells["zone"] = zone_of(cells["lat"], cells["lon"])

    year = pd.Timestamp(ref_date).year
    rows = []
    for _, r in cells.iterrows():
        zone = r["zone"]
        mc = mc_for_year_zone(tab, year, zone)
        mc = max(mc, FLOOR_MC)
        # GR 外推修正：若 mc > m_ref，背景率乘以 10^(b*(mc-m_ref)) 補回漏報
        if mc > m_ref:
            weight = 10.0 ** (b_value * (mc - m_ref))
        else:
            weight = 1.0
        rows.append({"lat": r["lat"], "lon": r["lon"], "zone": zone,
                     "mc_threshold": round(mc, 1), "mc_weight": round(weight, 4)})
    return pd.DataFrame(rows)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    tab = load_mc_table()
    grid = type("DummyGrid", (), {"frame": lambda self: grid_cells()})()
    # 用「今天」作為參考日期（實際使用時會由呼叫者傳入 t0）
    ref_date = pd.Timestamp.now()
    mask = build_mc_mask(ref_date, grid, tab)
    mask.to_parquet(OUT, index=False)
    print(f"輸出：{OUT}（{len(mask)} 格）")
    print(mask.groupby("zone")["mc_threshold"].agg(["min", "max", "count"]))
    print("mc_weight 不等於 1.0 的格數：", int((mask["mc_weight"] != 1.0).sum()))


if __name__ == "__main__":
    main()
