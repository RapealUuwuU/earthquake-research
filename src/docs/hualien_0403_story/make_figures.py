"""花蓮 0403 回放故事的圖。輸出 PNG（200 dpi）與 SVG。

執行：python docs/hualien_0403_story/make_figures.py
圖 1：震央 50 km 內每天 M3.5 以上的地震數（2024-03-01 ～ 04-30，台灣時間）。
圖 2：主震後 2 分鐘，模型預測「之後 1 天會有幾個 M3.5 以上」vs 實際。
數字來源見 README.md。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["svg.fonttype"] = "none"

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EPI = (23.8757, 121.5735)                       # GDMS 目錄，ML 7.19
MAIN_LOCAL = pd.Timestamp("2024-04-03 07:58:09")
# docs/reports/hazard_mainshock_response.md「每個主震」表，2024-04-02 23:58 那一列
PRED_V11, PRED_V12, ACTUAL_1D = 0, 439, 238


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def haversine_km(lat, lon, lat0, lon0):
    p = np.pi / 180
    a = np.sin((lat - lat0) * p / 2) ** 2 + np.cos(lat * p) * np.cos(lat0 * p) * np.sin((lon - lon0) * p / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def daily_counts():
    # 風險模型用的目錄（GDMS 重新定位，UTC）；earthquake_data/GDMScatalog.csv 只有 2026 年
    cat = pd.read_csv(REPO / "app" / "data" / "catalog_base.csv", parse_dates=["time"])
    cat = cat[(cat.time >= "2024-02-28") & (cat.time < "2024-05-02") & (cat.ml >= 3.5)].copy()
    cat["t"] = cat.time + pd.Timedelta(hours=8)
    cat = cat[haversine_km(cat.lat, cat.lon, *EPI) <= 50]
    days = pd.date_range("2024-03-01", "2024-04-30")
    return cat.t.dt.normalize().value_counts().reindex(days, fill_value=0), cat


def fig_daily(counts, cat):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = np.where(counts.index < MAIN_LOCAL.normalize(), "#9aa5b1", "#d1495b")
    ax.bar(counts.index, counts.values, color=colors, width=0.85)
    ax.set_yscale("symlog", linthresh=5)
    ax.set_yticks([0, 1, 5, 10, 50, 100, 200])
    ax.set_yticklabels(["0", "1", "5", "10", "50", "100", "200"])
    before = int(counts[counts.index < MAIN_LOCAL.normalize()].sum())
    ax.annotate(f"4/3 早上 7:58\n花蓮外海 規模 7.2", xy=(MAIN_LOCAL.normalize(), counts.max()),
                xytext=(-150, -10), textcoords="offset points", fontsize=11, color="#7a1f2b",
                arrowprops=dict(arrowstyle="->", color="#7a1f2b"))
    ax.text(pd.Timestamp("2024-03-02"), 60, f"地震前一個月：共 {before} 個\n（2015–2023 年同樣長的期間，中位數也是 6 個）",
            fontsize=10, color="#444444")
    ax.set_title("震央 50 公里內，每天規模 3.5 以上的地震有幾個", fontsize=13)
    ax.set_ylabel("個數（刻度前段等距、後段壓縮）")
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
    ax.text(0, -0.16, "資料：GDMS 地震目錄（app/data/catalog_base.csv，換成台灣時間）", transform=ax.transAxes, fontsize=8, color="#666666")
    save(fig, "fig1_daily_counts")
    return before


def fig_pred():
    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels = ["舊模型 v1.1", "新模型 v1.2", "實際發生"]
    vals = [PRED_V11, PRED_V12, ACTUAL_1D]
    bars = ax.barh(labels, vals, color=["#c7d3e0", "#1f6fb2", "#d1495b"])
    for b, v in zip(bars, vals):
        ax.text(b.get_width() + 6, b.get_y() + b.get_height() / 2, f"{v} 個" if v else "幾乎 0 個",
                va="center", fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, 520)
    ax.set_title("大地震後 2 分鐘：模型猜「接下來 1 天會有幾個餘震」", fontsize=13)
    ax.set_xlabel("震央 50 公里內、規模 3.5 以上的地震數")
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0, -0.3, "資料：docs/reports/hazard_mainshock_response.md（回測，非事前發布）", transform=ax.transAxes,
            fontsize=8, color="#666666")
    save(fig, "fig2_after_2min")


def main():
    counts, cat = daily_counts()
    before = fig_daily(counts, cat)
    fig_pred()
    after1 = int(cat[(cat.t >= MAIN_LOCAL) & (cat.t < MAIN_LOCAL + pd.Timedelta(days=1))].shape[0])
    print(f"before(3/1~4/2)={before}  first-day after (catalog, recount)={after1}  max/day={counts.max()}")


if __name__ == "__main__":
    main()
