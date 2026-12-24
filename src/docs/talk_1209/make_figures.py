#!/usr/bin/env python
"""12/9 成果展（簡報＋海報）用的圖與關鍵數字：全部從 repo 的報告、APP 參數與目錄產生，不手打數字。

為什麼這樣做
- 簡報上的每個數字都要追得到來源。這支程式直接解析 docs/reports/ 的報告表格（那些報告由
  pipeline／app 的程式產生）；表格格式變了就停下來報錯，而不是默默畫出舊數字。
- 歷史案例（圖 05、08）不用 APP 已部署的回放檔，而是用 app/data 的正式目錄與 v1.2＋κ 參數重算：
  「現在」用完整模型、「平常」用只有背景的模型，各自做滾動校準（和即時 APP 的
  app/live_update.py compute_hazard、pipeline 06 的 export_latest 同一把尺）。
  原因見 docs/talk_1209/README.md「已知問題」：目前部署的回放檔，「平常」還是舊算法，倍數偏高。

用法（在 repo 根目錄）
    python docs/talk_1209/make_figures.py                 # 全部 → docs/talk_1209/figures/
    python docs/talk_1209/make_figures.py --only 02 05    # 只畫部分
    python docs/talk_1209/make_figures.py --bare          # 不畫圖內大標題（放進已有標題的投影片）
    python docs/talk_1209/make_figures.py --dpi 300       # 海報用較高解析度

輸出
    figures/figNN_*.png       圖（13.33×7.5 英吋＝16:9 投影片大小）
    data/numbers.json         圖與講稿用到的關鍵數字＋來源
    data/case_replay.csv      四個歷史地震 × 4 個時間點（重算值；找得到 APP repo 時附上已部署回放檔的值對照）
    data/map_2024hualien.csv  2024 花蓮前後每格倍數（圖 08）

需要：matplotlib、pandas、numpy、scipy（pipeline 本來就要）。圖 08 的海岸線讀同層的
earthquake-risk-app/src/data/towns.topo.json（國土測繪中心鄉鎮界，APP 已簡化過）；找不到就略過圖 08。
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPORTS = REPO / "docs" / "reports"
FIG_DIR = HERE / "figures"
DATA_DIR = HERE / "data"
sys.path.insert(0, str(REPO / "app"))
sys.path.insert(0, str(REPO / "pipeline" / "src"))
import safe_console  # noqa: E402,F401  （Windows cp950 終端機遇到 ≥、− 不會中斷）

# 地磁重跑（2026-11-21，15 站）在 PR #37 的分支上；合併前從分支讀，合併後自動改讀工作目錄（取產生時間較新者）
GEOMAG_REFS = ("claude/geomag-2026-0afe8a", "origin/claude/geomag-2026-0afe8a")
APP_URL = "eqrisk-app.pages.dev"  # GitHub Pages 於 2026-11-22 隨帳號停權失效，改用 Cloudflare Pages

# ---------- 樣式（dataviz 參考色票；狀態四色沿用 APP 淺色主題 src/style.css 的 --lv0..3） ----------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE, PANEL = "#e1e0d9", "#c3c2b7", "#ffffff", "#f6f5f1"
BLUE, BLUE_DARK, OLD = "#2a78d6", "#1c5cab", "#898781"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]           # 類別色前 4 格（固定順序）
STATE_COLORS = ["#6f7c89", "#c99a12", "#d26a17", "#c63b30"]
STATE_TEXT = ["#ffffff", INK, "#ffffff", "#ffffff"]         # 色塊上的文字（黃底用深色字）
STATE_NAMES = ["和平常差不多", "比平常高一些", "比平常高不少", "遠高於平常"]
MAP_BASE = "#ecebe6"                                       # 地圖上「差不多或更低」退到背景
FIGSIZE = (13.333, 7.5)

plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "Segoe UI", "sans-serif"],   # 正黑體缺 − ≈ ≥，由 Segoe UI 補
    "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 13, "axes.edgecolor": AXIS, "axes.linewidth": 1.0, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.unicode_minus": False, "legend.frameon": False, "legend.fontsize": 12,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlepad": 10,
})

BARE = False
NUMBERS = {}


def note(key, value, source):
    """記一個關鍵數字與來源（寫進 data/numbers.json，講稿與海報以它為準）。"""
    NUMBERS[key] = {"value": value, "source": source}
    return value


# ---------- 讀報告 ----------

def read_report(rel):
    return (REPORTS / rel).read_text(encoding="utf-8")


def git_show(ref, rel):
    """讀另一個分支上的檔案（地磁重跑還在 PR 分支上時用）；讀不到回傳 None。"""
    try:
        r = subprocess.run(["git", "-C", str(REPO), "show", f"{ref}:{rel}"], capture_output=True, check=True)
        return r.stdout.decode("utf-8")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _split_row(line):
    return [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]


def md_tables(text):
    """[(最近的標題, 欄名, 列)]；列是 {欄名: 字串}。"""
    lines, out, heading, i = text.splitlines(), [], None, 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("#"):
            heading = ln.lstrip("#").strip()
        elif ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|\s*:?-{3,}", lines[i + 1].strip()):
            hdr, rows, i = _split_row(ln), [], i + 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(dict(zip(hdr, _split_row(lines[i]))))
                i += 1
            out.append((heading, hdr, rows))
            continue
        i += 1
    return out


def table_under(text, heading_prefix, n=0, where=""):
    hits = [rows for h, _, rows in md_tables(text) if h and h.startswith(heading_prefix)]
    if len(hits) <= n:
        raise SystemExit(f"{where}：找不到標題「{heading_prefix}」下的第 {n + 1} 個表格——報告格式可能變了")
    return hits[n]


def must(pattern, text, where):
    m = re.search(pattern, text)
    if not m:
        raise SystemExit(f"{where}：找不到「{pattern}」——報告格式可能變了")
    return m


_NUM = r"[-+]?\d+(?:\.\d+)?"


def num(s):
    s = s.replace("−", "-").replace(",", "")
    m = re.search(_NUM, s)
    if not m:
        raise ValueError(f"不是數字：{s!r}")
    return float(m.group(0))


def num_ci(s):
    """'1.64 [1.10–2.29]' → (1.64, 1.10, 2.29)"""
    s = s.replace("−", "-")
    m = re.match(rf"\s*({_NUM})\s*\[({_NUM})\s*[–-]\s*({_NUM})\]", s)
    if not m:
        raise ValueError(f"不是「值 [下限–上限]」：{s!r}")
    return tuple(float(g) for g in m.groups())


# ---------- 共用畫圖 ----------

def header(fig, title, subtitle=None):
    if BARE:
        return
    fig.text(0.035, 0.955, title, fontsize=22, fontweight="bold", color=INK, va="top")
    if subtitle:
        fig.text(0.035, 0.885, subtitle, fontsize=13.5, color=INK2, va="top")


def footnote(fig, text):
    fig.text(0.035, 0.018, text, fontsize=10, color=MUTED, va="bottom", linespacing=1.5)


def top(bare_top=0.93, titled_top=0.80):
    return bare_top if BARE else titled_top


def plain_log_ticks(ax, axis, ticks):
    fmt = [f"{t:g}" for t in ticks]
    if axis in ("y", "both"):
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels(fmt)
    if axis in ("x", "both"):
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(fmt)


def save(fig, name, dpi):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"  {path.relative_to(REPO)}")


def fmt_ratio(r):
    return f"{r:.2f}" if r < 10 else f"{r:.0f}"


def fmt_pct(p):
    if p > 0.99:
        return "> 99%"       # 四捨五入成 100% 會被讀成「一定發生」
    p *= 100
    if p < 1:
        return f"{p:.2f}%"
    if p < 10:
        return f"{p:.1f}%"
    return f"{p:.0f}%"


def state_of(ratio, th):
    return int(np.searchsorted(np.asarray(th), ratio, side="right"))


# ---------- 數字（每張圖都從這裡拿） ----------

def load_mainshock():
    src = "docs/reports/hazard_mainshock_response.md"
    txt = read_report("hazard_mainshock_response.md")
    rows = table_under(txt, "全部主震", where=src)
    data = {}
    for r in rows:
        data[(r["延遲"], r["模型"])] = {"d1": num_ci(r["預測÷實際（1 天）[95%]"]),
                                       "d7": num_ci(r["預測÷實際（7 天）[95%]"]), "n": int(r["主震"])}
    n_train = int(must(r"(\d+) 個淺層主震選出", txt, src).group(1))
    for d in ("2 分鐘", "1 小時", "1 天"):
        for m in ("v1.1", "v1.2"):
            if (d, m) not in data:
                raise SystemExit(f"{src}：缺 {d} {m} 這一列")
    n = note("mainshocks_test", data[("2 分鐘", "v1.2")]["n"], src + "（全部主震）")
    note("mainshocks_train_shallow", n_train, src + "（參數）")
    for m in ("v1.1", "v1.2"):
        note(f"ratio_2min_7d_{m}", data[("2 分鐘", m)]["d7"], src + "（全部主震，2 分鐘，7 天 [95%]）")
        note(f"ratio_2min_1d_{m}", data[("2 分鐘", m)]["d1"], src + "（全部主震，2 分鐘，1 天 [95%]）")
    note("ratio_1day_issue_1d_v1.2", data[("1 天", "v1.2")]["d1"], src + "（全部主震，主震後 1 天發布，1 天）")
    return data, n, n_train


def load_kappa():
    src = "docs/reports/probability_calibration.md"
    txt = read_report("probability_calibration.md")
    # 報告前面有「κ = 1 就是原本的公式」，所以只認粗體的那個值；那是 2026-11 未去重目錄的歷史校準值。
    # 現行值以 app/data/params.json 的 probability.kappa 為準（2026-12-17 去重目錄重估、Xie 裁決採用）
    kappa_report = float(must(r"\*\*κ = ([\d.]+)\*\*", txt, src).group(1))
    params_path = REPO / "app" / "data" / "params.json"
    prob = json.loads(params_path.read_text(encoding="utf-8")).get("probability") or {}
    if prob.get("kappa") is None:
        raise SystemExit(f"{params_path} 缺少 probability.kappa（機率換算校準值）；2026-12-17 裁決後不得靜默預設 1.0")
    k_app = float(prob["kappa"])
    # 報告四捨五入到小數 3 位、params.json 到 4 位；不一致只印警告並註明歷史出處，不再停止
    if abs(kappa_report - k_app) > 0.0005 + 1e-9:
        print(f"警告：{src} 的 κ = {kappa_report} 是 2026-11 歷史校準值；現行 {params_path.name} 的 probability.kappa = {k_app}"
              f"（2026-12-17 去重目錄重估、Xie 裁決採用；出處：ai-shared-brain decisions/2026-12-22_kappa裁決出處與schema落差.md）。繼續，以 params.json 為準。")
    obs = float(must(r"真的發生的比例 ([\d.]+)%", txt, src).group(1))
    total, better = (int(g) for g in must(r"(\d+) 組條件中 (\d+) 組", txt, src).groups())
    summ = {r[""]: r for r in table_under(txt, "測試期檢驗", 0, src)}
    cond = table_under(txt, "測試期檢驗", 1, src)
    if len(cond) != total:
        raise SystemExit(f"{src}：條件表有 {len(cond)} 列，文字寫 {total} 組")
    p_pois, p_k = num(summ["現在・卜瓦松"]["平均機率"]), num(summ["現在・κ"]["平均機率"])
    note("kappa", k_app, "app/data/params.json（probability.kappa 現行；2026-12-17 去重目錄重估、Xie 裁決採用）；" + src + f" 粗體 κ = {kappa_report} 為 2026-11 歷史值（未重算）")
    note("kappa_mean_prob_poisson_pct", p_pois, src + "（測試期，現在・卜瓦松；2026-11 歷史校準值，未重算）")
    note("kappa_mean_prob_kappa_pct", p_k, src + "（測試期，現在・κ；2026-11 歷史校準值，未重算）")
    note("kappa_observed_pct", obs, src + "（測試期真的發生的比例；2026-11 歷史校準值，未重算）")
    note("kappa_conditions_improved", [better, total], src + "（2026-11 歷史校準值，未重算）")
    m6 = [num(r["κ"]) for r in cond if r["規模"] == "M6"]
    note("kappa_m6_residual_range", [min(m6), max(m6)], src + "（M6 各條件 κ 欄；2026-11 歷史校準值，未重算）")
    note("kappa_m6_residual_median", float(np.median(m6)), src + "（M6 各條件 κ 欄的中位數；2026-11 歷史校準值，未重算）")
    return k_app, obs, total, better, p_pois, p_k, cond


def load_states():
    src = "docs/reports/state_frequency.md"
    txt = read_report("state_frequency.md")
    th = [float(g) for g in must(r"目前門檻（([\d.]+) / ([\d.]+) / ([\d.]+) 倍）", txt, src).groups()]
    days = int(must(r"共 (\d+) 天", txt, src).group(1))
    share = {r["狀態"]: num(r["所有縣市×天"]) for r in table_under(txt, "目前門檻", where=src)}
    rows = table_under(txt, "拿真的發生的地震檢查門檻", where=src)
    names = [r["狀態"] for r in rows]
    if names != STATE_NAMES:
        raise SystemExit(f"{src}：狀態名稱 {names} 和 APP 的 {STATE_NAMES} 不同")
    out = []
    for r in rows:
        out.append({"name": r["狀態"], "n": int(num(r["縣市×天"])), "k": int(num(r["真的發生"])),
                    "model": num(r["模型倍數"]), "real": num_ci(r["實際倍數 [95%]"]), "share": share[r["狀態"]]})
    note("state_thresholds", th, src)
    note("state_days", days, src)
    note("state_share_pct", [o["share"] for o in out], src + "（所有縣市×天）")
    note("state_model_multiple", [o["model"] for o in out], src + "（實際倍數表）")
    note("state_real_multiple", [o["real"] for o in out], src + "（實際倍數表 [95%]）")
    return th, days, out


def load_geomag():
    rel = "docs/reports/hazard_precursor_mag/README.md"
    cands = [("工作目錄", (REPO / rel).read_text(encoding="utf-8"))]
    for ref in GEOMAG_REFS:
        t = git_show(ref, rel)
        if t:
            cands.append((ref, t))
            break

    def stamp(t):
        m = re.search(r"產生（(\d{4}-\d{2}-\d{2} \d{2}:\d{2})）", t)
        return m.group(1) if m else ""

    where, txt = max(cands, key=lambda c: stamp(c[1]))
    rows = table_under(txt, "結果", where=rel)
    tests = [{"mag": r["規模"], "feat": r["特徵"], "n_test": int(num(r["測試地震"])), "gain": num(r["測試增益"]),
              "null_med": num(r["平移中位數"]), "null_95": num(r["平移 95%"]), "p": num(r["p"])} for r in rows]
    if len(tests) != 7 or tests[0]["mag"] != "M≥3.5" or not tests[0]["feat"].startswith("全部"):
        raise SystemExit(f"{rel}：第一列應該是事先指定的主要檢定（M≥3.5、全部特徵）")
    earlier = None
    rr = "docs/reports/hazard_precursor_mag/RERUN_2026-11-21.md"
    rerun = (REPO / rr).read_text(encoding="utf-8") if (REPO / rr).exists() else (
        git_show(where, rr) if where != "工作目錄" else None)
    if rerun and stamp(txt).startswith("2026-11-21"):
        st = re.search(r"\| 地磁資料 \| (\d+) 站.*?\| (\d+) 站", rerun)
        for r in table_under(rerun, "結果比較", where=rr):
            if r.get("檢定", "").startswith("主要"):
                m = re.search(rf"({_NUM})，p = ({_NUM})", r.get("11-17 原版", ""))
                if m:
                    earlier = {"gain": float(m.group(1)), "p": float(m.group(2)),
                               "stations_old": int(st.group(1)) if st else None, "stations_new": int(st.group(2)) if st else None}
    src = f"{rel}（產生於 {stamp(txt)}，讀自{where}）"
    note("geomag_primary_gain_nat", tests[0]["gain"], src)
    note("geomag_primary_p", tests[0]["p"], src)
    note("geomag_n_tests", len(tests), src)
    if earlier:
        note("geomag_primary_2026_11_17", earlier, rr + "（11-17 原版；站數取自同檔「改了什麼」表）")
    return tests, stamp(txt), where, earlier


def load_registry():
    """前兆總表（docs/reports/precursor_registry.md）的「主要檢定」表與合計列。只讀不改：eq-showcase 也解析這份檔。"""
    rel = "docs/reports/precursor_registry.md"
    txt = read_report("precursor_registry.md")
    rows = table_under(txt, "主要檢定", where=rel)
    prim = []
    for r in rows:
        d = r["係數方向"]
        direction = ("未登錄" if d.startswith("（") else "一半相反" if d.startswith("一半") else
                     "相反" if d.startswith("相反") else "一致" if d.startswith("一致") else d)
        prim.append({"name": r["候選"], "test": r["主要檢定"], "n_test": int(num(r["測試地震"])),
                     "gain": num(r["測試增益"]), "p": num(r["p"]), "direction": direction, "verdict": r["判定"]})
    if not prim or any(p["verdict"] not in ("支持", "不支持") for p in prim):
        raise SystemExit(f"{rel}：「主要檢定」表的「判定」欄格式變了")
    tot = must(r"\*\*合計\*\*\s*\|\s*\*\*(\d+)\*\*（登錄共 (\d+)）", txt, rel)
    src = f"{rel}「主要檢定」表與「合計」列"
    note("precursor_n_primary", len(prim), src)
    note("precursor_n_supported", sum(p["verdict"] == "支持" for p in prim), src)
    note("precursor_tests_run", int(tot.group(1)), src)
    note("precursor_tests_registered", int(tot.group(2)), src)
    note("precursor_min_primary_p", min(p["p"] for p in prim), src)
    return prim


def load_mc():
    src = "docs/reports/catalog_mc/mc_by_year_zone.csv"
    df = pd.read_csv(REPORTS / "catalog_mc" / "mc_by_year_zone.csv", encoding="utf-8-sig")
    df = df[df["zone"] == "全區"].dropna(subset=["mc"]).sort_values("year")
    by = df.set_index("year")["mc"]
    note("mc_2019", float(by[2019]), src)
    note("mc_2020_2023", [float(by[y]) for y in (2020, 2021, 2022, 2023)], src)
    return df


# ---------- 歷史案例重算（圖 05、08） ----------

def find_app_repo(explicit=None):
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    for parent in REPO.parents:
        cand = parent / "earthquake-risk-app"
        if (cand / "src" / "data" / "towns.topo.json").exists():
            return cand
    return None


def compute_replay(app_repo=None, radius_km=50.0, m=5.0, T=3.0):
    """四個歷史地震 × 4 個時間點，震央 radius_km、T 天、M≥m 的「現在 ÷ 平常」（APP 首頁算法）。

    和 app/export_history.py 用同一份目錄、同一組地震與時間點，但「平常」改成只有背景的模型
    ＋它自己在 t0 的滾動校準倍率（hz.background_only_export）——即時 APP 與 06 export_latest 的做法。
    """
    import export_history as eh
    import hazard_core as hc
    import live_update as lu
    from eqforecast import hazard as hz

    params, base = lu.load_params(), lu.read_base_catalog()
    prm, grid = lu.hazard_params(params), lu.grid_of(params)
    cat = hz.Catalog(base, grid, prm.m_ref)
    trailing = float(params.get("calibration_trailing_days", 730))
    mu_bg = float(params["fit_info"]["mu_bg_only"])
    kappa = float(params["probability"]["kappa"])
    cells = grid.frame()[["lat_bin", "lon_bin"]]
    shape = grid.shape
    scale = 10.0 ** (-prm.b * (m - prm.m_ref))

    deployed = {}
    if app_repo is not None:
        hist = Path(app_repo) / "public" / "history"
        for f in hist.glob("*.json"):
            if f.name != "index.json":
                deployed[f.stem] = json.loads(f.read_text(encoding="utf-8"))

    rows, maps = [], {}
    for q in eh.QUAKES:
        ms = eh.find_mainshock(base, q["date"])
        prior = base[(base["time"] >= ms["time"] - pd.Timedelta(days=7)) & (base["time"] < ms["time"] - pd.Timedelta(hours=1))]
        dist = hc.haversine_km(ms["lat"], ms["lon"], prior["lat"].to_numpy(), prior["lon"].to_numpy())
        near = prior[dist <= radius_km]
        fs = near.loc[near["ml"].idxmax()] if len(near) else None
        for key, delta, label in eh.OFFSETS:
            t0 = (ms["time"] + delta).floor("min")
            a, b = hz.expected_ref(cat, t0, T, prm)
            f_full = hz.trailing_factor(cat, t0, T, prm, trailing_days=trailing)
            n_full = ((a + b) * f_full).ravel()
            n_bg, f_bg = hz.background_only_export(cat, t0, T, prm, mu_bg, trailing_days=trailing)
            n_bg = np.asarray(n_bg).ravel()
            snap = hc.Snapshot({"grid": params["grid"], "params": params["params"], "probability": params["probability"],
                                "issue_time": str(t0)}, cells.copy(), np.array([T]), n_full[:, None], n_bg[:, None],
                               pd.DataFrame(), pd.DataFrame())
            w = hc.point_weights(snap, ms["lat"], ms["lon"], radius_km)
            p = hc.region_probability(snap, w, m, T, "full")
            pb = hc.region_probability(snap, w, m, T, "bg")
            row = {"quake": q["id"], "name": q["name"], "mainshock_utc": ms["time"], "ml": float(ms["ml"]),
                   "lat": float(ms["lat"]), "lon": float(ms["lon"]), "depth_km": float(ms["depth"]),
                   "snapshot": key, "label": label, "issued_utc": t0, "p": p, "p_bg": pb, "ratio": p / pb,
                   "f_full": f_full, "f_bg": float(f_bg),
                   "prior7d_max_ml": float(fs["ml"]) if fs is not None else np.nan,
                   "prior7d_max_hours_before": float((ms["time"] - fs["time"]) / pd.Timedelta(hours=1)) if fs is not None else np.nan}
            dep = deployed.get(f"{q['id']}-{key}")
            if dep is not None:
                row["ratio_deployed"] = _deployed_ratio(hc, dep, ms, radius_km, m, T)
            rows.append(row)
            if q["id"] == "2024-hualien":
                pc = -np.expm1(-n_full * scale / kappa)
                pbc = -np.expm1(-n_bg * scale / kappa)
                maps[key] = (pc / pbc).reshape(shape)
    # 2025 大埔：和 Hsieh et al. (2025, TAO 36:12) 快報同一個發布時間（2025-01-20 17:00 UTC，主震後約 43 分鐘）。
    # 快報的範圍 S 是一個方框（大小見其 Table 1），這裡是震央 50 km 的圓——範圍不同，只能當量級參考。
    ms = eh.find_mainshock(base, "2025-01-21")
    t0 = pd.Timestamp("2025-01-20 17:00")
    drows = []
    for T in (1.0, 3.0, 7.0, 10.0):
        a, b = hz.expected_ref(cat, t0, T, prm)
        f_full = hz.trailing_factor(cat, t0, T, prm, trailing_days=trailing)
        n_full = ((a + b) * f_full).ravel()
        n_bg = np.asarray(hz.background_only_export(cat, t0, T, prm, mu_bg, trailing_days=trailing)[0]).ravel()
        snap = hc.Snapshot({"grid": params["grid"], "params": params["params"], "probability": params["probability"],
                            "issue_time": str(t0)}, cells.copy(), np.array([T]), n_full[:, None], n_bg[:, None],
                           pd.DataFrame(), pd.DataFrame())
        w = hc.point_weights(snap, ms["lat"], ms["lon"], radius_km)
        win = base[(base["time"] >= t0) & (base["time"] < t0 + pd.Timedelta(days=T))]
        dd = hc.haversine_km(ms["lat"], ms["lon"], win["lat"].to_numpy(), win["lon"].to_numpy())
        drows.append({"T_days": T, "p_m5": hc.region_probability(snap, w, 5.0, T, "full"),
                      "n_m5_expected": hc.region_expected(snap, w, 5.0, T, "full"),
                      "p_m6": hc.region_probability(snap, w, 6.0, T, "full"),
                      "n_m5_observed": int(((dd <= radius_km) & (win["ml"] >= 5.0)).sum()),
                      "mainshock_utc": ms["time"], "ml": float(ms["ml"]), "issued_utc": t0})
    dapu = pd.DataFrame(drows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dapu.to_csv(DATA_DIR / "dapu_comparison.csv", index=False, float_format="%.5g", encoding="utf-8")
    note("dapu_ours_50km_p_m5", {f"{r.T_days:g}d": round(r.p_m5, 3) for r in dapu.itertuples()},
         "docs/talk_1209/data/dapu_comparison.csv（2025-01-20 17:00 UTC、震央 50 km、v1.2＋κ、正式目錄）")
    note("dapu_obs_50km_n_m5", {f"{r.T_days:g}d": r.n_m5_observed for r in dapu.itertuples()},
         "docs/talk_1209/data/dapu_comparison.csv（app/data/catalog_base.csv 計數）")

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "case_replay.csv", index=False, float_format="%.6g", encoding="utf-8")
    mp = cells.copy()
    for key, arr in maps.items():
        mp[f"ratio_{key}"] = arr.ravel()
    mp.to_csv(DATA_DIR / "map_2024hualien.csv", index=False, float_format="%.5g", encoding="utf-8")
    src = "docs/talk_1209/data/case_replay.csv（make_figures.py 用 app/data 目錄與 v1.2＋κ 參數重算）"
    for q in eh.QUAKES:
        sub = df[df["quake"] == q["id"]].set_index("snapshot")
        note(f"replay_{q['id']}", {k: round(float(v), 3) for k, v in sub["ratio"].items()}, src)
    return df, mp, shape, grid


def _deployed_ratio(hc, feed, ms, radius_km, m, T):
    params = {"grid": feed["grid"], "params": {"m_ref": feed["params"]["m_ref"], "b": feed["params"]["b"]},
              "probability": {"kappa": feed["params"].get("kappa", 1.0)}, "issue_time": feed["issued_at"]}
    cells = pd.DataFrame({"lat_bin": feed["cells"]["lat"], "lon_bin": feed["cells"]["lon"]})
    snap = hc.Snapshot(params, cells, np.array(feed["horizons_days"], float), np.array(feed["n_full"], float),
                       np.array(feed["n_bg"], float), pd.DataFrame(), pd.DataFrame())
    w = hc.point_weights(snap, ms["lat"], ms["lon"], radius_km)
    return hc.region_probability(snap, w, m, T, "full") / hc.region_probability(snap, w, m, T, "bg")


def topo_coast(app_repo):
    """鄉鎮界 TopoJSON → 只出現一次的弧（＝海岸線與離島外圍，不含鄉鎮之間的界線）。"""
    d = json.loads((Path(app_repo) / "src" / "data" / "towns.topo.json").read_text(encoding="utf-8"))
    (sx, sy), (tx, ty) = d["transform"]["scale"], d["transform"]["translate"]
    arcs = []
    for arc in d["arcs"]:
        q = np.cumsum(np.asarray(arc, float), axis=0)
        arcs.append(np.column_stack([q[:, 0] * sx + tx, q[:, 1] * sy + ty]))
    use = Counter()

    def walk(o):
        if isinstance(o, int):
            use[o if o >= 0 else ~o] += 1
        else:
            for v in o:
                walk(v)

    for obj in d["objects"].values():
        for g in obj["geometries"]:
            walk(g.get("arcs", []))
    return [arcs[i] for i, n in use.items() if n == 1]


# ---------- 圖 ----------

def fig01_flow(dpi, ms_n, n_cond, days, kappa, th):
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 133.33)
    ax.set_ylim(0, 75)
    ax.axis("off")
    header(fig, "系統怎麼運作：資料 → 模型 → 回測 → 修正 → APP",
           "每一步都只用「發布時間之前」的資料；參數只用訓練期選，測試期只拿來檢驗")
    boxes = [
        ("Input", "資料", ["GDMS 正式目錄", "只用定位良好的地震", "正式目錄約落後 1.5 個月", "之後用 CWA 有感報告", "＋USGS 即時補上"]),
        ("Analysis", "模型", ["背景：長期常震的地方", "近期加成：剛震過的地方", "（大森定律隨時間衰減）", "主震剛發生：依規模加權", "每格 0.2°、1 小時～30 天"]),
        ("Verification", "回測", ["參數只用 1995–2014 選", "2015–2026/09 只拿來檢驗", f"{ms_n} 個主震後的反應", f"{n_cond} 組機率條件", f"{days:,} 天的首頁狀態"]),
        ("Refinement", "修正", ["v1.2：主震剛發生時", "依規模加權（不再低估）", f"κ = {kappa:g}：機率換算", "考慮地震成群發生", "門檻 " + "／".join(f"{t:g}" for t in th) + " 檢查後維持"]),
        ("Output", "手機 APP", ["每 15 分鐘更新一次", "首頁：比平常高幾倍", "＋絕對機率", "規模、時間、範圍", "都能連續調整"]),
    ]
    x0, w, gap, y0, h = 3.0, 22.8, 3.6, 12.0, 36.0
    for i, (en, zh, lines) in enumerate(boxes):
        x = x0 + i * (w + gap)
        hl = (i == 3)
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                    fc=PANEL, ec=BLUE if hl else AXIS, lw=2.2 if hl else 1.2))
        ax.text(x + 1.8, y0 + h - 2.2, en, fontsize=11, color=MUTED, va="top")
        ax.text(x + 1.8, y0 + h - 5.4, zh, fontsize=19, fontweight="bold", color=INK, va="top")
        for k, ln in enumerate(lines):
            ax.text(x + 1.8, y0 + h - 12.6 - k * 4.7, ln, fontsize=12.2, color=INK2, va="top")
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.4, y0 + h / 2), (x + w + gap - 0.4, y0 + h / 2),
                                         arrowstyle="-|>", mutation_scale=18, lw=1.8, color=INK2))
    # 回饋：修正 → 模型
    xs = x0 + 3 * (w + gap) + w / 2
    xm = x0 + 1 * (w + gap) + w / 2
    ax.add_patch(FancyArrowPatch((xs, y0 + h + 0.6), (xm, y0 + h + 0.6), connectionstyle="arc3,rad=0.25",
                                 arrowstyle="-|>", mutation_scale=18, lw=1.8, color=BLUE))
    ax.text((xs + xm) / 2, y0 + h + 9.0, "發現問題 → 改模型 → 用同一套測試期重新檢驗", fontsize=12.5,
            color=BLUE_DARK, ha="center", va="center", fontweight="bold")
    ax.text(3.5, 6.0, "不做的事：不預測「哪一次地震會變成大地震」；地磁等前兆另做檢定，沒有證據就不放進機率。",
            fontsize=12.5, color=INK, va="center")
    footnote(fig, "資料來源：中央氣象署 GDMS 地震目錄、CWA 開放資料（有感地震報告）、USGS。更新由 cron-job.org 每 15 分鐘觸發 GitHub Actions。")
    save(fig, "fig01_system_flow.png", dpi)


def fig02_mainshock(dpi, data, n, n_train):
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.975, top=top(0.86, 0.72), bottom=0.2, wspace=0.08)
    header(fig, "大地震剛發生：v1.2 不再嚴重低估",
           f"主震後 2 分鐘發布、看之後 7 天：預測 ÷ 實際 {data[('2 分鐘', 'v1.1')]['d7'][0]:.2f} → "
           f"{data[('2 分鐘', 'v1.2')]['d7'][0]:.2f}（{n} 個 M≥5 主震，2015–2026，沒有參與擬合）")
    delays = ["2 分鐘", "1 小時", "1 天"]
    series = [("v1.1", "v1.1（舊版：剛發生的主震不依規模加權）", OLD, -0.14),
              ("v1.2", "v1.2（現行：主震剛發生時依規模加權）", BLUE, 0.14)]
    for ax, key, ttl in zip(axes, ("d1", "d7"), ("看之後 1 天", "看之後 7 天")):
        ax.axhline(1, color=INK2, lw=1.3, zorder=1)
        for mname, _, col, off in series:
            for i, d in enumerate(delays):
                v, lo, hi = data[(d, mname)][key]
                x = i + off
                ax.plot([x, x], [lo, hi], color=col, lw=2.4, solid_capstyle="round", zorder=2)
                ax.plot(x, v, "o", ms=11, color=col, mec=SURFACE, mew=2, zorder=3)
                box = dict(boxstyle="round,pad=0.12", fc=SURFACE, ec="none", alpha=0.9)
                if mname == "v1.2":
                    ax.text(x + 0.07, v, f"{v:.2f}", fontsize=12.5, color=INK, va="center", ha="left", fontweight="bold",
                            bbox=box, zorder=4)
                elif d == "2 分鐘":
                    ax.text(x - 0.07, v, f"{v:.2f}", fontsize=12.5, color=INK2, va="center", ha="right", bbox=box, zorder=4)
        ax.set_yscale("log")
        ax.set_ylim(0.035, 4.5)
        plain_log_ticks(ax, "y", [0.05, 0.1, 0.2, 0.5, 1, 2, 4])
        ax.set_xlim(-0.55, 2.55)
        ax.set_xticks(range(3), ["主震後\n2 分鐘發布", "主震後\n1 小時發布", "主震後\n1 天發布"])
        ax.grid(axis="x", visible=False)
        ax.set_title(ttl)
        ax.text(2.52, 1.08, "1＝預測剛好", fontsize=11, color=INK2, ha="right", va="bottom")
        ax.text(2.52, 0.92, "↓ 低估", fontsize=11, color=MUTED, ha="right", va="top")
        ax.text(2.52, 1.75, "↑ 高估", fontsize=11, color=MUTED, ha="right", va="bottom")
    axes[0].set_ylabel("預測數 ÷ 實際數（對數座標）")
    handles = [Line2D([], [], color=c, marker="o", ms=11, lw=0, mec=SURFACE, mew=2, label=lab) for _, lab, c, _ in series]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.08, top(0.97, 0.835)), ncol=2, fontsize=12.5,
               handlelength=1.6, columnspacing=2.5)
    footnote(fig, f"計數＝震央 50 km 內 M≥3.5 的地震；誤差線＝依主震重抽樣 2000 次的 95% 區間；主震＝M≥5 且前 30 天 100 km 內沒有更大的地震。\n"
                  f"v1.2 的規模加權參數只用訓練期（1995–2014）{n_train} 個淺層主震選。來源：docs/reports/hazard_mainshock_response.md")
    save(fig, "fig02_mainshock_response.png", dpi)


def fig03_kappa(dpi, kappa, obs, total, better, p_pois, p_k, cond):
    fig = plt.figure(figsize=FIGSIZE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.7], wspace=0.22, left=0.07, right=0.98, top=top(0.86, 0.76), bottom=0.2)
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    header(fig, f"機率換算考慮地震成群：平均機率 {p_pois:.1f}% → {p_k:.1f}%（實際 {obs:.1f}%）",
           f"群聚係數 κ = {kappa:g} 只用 1995–2014 估；2015–2026 測試，{total} 組條件中 {better} 組變準")
    # 左：平均機率
    ax1.bar([0, 1], [p_pois, p_k], width=0.58, color=[OLD, BLUE], zorder=2)
    for x, v in zip([0, 1], [p_pois, p_k]):
        ax1.text(x, v - 0.45, f"{v:.2f}%", ha="center", va="top", fontsize=14, fontweight="bold", color=SURFACE, zorder=4)
    ax1.axhline(obs, color=INK, lw=1.5, zorder=3)
    ax1.text(1.38, obs + 0.15, f"實際\n{obs:.2f}%", fontsize=12.5, color=INK, va="bottom", ha="left", fontweight="bold")
    ax1.set_xlim(-0.5, 1.95)
    ax1.set_ylim(0, 14)
    ax1.set_xticks([0, 1], ["卜瓦松\n（原本）", "κ 修正\n（現行）"])
    ax1.set_ylabel("測試期平均機率（%）")
    ax1.grid(axis="x", visible=False)
    ax1.set_title("所有條件平均")
    # 右：36 組條件的「預測 ÷ 實際」
    mags, Ts, Rs = ["M4", "M5", "M6"], ["1", "3", "7", "30"], ["25", "50", "100"]
    look = {(r["規模"], r["時間（天）"], r["半徑（km）"]): (num(r["卜瓦松"]), num(r["κ"])) for r in cond}
    xs, ys_p, ys_k = [], [], []
    for g, mg in enumerate(mags):
        for t, T in enumerate(Ts):
            for r, R in enumerate(Rs):
                x = g * 14.5 + t * 3.4 + r * 0.95
                pp, kk = look[(mg, T, R)]
                ax2.plot([x, x], [pp, kk], color=GRID, lw=1.6, zorder=1)
                xs.append(x); ys_p.append(pp); ys_k.append(kk)
            ax2.text(g * 14.5 + t * 3.4 + 0.95, 0.575, f"{T} 天", fontsize=10.5, color=MUTED, ha="center", va="top")
        ax2.text(g * 14.5 + 5.95, 0.505, mg, fontsize=14, fontweight="bold", color=INK, ha="center", va="top")
    ax2.scatter(xs, ys_p, s=58, color=OLD, edgecolor=SURFACE, linewidth=1.5, zorder=2, label="卜瓦松：P = 1 − exp(−N)")
    ax2.scatter(xs, ys_k, s=58, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3, label=f"群聚修正：P = 1 − exp(−N / κ)")
    ax2.axhline(1, color=INK2, lw=1.3, zorder=0)
    ax2.set_yscale("log")
    ax2.set_ylim(0.6, 2.6)
    plain_log_ticks(ax2, "y", [0.6, 0.8, 1, 1.25, 1.5, 2, 2.5])
    ax2.set_xlim(-1.2, 2 * 14.5 + 3 * 3.4 + 2 * 0.95 + 1.2)
    ax2.set_xticks([])
    ax2.grid(axis="x", visible=False)
    ax2.set_ylabel("預測平均 ÷ 實際比例（1＝剛好）")
    ax2.set_title("36 組條件逐一看")
    m6 = [look[("M6", T, R)][1] for T in Ts for R in Rs]
    ax2.text(2 * 14.5 + 5.95, 2.42, f"M6 修正後仍偏高（中位數 {np.median(m6):.2f}）", fontsize=12, color=INK,
             ha="center", va="center", fontweight="bold")
    lo = look[("M5", "1", "25")][1]
    ax2.text(14.5 + 0.7, lo, f"← 1 天、25 km 偏低（{lo:.2f}）", fontsize=12, color=INK, ha="left", va="center")
    ax2.legend(loc="upper left", fontsize=12, handletextpad=0.3)
    footnote(fig, "條件＝20 個縣市代表點 × 規模 4/5/6 × 1/3/7/30 天 × 半徑 25/50/100 km（每個時間群內，由左到右是半徑 25、50、100 km）。\n"
                  "κ＝每「群」平均幾個地震；地震成群發生時，用卜瓦松算「至少一次」會高估。來源：docs/reports/probability_calibration.md")
    save(fig, "fig03_kappa_calibration.png", dpi)


def fig04_states(dpi, th, days, states):
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes([0.085, 0.17, 0.43, top(0.76, 0.62)])
    header(fig, "首頁四個狀態，和真的發生的地震對得上",
           f"2015–2026 每天 08:00 發布 × 20 縣市（{days:,} 天）；看之後 3 天、代表點 50 km 內有沒有真的發生 M5 以上")
    lo_ax, hi_ax = 0.3, 40.0
    bounds = [lo_ax] + list(th) + [hi_ax]
    for i in range(4):
        b0, b1 = bounds[i], bounds[i + 1]
        ax.add_patch(Rectangle((b0, b0), b1 - b0, b1 - b0, fc=STATE_COLORS[i], alpha=0.12, ec="none", zorder=0))
    ax.plot([lo_ax, hi_ax], [lo_ax, hi_ax], color=INK2, lw=1.2, zorder=1)
    ax.text(17.0, 19.5, "實際＝模型", fontsize=11, color=INK2, rotation=45, ha="left", va="bottom", rotation_mode="anchor")
    for i, s in enumerate(states):
        v, lo, hi = s["real"]
        x = s["model"]
        if lo <= lo_ax:      # 下限 0：畫細一點，避免一條長線搶走視線，但不截斷區間
            ax.plot([x, x], [lo_ax * 1.02, hi], color=STATE_COLORS[i], lw=1.4, alpha=0.6, zorder=2)
            ax.plot(x, lo_ax * 1.07, marker="v", ms=8, color=STATE_COLORS[i], alpha=0.8, zorder=2)
            ax.text(x * 1.12, lo_ax * 1.07, "95% 下限 0", fontsize=10.5, color=INK2, va="center", ha="left")
        else:
            ax.plot([x, x], [lo, hi], color=STATE_COLORS[i], lw=2.6, solid_capstyle="round", zorder=2)
        ax.plot(x, v, "o", ms=13, color=STATE_COLORS[i], mec=SURFACE, mew=2.2, zorder=3)
        lab = f"{s['name']}\n模型 {x:.2f} → 實際 {v:.2f}"
        if i < 2:
            ax.text(x * 1.2, v / 1.05, lab, fontsize=11.5, color=INK, va="center", ha="left", linespacing=1.3)
        else:
            ax.text(x / 1.2, v, lab, fontsize=11.5, color=INK, va="center", ha="right", linespacing=1.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo_ax, hi_ax)
    ax.set_ylim(lo_ax, hi_ax)
    plain_log_ticks(ax, "both", [0.5, 1, 1.5, 3, 10, 30])
    ax.set_xlabel("模型倍數（該狀態裡的平均）")
    ax.set_ylabel("實際倍數（真的發生比例 ÷ 平常機率）")
    ax.set_aspect("equal")
    # 右側：使用者打開 APP 時看到各狀態的機會
    tx = 0.585
    yb = 0.72 if not BARE else 0.82
    fig.text(tx, yb + 0.05, "打開 APP 時看到各狀態的機會", fontsize=15, fontweight="bold", color=INK)
    fig.text(tx, yb + 0.012, "所有縣市 × 天；門檻 " + "／".join(f"{t:g}" for t in th) + " 倍", fontsize=11.5, color=INK2)
    for i, s in enumerate(states):
        y = yb - 0.075 - i * 0.112
        fig.patches.append(Rectangle((tx, y - 0.016), 0.017, 0.032, transform=fig.transFigure, fc=STATE_COLORS[i], ec="none"))
        fig.text(tx + 0.03, y, s["name"], fontsize=14, color=INK, va="center")
        fig.text(tx + 0.385, y, f"{s['share']:.2f}%", fontsize=20, fontweight="bold", color=INK, va="center", ha="right")
        fig.text(tx + 0.03, y - 0.043, f"{s['n']:,} 縣市×天，之後 3 天真的發生 M5：{s['k']} 次", fontsize=11, color=INK2, va="center")
    hi_share = sum(s["share"] for s in states[2:])
    fig.text(tx, yb - 0.545, f"「比平常高不少」以上：{hi_share:.2f}% 的縣市×天\n（每個縣市平均一年約 {hi_share / 100 * 365.25:.0f} 天）",
             fontsize=12.5, color=INK, linespacing=1.5)
    last = states[3]
    footnote(fig, f"實際倍數的誤差線＝以月為單位整塊重抽樣 2000 次的 95% 區間（地震會群聚，逐日重抽樣會低估不確定性）。"
                  f"「遠高於平常」只有 {last['n']} 縣市×天、{last['k']} 次，\n下限為 0（▼ 表示超出圖框）。門檻是事先定的規則：實際倍數落在該狀態範圍就維持。來源：docs/reports/state_frequency.md")
    save(fig, "fig04_state_check.png", dpi)


def fig05_cases(dpi, df, th):
    order = ["before1h", "after1h", "after1d", "after7d"]
    cols = ["主震前 1 小時", "主震後 1 小時", "主震後 1 天", "主震後 7 天"]
    quakes = list(dict.fromkeys(df["quake"]))
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes([0.03, 0.13, 0.94, top(0.80, 0.68)])
    header(fig, "歷史回放：主震前看不出來，主震後立刻升高",
           "震央周圍 50 km、之後 3 天、M5 以上：「現在」÷「平常」（APP 首頁的算法）；只用每個時間點之前的資料")
    lw, cw, rh = 3.6, 2.35, 1.0
    ax.set_xlim(0, lw + 4 * cw)
    ax.set_ylim(0, len(quakes) * rh + 0.62)
    ax.axis("off")
    ax.invert_yaxis()
    for j, c in enumerate(cols):
        ax.text(lw + (j + 0.5) * cw, 0.3, c, fontsize=14, fontweight="bold", color=INK, ha="center", va="center")
    for i, qid in enumerate(quakes):
        sub = df[df["quake"] == qid].set_index("snapshot")
        r0 = sub.iloc[0]
        y = 0.62 + i * rh
        ax.text(0.1, y + 0.33, f"{r0['name']}　ML {r0['ml']:.1f}", fontsize=14.5, fontweight="bold", color=INK, va="center")
        if np.isfinite(r0["prior7d_max_ml"]):
            hrs = r0["prior7d_max_hours_before"]
            when = f"{hrs:.0f} 小時" if hrs < 48 else f"{hrs / 24:.1f} 天"
            pre = f"前 7 天 50 km 內最大：ML {r0['prior7d_max_ml']:.1f}（主震前 {when}）"
        else:
            pre = "前 7 天 50 km 內沒有 M≥3.5"
        ax.text(0.1, y + 0.68, pre, fontsize=11, color=INK2, va="center")
        for j, key in enumerate(order):
            r = sub.loc[key]
            s = state_of(r["ratio"], th)
            x = lw + j * cw
            fc = STATE_COLORS[s] if s > 0 else PANEL
            tc = STATE_TEXT[s] if s > 0 else INK
            ax.add_patch(FancyBboxPatch((x + 0.06, y + 0.06), cw - 0.12, rh - 0.12, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=fc, ec=AXIS if s == 0 else "none", lw=1))
            ax.text(x + cw / 2, y + 0.33, f"{fmt_ratio(r['ratio'])} 倍", fontsize=19, fontweight="bold", color=tc,
                    ha="center", va="center")
            ax.text(x + cw / 2, y + 0.70, f"{STATE_NAMES[s]}｜機率 {fmt_pct(r['p'])}", fontsize=10.5, color=tc,
                    ha="center", va="center")
    footnote(fig, "用事後整理好的正式目錄與 v1.2＋κ 參數重算（「平常」＝只有背景的模型，和即時 APP 同一把尺），不是當時真的發布的數字，也不是預報。\n"
                  "主震前升高的案例是因為前震已經發生——模型只對「已經發生的地震」反應，不知道哪一次會變成主震。來源：docs/talk_1209/data/case_replay.csv")
    save(fig, "fig05_case_replay.png", dpi)


def fig06_geomag(dpi, tests, stamp, where, earlier):
    fig = plt.figure(figsize=FIGSIZE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=0.42, left=0.165, right=0.985, top=top(0.84, 0.72), bottom=0.22)
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    t0 = tests[0]
    sub = f"事先指定的主要檢定（M≥3.5、全部 6 個特徵）：增益 {t0['gain']:+.4f} nat、p = {t0['p']:.3f}"
    if earlier:
        sn, so = earlier.get("stations_new"), earlier.get("stations_old")
        sub += (f"（11-21 重跑，{sn} 站）；11-17 原版（{so} 站）p = {earlier['p']:.3f}" if sn and so
                else f"；11-17 原版 p = {earlier['p']:.3f}")
    header(fig, "負結果也是結果：地磁特徵沒有讓預報變準", sub)
    left = [t for t in tests if t["mag"] == "M≥3.5"]
    right = [t for t in tests if t["feat"].startswith("全部")]

    def label(t, panel):
        if t is t0:
            return "全部 6 個特徵\n（主要檢定）" if panel == 0 else f"M≥3.5（{t['n_test']:,} 個）\n＝主要檢定"
        if panel == 0:
            return t["feat"].replace("只用", "只用\n")
        return f"{t['mag']}（{t['n_test']:,} 個）"

    for panel, (ax, rows, xl, ticks, ttl) in enumerate((
            (a1, left, (-0.1, 0.165), [-0.1, -0.05, 0, 0.05, 0.1], "M≥3.5：主要檢定與拆開看"),
            (a2, right, (-1.0, 0.48), [-1.0, -0.8, -0.6, -0.4, -0.2, 0, 0.2], "提高規模門檻：越大越差"))):
        n = len(rows)
        px = ticks[-1] + (xl[1] - ticks[-1]) * 0.18
        for k, t in enumerate(rows):
            y = n - 1 - k
            if t is t0:
                ax.axhspan(y - 0.45, y + 0.45, color=PANEL, zorder=0)
            ax.plot([t["null_med"], t["null_95"]], [y, y], color=GRID, lw=11, solid_capstyle="butt", zorder=1)
            ax.plot([t["null_med"]] * 2, [y - 0.22, y + 0.22], color=INK2, lw=1.6, zorder=2)
            ax.plot(t["gain"], y, "o", ms=12, color=BLUE, mec=SURFACE, mew=2, zorder=3)
            ax.text(px, y, f"p = {t['p']:.3f}", fontsize=12.5, va="center", ha="left",
                    color=INK, fontweight="bold" if t is t0 else "normal")
        ax.axvline(0, color=INK2, lw=1.2, zorder=1)
        ax.set_yticks(range(n), [label(t, panel) for t in rows][::-1])
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_xlim(*xl)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.set_xticklabels([f"{v:g}" for v in ticks])
        ax.grid(axis="y", visible=False)
        ax.set_title(ttl)
        ax.set_xlabel("測試期資訊增益（nat／每個地震）")
        ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], color=GRID, lw=11, label="碰巧的範圍：循環平移 200 次的中位數～95 百分位"),
               Line2D([], [], color=BLUE, marker="o", ms=11, lw=0, mec=SURFACE, mew=2, label="真實的測試期增益（0＝和沒加地磁一樣）")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.075), ncol=2, fontsize=12, handlelength=2.4)
    footnote(fig, f"訓練 2020-11～2023、測試 2024-01～2026-09、7 天窗；p＝平移結果不輸真實結果的比例。共 {len(tests)} 個檢定（Bonferroni 門檻 0.05/{len(tests)} ≈ {0.05 / len(tests):.3f}），"
                  f"單一個 p ≈ 0.05 不能當發現。\n規模越大越負＝訓練期擬合的係數在測試期不成立（過度擬合）。"
                  f"來源：docs/reports/hazard_precursor_mag/README.md（產生於 {stamp}）")
    save(fig, "fig06_geomag_test.png", dpi)


def fig07_mc(dpi, mc):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.08, right=0.97, top=top(0.9, 0.78), bottom=0.17)
    header(fig, "2020 年起小地震「變少」：是編目作業，不是地震變少",
           "每年的完備規模 Mc（低於它的小地震沒有記錄完整）；研究區、定位良好的地震")
    yrs, v = mc["year"].to_numpy(), mc["mc"].to_numpy()
    ax.axvspan(2019.79, yrs.max() + 0.5, color=STATE_COLORS[1], alpha=0.10, zorder=0)
    ax.plot(yrs, v, color=BLUE, lw=2.2, zorder=2)
    ax.plot(yrs, v, "o", ms=7, color=BLUE, mec=SURFACE, mew=1.5, zorder=3)
    ax.axvline(2019.79, color=INK2, lw=1.3, zorder=1)
    ax.text(2019.55, 3.3, "GDMS 官方說明：資料量大，優先處理 M≥2；\n全部處理完成的目錄只到 2019-10", fontsize=12, color=INK,
            ha="right", va="top", linespacing=1.45)
    ax.text(2020.0, 3.3, "2019-10 之後：\nM<2 沒有全部處理完", fontsize=12, color=INK, ha="left", va="top", linespacing=1.45)
    ax.axhline(3.5, color=INK, lw=1.3, zorder=1)
    ax.text(1990.2, 3.57, "風險模型只用 M≥3.5 → 不受影響", fontsize=12.5, color=INK, va="bottom", fontweight="bold")
    by = dict(zip(yrs, v))
    for y in (2019, 2022):
        ax.text(y, by[y] - 0.13, f"{by[y]:.1f}", fontsize=12.5, color=INK, ha="center", va="top", fontweight="bold")
    ax.set_xlim(1989.5, yrs.max() + 0.5)
    ax.set_ylim(1.0, 4.0)
    ax.set_xlabel("年")
    ax.set_ylabel("完備規模 Mc（ML）")
    ax.grid(axis="x", visible=False)
    footnote(fig, "Mc＝MAXC＋0.2 與 GFT90 取較大者（Wiemer & Wyss 2000）。官方說明出自 GDMS 地震目錄下載頁（2026-11-21 使用者截圖，見 hazard_v1_2_findings.md 附記）。\n"
                  "影響：用小地震算 b 值、Mc 時要把 2019-10 前後分開。來源：docs/reports/catalog_mc/mc_by_year_zone.csv")
    save(fig, "fig07_mc_by_year.png", dpi)


def fig08_map(dpi, mp, shape, grid, df, th, app_repo):
    coast = topo_coast(app_repo)
    keys = [("before1h", "主震前 1 小時"), ("after1h", "主震後 1 小時"), ("after7d", "主震後 7 天")]
    sub = df[df["quake"] == "2024-hualien"].iloc[0]
    fig = plt.figure(figsize=FIGSIZE)
    header(fig, f"2024 花蓮地震（ML {sub['ml']:.1f}）前後：每格 3 天 M5 機率 ÷ 平常",
           "只用每個時間點之前的資料；v1.2＋κ 參數、事後整理的正式目錄（不是當時真的發布的畫面）")
    lat_e = grid.lat_min + np.arange(shape[0] + 1) * grid.deg
    lon_e = grid.lon_min + np.arange(shape[1] + 1) * grid.deg
    cmap = matplotlib.colors.ListedColormap([MAP_BASE] + STATE_COLORS[1:])
    norm = matplotlib.colors.BoundaryNorm([0] + list(th) + [1e9], cmap.N)
    # 圖上會被問「為什麼這裡也紅」的地方：離震央 100 km 以上、時間窗內最大的地震（從同一份目錄找，不手標）
    import hazard_core as hc
    import live_update as lu
    base = lu.read_base_catalog()
    ms_t = pd.Timestamp(sub["mainshock_utc"])

    def far_event(t_lo, t_hi, min_km=100.0):
        w_ = base[(base["time"] >= t_lo) & (base["time"] < t_hi)]
        d_ = hc.haversine_km(sub["lat"], sub["lon"], w_["lat"].to_numpy(), w_["lon"].to_numpy())
        w_ = w_[d_ > min_km]
        return w_.loc[w_["ml"].idxmax()] if len(w_) else None

    callouts = {"before1h": far_event(ms_t - pd.Timedelta(days=1), ms_t - pd.Timedelta(hours=1)),
                "after1h": far_event(ms_t, ms_t + pd.Timedelta(hours=1))}
    w, gap, x0 = 0.27, 0.035, 0.07
    for k, (key, ttl) in enumerate(keys):
        ax = fig.add_axes([x0 + k * (w + gap), 0.135, w, top(0.73, 0.63)])
        arr = mp[f"ratio_{key}"].to_numpy().reshape(shape)
        ax.pcolormesh(lon_e, lat_e, arr, cmap=cmap, norm=norm, shading="flat", zorder=1)
        for line in coast:
            ax.plot(line[:, 0], line[:, 1], color=INK2, lw=0.6, zorder=2)
        ax.plot(sub["lon"], sub["lat"], marker="*", ms=17, color=SURFACE, mec=INK, mew=1.4, zorder=3)
        ev = callouts.get(key)
        if ev is not None:
            dt = (ev["time"] - ms_t) / pd.Timedelta(minutes=1)
            when = f"主震前 {-dt / 60:.1f} 小時" if dt < 0 else f"主震後 {dt:.0f} 分鐘"
            txt = f"{when}\nML {ev['ml']:.1f}（深 {ev['depth']:.0f} km）"
            tx_ = min(max(ev["lon"] + (-1.0 if ev["lon"] < 121 else 0.25), grid.lon_min + 0.05), grid.lon_max - 1.55)
            ty_ = min(max(ev["lat"] + (-1.0 if ev["lat"] < 24 else 0.42), grid.lat_min + 0.1), grid.lat_max - 0.45)
            ax.annotate(txt, xy=(ev["lon"], ev["lat"]), xytext=(tx_, ty_), fontsize=10.5, color=INK, zorder=5,
                        bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=AXIS, lw=0.8),
                        arrowprops=dict(arrowstyle="-", color=INK, lw=1))
        mx = np.nanmax(arr)
        ax.set_title(f"{ttl}（最高 {fmt_ratio(mx)} 倍）", fontsize=14)
        ax.set_xlim(grid.lon_min, grid.lon_max)
        ax.set_ylim(grid.lat_min, grid.lat_max)
        ax.set_aspect(1 / np.cos(np.radians(23.5)))
        ax.set_xticks([120, 121, 122], ["120°E", "121°E", "122°E"])
        ax.set_yticks([22, 23, 24, 25], ["22°N", "23°N", "24°N", "25°N"] if k == 0 else [])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(AXIS)
    labels = ["和平常差不多或更低（< %g 倍）" % th[0], f"比平常高一些（{th[0]:g}–{th[1]:g}）",
              f"比平常高不少（{th[1]:g}–{th[2]:g}）", f"遠高於平常（≥ {th[2]:g}）"]
    handles = [Patch(fc=c, ec=AXIS if i == 0 else "none", label=l) for i, (c, l) in enumerate(zip([MAP_BASE] + STATE_COLORS[1:], labels))]
    handles.append(Line2D([], [], marker="*", ms=15, color=SURFACE, mec=INK, mew=1.3, lw=0, label="主震震央"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.035), ncol=5, fontsize=11.5, handlelength=1.4,
               columnspacing=1.4)
    fig.text(0.035, 0.012, "每格 0.2°（約 22 km）的倍數；APP 首頁是「選定地點周圍 50 km」的倍數，數字會不同。海岸線：國土測繪中心鄉鎮界（APP 簡化版）。"
                           "來源：docs/talk_1209/data/map_2024hualien.csv", fontsize=10, color=MUTED)
    save(fig, "fig08_map_2024hualien.png", dpi)


# ---------- 主程式 ----------

def fig09_precursors(dpi, prim, n_run, n_reg):
    """7 個前兆的主要檢定一覽：p 值點圖（越左越「不像碰巧」），右側列增益與係數方向。"""
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes([0.25, 0.20, 0.44, top(0.70, 0.60)])
    n, k = len(prim), sum(p["verdict"] == "支持" for p in prim)
    header(fig, f"負結果也是結果：{n} 個前兆，事先登錄，{'全部不支持' if k == 0 else f'{k} 個支持'}",
           f"每個前兆都先提交定義、再看資料；主要檢定 {n} 個、全部 {n_reg} 個檢定（已執行 {n_run} 個）")
    bonf = 0.05 / n
    ax.axvspan(0, 0.05, color=PANEL, zorder=0)
    ax.axvline(0.05, color=INK2, lw=1.2, ls="--", zorder=1)
    ax.axvline(bonf, color=INK2, lw=1.0, ls=":", zorder=1)
    ax.text(0.05, n - 0.35, f" 虛線 p = 0.05；點線＝多重比較門檻 0.05/{n} ≈ {bonf:.4f}", fontsize=11, color=INK2, va="bottom")
    for i, p in enumerate(prim):
        y = n - 1 - i
        ok = p["verdict"] == "支持"
        ax.plot(p["p"], y, "o", ms=13, color=BLUE if ok else OLD, mec=SURFACE, mew=2, zorder=3, clip_on=False)
        ax.text(1.05, y, f"增益 {p['gain']:+.3f}｜方向{p['direction']}｜{p['verdict']}",
                transform=ax.get_yaxis_transform(), fontsize=12.5, va="center", ha="left", color=INK)
    ax.set_yticks(range(n), [f"{p['name']}\n{p['n_test']:,} 個測試地震" for p in prim][::-1])
    ax.set_ylim(-0.6, n - 0.3)
    ax.set_xlim(0, 1)
    ticks = [0.05, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([f"{v:g}" for v in ticks])
    ax.set_xlabel("主要檢定的 p 值（把前兆資料沿時間平移 200 次，碰巧做得一樣好或更好的比例）")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    footnote(fig, "支持＝三者同時成立：p < 0.05、測試期增益 > 0、係數方向和事先登錄的一致。增益單位 nat／每個地震（0＝和沒加前兆一樣）。\n"
                  "只能說「這套資料、這種用法、這段期間」沒有證據，不能推到所有前兆。來源：docs/reports/precursor_registry.md")
    save(fig, "fig09_precursor_summary.png", dpi)


def main():
    global BARE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="*", help="只產生這些圖號，例如 02 05")
    ap.add_argument("--bare", action="store_true", help="不畫圖內大標題與副標")
    ap.add_argument("--dpi", type=int, default=150, help="解析度（預設 150 → 2000×1125 像素）")
    ap.add_argument("--app-repo", help="earthquake-risk-app 的路徑（預設找同層資料夾）")
    args = ap.parse_args()
    BARE = args.bare
    want = set(args.only or [f"{i:02d}" for i in range(1, 10)])

    print("讀報告……")
    ms_data, ms_n, n_train = load_mainshock()
    kappa, obs, total, better, p_pois, p_k, cond = load_kappa()
    th, days, states = load_states()
    tests, stamp, where, earlier = load_geomag()
    prim = load_registry()
    mc = load_mc()
    app_repo = find_app_repo(args.app_repo)
    df = mp = shape = grid = None
    if want & {"05", "08"}:
        print("重算歷史案例……")
        df, mp, shape, grid = compute_replay(app_repo)

    print("畫圖：")
    if "01" in want:
        fig01_flow(args.dpi, ms_n, total, days, kappa, th)
    if "02" in want:
        fig02_mainshock(args.dpi, ms_data, ms_n, n_train)
    if "03" in want:
        fig03_kappa(args.dpi, kappa, obs, total, better, p_pois, p_k, cond)
    if "04" in want:
        fig04_states(args.dpi, th, days, states)
    if "05" in want:
        fig05_cases(args.dpi, df, th)
    if "06" in want:
        fig06_geomag(args.dpi, tests, stamp, where, earlier)
    if "07" in want:
        fig07_mc(args.dpi, mc)
    if "08" in want:
        if app_repo is None:
            print("  略過圖 08：找不到 earthquake-risk-app（海岸線）；用 --app-repo 指定")
        else:
            fig08_map(args.dpi, mp, shape, grid, df, th, app_repo)
    if "09" in want:
        fig09_precursors(args.dpi, prim, NUMBERS["precursor_tests_run"]["value"], NUMBERS["precursor_tests_registered"]["value"])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / "numbers.json"
    # 只畫部分圖時保留其他圖的數字；全部重跑時整份重寫，不留下過時的鍵
    old = json.loads(out.read_text(encoding="utf-8")) if (out.exists() and args.only) else {}
    old.update(NUMBERS)
    out.write_text(json.dumps(old, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"數字：{out.relative_to(REPO)}（{len(old)} 項）")
    if df is not None and "ratio_deployed" in df:
        d = df.dropna(subset=["ratio_deployed"])
        print("APP 已部署回放檔 vs 重算（震央 50 km、3 天、M5 倍數）：")
        for _, r in d.iterrows():
            print(f"  {r['quake']:<14} {r['snapshot']:<9} 已部署 {r['ratio_deployed']:8.2f}  重算 {r['ratio']:8.2f}")


if __name__ == "__main__":
    main()
