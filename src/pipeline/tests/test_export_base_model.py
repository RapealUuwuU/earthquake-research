"""手機端計算用的靜態模型檔（app/export_base_model.py）與對照資料（app/export_etas_parity.py）的測試。

手機端（APP 的 src/core/etas.ts）和 Python 的逐格一致性在 APP repo 的 model.parity.test.ts 檢查；
這裡檢查模型檔本身：壓縮後的正式目錄是否完整、缺口對照表和 assess_gap 是否一致、查表內插的誤差。
"""
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
import export_base_model as ebm  # noqa: E402
import export_etas_parity as eep  # noqa: E402
import live_update as lu  # noqa: E402
from eqforecast import hazard as hz  # noqa: E402

BASE = ROOT / "app" / "data"


class TestBaseModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ebm.build_base_model(BASE, gap_max_days=3, workers=1, log=lambda *_: None)
        cls.params = lu.load_params(BASE)
        cls.base = lu.read_base_catalog(BASE)

    def test_json_without_nan(self):
        text = json.dumps(self.model, ensure_ascii=False, allow_nan=False)
        self.assertLess(len(text), 200_000)

    def test_counts_and_window_reproduce_the_catalog(self):
        prm, grid = lu.hazard_params(self.params), lu.grid_of(self.params)
        cat = hz.Catalog(self.base, grid, prm.m_ref)
        c = self.model["catalog"]
        self.assertEqual(sum(c["counts"]), len(cat))
        self.assertEqual(c["n_events"], len(cat))
        self.assertEqual(len(c["counts"]), grid.shape[0] * grid.shape[1])
        self.assertEqual(c["t_start_us"], ebm._us(cat.time[0]))
        ev = self.model["events"]
        lo = ebm._us(pd.Timestamp(self.params["catalog_end"]) - pd.Timedelta(days=ebm.WINDOW_DAYS))
        self.assertTrue(all(t >= lo for t in ev["t_us"]))
        self.assertEqual(ev["t_us"], sorted(ev["t_us"]))
        self.assertTrue(all(m >= prm.m_ref for m in ev["ml"]))
        # 最後一段的事件數＝Catalog 在同一段的事件數
        self.assertEqual(len(ev["t_us"]), int((cat.time >= np.datetime64(lo, "us")).sum()))

    def test_parameters_and_calibration_in_horizon_order(self):
        h = self.model["horizons_days"]
        self.assertEqual(h, sorted(h))
        self.assertEqual(self.model["calibration_full"][0], self.params["calibration_factors"][f"{h[0]:.5f}"])
        self.assertEqual(self.model["calibration_bg"][-1], self.params["calibration_factors_bg"][f"{h[-1]:.5f}"])
        self.assertEqual(self.model["params"]["young_days"], self.params["params"]["young_days"])
        self.assertEqual(self.model["gap"]["keys"][0], "0.04167")
        self.assertEqual(self.model["gap"]["keys"][4], "1")

    def test_gap_table_matches_assess_gap(self):
        rows = self.model["gap"]["ratio"]
        self.assertEqual(len(rows), 4)                      # 0、1、2、3 天
        self.assertEqual(rows[0], [1.0] * 10)
        exact = lu.assess_gap(self.base, self.params, 2.0)
        for v, T in zip(rows[2], self.params["export_horizons_days"]):
            self.assertAlmostEqual(v, exact[f"{T:.5f}"], places=5)

    def test_feed_extras_follow_export_feed(self):
        f = self.model["feed"]
        self.assertEqual(len(f["cells"]["lat"]), 500)
        self.assertEqual(f["params"]["b"], round(self.params["params"]["b"], 4))
        self.assertTrue(f["backtest"])
        for r in f["recent"]:
            self.assertEqual(r["source"], "GDMS")
            self.assertEqual(r["ml"], round(r["ml"], 1))


class TestGapLookup(unittest.TestCase):
    GAP = {"step_days": 1.0, "ratio": [[1.0, 1.0], [0.9, 0.8], [0.7, 0.6]], "keys": ["1", "3"]}

    def test_interpolation_and_range(self):
        self.assertIsNone(ebm.gap_ratio_from_table(self.GAP, 0))
        self.assertIsNone(ebm.gap_ratio_from_table(self.GAP, -1))
        self.assertEqual(ebm.gap_ratio_from_table(self.GAP, 1.0), [0.9, 0.8])
        r = ebm.gap_ratio_from_table(self.GAP, 1.25)
        self.assertAlmostEqual(r[0], 0.85)
        self.assertEqual(ebm.gap_ratio_from_table(self.GAP, 2.0), [0.7, 0.6])     # 最後一列
        self.assertIsNone(ebm.gap_ratio_from_table(self.GAP, 2.01))                # 超出表的範圍

    def test_undercount_rounding(self):
        u = ebm.undercount_from_table({"gap": self.GAP}, 1.5)
        self.assertEqual(u, {"1": 0.2, "3": 0.3})
        self.assertEqual(ebm.undercount_from_table({"gap": self.GAP}, 0), {})

    def test_interpolated_table_is_close_to_assess_gap(self):
        """每天一個值、線性內插，和逐次重算的差距要小於 0.5 個百分點（實際約 0.1–0.2）。"""
        params, base = lu.load_params(BASE), lu.read_base_catalog(BASE)
        keys = [f"{T:.5f}" for T in params["export_horizons_days"]]
        rows = {d: lu.assess_gap(base, params, float(d)) for d in (40, 41)}
        gap = {"step_days": 1.0, "ratio": [[0.0] * 10] * 40 + [[rows[d][k] for k in keys] for d in (40, 41)]}
        worst = 0.0
        for g in (40.2, 40.5, 40.85):
            exact = lu.assess_gap(base, params, g)
            interp = ebm.gap_ratio_from_table(gap, g)
            worst = max(worst, max(abs(a - exact[k]) for a, k in zip(interp, keys)))
        self.assertLess(worst, 0.005)


class TestParityExport(unittest.TestCase):
    def test_parse_cases_follow_live_update(self):
        p = eep.parse_cases()
        self.assertEqual([r["id"] for r in p["usgs_expected"]], ["us7000tva4", "us7000twdk", "us7000nodp"])
        self.assertIsNone(p["usgs_expected"][2]["depth"])
        ids = [r["id"] for r in p["cwa_expected"]]
        self.assertEqual(ids, ["E-A0015-001:115080", "E-A0015-001:115081", "E-A0015-001:115082",
                               "E-A0015-001:2026-11-18T19:04:05", "E-A0015-001:115000:2026-11-20T02:00:00",
                               "E-A0015-001:115000:2026-11-21T03:30:15"])
        self.assertEqual(p["cwa_expected"][0]["time"], "2026-11-15T23:47:07.000Z")   # 臺灣時間 → UTC

    def test_store_frame_round_trip(self):
        st = eep.store_frame(eep.synthetic_store())
        self.assertEqual(len(st), len(eep.real_store()) + len(eep.SYNTHETIC))
        self.assertTrue(st["depth"].isna().any())                                   # 深度缺值保留成 NaN
        self.assertTrue(pd.api.types.is_datetime64_dtype(st["time"]))

    def test_unit_cases_are_finite(self):
        u = eep.unit_cases()
        self.assertEqual(len(u["gl48"]["x"]), 48)
        # 年紀遠大於 tau 的地震，遞減後的積分會變成 0（exp 下溢），這也是 TS 要對上的值
        self.assertTrue(all(math.isfinite(c["decayed"]) and c["decayed"] >= 0 for c in u["omori"]))
        self.assertTrue(any(c["decayed"] > 0 for c in u["omori"]))


if __name__ == "__main__":
    unittest.main()
