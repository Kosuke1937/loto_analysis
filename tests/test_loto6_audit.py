"""Offline regression tests for the source-aware Loto6 audit CLI."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit_loto6_forecast", ROOT / "scripts" / "audit_loto6_forecast.py")
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)

# Real frozen Nov 26 2026 #2158 tickets, deliberately not model-generated here.
TICKETS_2158 = [
    [23,27,30,33,34,38], [16,22,25,28,39,42], [4,17,31,35,37,40],
    [6,13,14,20,24,43], [7,8,11,19,21,32], [2,3,10,15,41,42],
    [5,9,19,26,36,40], [1,6,12,23,29,37], [1,18,21,26,35,38],
    [12,14,18,33,36,39],
]

class AuditTests(unittest.TestCase):
    def setUp(self):
        self.f = {"draw": 2158, "cutoff": 2157, "tickets": TICKETS_2158,
                  "provenance": "claimed_predraw"}
        self.h = {2157: {"date": "2026/11/23", "main": [13,20,22,34,38,39], "bonus": 33},
                  2158: {"date": "2026/11/26", "main": [5,13,15,23,27,42], "bonus": 16}}

    def test_real_2158_regression(self):
        r = module.audit(self.f, self.h)
        self.assertEqual(r["status"], "HISTORY_RESULT_AVAILABLE")
        self.assertEqual(r["evaluation"]["maximum_match"], 2)
        self.assertEqual(r["evaluation"]["winner_subset_recall"]["2"]["covered"], 2)
        self.assertEqual(r["evaluation"]["winner_subset_recall"]["3"]["covered"], 0)
        self.assertEqual(r["evaluation"]["distribution"],
                         {"0": 4, "1": 4, "2": 2, "3": 0, "4": 0, "5": 0, "6": 0})
        self.assertEqual(r["evaluation"]["tickets"][1]["bonus_present"], True)
        self.assertEqual(r["portfolio"]["distinct_numbers"], 43)
        self.assertEqual(r["portfolio"]["max_pairwise_overlap"], 1)
        self.assertAlmostEqual(r["portfolio"]["fair_p_5plus_if_disjoint"], 2230/6096454)
        self.assertAlmostEqual(r["portfolio"]["fair_p_4plus_if_disjoint"], 102130/6096454)

    def test_baseline_counterfactual(self):
        f = {**self.f, "baseline": TICKETS_2158}
        r = module.audit(f, self.h)
        self.assertEqual(r["paired_differences"]["maximum_match"], 0)
        self.assertEqual(r["paired_differences"]["correct_subsets_2"], 0)
        self.assertEqual(r["paired_differences"]["at_least_4"], 0)

    def test_missing_result_is_pending_not_zero_match(self):
        f = {**self.f, "draw": 2160, "cutoff": 2159}
        h = {**self.h, 2159: {"date": "2026/11/30", "main": [24,32,33,34,36,40], "bonus": 43}}
        r = module.audit(f, h)
        self.assertEqual(r["status"], "PENDING_RESULT")
        self.assertIsNone(r["evaluation"])
        self.assertIsNone(r["outcome"])

    def test_bonus_prize_is_second_not_third(self):
        one = [1,2,3,4,5,7]
        rows = [one] + [[i,i+1,i+2,i+3,i+4,i+5] for i in range(9, 27, 2)]
        self.assertEqual(len(rows), 10)
        w = {"main": [1,2,3,4,5,6], "bonus": 7}
        got = module.ticket_audit(rows, w)
        self.assertEqual(got["tickets"][0]["prize_tier"], "2等")
        w["bonus"] = 8
        self.assertEqual(module.ticket_audit(rows, w)["tickets"][0]["prize_tier"], "3等")

    def test_invalid_tickets_rejected(self):
        with self.assertRaises(ValueError):
            module.validate_numbers([1,2,3,4,5,5])
        with self.assertRaises(ValueError):
            module.validate_numbers([1,2,3,4,5,True])

    def test_js_history_reader_and_duplicate_guard(self):
        a = [2157,"2026/11/23",13,20,22,34,38,39,33,0]
        b = [2158,"2026/11/26",5,13,15,23,27,42,16,1]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "loto6-chunk-1.js").write_text(
                "window.LOTO6_CHUNKS=window.LOTO6_CHUNKS||[];window.LOTO6_CHUNKS.push("
                + json.dumps([a,b]) + ");", encoding="utf-8")
            parsed = module.load_history(root)
            self.assertEqual(parsed[2158]["main"], [5,13,15,23,27,42])
            (root / "loto6-chunk-2.js").write_text(
                "window.LOTO6_CHUNKS.push(" + json.dumps([b]) + ");", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                module.load_history(root)

    def test_reader_detects_retrospective_and_cutoff(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"forecast.json"
            p.write_text(json.dumps({"target":2159,"trainedThrough":2158,
                                     "prediction":TICKETS_2158,
                                     "createdIn":"2026-12-03 postdraw retrospective"}),encoding="utf-8")
            out = module.read_forecast(p)
            self.assertEqual((out["draw"],out["cutoff"],out["provenance"]),
                             (2159,2158,"retrospective"))
            p.write_text(json.dumps({"draw":2158,"predictionCutoffDraw":2158,
                                     "tickets":TICKETS_2158}),encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "earlier history cutoff"):
                module.read_forecast(p)

    def test_v3_three_match_not_reported_without_enumeration(self):
        p = module.portfolio_geometry(TICKETS_2158)
        self.assertIsNone(p["fair_p_3plus"])
        self.assertIn("enumeration", p["fair_p_3plus_note"])

if __name__ == "__main__":
    unittest.main()
