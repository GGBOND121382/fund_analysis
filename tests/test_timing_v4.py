import json
import unittest
import pandas as pd

from scripts.timing_v4_recovery import parse_asset_filter, tiers


class TestTimingV4EvidenceLabels(unittest.TestCase):
    def test_asset_filter_is_explicit_and_validated(self):
        self.assertEqual(parse_asset_filter("csi300"), ["csi300"])
        self.assertEqual(parse_asset_filter("csi300,nasdaq100"), ["csi300", "nasdaq100"])
        with self.assertRaises(ValueError):
            parse_asset_filter("csi300,not-an-asset")

    def test_tier_summary_is_inner_screen_only(self):
        rows = []
        for fold in ("inner1", "inner2", "inner3"):
            rows.append(dict(asset="csi300", trial="TP0_SL0", family="TP0",
                             fold=fold, twr=.10, mdd=.10))
            rows.append(dict(asset="csi300", trial="SL1_test", family="SL1",
                             fold=fold, twr=.12, mdd=.08))
        res = pd.DataFrame(rows)
        events = pd.DataFrame([
            dict(asset="csi300", trial="SL1_test", kind="SL_SELL", fold="inner1"),
            dict(asset="csi300", trial="SL1_test", kind="SL_SELL", fold="inner2"),
            dict(asset="csi300", trial="SL1_test", kind="SL_SELL", fold="inner2"),
        ])
        summary = tiers(res, events)
        self.assertEqual(len(summary), 1)
        item = json.loads(summary.iloc[0].defensive)
        self.assertTrue(item["event_coverage_ok"])
        self.assertEqual(item["evidence_status"], "INNER_SCREEN_ONLY")
        self.assertNotIn("validated", item)


if __name__ == "__main__":
    unittest.main()
