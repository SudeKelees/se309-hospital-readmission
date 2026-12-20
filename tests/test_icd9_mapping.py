import math
import unittest

import pandas as pd

from src.icd9_mapping import (
    add_icd9_groups,
    compute_subgroup_readmission_rates,
    map_icd9_to_group,
    simulate_prevalence_ppv_nne,
    summarize_icd9_coverage,
)


class MapICD9ToGroupTests(unittest.TestCase):
    def test_missing_and_unmapped_values(self):
        for code in (None, float("nan"), "", "?", "None"):
            with self.subTest(code=code):
                self.assertEqual(map_icd9_to_group(code), "Missing")
        self.assertEqual(map_icd9_to_group("not-a-code"), "Unmapped")

    def test_external_and_supplementary_codes(self):
        self.assertEqual(map_icd9_to_group("E932.0"), "External_Supplementary_EV")
        self.assertEqual(map_icd9_to_group("V58.61"), "External_Supplementary_EV")

    def test_clinical_group_boundaries(self):
        expected = {
            "250.01": "Diabetes",
            "390": "Circulatory",
            "459": "Circulatory",
            "785": "Circulatory",
            "460": "Respiratory",
            "519": "Respiratory",
            "520": "Digestive",
            "579": "Digestive",
            "800": "Injury_Poisoning",
            "710": "Musculoskeletal",
            "580": "Genitourinary",
            "140": "Neoplasms",
            "780": "Other_Clinical",
        }
        for code, group in expected.items():
            with self.subTest(code=code):
                self.assertEqual(map_icd9_to_group(code), group)


class ICD9DataFrameFunctionTests(unittest.TestCase):
    def test_add_icd9_groups_uses_col_group_names_and_returns_copy(self):
        original = pd.DataFrame({"diag_1": ["250.01"], "diag_2": ["390"]})
        result = add_icd9_groups(original, cols=("diag_1", "diag_2"))
        self.assertEqual(result["diag_1_group"].tolist(), ["Diabetes"])
        self.assertEqual(result["diag_2_group"].tolist(), ["Circulatory"])
        self.assertNotIn("diag_1_group", original.columns)

    def test_summarize_icd9_coverage_counts_mapped_missing_unmapped(self):
        df = pd.DataFrame({"diag_1": ["250.01", "?", "bad"]})
        summary = summarize_icd9_coverage(df, cols=("diag_1",)).iloc[0]
        self.assertEqual(summary["total_rows"], 3)
        self.assertEqual(summary["mapped_rows"], 1)
        self.assertAlmostEqual(summary["mapped_pct"], 100 / 3, places=2)
        self.assertEqual(summary["missing_rows"], 1)
        self.assertEqual(summary["unmapped_rows"], 1)

    def test_compute_subgroup_readmission_rates(self):
        df = pd.DataFrame(
            {"group": ["A", "A", "B"], "readmitted": ["<30", "NO", "<30"]}
        )
        summary = compute_subgroup_readmission_rates(df, "group").set_index("group")
        self.assertEqual(summary.loc["A", "n_encounters"], 2)
        self.assertEqual(summary.loc["A", "readmit_30d_count"], 1)
        self.assertAlmostEqual(summary.loc["A", "readmit_30d_rate"], 0.5)
        self.assertEqual(summary.loc["B", "nne_naive"], 1.0)

    def test_simulate_prevalence_ppv_nne(self):
        result = simulate_prevalence_ppv_nne(0.65, 0.70, [0.05, 0.25])
        self.assertEqual(result["prevalence"].tolist(), [0.05, 0.25])
        self.assertAlmostEqual(result.loc[0, "ppv"], 0.1024, places=4)
        self.assertAlmostEqual(result.loc[0, "nne"], 9.77, places=2)
        self.assertGreater(result.loc[1, "ppv"], result.loc[0, "ppv"])
        self.assertGreater(result.loc[0, "nne"], result.loc[1, "nne"])

    def test_zero_ppv_has_infinite_nne(self):
        result = simulate_prevalence_ppv_nne(0.0, 0.70, [0.05])
        self.assertEqual(result.loc[0, "ppv"], 0.0)
        self.assertTrue(math.isinf(result.loc[0, "nne"]))


if __name__ == "__main__":
    unittest.main()
