import math
import unittest

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from src.evaluation import (
    build_cv_comparison_table,
    build_pruning_table,
    compute_classification_metrics,
    compute_net_benefit,
    evaluate_estimator_cv,
    extract_rf_feature_importance,
)


class ClassificationMetricsTests(unittest.TestCase):
    def test_zeror_accuracy_paradox_and_infinite_nne(self):
        y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
        y_pred = np.zeros_like(y_true)
        y_proba = np.full(len(y_true), 0.2)

        m = compute_classification_metrics(y_true, y_pred, y_proba)
        self.assertAlmostEqual(m["accuracy"], 0.8)
        self.assertEqual(m["sensitivity"], 0.0)
        self.assertEqual(m["specificity"], 1.0)
        self.assertEqual(m["precision"], 0.0)
        self.assertTrue(math.isinf(m["nne"]))
        self.assertEqual(m["f1"], 0.0)
        self.assertAlmostEqual(m["roc_auc"], 0.5)
        self.assertAlmostEqual(m["pr_auc"], 0.2)
        self.assertAlmostEqual(m["oe_ratio"], 1.0)

    def test_exact_confusion_counts_and_nne(self):
        y_true = np.array([1, 1, 0, 0, 0, 0])
        y_pred = np.array([1, 0, 1, 1, 0, 0])
        y_proba = np.array([0.8, 0.4, 0.7, 0.6, 0.1, 0.2])

        m = compute_classification_metrics(y_true, y_pred, y_proba)
        self.assertEqual((m["tn"], m["fp"], m["fn"], m["tp"]), (2.0, 2.0, 1.0, 1.0))
        self.assertAlmostEqual(m["sensitivity"], 0.5)
        self.assertAlmostEqual(m["specificity"], 0.5)
        self.assertAlmostEqual(m["precision"], 1.0 / 3.0)
        self.assertAlmostEqual(m["nne"], 3.0)
        self.assertAlmostEqual(m["oe_ratio"], 2.0 / 2.8)


class NetBenefitTests(unittest.TestCase):
    def test_net_benefit_formula(self):
        y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
        y_proba = np.array([0.05] * 7 + [0.30, 0.80, 0.90])
        # At threshold 0.20: TP=2, FP=1, n=10 -> 0.2 - 0.1 * (0.2 / 0.8) = 0.175
        nb = compute_net_benefit(y_true, y_proba, threshold=0.20)
        self.assertAlmostEqual(nb, 0.175, places=6)

    def test_invalid_threshold_raises(self):
        with self.assertRaises(ValueError):
            compute_net_benefit([0, 1], [0.1, 0.9], threshold=0.0)
        with self.assertRaises(ValueError):
            compute_net_benefit([0, 1], [0.1, 0.9], threshold=1.0)


class CrossValidationAndFeatureImportanceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        n = 120
        self.groups = np.repeat(np.arange(60), 2)
        signal = rng.normal(size=n)
        cat_a = np.where(signal > 0.3, "High", "Low")
        cat_b = rng.choice(["Not_Measured", "Norm", ">8"], size=n)
        self.X = pd.DataFrame(
            {
                "number_inpatient": np.maximum(0, np.round(signal * 2 + 1)).astype(float),
                "time_in_hospital": rng.integers(1, 10, size=n).astype(float),
                "discharge_disposition_id": cat_a,
                "A1Cresult": cat_b,
            }
        )
        probs = 1.0 / (1.0 + np.exp(-(signal - 1.2)))
        self.y = pd.Series((rng.random(n) < probs).astype(int))
        sgkf = StratifiedGroupKFold(n_splits=4)
        self.cv_splits = list(sgkf.split(self.X, self.y, self.groups))
        self.pre = ColumnTransformer(
            [
                ("num", "passthrough", ["number_inpatient", "time_in_hospital"]),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ["discharge_disposition_id", "A1Cresult"],
                ),
            ],
            sparse_threshold=0.0,
        )

    def test_leakage_guard_raises_when_patient_overlaps(self):
        bad_splits = [(np.arange(0, 80), np.arange(78, 120))]
        with self.assertRaises(ValueError):
            evaluate_estimator_cv(
                DummyClassifier(strategy="most_frequent"),
                self.X,
                self.y,
                bad_splits,
                model_name="ZeroR",
                groups=self.groups,
            )

    def test_pruning_and_comparison_tables_and_leaves(self):
        zeror = evaluate_estimator_cv(
            DummyClassifier(strategy="most_frequent"),
            self.X,
            self.y,
            self.cv_splits,
            model_name="ZeroR",
            groups=self.groups,
        )
        self.assertTrue(math.isinf(zeror["summary_row"]["CV NNE (1/PPV)"]))

        dt_shallow = evaluate_estimator_cv(
            Pipeline([("preprocessor", self.pre), ("clf", DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=42))]),
            self.X,
            self.y,
            self.cv_splits,
            model_name="DT depth=2",
            groups=self.groups,
        )
        dt_unpruned = evaluate_estimator_cv(
            Pipeline([("preprocessor", self.pre), ("clf", DecisionTreeClassifier(max_depth=None, class_weight="balanced", random_state=42))]),
            self.X,
            self.y,
            self.cv_splits,
            model_name="DT depth=None",
            groups=self.groups,
        )
        self.assertGreater(
            dt_unpruned["summary_row"]["Avg Leaves"],
            dt_shallow["summary_row"]["Avg Leaves"],
        )

        pruning_df = build_pruning_table([dt_shallow, dt_unpruned])
        self.assertEqual(len(pruning_df), 2)
        self.assertIn("Overfit Gap (ROC-AUC)", pruning_df.columns)
        self.assertIn("Avg Leaves", pruning_df.columns)

        comp_df = build_cv_comparison_table([zeror, dt_shallow, dt_unpruned])
        self.assertEqual(len(comp_df), 3)
        self.assertIn("CV PR-AUC", comp_df.columns)
        self.assertIn("CV NNE (1/PPV)", comp_df.columns)

    def test_extract_rf_feature_importance_aggregates_columns(self):
        rf_res = evaluate_estimator_cv(
            Pipeline([("preprocessor", self.pre), ("clf", RandomForestClassifier(n_estimators=20, max_depth=4, random_state=42))]),
            self.X,
            self.y,
            self.cv_splits,
            model_name="RF",
            groups=self.groups,
            return_fitted_estimators=True,
        )
        enc_df, clin_df = extract_rf_feature_importance(
            rf_res["fitted_estimators"], self.X.columns.tolist(), top_n=4
        )
        self.assertEqual(set(clin_df["Clinical Feature"]), set(self.X.columns))
        self.assertAlmostEqual(clin_df["Aggregated Importance Mean"].sum(), 1.0, places=5)
        self.assertGreater(len(enc_df), 0)


if __name__ == "__main__":
    unittest.main()
