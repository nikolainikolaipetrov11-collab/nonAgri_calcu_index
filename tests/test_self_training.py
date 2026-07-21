"""RF迭代自训练的轻量逻辑测试；不读取真实大表，也不训练完整森林。"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def load_training_module():
    script_path = PROJECT_ROOT / "03_iter_self_training.py"
    spec = importlib.util.spec_from_file_location("iter_self_training_logic_test", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载测试脚本：{script_path}")
    module = importlib.util.module_from_spec(spec)
    # dataclass需要在执行类定义时能够从sys.modules找到当前模块。
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MODULE = load_training_module()


class SelfTrainingTests(unittest.TestCase):
    def test_monthly_imputer_uses_each_month_median(self) -> None:
        frame = pd.DataFrame(
            {
                "month": [4, 4, 5, 5],
                "feature": [1.0, np.nan, 100.0, np.nan],
            }
        )
        imputer = MODULE.MonthlyMedianImputer()
        result = imputer.fit_transform(frame)
        self.assertEqual(result["feature"].tolist(), [1.0, 1.0, 100.0, 100.0])
        self.assertIsInstance(clone(imputer), MODULE.MonthlyMedianImputer)

    def test_validation_parcel_all_months_are_excluded(self) -> None:
        source = pd.DataFrame(
            {
                "parcel_id": ["holdout", "holdout", "train", "train"],
                "month": [4, 5, 4, 5],
                "conf": [0.99, 0.92, 0.99, 0.92],
                "src_valid": [True, True, True, True],
                "row_key": ["holdout|4", "holdout|5", "train|4", "train|5"],
            }
        )
        reserved = {"holdout"}
        rule = MODULE.make_rule_pool(source, set(), reserved)
        self.assertEqual(set(rule["parcel_id"]), {"train"})

        candidate = MODULE.make_iteration_candidate(
            source=source,
            train_keys={"train|4"},
            gold_keys=set(),
            validation_parcels=reserved,
            current_conf=0.90,
            previous_conf=0.95,
        )
        self.assertEqual(candidate["row_key"].tolist(), ["train|5"])

    def test_balance_limits_repeat_count_and_does_not_duplicate_gold(self) -> None:
        cfg = MODULE.CONFIG._settings["self_training"]
        original = dict(cfg)
        try:
            cfg.update(
                {
                    "balance_min_per_class": 10,
                    "balance_majority_ratio": 8,
                    "balance_max_per_group": 3000,
                    "balance_max_repeat": 3,
                }
            )
            frame = pd.DataFrame(
                {
                    "parcel_id": ["gold", "rule_a", "rule_b"],
                    "month": [7, 7, 7],
                    "label": [1, 1, 1],
                    "lab_src": ["gold", "rule", "rule"],
                    "row_key": ["gold|7", "rule_a|7", "rule_b|7"],
                }
            )
            balanced = MODULE.balance_training_pool(frame, round_no=1)
            repeats = balanced["row_key"].value_counts()
            self.assertEqual(int(repeats["gold|7"]), 1)
            self.assertLessEqual(int(repeats.max()), 3)
            # 1条黄金样本不复制，2条普通样本最多各出现3次，因此最多7行。
            self.assertEqual(len(balanced), 7)
        finally:
            cfg.clear()
            cfg.update(original)

    def test_unverified_candidate_does_not_become_first_champion(self) -> None:
        empty_validation = pd.DataFrame(columns=["parcel_id", "label"])
        decision = MODULE.decide_champion_promotion(
            candidate_model=None,
            candidate_features=[],
            validation=empty_validation,
            previous_run=None,
            previous_bundle=None,
        )
        self.assertFalse(decision["promoted"])
        self.assertEqual(decision["candidate_status"], "unverified_candidate")
        self.assertIn("unverified", decision["reason"])

    def test_named_output_version_never_overwrites_existing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            run_number, run_dir = MODULE.next_run_dir(base, "rf_demo_v1")
            self.assertIsNone(run_number)
            self.assertEqual(run_dir.name, "rf_demo_v1")
            with self.assertRaises(FileExistsError):
                MODULE.next_run_dir(base, "rf_demo_v1")

    def test_tiny_optical_run_writes_standard_outputs(self) -> None:
        module = load_training_module()
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            threshold_csv = folder / "rules.csv"
            gold_csv = folder / "gold.csv"
            output_dir = folder / "outputs"

            rows = []
            for label in module.LABEL_VALUES:
                for parcel_index in range(2):
                    parcel_id = f"L{label}_{parcel_index}"
                    for month in module.TRAIN_MONTHS:
                        row = {
                            "parcel_id": parcel_id,
                            "month": month,
                            "label": label,
                            "conf": 0.99,
                        }
                        row.update(
                            {
                                feature: float(label * 10 + month / 10 + feature_index / 1000)
                                for feature_index, feature in enumerate(module.BASE_FEATURE_ORDER)
                            }
                        )
                        rows.append(row)
            pd.DataFrame(rows).to_csv(threshold_csv, index=False, encoding="utf-8-sig")
            gold_csv.write_text("parcel_id,month,label\n", encoding="utf-8-sig")

            module.CONFIG._settings["model"]["n_estimators"] = 5
            module.CONFIG._settings["model"]["min_samples_leaf"] = 1
            module.CONFIG._settings["champion"]["validation_ratio"] = 0.0
            module.CONFIG._settings["self_training"]["balance_min_per_class"] = 2
            module.CONFIG._settings["self_training"]["balance_max_repeat"] = 2
            args = module.parse_args(
                [
                    "--threshold-csv",
                    str(threshold_csv),
                    "--gold-csv",
                    str(gold_csv),
                    "--feature-set",
                    "optical",
                    "--output-dir",
                    str(output_dir),
                    "--version",
                    "rf_tiny_v1",
                    "--output-level",
                    "standard",
                    "--query-size",
                    "2",
                ]
            )
            module.main(args=args)

            run_dir = output_dir / "rf_tiny_v1"
            self.assertTrue((run_dir / "iter_final_pred.csv").exists())
            self.assertTrue((run_dir / "iter_model.pkl").exists())
            self.assertTrue((run_dir / "iter_al_query.csv").exists())
            self.assertFalse((run_dir / "iter1_pred.csv").exists())
            self.assertFalse((run_dir / "iter_al_pool.csv").exists())
            self.assertEqual((output_dir / "champion_optical.txt").read_text().strip(), "")
            self.assertFalse((output_dir / "champion_run.txt").exists())

    def test_invalid_iteration_threshold_order_is_rejected(self) -> None:
        cfg = MODULE.CONFIG._settings["self_training"]
        original = dict(cfg)
        try:
            cfg["init_conf"] = 0.95
            cfg["iter_confs"] = [0.90, 0.92]
            with self.assertRaisesRegex(ValueError, "严格递减"):
                MODULE.validate_self_training_settings()
        finally:
            cfg.clear()
            cfg.update(original)


if __name__ == "__main__":
    unittest.main()
