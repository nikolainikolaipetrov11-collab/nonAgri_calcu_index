"""SAR 多源特征的轻量逻辑测试；不读取项目中的真实遥感影像。"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "index_calcu_nonAgri"))

from index_calcu_nonAgri.extract_sar_nonAgri import (  # noqa: E402
    _masked_raster_to_float,
    calculate_sar_features,
)
from index_calcu_nonAgri.feature_schema import (  # noqa: E402
    FEATURE_ORDER,
    OPTICAL_FEATURES,
    OPTICAL_QUALITY_FIELDS,
    QUALITY_FIELDS,
    SAR_DIRECT_FEATURES,
    SAR_SOURCE_QUALITY_FIELDS,
    TEXTURE_FEATURES,
    TEXTURE_QUALITY_FIELDS,
    monthly_field_name,
    validate_schema,
)
from index_calcu_nonAgri.build_csv import build_mutation_tensor  # noqa: E402
from index_calcu_nonAgri.build_long_csv import build_long_csv  # noqa: E402
from index_calcu_nonAgri.sar_fusion import (  # noqa: E402
    apply_multisource_quality,
    derive_relative_wetness,
)


class SarFeatureTests(unittest.TestCase):
    @staticmethod
    def _load_training_module():
        script_path = PROJECT_ROOT / "03_iter_self_training.py"
        spec = importlib.util.spec_from_file_location("iter_self_training_test", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法加载测试脚本：{script_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def test_uniform_and_checkerboard_texture_are_distinct(self) -> None:
        valid = np.ones((8, 8), dtype=bool)
        uniform = np.full((8, 8), 80, dtype=np.uint8)
        checkerboard = (np.indices((8, 8)).sum(axis=0) % 2 * 160 + 20).astype(np.uint8)

        uniform_result = calculate_sar_features(uniform, valid, expected_pixels=64)
        checker_result = calculate_sar_features(checkerboard, valid, expected_pixels=64)

        self.assertAlmostEqual(float(uniform_result["HH_con"]), 0.0)
        self.assertAlmostEqual(float(uniform_result["HH_hom"]), 1.0)
        self.assertGreater(float(checker_result["HH_con"]), 0.0)
        self.assertLess(float(checker_result["HH_hom"]), 1.0)
        self.assertGreater(float(checker_result["HH_ent"]), 0.0)

    def test_uint8_mask_is_converted_before_nan_fill(self) -> None:
        raster = np.ma.array(
            np.array([[10, 20], [30, 40]], dtype=np.uint8),
            mask=np.array([[False, True], [False, False]]),
        )
        data, valid = _masked_raster_to_float(raster)
        self.assertEqual(data.dtype, np.float64)
        self.assertTrue(np.isnan(data[0, 1]))
        self.assertFalse(bool(valid[0, 1]))
        self.assertTrue(bool(valid[1, 1]))

    def test_relative_wetness_uses_same_parcel_time_baseline(self) -> None:
        frame = pd.DataFrame(
            {
                "parcel_id": ["1", "1", "1"],
                "month": [4, 5, 6],
                "NDV_md": [0.05, 0.05, 0.05],
                "SAV_md": [0.05, 0.05, 0.05],
                "NDW_95": [-0.10, -0.10, -0.10],
                "HH_md": [30.0, 50.0, 70.0],
                "HH_con": [1.0, 1.0, 1.0],
                "HH_ent": [1.0, 1.0, 1.0],
                "HH_hom": [0.8, 0.8, 0.8],
                "sar_valid": [1.0, 1.0, 1.0],
            }
        )
        result = derive_relative_wetness(frame)
        self.assertEqual(result["wet_valid"].tolist(), [1.0, 1.0, 1.0])
        self.assertAlmostEqual(float(result.loc[0, "HH_wet"]), 0.0)
        self.assertAlmostEqual(float(result.loc[1, "HH_wet"]), 0.5)
        self.assertAlmostEqual(float(result.loc[2, "HH_wet"]), 1.0)

    def test_relative_wetness_does_not_filter_by_optical_or_texture(self) -> None:
        frame = pd.DataFrame(
            {
                "parcel_id": ["1", "1", "1"],
                "month": [4, 5, 6],
                # 这些值在旧版会因高植被和复杂纹理全部被排除。
                "NDV_md": [0.80, 0.80, 0.80],
                "SAV_md": [0.70, 0.70, 0.70],
                "NDW_95": [0.50, 0.50, 0.50],
                "HH_md": [30.0, 50.0, 70.0],
                "HH_con": [999.0, 999.0, 999.0],
                "HH_ent": [999.0, 999.0, 999.0],
                "HH_hom": [0.0, 0.0, 0.0],
                "sar_valid": [0.1, 0.1, 0.1],
            }
        )
        result = derive_relative_wetness(frame)
        self.assertEqual(result["wet_valid"].tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(result["HH_wet"].notna().tolist(), [True, True, True])

    def test_sar_quality_score_does_not_downweight_valid_hh(self) -> None:
        frame = pd.DataFrame(
            {
                "cov_ratio": [1.0],
                "idx_valid": [1.0],
                "mix_ratio": [0.0],
                "rad_score": [1.0],
                "cld_ratio": [0.0],
                "tex_valid": [1.0],
                "sar_cov": [1.0],
                "sar_valid": [1.0],
                # 即使诊断分为0，只要HH值存在，就不做业务降权。
                "sar_q": [0.0],
                "wet_valid": [1.0],
                "src_n": [1],
                "HH_md": [50.0],
                "HH_wet": [0.5],
            }
        )
        result = apply_multisource_quality(frame)
        self.assertAlmostEqual(float(result.loc[0, "q_score"]), 1.0)

    def test_all_long_and_monthly_wide_fields_fit_dbf_limit(self) -> None:
        validate_schema([4, 10])
        long_fields = ["parcel_id", "month", *QUALITY_FIELDS, *FEATURE_ORDER]
        self.assertFalse([field for field in long_fields if len(field) > 10])
        wide_fields = [
            monthly_field_name(field, month)
            for month in [4, 10]
            for field in [*QUALITY_FIELDS, *FEATURE_ORDER]
        ]
        self.assertFalse([field for field in wide_fields if len(field) > 10])
        self.assertEqual(len(wide_fields), len(set(wide_fields)))

    def test_synthetic_monthly_csvs_build_47_dimension_outputs(self) -> None:
        """只用几行临时 CSV 验证真实汇总接口，不接触项目中的大影像。"""
        months = [4, 5, 6]
        parcel_ids = ["1", "2"]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for month_index, month in enumerate(months):
                optical = pd.DataFrame({"parcel_id": parcel_ids})
                for field in OPTICAL_QUALITY_FIELDS:
                    optical[field] = 0 if field == "qa_flag" else 1.0
                for field in OPTICAL_FEATURES:
                    optical[field] = 0.05
                optical["NDW_95"] = -0.10
                optical.to_csv(
                    folder / f"Optical_Features_out_{month}.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

                texture = pd.DataFrame({"parcel_id": parcel_ids})
                texture[TEXTURE_QUALITY_FIELDS[0]] = 64
                texture[TEXTURE_QUALITY_FIELDS[1]] = 1.0
                texture["GLCcon"] = 1.0
                texture["GLCcor"] = 0.5
                texture["LBPvar"] = 0.2
                texture.to_csv(
                    folder / f"Texture_Features_out_{month}.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

                sar = pd.DataFrame({"parcel_id": parcel_ids})
                for field in SAR_SOURCE_QUALITY_FIELDS:
                    if field == "sar_n":
                        sar[field] = 64
                    elif field == "sar_flag":
                        sar[field] = 0
                    else:
                        sar[field] = 1.0
                for field in SAR_DIRECT_FEATURES:
                    sar[field] = 1.0
                sar["HH_md"] = [30.0 + 20.0 * month_index, 80.0]
                sar["HH_mn"] = sar["HH_md"]
                sar["HH_95"] = sar["HH_md"] + 5.0
                sar["HH_hom"] = 0.8
                sar.to_csv(
                    folder / f"SAR_Features_out_{month}.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

            long_path = build_long_csv(
                input_dir=folder,
                output_csv=folder / "long.csv",
                months=months,
            )
            outputs = build_mutation_tensor(
                input_dir=folder,
                output_dir=folder,
                months=months,
            )

            long_df = pd.read_csv(long_path, encoding="utf-8-sig")
            wide_df = pd.read_csv(outputs["wide_csv"], encoding="utf-8-sig")
            tensor = np.load(outputs["tensor_npy"])
            self.assertEqual(tensor.shape, (2, 3, 47))
            self.assertEqual(len(FEATURE_ORDER), 47)
            self.assertTrue({"HH_wet", "wet_valid"}.issubset(long_df.columns))
            self.assertFalse([column for column in long_df.columns if len(column) > 10])
            self.assertFalse([column for column in wide_df.columns if len(column) > 10])
            self.assertEqual(len(wide_df.columns), len(set(wide_df.columns)))

    def test_training_bridge_uses_version_table_as_only_feature_source(self) -> None:
        module = self._load_training_module()
        with tempfile.TemporaryDirectory() as temporary:
            feature_path = Path(temporary) / "features.csv"
            version_row = {"parcel_id": "1", "month": 4}
            version_row.update({field: 1.0 for field in FEATURE_ORDER})
            version_row["HH_md"] = 12.0
            version_row["HH_con"] = np.nan
            pd.DataFrame([version_row]).to_csv(
                feature_path, index=False, encoding="utf-8-sig"
            )

            module.CONFIG.feature_long_csv = feature_path
            module.FEATURE_SET = "fusion"
            source = pd.DataFrame(
                [{"parcel_id": 1, "month": 4, "label": 3, "conf": 0.99,
                  "HH_md": 999.0, "HH_con": 999.0}]
            )
            result = module.attach_multisource_features(source)
            self.assertEqual(float(result.loc[0, "HH_md"]), 12.0)
            self.assertTrue(pd.isna(result.loc[0, "HH_con"]))

    def test_training_bridge_rejects_mismatched_parcel_month_grid(self) -> None:
        module = self._load_training_module()
        with tempfile.TemporaryDirectory() as temporary:
            feature_path = Path(temporary) / "features.csv"
            version_row = {"parcel_id": "2", "month": 4}
            version_row.update({field: 1.0 for field in FEATURE_ORDER})
            pd.DataFrame([version_row]).to_csv(
                feature_path, index=False, encoding="utf-8-sig"
            )
            module.CONFIG.feature_long_csv = feature_path
            module.FEATURE_SET = "fusion"
            source = pd.DataFrame(
                [{"parcel_id": "1", "month": 4, "label": 3, "conf": 0.99}]
            )
            with self.assertRaisesRegex(ValueError, "无法与阈值分割结果对应"):
                module.attach_multisource_features(source)


if __name__ == "__main__":
    unittest.main()
