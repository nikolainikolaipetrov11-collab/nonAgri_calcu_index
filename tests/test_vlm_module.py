"""VLM辅助模块的轻量测试；不下载模型，也不读取真实遥感大影像。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from VLM.build_shadow import build_shadow_frame  # noqa: E402
from VLM.earthdial_backend import _quantized_dispatch_compat, build_prompt  # noqa: E402
from VLM.export_pixels import (  # noqa: E402
    _fixed_stretch,
    apply_target_focus,
    build_temporal_sheet,
    export_vlm_inputs,
)
from VLM.schema import (  # noqa: E402
    INPUT_FIELDS,
    PREDICTION_FIELDS,
    SHADOW_FIELDS,
    parse_label_response,
    validate_short_fields,
)


class VlmModuleTests(unittest.TestCase):
    def test_quantized_dispatch_forces_accelerate_hooks(self) -> None:
        """量化模型必须使用设备钩子，不能被Accelerate再次调用model.to。"""
        from transformers import modeling_utils

        original_dispatch = modeling_utils.dispatch_model
        calls = []

        def fake_dispatch(model, device_map, force_hooks=False):
            calls.append(bool(force_hooks))
            return model

        modeling_utils.dispatch_model = fake_dispatch
        try:
            with _quantized_dispatch_compat(True):
                model = SimpleNamespace(is_quantized=True)
                modeling_utils.dispatch_model(model, device_map={"": 0})
        finally:
            modeling_utils.dispatch_model = original_dispatch

        self.assertEqual(calls, [True])

    def test_all_vlm_business_fields_fit_dbf_limit(self) -> None:
        for fields in [INPUT_FIELDS, PREDICTION_FIELDS, SHADOW_FIELDS]:
            validate_short_fields(fields)
            self.assertFalse([field for field in fields if len(field) > 10])
            self.assertEqual(len(fields), len({field.lower() for field in fields}))

    def test_model_response_parser_is_strict(self) -> None:
        self.assertEqual(parse_label_response('{"label": 1}'), 1)
        self.assertEqual(parse_label_response('```json\n{"label":"2"}\n```'), 2)
        with self.assertRaises(ValueError):
            parse_label_response("This looks like building.")
        with self.assertRaises(ValueError):
            parse_label_response('{"label": 4}')
        with self.assertRaises(ValueError):
            parse_label_response('{"confidence": 0.99}')

    def test_fixed_stretch_does_not_depend_on_local_distribution(self) -> None:
        first = _fixed_stretch(np.array([[0.02, 0.21, 0.40]]), 0.02, 0.40)
        second = _fixed_stretch(np.array([[0.21]]), 0.02, 0.40)
        self.assertEqual(int(first[0, 1]), int(second[0, 0]))
        self.assertEqual(int(first[0, 0]), 0)
        self.assertEqual(int(first[0, 2]), 255)

    def test_target_focus_keeps_context_and_marks_boundary(self) -> None:
        image = np.full((5, 5, 3), 100, dtype=np.uint8)
        mask = np.zeros((5, 5), dtype=bool)
        mask[1:4, 1:4] = True
        result = apply_target_focus(image, mask, 0.5)
        self.assertEqual(result[0, 0].tolist(), [50, 50, 50])
        self.assertEqual(result[1, 1].tolist(), [255, 220, 0])
        self.assertEqual(result[2, 2].tolist(), [100, 100, 100])

    def test_temporal_sheet_marks_requested_month(self) -> None:
        months = [4, 5, 6, 7, 8, 9, 10]
        images = {month: Image.new("RGB", (32, 32), (month, month, month)) for month in months}
        sheet = build_temporal_sheet(images, months, target_month=7, tile_size=64, title="RGB")
        self.assertEqual(sheet.size, (128, 64))
        # M7位于第一行第四格，其左上边框应为红色。
        self.assertEqual(sheet.getpixel((96, 0)), (255, 40, 40))

    def test_prompt_requires_target_month_only(self) -> None:
        prompt = build_prompt(9, sar_complete=False)
        self.assertIn("target month M9", prompt)
        self.assertIn("missing-HH", prompt)
        self.assertIn('{"label": 0}', prompt)
        self.assertEqual(prompt.count("<image>"), 3)

    def test_shadow_conflict_only_changes_derived_check_flag(self) -> None:
        rf = pd.DataFrame(
            [
                {
                    "parcel_id": "1",
                    "month": 7,
                    "src_lbl": 0,
                    "pred_lbl": 0,
                    "mdl_conf": 0.60,
                    "p0_veg": 0.60,
                    "p1_bld": 0.20,
                    "p2_wat": 0.05,
                    "p3_soil": 0.15,
                    "need_chk": False,
                    "chk_rsn": "ok",
                },
                {
                    "parcel_id": "2",
                    "month": 8,
                    "src_lbl": 3,
                    "pred_lbl": 1,
                    "mdl_conf": 0.70,
                    "p0_veg": 0.10,
                    "p1_bld": 0.70,
                    "p2_wat": 0.05,
                    "p3_soil": 0.15,
                    "need_chk": True,
                    "chk_rsn": "conflict",
                },
            ]
        )
        vlm = pd.DataFrame(
            [
                {
                    "parcel_id": "1",
                    "month": 7,
                    "vlm_lbl": 1,
                    "vlm_p0": np.nan,
                    "vlm_p1": np.nan,
                    "vlm_p2": np.nan,
                    "vlm_p3": np.nan,
                    "vlm_ok": 1,
                    "vlm_ver": "ed4b_ms",
                    "raw_txt": '{"label":1}',
                    "err_msg": "",
                },
                {
                    "parcel_id": "2",
                    "month": 8,
                    "vlm_lbl": 1,
                    "vlm_p0": np.nan,
                    "vlm_p1": np.nan,
                    "vlm_p2": np.nan,
                    "vlm_p3": np.nan,
                    "vlm_ok": 1,
                    "vlm_ver": "ed4b_ms",
                    "raw_txt": '{"label":1}',
                    "err_msg": "",
                },
            ]
        )
        result = build_shadow_frame(rf, vlm)
        first = result.loc[result["parcel_id"] == "1"].iloc[0]
        second = result.loc[result["parcel_id"] == "2"].iloc[0]
        self.assertEqual(int(first["vlm_agr"]), 0)
        self.assertEqual(int(first["need_chk"]), 1)
        self.assertIn("vlm_dis", first["chk_rsn"])
        self.assertEqual(int(second["vlm_agr"]), 1)
        self.assertEqual(int(second["need_chk"]), 1)

    def test_synthetic_rasters_export_real_rgb_and_hh_panels(self) -> None:
        """验证SRC_ID确实回到原始四波段，而不是从指数反算RGB。"""
        import geopandas as gpd
        import rasterio
        from rasterio.transform import from_origin
        from shapely.geometry import box

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            feature_run = root / "index_run"
            mosaic_dir = feature_run / "mosaics"
            raw_month = root / "raw" / "4"
            sar_month = root / "sar" / "4"
            output_dir = root / "vlm_run"
            for folder in [mosaic_dir, raw_month, sar_month, output_dir]:
                folder.mkdir(parents=True, exist_ok=True)

            transform = from_origin(0, 20, 1, 1)
            raw_path = raw_month / "scene.dat"
            raw_profile = {
                "driver": "GTiff",
                "height": 20,
                "width": 20,
                "count": 4,
                "dtype": "float32",
                "crs": "EPSG:3857",
                "transform": transform,
            }
            with rasterio.open(raw_path, "w", **raw_profile) as dst:
                for band, value in enumerate([1000, 2000, 3000, 4000], start=1):
                    dst.write(np.full((20, 20), value, dtype=np.float32), band)

            mosaic_path = mosaic_dir / "Optical_Mosaic_out_4.tif"
            mosaic_profile = {**raw_profile, "count": 10, "nodata": np.nan}
            with rasterio.open(mosaic_path, "w", **mosaic_profile) as dst:
                dst.write(np.zeros((10, 20, 20), dtype=np.float32))
                dst.write(np.ones((20, 20), dtype=np.float32), 9)
                dst.write(np.ones((20, 20), dtype=np.float32), 10)
                descriptions = [
                    "NDVI", "EVI", "GCVI", "SAVI", "ISI_PISI",
                    "UBI", "NDWI", "NIR_REF", "SRC_ID", "PX_QUAL",
                ]
                for index, description in enumerate(descriptions, start=1):
                    dst.set_band_description(index, description)
                dst.update_tags(
                    source_manifest=json.dumps([{"id": 1, "file": raw_path.name}]),
                    reflectance_scale="10000",
                )

            sar_path = sar_month / "hh.tif"
            sar_profile = {**raw_profile, "count": 1, "dtype": "uint8"}
            with rasterio.open(sar_path, "w", **sar_profile) as dst:
                dst.write(np.full((20, 20), 80, dtype=np.uint8), 1)

            shp_path = root / "parcel.shp"
            gpd.GeoDataFrame(
                {"parcel_id": ["1"], "geometry": [box(5, 5, 15, 15)]},
                crs="EPSG:3857",
            ).to_file(shp_path)
            candidate_csv = root / "query.csv"
            pd.DataFrame([{"parcel_id": "1", "month": 4}]).to_csv(
                candidate_csv, index=False, encoding="utf-8-sig"
            )

            manifest_path = export_vlm_inputs(
                candidate_csv=candidate_csv,
                feature_run=feature_run,
                shp_path=shp_path,
                raw_root=root / "raw",
                sar_root=root / "sar",
                output_dir=output_dir,
                months=[4],
            )
            manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
            self.assertEqual(int(manifest.loc[0, "inp_ok"]), 1)
            self.assertEqual(int(manifest.loc[0, "sar_ok"]), 1)
            rgb_path = next(output_dir.glob("views/*/M4/rgb.png"))
            with Image.open(rgb_path) as rgb:
                red, green, blue = rgb.getpixel((rgb.width // 2, rgb.height // 2))
            self.assertGreater(red, green)
            self.assertGreater(green, blue)
            hh_path = next(output_dir.glob("views/*/M4/hh.png"))
            with Image.open(hh_path) as hh:
                self.assertEqual(hh.getpixel((hh.width // 2, hh.height // 2)), (80, 80, 80))


if __name__ == "__main__":
    unittest.main()
