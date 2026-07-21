"""GF-1/Planet 光学源切换的轻量测试；不读取真实工作站影像。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
import geopandas as gpd
from rasterio.transform import from_origin
from shapely.geometry import box


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "index_calcu_nonAgri"))

from index_calcu_nonAgri.optical_source import (  # noqa: E402
    band_map_text,
    inspect_optical_source,
    optical_month_files,
    parse_band_map,
)
from index_calcu_nonAgri.quality_mosaic import (  # noqa: E402
    QualityMosaicConfig,
    build_parcel_quality_mosaic,
)


class OpticalSourceTests(unittest.TestCase):
    @staticmethod
    def _write_tif(path: Path, descriptions: list[str] | None) -> None:
        profile = {
            "driver": "GTiff",
            "height": 8,
            "width": 8,
            "count": 4,
            "dtype": "uint16",
            "crs": "EPSG:4536",
            "transform": from_origin(100, 200, 3, 3),
            "nodata": 0,
        }
        with rasterio.open(path, "w", **profile) as dst:
            for index, value in enumerate([1000, 4000, 2000, 3000], start=1):
                dst.write(np.full((8, 8), value, dtype=np.uint16), index)
            if descriptions:
                for index, description in enumerate(descriptions, start=1):
                    dst.set_band_description(index, description)

    def test_parse_explicit_band_map(self) -> None:
        expected = {"blue": 1, "green": 2, "red": 3, "nir": 4}
        self.assertEqual(parse_band_map("1,2,3,4"), expected)
        self.assertEqual(
            parse_band_map("red=3,nir=4,blue=1,green=2"),
            expected,
        )
        self.assertIsNone(parse_band_map("auto"))
        with self.assertRaises(ValueError):
            parse_band_map("blue=1,green=1,red=3,nir=4")

    def test_seven_month_planet_tifs_are_discovered_and_auto_mapped(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # 故意使用非 1/2/3/4=B/G/R/NIR 顺序，验证代码读取的是语义映射，
            # 而不是把四个 Planet 波段按文件位置直接猜成固定顺序。
            descriptions = ["Red", "Near Infrared", "Blue", "Green"]
            for month in range(4, 11):
                folder = root / str(month)
                folder.mkdir()
                self._write_tif(folder / f"planet_{month}.tif", descriptions)
            # Planet 交付目录常同时带 UDM2；它是质量掩膜，不应混入反射率镶嵌。
            self._write_tif(root / "4" / "planet_4_udm2.tif", None)

            inspection = inspect_optical_source(
                raw_dir=root,
                months=list(range(4, 11)),
                requested_band_map=None,
                reflectance_scale=10000.0,
            )

            self.assertEqual(inspection.errors, [])
            self.assertEqual(
                band_map_text(inspection.band_map),
                "blue=3,green=4,red=1,nir=2",
            )
            self.assertEqual(len(inspection.records), 7)
            self.assertTrue(all(len(inspection.month_files[month]) == 1 for month in range(4, 11)))
            self.assertEqual(len(inspection.ignored_files[4]), 1)
            self.assertEqual(optical_month_files(root, 4)[0].suffix.lower(), ".tif")

    def test_auto_mapping_stops_when_metadata_has_no_band_meaning(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "4"
            folder.mkdir()
            self._write_tif(folder / "unknown.tif", None)

            inspection = inspect_optical_source(
                raw_dir=root,
                months=[4],
                requested_band_map=None,
                reflectance_scale=10000.0,
            )

            self.assertIsNone(inspection.band_map)
            self.assertTrue(any("不会猜测" in message for message in inspection.errors))

    def test_explicit_mapping_conflicting_with_metadata_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "4"
            folder.mkdir()
            self._write_tif(folder / "planet.tif", ["Red", "NIR", "Blue", "Green"])

            inspection = inspect_optical_source(
                raw_dir=root,
                months=[4],
                requested_band_map=parse_band_map("1,2,3,4"),
                reflectance_scale=10000.0,
            )

            self.assertTrue(any("元数据冲突" in message for message in inspection.errors))

    def test_quality_mosaic_reads_configured_band_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "planet.tif"
            output = root / "mosaic.tif"
            shp = root / "parcel.shp"
            # 源顺序为 R/NIR/B/G，而指数计算内部必须得到 B/G/R/NIR。
            self._write_tif(source, ["Red", "NIR", "Blue", "Green"])
            gpd.GeoDataFrame(
                {"parcel_id": ["p1"]},
                geometry=[box(100, 176, 124, 200)],
                crs="EPSG:4536",
            ).to_file(shp)
            config = QualityMosaicConfig(
                sensor_name="planet",
                blue_band=3,
                green_band=4,
                red_band=1,
                nir_band=2,
                reflectance_scale=10000.0,
                input_nodata=0.0,
                reflectance_min=-0.1,
                reflectance_max=1.5,
                chunk_size=256,
                preview_size=64,
                full_coverage=0.98,
                cloud_brightness=0.45,
                cloud_whiteness=0.25,
                cloud_nir_min=0.25,
                cloud_ndvi_max=0.35,
                radiometric_sigma=0.18,
                min_overlap_pixels=10,
            )

            build_parcel_quality_mosaic([source], shp, output, config, "test")

            with rasterio.open(output) as src:
                ndvi = src.read(1)
                self.assertTrue(np.allclose(ndvi[np.isfinite(ndvi)], 0.6, atol=1e-6))
                self.assertEqual(
                    src.tags()["band_map"],
                    "blue=3,green=4,red=1,nir=2",
                )


if __name__ == "__main__":
    unittest.main()
