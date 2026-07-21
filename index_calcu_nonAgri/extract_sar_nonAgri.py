"""提取月度 HH 灰度代理特征，不把 8 位像元值解释为 dB/Sigma0。

当前 SAR 成果缺少物理定标元数据。项目在用户确认 4—10 月采用同一灰度映射
的前提下，使用固定 0—255→GLCM 灰度级量化，提取地块强度、结构和纹理。
相对湿润度 ``HH_wet`` 由汇总阶段使用同一地块全部有效月份的 ``HH_md`` 计算，
不再使用 NDVI、SAVI、NDWI 或 SAR 纹理条件筛选月份。
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from rasterio.windows import Window, from_bounds


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from project_config import CONFIG  # noqa: E402
from feature_schema import (  # noqa: E402
    CALC_VERSION,
    SAR_DIRECT_FEATURES,
    SAR_SOURCE_QUALITY_FIELDS,
    validate_schema,
)
from index_run_context import file_identity, sar_month_files  # noqa: E402


CONFIG.ensure_runtime_dirs()
FULL_MONTHS = [int(month) for month in CONFIG.get("processing", "full_months")]
MAX_WORKERS = int(CONFIG.get("processing", "max_workers"))
SAR_CONFIG_KEYS = [
    "mode",
    "mapping_assumption",
    "input_nodata",
    "levels",
    "distances",
    "min_stats_pixels",
    "min_texture_pixels",
    "min_coverage",
    "saturation_value",
    "max_saturation",
    "max_zero_ratio",
    "crop_buffer_pixels",
]
SAR_CONFIG = {key: CONFIG.get("sar", key) for key in SAR_CONFIG_KEYS}
# 单独记录提取器补丁版本，允许在不重算耗时光学结果的前提下，识别并重算
# 由旧版 SAR 提取器生成的错误月度 CSV。
SAR_EXTRACT_VERSION = "1.0.1"
SAR_FUSION_CONFIG_KEYS = [
    "wet_ndvi_max",
    "wet_savi_max",
    "wet_ndwi_max",
    "wet_texture_quantile",
    "wet_min_months",
    "wet_min_span",
    "wet_direction",
]

SAR_LEVELS = int(np.clip(SAR_CONFIG["levels"], 8, 256))
SAR_DISTANCES = [int(value) for value in SAR_CONFIG["distances"] if int(value) > 0]
MIN_STATS_PIXELS = max(3, int(SAR_CONFIG["min_stats_pixels"]))
MIN_TEXTURE_PIXELS = max(9, int(SAR_CONFIG["min_texture_pixels"]))
MIN_COVERAGE = float(np.clip(SAR_CONFIG["min_coverage"], 0.0, 1.0))
SAR_NODATA = SAR_CONFIG["input_nodata"]
SATURATION_VALUE = int(np.clip(SAR_CONFIG["saturation_value"], 0, 255))
MAX_SATURATION = max(float(SAR_CONFIG["max_saturation"]), 1e-6)
MAX_ZERO_RATIO = max(float(SAR_CONFIG["max_zero_ratio"]), 1e-6)
CROP_BUFFER_PIXELS = max(0, int(SAR_CONFIG["crop_buffer_pixels"]))

validate_schema(FULL_MONTHS)


def get_sar_processing_config() -> dict[str, Any]:
    """返回所有会改变月度 SAR 或多月湿润度结果的参数，供版本清单核对。"""
    return {
        "direct": {key: CONFIG.get("sar", key) for key in SAR_CONFIG_KEYS},
        "fusion": {key: CONFIG.get("sar", key) for key in SAR_FUSION_CONFIG_KEYS},
    }


def _paired_slices(shape: tuple[int, int], row_offset: int, col_offset: int):
    """返回不越界的像元对切片；GLCM 不允许跨越地块边界。"""
    height, width = shape
    row_a = slice(max(0, -row_offset), min(height, height - row_offset))
    row_b = slice(max(0, row_offset), min(height, height + row_offset))
    col_a = slice(max(0, -col_offset), min(width, width - col_offset))
    col_b = slice(max(0, col_offset), min(width, width + col_offset))
    return (row_a, col_a), (row_b, col_b)


def _masked_glcm_features(img_quantized: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    """计算四方向掩膜 GLCM，地块外和无效像元不参与任何像元对。"""
    values = {"HH_con": [], "HH_ent": [], "HH_hom": [], "HH_cor": []}
    level_values = np.arange(SAR_LEVELS, dtype=np.float64)
    ii, jj = np.meshgrid(level_values, level_values, indexing="ij")

    for distance in SAR_DISTANCES:
        for row_offset, col_offset in [
            (0, distance),
            (distance, distance),
            (distance, 0),
            (distance, -distance),
        ]:
            slice_a, slice_b = _paired_slices(img_quantized.shape, row_offset, col_offset)
            valid_pairs = valid_mask[slice_a] & valid_mask[slice_b]
            if not np.any(valid_pairs):
                continue

            first = img_quantized[slice_a][valid_pairs].astype(np.int64)
            second = img_quantized[slice_b][valid_pairs].astype(np.int64)
            counts = np.bincount(
                first * SAR_LEVELS + second,
                minlength=SAR_LEVELS * SAR_LEVELS,
            ).reshape(SAR_LEVELS, SAR_LEVELS)
            matrix = counts.astype(np.float64) + counts.T.astype(np.float64)
            total = float(matrix.sum())
            if total <= 0:
                continue
            probability = matrix / total

            values["HH_con"].append(float(np.sum(probability * (ii - jj) ** 2)))
            nonzero = probability > 0
            values["HH_ent"].append(
                float(-np.sum(probability[nonzero] * np.log2(probability[nonzero])))
            )
            values["HH_hom"].append(
                float(np.sum(probability / (1.0 + (ii - jj) ** 2)))
            )

            mean_i = float(np.sum(probability * ii))
            mean_j = float(np.sum(probability * jj))
            std_i = float(np.sqrt(np.sum(probability * (ii - mean_i) ** 2)))
            std_j = float(np.sqrt(np.sum(probability * (jj - mean_j) ** 2)))
            if std_i <= 1e-12 or std_j <= 1e-12:
                values["HH_cor"].append(1.0)
            else:
                correlation = np.sum(
                    probability * (ii - mean_i) * (jj - mean_j)
                ) / (std_i * std_j)
                values["HH_cor"].append(float(correlation))

    return {
        field: float(np.mean(items)) if items else np.nan
        for field, items in values.items()
    }


def calculate_sar_features(
    img_2d: np.ndarray,
    valid_mask: np.ndarray,
    expected_pixels: int,
) -> dict[str, float | int]:
    """计算一个地块的 HH 灰度特征及质量字段，供真实流程和合成测试共用。"""
    data = np.asarray(img_2d, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(data)
    if SAR_NODATA is not None:
        valid &= ~np.isclose(data, float(SAR_NODATA))

    valid_count = int(valid.sum())
    expected = max(0, int(expected_pixels))
    coverage = float(np.clip(valid_count / expected, 0.0, 1.0)) if expected else 0.0
    result: dict[str, float | int] = {
        "sar_n": valid_count,
        "sar_cov": coverage,
        "sar_valid": 0.0,
        "sar_sat": np.nan,
        "sar_zero": np.nan,
        "sar_flag": 0,
        "sar_q": 0.0,
        **{field: np.nan for field in SAR_DIRECT_FEATURES},
    }

    flag = 0
    if coverage < MIN_COVERAGE:
        flag |= 1
    if valid_count < MIN_STATS_PIXELS:
        flag |= 2
        result["sar_flag"] = flag
        return result

    pixels = data[valid]
    mean_value = float(np.mean(pixels))
    std_value = float(np.std(pixels))
    result.update(
        {
            "HH_mn": mean_value,
            "HH_md": float(np.median(pixels)),
            "HH_cv": float(std_value / abs(mean_value)) if abs(mean_value) > 1e-12 else np.nan,
            "HH_95": float(np.percentile(pixels, 95)),
            "sar_sat": float(np.mean(pixels >= SATURATION_VALUE)),
            "sar_zero": float(np.mean(pixels == 0)),
        }
    )

    if valid_count >= MIN_TEXTURE_PIXELS:
        # 固定映射保证同一灰度在所有地块和月份进入同一 GLCM 灰度级。
        clipped = np.clip(np.nan_to_num(data, nan=0.0), 0.0, 255.0)
        quantized = np.floor(clipped * SAR_LEVELS / 256.0).astype(np.uint16)
        quantized = np.clip(quantized, 0, SAR_LEVELS - 1)
        result.update(_masked_glcm_features(quantized, valid))
    else:
        flag |= 2

    if float(result["sar_sat"]) > MAX_SATURATION:
        flag |= 4
    if float(result["sar_zero"]) > MAX_ZERO_RATIO:
        flag |= 32

    finite_count = sum(np.isfinite(float(result[field])) for field in SAR_DIRECT_FEATURES)
    valid_fraction = float(finite_count / len(SAR_DIRECT_FEATURES))
    sat_penalty = 1.0 - 0.5 * min(float(result["sar_sat"]) / MAX_SATURATION, 1.0)
    zero_penalty = 1.0 - 0.5 * min(float(result["sar_zero"]) / MAX_ZERO_RATIO, 1.0)
    result["sar_valid"] = valid_fraction
    result["sar_flag"] = flag
    result["sar_q"] = float(
        np.clip(coverage * valid_fraction * sat_penalty * zero_penalty, 0.0, 1.0)
    )
    return result


def _empty_result(parcel_id: Any, flag: int) -> dict[str, Any]:
    return {
        "parcel_id": parcel_id,
        "sar_n": 0,
        "sar_cov": 0.0,
        "sar_valid": 0.0,
        "sar_sat": np.nan,
        "sar_zero": np.nan,
        "sar_flag": int(flag),
        "sar_q": 0.0,
        **{field: np.nan for field in SAR_DIRECT_FEATURES},
    }


def _masked_raster_to_float(raster: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """先把 uint8 掩膜数组转为浮点，再用 NaN 表示地块外像元。

    ``MaskedArray.filled(np.nan)`` 会先尝试把 NaN 转回原始 uint8，从而抛出
    TypeError。必须先转为浮点；这是旧版所有 SAR 地块都变成 ``sar_flag=8``
    的直接原因。
    """
    if np.ma.isMaskedArray(raster):
        masked = np.ma.asarray(raster).astype(np.float64)
        data = masked.filled(np.nan)
        valid = ~np.ma.getmaskarray(masked) & np.isfinite(data)
        return data, valid
    data = np.asarray(raster, dtype=np.float64)
    return data, np.isfinite(data)


def _extract_sar_chunk(args) -> tuple[pd.DataFrame, dict[str, int]]:
    gdf_chunk, tif_path = args
    rows: list[dict[str, Any]] = []
    error_counts: Counter[str] = Counter()
    with rasterio.Env(
        NUM_THREADS="all_cpus",
        GDAL_CACHEMAX=512,
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_DEBUG="OFF",
    ):
        with rasterio.open(tif_path) as src:
            pixel_area = abs(float(src.transform.a * src.transform.e))
            for _, row in gdf_chunk.iterrows():
                geom, parcel_id = row.geometry, row.parcel_id
                if geom is None or geom.is_empty or not geom.is_valid:
                    rows.append(_empty_result(parcel_id, 8))
                    continue
                try:
                    raster, _ = mask(src, [geom], crop=True, filled=False, indexes=1)
                    img_data, valid_mask = _masked_raster_to_float(raster)
                    expected_pixels = max(1, int(round(float(geom.area) / pixel_area)))
                    features = calculate_sar_features(img_data, valid_mask, expected_pixels)
                    rows.append({"parcel_id": parcel_id, **features})
                except Exception as exc:
                    # 保留聚合后的异常类型，避免子进程把真正原因完全吞掉。
                    message = f"{type(exc).__name__}: {exc}"[:240]
                    error_counts[message] += 1
                    rows.append(_empty_result(parcel_id, 8))
    frame = pd.DataFrame(
        rows, columns=["parcel_id", *SAR_SOURCE_QUALITY_FIELDS, *SAR_DIRECT_FEATURES]
    )
    return frame, dict(error_counts)


def _crop_window(src: rasterio.DatasetReader, bounds: tuple[float, float, float, float]) -> Window:
    raw = from_bounds(*bounds, transform=src.transform)
    col_start = max(0, math.floor(raw.col_off) - CROP_BUFFER_PIXELS)
    row_start = max(0, math.floor(raw.row_off) - CROP_BUFFER_PIXELS)
    col_stop = min(src.width, math.ceil(raw.col_off + raw.width) + CROP_BUFFER_PIXELS)
    row_stop = min(src.height, math.ceil(raw.row_off + raw.height) + CROP_BUFFER_PIXELS)
    if col_stop <= col_start or row_stop <= row_start:
        raise ValueError("SAR 与地块 SHP 没有空间交集。")
    return Window(col_start, row_start, col_stop - col_start, row_stop - row_start)


def _clip_is_current(path: Path, expected_meta: dict[str, Any]) -> bool:
    meta_path = path.with_suffix(".meta.json")
    if not path.exists() or path.stat().st_size == 0 or not meta_path.exists():
        return False
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return all(metadata.get(key) == value for key, value in expected_meta.items())


def _sar_raster_header(source_path: Path) -> dict[str, Any]:
    """只读取 TIFF 头并校验正式提取所依赖的基本条件，不扫描整幅像元。"""
    with rasterio.open(source_path) as src:
        if src.count != 1:
            raise ValueError(f"SAR 必须为单波段 HH，当前波段数={src.count}：{source_path}")
        if src.dtypes[0].lower() != "uint8":
            raise ValueError(
                f"当前 byte_gray_proxy 流程只接受 uint8 灰度，当前={src.dtypes[0]}："
                f"{source_path}。请先重新审计，不能自动截断到0—255。"
            )
        if src.crs is None:
            raise ValueError(f"SAR 缺少坐标系，不能与地块可靠叠加：{source_path}")
        if src.width <= 0 or src.height <= 0 or abs(float(src.transform.a * src.transform.e)) <= 0:
            raise ValueError(f"SAR 网格尺寸或仿射变换无效：{source_path}")
        return {
            "width": int(src.width),
            "height": int(src.height),
            "count": int(src.count),
            "dtype": str(src.dtypes[0]),
            "crs": src.crs.to_string(),
            "transform": [float(value) for value in src.transform[:6]],
            "nodata": None if src.nodata is None else float(src.nodata),
        }


def create_sar_clip(
    source_path: Path,
    gdf: gpd.GeoDataFrame,
    output_path: Path,
    source_metadata: dict[str, Any],
) -> Path:
    """按 SHP 外接矩形流式裁剪 SAR，保持原始网格和灰度，不做重采样。"""
    expected_meta = {
        **source_metadata,
        "calc_version": CALC_VERSION,
        "source_identity": file_identity(source_path),
        "buffer_pixels": CROP_BUFFER_PIXELS,
        "resampling": "none",
    }
    if _clip_is_current(output_path, expected_meta):
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp.tif")
    with rasterio.open(source_path) as src:
        aligned = gdf.to_crs(src.crs) if gdf.crs != src.crs else gdf
        window = _crop_window(src, tuple(float(value) for value in aligned.total_bounds))
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            width=int(window.width),
            height=int(window.height),
            transform=src.window_transform(window),
            count=1,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            compress="deflate",
            predictor=1,
            BIGTIFF="IF_SAFER",
        )
        with rasterio.open(temporary, "w", **profile) as dst:
            for _, out_window in dst.block_windows(1):
                source_window = Window(
                    window.col_off + out_window.col_off,
                    window.row_off + out_window.row_off,
                    out_window.width,
                    out_window.height,
                )
                dst.write(src.read(1, window=source_window), 1, window=out_window)
    temporary.replace(output_path)
    output_path.with_suffix(".meta.json").write_text(
        json.dumps(expected_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output_path


def _output_is_current(path: Path, source_metadata: dict[str, Any]) -> bool:
    metadata_path = path.with_suffix(".meta.json")
    if not path.exists() or path.stat().st_size == 0 or not metadata_path.exists():
        return False
    try:
        columns = pd.read_csv(path, nrows=0).columns.tolist()
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    expected_columns = ["parcel_id", *SAR_SOURCE_QUALITY_FIELDS, *SAR_DIRECT_FEATURES]
    expected_parameters = {
        **source_metadata,
        "calc_version": CALC_VERSION,
        "sar_extract_version": SAR_EXTRACT_VERSION,
        "sar_mode": SAR_CONFIG["mode"],
        "mapping_assumption": SAR_CONFIG["mapping_assumption"],
        "sar_parameters": get_sar_processing_config()["direct"],
    }
    if metadata.get("status") == "complete" and int(metadata.get("valid_feature_rows", 0)) <= 0:
        return False
    return columns == expected_columns and all(
        metadata.get(key) == value for key, value in expected_parameters.items()
    )


def _write_month_csv(
    frame: pd.DataFrame,
    output_csv: Path,
    source_metadata: dict[str, Any],
    status: str,
    diagnostics: dict[str, Any] | None = None,
) -> None:
    columns = ["parcel_id", *SAR_SOURCE_QUALITY_FIELDS, *SAR_DIRECT_FEATURES]
    too_long = [field for field in columns if len(field) > 10]
    if too_long:
        raise ValueError(f"SAR CSV 字段超过 10 字符：{too_long}")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.reindex(columns=columns).to_csv(output_csv, index=False, encoding="utf-8-sig")
    metadata = {
        **source_metadata,
        "calc_version": CALC_VERSION,
        "sar_extract_version": SAR_EXTRACT_VERSION,
        "status": status,
        "sar_mode": SAR_CONFIG["mode"],
        "mapping_assumption": SAR_CONFIG["mapping_assumption"],
        "physical_unit": None,
        "calibrated_backscatter": False,
        "levels": SAR_LEVELS,
        "distances": SAR_DISTANCES,
        "min_stats_pixels": MIN_STATS_PIXELS,
        "min_texture_pixels": MIN_TEXTURE_PIXELS,
        "sar_parameters": get_sar_processing_config()["direct"],
        "quality_fields": SAR_SOURCE_QUALITY_FIELDS,
        "features": SAR_DIRECT_FEATURES,
        "row_count": int(len(frame)),
        "valid_feature_rows": int(frame[SAR_DIRECT_FEATURES].notna().any(axis=1).sum()),
    }
    if diagnostics:
        metadata["diagnostics"] = diagnostics
    output_csv.with_suffix(".meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def extract_monthly_sar(
    shp_path: str | Path | None = None,
    sar_root: str | Path | None = None,
    out_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    months: list[int] | None = None,
    source_metadata_factory=None,
) -> list[Path]:
    """为指定月份生成 SAR_Features_out_月份.csv；缺月保留 NaN 和 sar_flag=16。"""
    shp = Path(shp_path or CONFIG.parcel_shp)
    root = Path(sar_root or CONFIG.sar_raw_dir)
    destination = Path(out_dir or CONFIG.feature_calc_dir)
    cache = Path(cache_dir or destination / "sar_cache")
    run_months = [int(month) for month in (months or FULL_MONTHS)]

    if not shp.is_file():
        raise FileNotFoundError(f"地块 SHP 不存在：{shp}")
    gdf = gpd.read_file(shp)
    if gdf.crs is None:
        raise ValueError(f"地块 SHP 缺少坐标系：{shp}")
    if "parcel_id" not in gdf.columns:
        raise ValueError(f"地块矢量缺少 parcel_id 字段：{shp}")
    if int(gdf["parcel_id"].duplicated().sum()):
        raise ValueError("地块矢量存在重复 parcel_id，请先修正编号。")

    outputs: list[Path] = []
    for month in run_months:
        source_files = sar_month_files(root, month)
        output_csv = destination / f"SAR_Features_out_{month}.csv"
        base_metadata = (
            source_metadata_factory(month, source_files[0] if len(source_files) == 1 else None)
            if source_metadata_factory is not None
            else {"month": month}
        )
        if len(source_files) > 1:
            raise ValueError(f"{month} 月发现多个 SAR TIFF，无法确定输入：{source_files}")
        if not source_files:
            missing = pd.DataFrame([_empty_result(pid, 16) for pid in gdf["parcel_id"]])
            _write_month_csv(missing, output_csv, base_metadata, "missing_source")
            outputs.append(output_csv)
            print(f"[SAR缺月] {month} 月没有 TIFF，已保留 {len(missing)} 行 NaN 和 sar_flag=16。")
            continue
        base_metadata["raster_header"] = _sar_raster_header(source_files[0])
        if _output_is_current(output_csv, base_metadata):
            outputs.append(output_csv)
            print(f"[SAR跳过] {month} 月特征和来源元数据均未变化。")
            continue

        source_path = source_files[0]
        clip_path = cache / f"SAR_Clip_out_{month}.tif"
        clip_path = create_sar_clip(source_path, gdf, clip_path, base_metadata)
        with rasterio.open(clip_path) as src:
            aligned = gdf.to_crs(src.crs) if gdf.crs != src.crs else gdf

        chunks = np.array_split(aligned, max(1, MAX_WORKERS * 4))
        tasks = [(chunk, str(clip_path)) for chunk in chunks]
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            chunk_results = list(executor.map(_extract_sar_chunk, tasks))
        parts = [result[0] for result in chunk_results]
        error_counts: Counter[str] = Counter()
        for _, chunk_errors in chunk_results:
            error_counts.update(chunk_errors)
        frame = pd.concat(parts, ignore_index=True)
        valid_feature_rows = int(frame[SAR_DIRECT_FEATURES].notna().any(axis=1).sum())
        exception_rows = int(sum(error_counts.values()))
        diagnostics = {
            "exception_rows": exception_rows,
            "exception_examples": dict(error_counts.most_common(5)),
        }
        if valid_feature_rows == 0:
            raise RuntimeError(
                f"{month} 月 SAR 未生成任何有效特征，已停止写出，不能标记为完成。"
                f"子进程异常摘要：{diagnostics['exception_examples']}"
            )
        if exception_rows:
            print(
                f"[SAR质量提示] {month} 月有 {exception_rows} 个地块处理异常，"
                f"已写 sar_flag=8；示例：{diagnostics['exception_examples']}"
            )
        _write_month_csv(
            frame, output_csv, base_metadata, "complete", diagnostics=diagnostics
        )
        outputs.append(output_csv)
        print(
            f"[SAR完成] {month} 月：{len(frame)} 个地块，"
            f"{valid_feature_rows} 行至少有一个有效HH特征 -> {output_csv}"
        )
    return outputs


if __name__ == "__main__":
    extract_monthly_sar()
