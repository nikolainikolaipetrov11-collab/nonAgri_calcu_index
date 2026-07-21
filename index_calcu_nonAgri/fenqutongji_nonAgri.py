"""
    用于计算光学指数
    fenqutongji.py
"""
import os
import json
import re
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.windows import Window
from rasterio.mask import mask
import geopandas as gpd
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import logging
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_config import CONFIG
from feature_schema import (
    CALC_VERSION,
    INDEX_NAMES,
    OPTICAL_FEATURES,
    OPTICAL_QUALITY_FIELDS,
    VEGETATION_INDICES,
    short_feature_name,
    validate_schema,
)
from quality_mosaic import (
    FINAL_BAND_DESCRIPTIONS,
    QualityMosaicConfig,
    build_parcel_quality_mosaic,
    source_band_indexes,
)
from optical_source import optical_month_files

# ==========================================
# 0. 基础路径与性能配置
# ==========================================
logging.basicConfig(level=logging.INFO, format='%(message)s')


CONFIG.ensure_runtime_dirs()

PROCESS_DIR = str(CONFIG.date_process_dir)
OUT_DIR = str(CONFIG.feature_calc_dir)
SHP_PATH = str(CONFIG.parcel_shp)
RAW_DIR = str(CONFIG.date_raw_dir)


CHUNK_SIZE = CONFIG.get("processing", "chunk_size")
MAX_WORKERS = CONFIG.get("processing", "max_workers")
MOSAIC_CHUNK_SIZE = CONFIG.get("processing", "mosaic_chunk_size")
QUALITY_CHUNK_SIZE = CONFIG.get("processing", "quality_chunk_size")
FULL_MONTHS = [int(month) for month in CONFIG.get("processing", "full_months")]

REFLECTANCE_SCALE = float(CONFIG.get("indices", "reflectance_scale"))
INPUT_NODATA = CONFIG.get("indices", "input_nodata")
REFLECTANCE_MIN = float(CONFIG.get("indices", "reflectance_min"))
REFLECTANCE_MAX = float(CONFIG.get("indices", "reflectance_max"))
MIN_STATS_PIXELS = max(3, int(CONFIG.get("indices", "min_stats_pixels")))
MIN_COVERAGE = float(CONFIG.get("indices", "min_coverage"))
MIN_INDEX_VALID = float(CONFIG.get("indices", "min_index_valid"))
PRIMARY_FULL_COVERAGE = float(CONFIG.get("indices", "primary_full_coverage"))
CLOUD_BRIGHTNESS = float(CONFIG.get("indices", "cloud_brightness"))
CLOUD_WHITENESS = float(CONFIG.get("indices", "cloud_whiteness"))
CLOUD_NIR_MIN = float(CONFIG.get("indices", "cloud_nir_min"))
CLOUD_NDVI_MAX = float(CONFIG.get("indices", "cloud_ndvi_max"))
QUALITY_PREVIEW_SIZE = int(CONFIG.get("indices", "quality_preview_size"))
QUALITY_MIN_OVERLAP = int(CONFIG.get("indices", "quality_min_overlap"))
RADIOMETRIC_SIGMA = float(CONFIG.get("indices", "radiometric_sigma"))
LOW_RADIOMETRIC_SCORE = float(CONFIG.get("indices", "low_radiometric_score"))
MAX_MIX_RATIO = float(CONFIG.get("indices", "max_mix_ratio"))
MAX_CLOUD_RATIO = float(CONFIG.get("indices", "max_cloud_ratio"))

CORE_QUALITY_INDICES = {"NDVI", "EVI", "GCVI", "SAVI", "NDWI"}
LEGACY_BAND_DESCRIPTIONS = [
    "NDVI",
    "EVI",
    "GCVI",
    "SAVI",
    "ISI_PISI",
    "UBI",
    "NDWI",
    "NIR_REF",
    "SRC_VALID",
]

QUALITY_MOSAIC_CONFIG = QualityMosaicConfig(
    sensor_name=str(CONFIG.get("indices", "sensor_name")),
    blue_band=int(CONFIG.get("indices", "blue_band")),
    green_band=int(CONFIG.get("indices", "green_band")),
    red_band=int(CONFIG.get("indices", "red_band")),
    nir_band=int(CONFIG.get("indices", "nir_band")),
    reflectance_scale=REFLECTANCE_SCALE,
    input_nodata=INPUT_NODATA,
    reflectance_min=REFLECTANCE_MIN,
    reflectance_max=REFLECTANCE_MAX,
    chunk_size=max(256, int(QUALITY_CHUNK_SIZE)),
    preview_size=max(64, int(QUALITY_PREVIEW_SIZE)),
    full_coverage=float(np.clip(PRIMARY_FULL_COVERAGE, 0.0, 1.0)),
    cloud_brightness=CLOUD_BRIGHTNESS,
    cloud_whiteness=CLOUD_WHITENESS,
    cloud_nir_min=CLOUD_NIR_MIN,
    cloud_ndvi_max=CLOUD_NDVI_MAX,
    radiometric_sigma=max(RADIOMETRIC_SIGMA, 1e-3),
    min_overlap_pixels=max(10, QUALITY_MIN_OVERLAP),
)


def get_optical_processing_config(mosaic_config=None):
    """返回会改变质量镶嵌或地块统计结果的全部参数，供版本清单核对。"""
    mosaic_config = mosaic_config or QUALITY_MOSAIC_CONFIG
    return {
        "quality_mosaic": vars(mosaic_config),
        "min_stats_pixels": MIN_STATS_PIXELS,
        "min_coverage": MIN_COVERAGE,
        "min_index_valid": MIN_INDEX_VALID,
        "low_radiometric_score": LOW_RADIOMETRIC_SCORE,
        "max_mix_ratio": MAX_MIX_RATIO,
        "max_cloud_ratio": MAX_CLOUD_RATIO,
    }

validate_schema(FULL_MONTHS)


# ==========================================
# 1. 核心解算与镶嵌逻辑
# ==========================================
def _safe_ratio(numerator, denominator):
    """只在分母有效时计算比值，避免把除零结果伪装成真实 0。"""
    result = np.full_like(numerator, np.nan, dtype=np.float32)
    np.divide(numerator, denominator, out=result, where=np.abs(denominator) > 1e-8)
    return result


def _keep_range(values, lower, upper):
    """把超出物理合理范围的异常值保留为缺失，而不是强行截到边界。"""
    return np.where(np.isfinite(values) & (values >= lower) & (values <= upper), values, np.nan).astype(
        np.float32
    )


def _validate_source_scale(src):
    """用低分辨率抽样检查反射率缩放，尽早发现 1 与 10000 的量纲配置错误。"""
    if REFLECTANCE_SCALE <= 0:
        raise ValueError("NONAGRI_REFLECTANCE_SCALE 必须大于 0。")
    indexes = source_band_indexes(QUALITY_MOSAIC_CONFIG)
    if src.count < max(indexes):
        raise ValueError(
            f"光学影像只有 {src.count} 个波段，但配置需要读取波段 {max(indexes)}。"
        )

    sample_height = min(src.height, 256)
    sample_width = min(src.width, 256)
    sample = src.read(
        indexes,
        out_shape=(4, sample_height, sample_width),
        masked=True,
    ).astype(np.float32)
    sample_values = sample.filled(np.nan)
    valid = np.all(np.isfinite(sample_values), axis=0)
    if INPUT_NODATA is not None:
        all_nodata = np.all(np.isclose(sample_values, float(INPUT_NODATA), atol=1e-6), axis=0)
        valid &= ~all_nodata
    normalized = sample_values[:, valid] / REFLECTANCE_SCALE
    normalized = normalized[np.isfinite(normalized)]
    if normalized.size == 0:
        return

    p99 = float(np.percentile(normalized, 99))
    if p99 < 0.005:
        raise ValueError(
            "抽样反射率几乎为 0，当前缩放系数可能过大。"
            f"抽样 p99={p99:.6f}，当前 scale={REFLECTANCE_SCALE}；"
            "若输入已经是 0-1 反射率，请设置 NONAGRI_REFLECTANCE_SCALE=1。"
        )
    if p99 > max(REFLECTANCE_MAX * 2.0, 3.0):
        raise ValueError(
            "抽样反射率明显过大，当前缩放系数可能过小。"
            f"抽样 p99={p99:.3f}，当前 scale={REFLECTANCE_SCALE}。"
        )


def calculate_gf1_indices(input_dat, output_tif):
    try:
        with rasterio.open(input_dat) as src:
            _validate_source_scale(src)
            meta = src.meta.copy()
            img_height, img_width = src.height, src.width
            meta.update({"driver": "GTiff", "count": 9, "dtype": 'float32', "nodata": np.nan,
                         "compress": "lzw", "tiled": True, "blockxsize": 256, "blockysize": 256, "BIGTIFF": "YES"})

            with rasterio.open(output_tif, 'w', **meta) as dst:
                dst.update_tags(
                    calc_ver=CALC_VERSION,
                    source_type="single_scene_indices",
                    reflectance_scale=str(REFLECTANCE_SCALE),
                )
                for band_index, description in enumerate(LEGACY_BAND_DESCRIPTIONS, start=1):
                    dst.set_band_description(band_index, description)

                for row_off in range(0, img_height, CHUNK_SIZE):
                    for col_off in range(0, img_width, CHUNK_SIZE):
                        curr_h = min(CHUNK_SIZE, img_height - row_off)
                        curr_w = min(CHUNK_SIZE, img_width - col_off)
                        window = Window(col_off, row_off, curr_w, curr_h)

                        raw_bands = [
                            src.read(band_index, window=window, masked=True).astype(np.float32).filled(np.nan)
                            for band_index in source_band_indexes(QUALITY_MOSAIC_CONFIG)
                        ]
                        blue_raw, green_raw, red_raw, nir_raw = raw_bands

                        # NoData 元数据和“四波段同时为 0”的背景都要排除。不能让背景参与
                        # EVI/SAVI/PISI，更不能在后续镶嵌时用 0 覆盖真实负值。
                        valid_source = np.logical_and.reduce([np.isfinite(band) for band in raw_bands])
                        if INPUT_NODATA is not None:
                            all_nodata = np.logical_and.reduce(
                                [np.isclose(band, float(INPUT_NODATA), atol=1e-6) for band in raw_bands]
                            )
                            valid_source &= ~all_nodata

                        blue = blue_raw / REFLECTANCE_SCALE
                        green = green_raw / REFLECTANCE_SCALE
                        red = red_raw / REFLECTANCE_SCALE
                        nir = nir_raw / REFLECTANCE_SCALE
                        for reflectance in [blue, green, red, nir]:
                            valid_source &= (reflectance >= REFLECTANCE_MIN) & (reflectance <= REFLECTANCE_MAX)
                            reflectance[~valid_source] = np.nan

                        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                            ndvi = _keep_range(_safe_ratio(nir - red, nir + red), -1.0, 1.0)
                            evi = _keep_range(
                                _safe_ratio(2.5 * (nir - red), nir + 6.0 * red - 7.5 * blue + 1.0),
                                -1.0,
                                2.5,
                            )
                            gcvi = _keep_range(_safe_ratio(nir, green) - 1.0, -1.0, 10.0)
                            savi = _keep_range(_safe_ratio(1.5 * (nir - red), nir + red + 0.5), -1.5, 1.5)

                            # 该公式原名为 PISI。为兼容项目已有字段暂保留 ISI 名称。
                            isi = _keep_range(0.8192 * blue - 0.5735 * nir + 0.0750, -1.0, 1.0)
                            # UBI 公式先保持项目原口径，后续需结合新疆裸土黄金样本做消融验证。
                            ubi = _keep_range(1.34 * blue - 2.24 * green, -5.0, 5.0)
                            ndwi = _keep_range(_safe_ratio(green - nir, green + nir), -1.0, 1.0)

                        index_stack = np.stack([ndvi, evi, gcvi, savi, isi, ubi, ndwi], axis=0)
                        common_valid = valid_source & np.all(np.isfinite(index_stack), axis=0)

                        # 前 8 个业务/纹理波段使用完全一致的有效掩膜。这样按 first-valid
                        # 镶嵌时，同一像元的整组指数一定来自同一景影像。第 9 波段只记录
                        # 原始反射率覆盖，用于区分“影像没覆盖”和“指数被质量规则剔除”。
                        index_stack[:, ~common_valid] = np.nan
                        nir_reflectance = np.where(common_valid, nir, np.nan).astype(np.float32)
                        source_valid_band = np.where(valid_source, 1.0, np.nan).astype(np.float32)
                        dst.write(index_stack.astype(np.float32), indexes=list(range(1, 8)), window=window)
                        dst.write(nir_reflectance, 8, window=window)
                        dst.write(source_valid_band, 9, window=window)

                        del raw_bands, index_stack, nir_reflectance, source_valid_band
        return output_tif, True, ""
    except Exception as e:
        return output_tif, False, str(e)


def memory_safe_mosaic(src_paths, out_path, chunk_size=4096):
    """在第一景影像的像元网格上按稳定顺序选择第一景有效像元。

    单景指数 tif 的前 8 个业务/纹理波段使用共同有效掩膜，因此 ``method='first'`` 会从
    同一景影像复制整组指数。旧版 ``method='max'`` 会让每个指数各自选择最大值，
    从而把不同日期的植被、水体和建设指数拼成一个现实中不存在的像元。

    不同正射影像的起始坐标可能存在小于一个像元的网格相位差。这不等于地物一定错位，
    也不应要求偏移量必须恰好是整数像元。这里以排序后的第一景为基准网格，合并时使用
    最近邻方式对齐其他影像，避免对已经计算好的指数做双线性平滑。
    """
    if not src_paths:
        raise ValueError("没有成功生成任何单景指数 tif，无法执行镶嵌。")

    srcs = [rasterio.open(fp) for fp in sorted(src_paths)]
    try:
        reference = srcs[0]
        if reference.crs is None:
            raise ValueError("输入影像缺少 CRS，无法保证多时相空间一致性。")
        if abs(reference.transform.b) > 1e-9 or abs(reference.transform.d) > 1e-9:
            raise ValueError("当前镶嵌仅接受北向上、无旋转的预处理影像。")

        base_transform = reference.transform
        res_x, res_y = reference.res
        # 使用浮点像元范围计算整个镶嵌边界。旧代码先把影像起点四舍五入为整数，
        # 同时又要求小数误差小于 1e-5 像元，实际远严于“1 个像元以内”的项目要求。
        # 改为 floor/ceil 包住所有影像，再交给 rasterio 按参考网格最近邻对齐。
        pixel_extents = []
        max_grid_phase = 0.0
        for src in srcs:
            if src.count != 9:
                raise ValueError(f"单景指数 tif 必须为 9 波段（含覆盖率辅助波段）：{src.name}")
            if src.crs != reference.crs or not np.allclose(src.res, reference.res, rtol=0, atol=1e-7):
                raise ValueError(f"影像 CRS 或分辨率不一致，请先完成配准：{src.name}")
            if abs(src.transform.b) > 1e-9 or abs(src.transform.d) > 1e-9:
                raise ValueError(f"影像存在旋转项，请先转换为北向上网格：{src.name}")

            col_offset_float = (src.transform.c - base_transform.c) / base_transform.a
            row_offset_float = (src.transform.f - base_transform.f) / base_transform.e
            col_phase = abs(col_offset_float - round(col_offset_float))
            row_phase = abs(row_offset_float - round(row_offset_float))
            grid_phase = max(col_phase, row_phase)
            max_grid_phase = max(max_grid_phase, grid_phase)
            if grid_phase > 1e-5:
                logging.info(
                    "      [!] 检测到亚像元网格偏移，将按第一景最近邻对齐: "
                    f"{Path(src.name).name} "
                    f"(列相位差={col_phase:.4f}，行相位差={row_phase:.4f} 像元)"
                )

            pixel_extents.append(
                (
                    col_offset_float,
                    row_offset_float,
                    col_offset_float + src.width,
                    row_offset_float + src.height,
                )
            )

        # 加入极小容差，避免本应为整数的浮点值因 1e-12 误差意外多扩一行或一列。
        edge_tolerance = 1e-9
        min_col = int(np.floor(min(item[0] for item in pixel_extents) + edge_tolerance))
        min_row = int(np.floor(min(item[1] for item in pixel_extents) + edge_tolerance))
        max_col = int(np.ceil(max(item[2] for item in pixel_extents) - edge_tolerance))
        max_row = int(np.ceil(max(item[3] for item in pixel_extents) - edge_tolerance))
        width = max_col - min_col
        height = max_row - min_row
        global_transform = base_transform * rasterio.Affine.translation(min_col, min_row)

        meta = reference.meta.copy()
        meta.update(
            {
                "height": height,
                "width": width,
                "transform": global_transform,
                "compress": "lzw",
                "tiled": True,
                "blockxsize": 256,
                "blockysize": 256,
                "BIGTIFF": "YES",
                "nodata": np.nan,
            }
        )
        bands_count = reference.count
        logging.info(f"      [*] 正在开辟 {width} x {height} 统一像元网格...")

        with rasterio.open(out_path, 'w', **meta) as dst:
            dst.update_tags(
                calc_ver=CALC_VERSION,
                mosaic_mode="first_valid_vector",
                grid_align="reference_nearest",
                max_grid_phase=f"{max_grid_phase:.6f}",
                reflectance_scale=str(REFLECTANCE_SCALE),
            )
            for band_index, description in enumerate(LEGACY_BAND_DESCRIPTIONS, start=1):
                dst.set_band_description(band_index, description)

            for row_off in range(0, height, chunk_size):
                for col_off in range(0, width, chunk_size):
                    curr_h = min(chunk_size, height - row_off)
                    curr_w = min(chunk_size, width - col_off)
                    window = Window(col_off, row_off, curr_w, curr_h)
                    win_bounds = rasterio.windows.bounds(window, global_transform)

                    intersecting_srcs = [
                        src
                        for src in srcs
                        if not (
                            src.bounds.right <= win_bounds[0]
                            or src.bounds.left >= win_bounds[2]
                            or src.bounds.top <= win_bounds[1]
                            or src.bounds.bottom >= win_bounds[3]
                        )
                    ]
                    if not intersecting_srcs:
                        continue

                    chunk_mosaic, _ = merge(
                        intersecting_srcs,
                        bounds=win_bounds,
                        res=(res_x, res_y),
                        nodata=np.nan,
                        method='first',
                        resampling=Resampling.nearest,
                    )
                    write_h = min(curr_h, chunk_mosaic.shape[1])
                    write_w = min(curr_w, chunk_mosaic.shape[2])
                    block = np.full((bands_count, curr_h, curr_w), np.nan, dtype=np.float32)
                    block[:, :write_h, :write_w] = chunk_mosaic[:, :write_h, :write_w]
                    dst.write(block, window=window)
                    del chunk_mosaic, block
    finally:
        for src in srcs:
            src.close()


# ==========================================
# 2. 多进程内存切片提取特征
# ==========================================
def _valid_pixel_values(data):
    values = data.compressed() if hasattr(data, "compressed") else np.asarray(data).ravel()
    values = np.asarray(values, dtype=np.float32)
    return values[np.isfinite(values)]


def _estimate_parcel_pixel_count(geom, src):
    """按地块面积和像元面积估算完整地块像元数，覆盖率分母不能只看裁剪交集。"""
    if geom is None or geom.is_empty:
        return 0
    pixel_area = abs(src.transform.a * src.transform.e - src.transform.b * src.transform.d)
    if pixel_area <= 0:
        return 0
    return max(int(np.ceil(geom.area / pixel_area)), 1)


def _empty_feature_result(parcel_id, parcel_pixel_count=0, qa_flag=8):
    result = {
        "parcel_id": parcel_id,
        "px_total": int(parcel_pixel_count),
        "px_cover": 0,
        "cov_ratio": 0.0,
        "idx_valid": 0.0,
        "src_n": 0,
        "mix_ratio": 0.0,
        "rad_score": 0.0,
        "cld_ratio": 0.0,
        "qa_flag": int(qa_flag),
    }
    for feature_name in OPTICAL_FEATURES:
        result[feature_name] = np.nan
    return result


def _extract_chunk(args):
    gdf_chunk, tif_path, bands_names = args
    results = []

    with rasterio.Env(NUM_THREADS='all_cpus', GDAL_CACHEMAX=1024, GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',
                      CPL_DEBUG='OFF'):
        with rasterio.open(tif_path) as src:
            for _, row in gdf_chunk.iterrows():
                geom, pid = row.geometry, row.parcel_id
                parcel_pixel_count = 0

                if geom is None or geom.is_empty or not geom.is_valid:
                    # 不丢弃问题地块编号；用 qa_flag=8 和 NaN 明确标记几何无法参与统计。
                    results.append(_empty_feature_result(pid, parcel_pixel_count, qa_flag=8))
                    continue

                try:
                    parcel_pixel_count = _estimate_parcel_pixel_count(geom, src)
                    out_image, _ = mask(src, [geom], crop=True, filled=False)
                    if out_image.shape[0] < len(FINAL_BAND_DESCRIPTIONS):
                        results.append(_empty_feature_result(pid, parcel_pixel_count, qa_flag=8))
                        continue

                    source_data = out_image[8]
                    quality_data = out_image[9]
                    source_values = _valid_pixel_values(source_data)
                    covered_pixel_count = int(source_values.size)
                    if parcel_pixel_count == 0 and covered_pixel_count > 0:
                        parcel_pixel_count = covered_pixel_count
                    coverage_ratio = covered_pixel_count / parcel_pixel_count if parcel_pixel_count > 0 else 0.0

                    if source_values.size:
                        source_ids, source_counts = np.unique(source_values.astype(np.int32), return_counts=True)
                        source_count = int(len(source_ids))
                        dominant_count = int(source_counts.max())
                        mix_ratio = 1.0 - dominant_count / covered_pixel_count
                    else:
                        source_count = 0
                        mix_ratio = 0.0

                    quality_values = _valid_pixel_values(quality_data)
                    positive_quality = quality_values[quality_values > 0]
                    radiometric_score = float(np.mean(positive_quality)) if positive_quality.size else 0.0
                    cloud_pixels = int(np.isclose(quality_values, -1.0, atol=1e-6).sum())
                    cloud_ratio = cloud_pixels / parcel_pixel_count if parcel_pixel_count > 0 else 0.0

                    res = {
                        "parcel_id": pid,
                        "px_total": int(parcel_pixel_count),
                        "px_cover": int(covered_pixel_count),
                        "cov_ratio": float(np.clip(coverage_ratio, 0.0, 1.0)),
                        "src_n": source_count,
                        "mix_ratio": float(np.clip(mix_ratio, 0.0, 1.0)),
                        "rad_score": float(np.clip(radiometric_score, 0.0, 1.0)),
                        "cld_ratio": float(np.clip(cloud_ratio, 0.0, 1.0)),
                    }
                    core_valid_ratios = []

                    for i, b_name in enumerate(bands_names):
                        data = out_image[i]
                        valid_data = _valid_pixel_values(data)
                        valid_ratio = valid_data.size / covered_pixel_count if covered_pixel_count > 0 else 0.0
                        if b_name in CORE_QUALITY_INDICES:
                            core_valid_ratios.append(float(np.clip(valid_ratio, 0.0, 1.0)))

                        statistics = ["mean", "median", "cv", "q05", "q10"] if b_name in VEGETATION_INDICES else [
                            "mean",
                            "median",
                            "cv",
                            "q90",
                            "q95",
                        ]
                        if valid_data.size < MIN_STATS_PIXELS:
                            for statistic in statistics:
                                res[short_feature_name(b_name, statistic)] = np.nan
                        else:
                            mean_val = float(np.mean(valid_data))
                            res[short_feature_name(b_name, "mean")] = mean_val
                            res[short_feature_name(b_name, "median")] = float(np.median(valid_data))
                            # CV 按定义不能为负；均值接近 0 时保留 NaN，避免伪造一个“稳定的 0”。
                            res[short_feature_name(b_name, "cv")] = (
                                float(np.std(valid_data) / abs(mean_val)) if abs(mean_val) > 1e-6 else np.nan
                            )

                            if b_name in VEGETATION_INDICES:
                                res[short_feature_name(b_name, "q05")] = float(np.percentile(valid_data, 5))
                                res[short_feature_name(b_name, "q10")] = float(np.percentile(valid_data, 10))
                            else:
                                res[short_feature_name(b_name, "q90")] = float(np.percentile(valid_data, 90))
                                res[short_feature_name(b_name, "q95")] = float(np.percentile(valid_data, 95))

                    index_valid_ratio = float(np.mean(core_valid_ratios)) if core_valid_ratios else 0.0
                    res["idx_valid"] = index_valid_ratio
                    qa_flag = 0
                    if res["cov_ratio"] < MIN_COVERAGE:
                        qa_flag |= 1
                    if index_valid_ratio < MIN_INDEX_VALID:
                        qa_flag |= 2
                    if covered_pixel_count < MIN_STATS_PIXELS:
                        qa_flag |= 4
                    if res["rad_score"] < LOW_RADIOMETRIC_SCORE:
                        qa_flag |= 32
                    if res["mix_ratio"] > MAX_MIX_RATIO:
                        qa_flag |= 64
                    if res["cld_ratio"] > MAX_CLOUD_RATIO:
                        qa_flag |= 128
                    res["qa_flag"] = qa_flag
                except Exception:
                    # 8 表示裁剪或统计异常。保留 NaN 和质量标记，后续可定位地块，不伪造为真实 0。
                    res = _empty_feature_result(pid, parcel_pixel_count, qa_flag=8)

                results.append(res)

    gc.collect()
    return pd.DataFrame(results)


def extract_optical_features(
    shp_path,
    tif_path,
    output_csv,
    source_metadata=None,
    mosaic_config=None,
):
    mosaic_config = mosaic_config or QUALITY_MOSAIC_CONFIG
    logging.info(f"      [*] 正在加载矢量并投递至 {MAX_WORKERS} 核计算引擎...")
    gdf = gpd.read_file(shp_path)
    if "parcel_id" not in gdf.columns:
        raise ValueError(f"地块矢量缺少 parcel_id 字段：{shp_path}")
    duplicate_count = int(gdf["parcel_id"].duplicated().sum())
    if duplicate_count:
        raise ValueError(f"地块矢量存在 {duplicate_count} 个重复 parcel_id，请先修正编号后再提取。")

    with rasterio.open(tif_path) as src:
        if gdf.crs != src.crs:
            gdf = gdf.to_crs(src.crs)

    bands = INDEX_NAMES

    num_chunks = MAX_WORKERS * 4
    chunks = np.array_split(gdf, num_chunks)
    tasks = [(chunk, tif_path, bands) for chunk in chunks]

    df_list = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for i, df_res in enumerate(executor.map(_extract_chunk, tasks), 1):
            df_list.append(df_res)
            logging.info(f"        -> 批次 {i}/{num_chunks} 并发提取完成")

    final_df = pd.concat(df_list, ignore_index=True)

    expected_cols = ['parcel_id', *OPTICAL_QUALITY_FIELDS, *OPTICAL_FEATURES]
    final_df = final_df[expected_cols]
    final_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    metadata = {
        "calc_version": CALC_VERSION,
        "reflectance_scale": mosaic_config.reflectance_scale,
        "mosaic_mode": "parcel_primary_quality_fill",
        "grid_align": "reference_nearest",
        "min_stats_pixels": MIN_STATS_PIXELS,
        "min_coverage": MIN_COVERAGE,
        "min_index_valid": MIN_INDEX_VALID,
        "low_radiometric_score": LOW_RADIOMETRIC_SCORE,
        "max_mix_ratio": MAX_MIX_RATIO,
        "max_cloud_ratio": MAX_CLOUD_RATIO,
        "quality_config": vars(mosaic_config),
        "row_count": int(len(final_df)),
        "quality_fields": OPTICAL_QUALITY_FIELDS,
        "feature_count": len(OPTICAL_FEATURES),
        "features": OPTICAL_FEATURES,
    }
    # 记录 shp 指纹、运行版本和质量镶嵌身份，避免误跳过其他版本的旧 CSV。
    if source_metadata:
        metadata.update(source_metadata)
    Path(output_csv).with_suffix(".meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ==========================================
# 3. 主引擎
# ==========================================
def _feature_output_is_current(csv_path, source_metadata=None, mosaic_config=None):
    mosaic_config = mosaic_config or QUALITY_MOSAIC_CONFIG
    path = Path(csv_path)
    metadata_path = path.with_suffix(".meta.json")
    if not path.exists() or path.stat().st_size == 0 or not metadata_path.exists():
        return False
    try:
        columns = pd.read_csv(path, nrows=0).columns.tolist()
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    expected = ['parcel_id', *OPTICAL_QUALITY_FIELDS, *OPTICAL_FEATURES]
    parameters_current = (
        columns == expected
        and metadata.get("calc_version") == CALC_VERSION
        and metadata.get("reflectance_scale") == mosaic_config.reflectance_scale
        and metadata.get("mosaic_mode") == "parcel_primary_quality_fill"
        and metadata.get("grid_align") == "reference_nearest"
        and metadata.get("min_stats_pixels") == MIN_STATS_PIXELS
        and metadata.get("min_coverage") == MIN_COVERAGE
        and metadata.get("min_index_valid") == MIN_INDEX_VALID
        and metadata.get("low_radiometric_score") == LOW_RADIOMETRIC_SCORE
        and metadata.get("max_mix_ratio") == MAX_MIX_RATIO
        and metadata.get("max_cloud_ratio") == MAX_CLOUD_RATIO
        and metadata.get("quality_config") == vars(mosaic_config)
    )
    if not parameters_current:
        return False
    if source_metadata:
        return all(metadata.get(key) == value for key, value in source_metadata.items())
    return True


def _mosaic_is_current(tif_path, mosaic_config=None):
    """只复用当前 10 波段、当前算法版本的地块质量镶嵌。"""
    mosaic_config = mosaic_config or QUALITY_MOSAIC_CONFIG
    path = Path(tif_path)
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with rasterio.open(path) as src:
            tags = src.tags()
            if src.count != len(FINAL_BAND_DESCRIPTIONS):
                logging.warning(
                    f"  [不能复用] 已有镶嵌波段数为 {src.count}，"
                    f"当前流程需要 {len(FINAL_BAND_DESCRIPTIONS)} 波段：{path}"
                )
                return False
            if tags.get("calc_ver") != CALC_VERSION:
                logging.warning(f"  [不能复用] 镶嵌算法版本已变化：{path}")
                return False
            if tags.get("mosaic_mode") != "parcel_primary_quality_fill":
                logging.warning(f"  [不能复用] 镶嵌选景模式不是地块主景质量模式：{path}")
                return False
            try:
                stored_config = json.loads(tags.get("quality_config", "{}"))
            except json.JSONDecodeError:
                stored_config = {}
            if stored_config != vars(mosaic_config):
                logging.warning(f"  [不能复用] 质量筛选参数已经变化：{path}")
                return False
            return True
    except Exception as exc:
        logging.warning(f"  [不能复用] 已有镶嵌无法打开：{path}；{exc}")
        return False


def _discover_month_folders(raw_dir=None, full_months=None):
    """只接受配置中的 4-10 月目录，避免把其他临时目录误当成月份。"""
    raw_dir = str(raw_dir or RAW_DIR)
    allowed_months = {int(month) for month in (full_months or FULL_MONTHS)}
    discovered_by_month = {}
    pattern = re.compile(r"^(?:out_)?(?P<month>\d{1,2})$")
    for folder_name in os.listdir(raw_dir):
        folder_path = os.path.join(raw_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
        match = pattern.match(folder_name)
        if not match:
            logging.warning(f"[跳过] 无法识别为月份目录：{folder_name}")
            continue
        month = int(match.group("month"))
        if month in allowed_months:
            existing = discovered_by_month.get(month)
            if existing is None:
                discovered_by_month[month] = (month, folder_name, folder_path)
            else:
                # 与来源签名逻辑保持一致：同时存在 4 和 out_4 时优先使用简洁的 4 目录。
                preferred = min(
                    [existing, (month, folder_name, folder_path)],
                    key=lambda item: (item[1] != str(month), item[1]),
                )
                discovered_by_month[month] = preferred
                logging.warning(
                    f"[警告] {month} 月同时存在多个候选目录，仅使用：{preferred[2]}"
                )
    return sorted(discovered_by_month.values(), key=lambda item: item[0])


def main_pipeline(
    shp_path=None,
    process_dir=None,
    out_dir=None,
    raw_dir=None,
    months=None,
    source_metadata_factory=None,
    force_mosaic_months=None,
    mosaic_config=None,
):
    """计算当前 shp 版本的月度质量镶嵌，并输出逐月光学特征。

    所有参数均保留默认值，因此旧的直接运行方式仍然可用；统一版本入口会显式传入
    shp、版本输出目录和月份，从而实现不同地块数据之间的结果隔离。
    """
    shp_path = str(shp_path or SHP_PATH)
    process_dir = str(process_dir or PROCESS_DIR)
    out_dir = str(out_dir or OUT_DIR)
    raw_dir = str(raw_dir or RAW_DIR)
    run_months = [int(month) for month in (months or FULL_MONTHS)]
    force_mosaic_months = {int(month) for month in (force_mosaic_months or set())}
    mosaic_config = mosaic_config or QUALITY_MOSAIC_CONFIG

    logging.info("=" * 65)
    logging.info(f"启动流 B: 四波段光学特征提取 | 进程数: {MAX_WORKERS}")
    logging.info("=" * 65)
    logging.info(f"光学数据源: {mosaic_config.sensor_name}")
    logging.info(f"光学原始影像读取目录: {raw_dir}")
    logging.info(
        "B/G/R/NIR 波段映射: "
        f"{mosaic_config.blue_band}/{mosaic_config.green_band}/"
        f"{mosaic_config.red_band}/{mosaic_config.nir_band}"
    )
    logging.info(f"地块矢量 shp: {shp_path}")
    logging.info(f"当前版本质量镶嵌目录: {process_dir}")
    logging.info(f"当前版本特征输出目录: {out_dir}")
    logging.info(f"反射率缩放系数: {mosaic_config.reflectance_scale}")

    errors = []
    if not Path(raw_dir).is_dir():
        errors.append(f"光学原始影像目录不存在：{raw_dir}")
    if not Path(shp_path).is_file():
        errors.append(f"地块矢量 shp 不存在：{shp_path}")
    if errors:
        logging.error(CONFIG.format_errors("启动失败：必要输入路径不完整。", errors))
        return

    Path(process_dir).mkdir(parents=True, exist_ok=True)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    month_folders = _discover_month_folders(raw_dir, run_months)
    if not month_folders:
        logging.error(f"没有发现请求月份的原始影像目录：{raw_dir}")
        return

    for month, month_folder, folder_path in month_folders:
        month_token = f"out_{month}"
        logging.info(f"\n>>> 正在处理时序节点: {month_token}（来源目录 {month_folder}）")

        mosaic_tif_path = os.path.join(process_dir, f"Optical_Mosaic_{month_token}.tif")
        out_csv_path = os.path.join(out_dir, f"Optical_Features_{month_token}.csv")

        source_metadata = (
            source_metadata_factory(month, Path(mosaic_tif_path))
            if source_metadata_factory is not None
            else None
        )

        if month not in force_mosaic_months and _feature_output_is_current(
            out_csv_path, source_metadata, mosaic_config
        ):
            logging.info(f"  [跳过] {month} 月 v4 光学特征和版本元数据均完整。")
            continue

        if month not in force_mosaic_months and _mosaic_is_current(
            mosaic_tif_path, mosaic_config
        ):
            logging.info(
                f"  [直接复用] 已发现 {month} 月当前版本 10 波段质量镶嵌，"
                "直接提取地块特征。"
            )
        else:
            if month in force_mosaic_months:
                logging.info(f"  [明确重建] 已通过 --rebuild-mosaic 指定 {month} 月，将重建质量镶嵌。")
            source_files = optical_month_files(Path(raw_dir), month)
            if not source_files:
                logging.error(
                    f"  [失败] {month} 月目录没有 .dat/.tif/.tiff 文件：{folder_path}"
                )
                continue

            logging.info(
                f"  [1/2] 自动评估 {len(source_files)} 景影像，为每个地块选择主景并补齐缺口..."
            )
            summary = build_parcel_quality_mosaic(
                source_files,
                shp_path,
                mosaic_tif_path,
                mosaic_config,
                CALC_VERSION,
            )
            logging.info(
                "      [√] 10 波段地块质量镶嵌完成；"
                f"未生成单景指数 TIFF：{summary['mosaic_path']}"
            )

        logging.info(f"  [2/2] 正在提取 7 类光学指数、来源和质量字段...")
        # 镶嵌可能刚刚生成，因此此处重新取得身份标记再写入 CSV 元数据。
        source_metadata = (
            source_metadata_factory(month, Path(mosaic_tif_path))
            if source_metadata_factory is not None
            else None
        )
        extract_optical_features(
            shp_path,
            mosaic_tif_path,
            out_csv_path,
            source_metadata,
            mosaic_config,
        )
        logging.info(f"  [√] {month} 月 v4 光学特征已生成。")


if __name__ == "__main__":
    main_pipeline()
