"""GF-1 / Planet 四波段光学影像的月度质量镶嵌。

本模块直接读取同月的四波段预处理影像，先为每个地块选择主景，再在主景
无有效像元的位置使用其他高质量影像补齐。指数只在最终选定的反射率上计算，
因此不会生成需要长期保留的单景指数 TIFF，也不会把不同影像的不同指数拼到
同一个像元中。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from shapely.geometry import box


FINAL_BAND_DESCRIPTIONS = [
    "NDVI",
    "EVI",
    "GCVI",
    "SAVI",
    "ISI_PISI",
    "UBI",
    "NDWI",
    "NIR_REF",
    "SRC_ID",
    "PX_QUAL",
]


@dataclass(frozen=True)
class QualityMosaicConfig:
    """质量镶嵌参数；由 project_config.py 统一传入。"""

    sensor_name: str
    blue_band: int
    green_band: int
    red_band: int
    nir_band: int
    reflectance_scale: float
    input_nodata: float | None
    reflectance_min: float
    reflectance_max: float
    chunk_size: int
    preview_size: int
    full_coverage: float
    cloud_brightness: float
    cloud_whiteness: float
    cloud_nir_min: float
    cloud_ndvi_max: float
    radiometric_sigma: float
    min_overlap_pixels: int


@dataclass
class SceneQuality:
    scene_id: int
    path: Path
    bounds: tuple[float, float, float, float]
    valid_ratio: float
    cloud_ratio: float
    radiometric_score: float
    sharpness: float
    scene_score: float


def source_band_indexes(config: QualityMosaicConfig) -> list[int]:
    """按指数公式需要的 B/G/R/NIR 顺序返回源影像波段号。"""
    indexes = [
        int(config.blue_band),
        int(config.green_band),
        int(config.red_band),
        int(config.nir_band),
    ]
    if any(index <= 0 for index in indexes) or len(set(indexes)) != 4:
        raise ValueError(f"B/G/R/NIR 必须对应四个不同的正整数波段号：{indexes}")
    return indexes


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full_like(numerator, np.nan, dtype=np.float32)
    np.divide(numerator, denominator, out=result, where=np.abs(denominator) > 1e-8)
    return result


def _keep_range(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    return np.where(
        np.isfinite(values) & (values >= lower) & (values <= upper),
        values,
        np.nan,
    ).astype(np.float32)


def calculate_final_indices(reflectance: np.ndarray) -> np.ndarray:
    """从同一来源的 B/G/R/NIR 反射率一次性计算 7 个指数和 NIR。

    先选择反射率来源、后计算指数，可以从结构上保证同一个像元的全部指数同源。
    """
    blue, green, red, nir = reflectance
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ndvi = _keep_range(_safe_ratio(nir - red, nir + red), -1.0, 1.0)
        evi = _keep_range(
            _safe_ratio(2.5 * (nir - red), nir + 6.0 * red - 7.5 * blue + 1.0),
            -1.0,
            2.5,
        )
        gcvi = _keep_range(_safe_ratio(nir, green) - 1.0, -1.0, 10.0)
        savi = _keep_range(_safe_ratio(1.5 * (nir - red), nir + red + 0.5), -1.5, 1.5)
        # 项目旧字段叫 ISI，但现有公式实际对应 PISI；继续保留字段兼容性。
        isi = _keep_range(0.8192 * blue - 0.5735 * nir + 0.0750, -1.0, 1.0)
        ubi = _keep_range(1.34 * blue - 2.24 * green, -5.0, 5.0)
        ndwi = _keep_range(_safe_ratio(green - nir, green + nir), -1.0, 1.0)

    stack = np.stack([ndvi, evi, gcvi, savi, isi, ubi, ndwi, nir], axis=0)
    # 业务指数和纹理 NIR 共用有效掩膜，避免一个像元只留下部分指数。
    common_valid = np.all(np.isfinite(stack), axis=0)
    stack[:, ~common_valid] = np.nan
    return stack.astype(np.float32)


def _source_masks(raw: np.ndarray, config: QualityMosaicConfig):
    """返回反射率、原始覆盖、物理有效和明显云掩膜。

    云规则故意设置得保守，只排除非常明显的亮白云。薄云和云影不在指数阶段
    强行处理，避免把新疆亮裸土、水体或地形阴影误删。
    """
    raw = np.asarray(raw, dtype=np.float32)
    coverage = np.all(np.isfinite(raw), axis=0)
    if config.input_nodata is not None:
        all_nodata = np.all(
            np.isclose(raw, float(config.input_nodata), atol=1e-6),
            axis=0,
        )
        coverage &= ~all_nodata

    reflectance = raw / config.reflectance_scale
    valid = coverage.copy()
    for band in reflectance:
        valid &= (
            np.isfinite(band)
            & (band >= config.reflectance_min)
            & (band <= config.reflectance_max)
        )

    blue, green, red, nir = reflectance
    visible_mean = (blue + green + red) / 3.0
    whiteness = (
        np.abs(blue - visible_mean)
        + np.abs(green - visible_mean)
        + np.abs(red - visible_mean)
    ) / (3.0 * np.maximum(np.abs(visible_mean), 1e-6))
    ndvi = _safe_ratio(nir - red, nir + red)
    cloud = (
        valid
        & (visible_mean >= config.cloud_brightness)
        & (nir >= config.cloud_nir_min)
        & (whiteness <= config.cloud_whiteness)
        & (ndvi <= config.cloud_ndvi_max)
    )
    clear_valid = valid & ~cloud
    reflectance[:, ~valid] = np.nan
    return reflectance.astype(np.float32), coverage, clear_valid, cloud


def _validate_source_scale(src, config: QualityMosaicConfig) -> None:
    """抽样检查 1 与 10000 量纲配置，避免整月被错误缩放后仍继续运行。"""
    if config.reflectance_scale <= 0:
        raise ValueError("NONAGRI_REFLECTANCE_SCALE 必须大于 0。")
    indexes = source_band_indexes(config)
    if src.count < max(indexes):
        raise ValueError(
            f"光学影像只有 {src.count} 个波段，但配置需要读取波段 {max(indexes)}：{src.name}"
        )
    sample_height = min(src.height, 256)
    sample_width = min(src.width, 256)
    sample = src.read(
        indexes,
        out_shape=(4, sample_height, sample_width),
        masked=True,
    ).astype(np.float32).filled(np.nan)
    coverage = np.all(np.isfinite(sample), axis=0)
    if config.input_nodata is not None:
        coverage &= ~np.all(
            np.isclose(sample, float(config.input_nodata), atol=1e-6),
            axis=0,
        )
    normalized = sample[:, coverage] / config.reflectance_scale
    normalized = normalized[np.isfinite(normalized)]
    if normalized.size == 0:
        return
    p99 = float(np.percentile(normalized, 99))
    if p99 < 0.005:
        raise ValueError(
            f"影像抽样反射率几乎为 0，缩放系数可能过大：{src.name}；"
            f"p99={p99:.6f}，scale={config.reflectance_scale}。"
        )
    if p99 > max(config.reflectance_max * 2.0, 3.0):
        raise ValueError(
            f"影像抽样反射率明显过大，缩放系数可能过小：{src.name}；"
            f"p99={p99:.3f}，scale={config.reflectance_scale}。"
        )


def _grid_spec(sources: list[rasterio.io.DatasetReader], config: QualityMosaicConfig):
    """以排序后的第一景为参考，建立覆盖全部影像的统一像元网格。"""
    reference = sources[0]
    if reference.crs is None:
        raise ValueError("输入影像缺少 CRS，无法进行质量镶嵌。")
    required_band = max(source_band_indexes(config))
    if reference.count < required_band:
        raise ValueError(
            f"光学影像只有 {reference.count} 个波段，但配置需要读取波段 {required_band}："
            f"{reference.name}"
        )
    if abs(reference.transform.b) > 1e-9 or abs(reference.transform.d) > 1e-9:
        raise ValueError("质量镶嵌仅支持北向上、无旋转的预处理影像。")

    base_transform = reference.transform
    pixel_extents = []
    max_grid_phase = 0.0
    for src in sources:
        if src.count < required_band:
            raise ValueError(
                f"光学影像只有 {src.count} 个波段，但配置需要读取波段 {required_band}："
                f"{src.name}"
            )
        if src.crs != reference.crs or not np.allclose(src.res, reference.res, rtol=0, atol=1e-7):
            raise ValueError(f"同月影像 CRS 或分辨率不一致，请先完成配准：{src.name}")
        if abs(src.transform.b) > 1e-9 or abs(src.transform.d) > 1e-9:
            raise ValueError(f"影像存在旋转项，请先转换为北向上网格：{src.name}")

        col_offset = (src.transform.c - base_transform.c) / base_transform.a
        row_offset = (src.transform.f - base_transform.f) / base_transform.e
        col_phase = abs(col_offset - round(col_offset))
        row_phase = abs(row_offset - round(row_offset))
        max_grid_phase = max(max_grid_phase, col_phase, row_phase)
        pixel_extents.append(
            (col_offset, row_offset, col_offset + src.width, row_offset + src.height)
        )

    tolerance = 1e-9
    min_col = int(np.floor(min(item[0] for item in pixel_extents) + tolerance))
    min_row = int(np.floor(min(item[1] for item in pixel_extents) + tolerance))
    max_col = int(np.ceil(max(item[2] for item in pixel_extents) - tolerance))
    max_row = int(np.ceil(max(item[3] for item in pixel_extents) - tolerance))
    width = max_col - min_col
    height = max_row - min_row
    transform = base_transform * rasterio.Affine.translation(min_col, min_row)
    return reference.crs, transform, width, height, max_grid_phase


def _preview_grid(transform, width: int, height: int, preview_size: int):
    longest = max(width, height)
    scale = max(1.0, longest / max(64, preview_size))
    preview_width = max(1, int(np.ceil(width / scale)))
    preview_height = max(1, int(np.ceil(height / scale)))
    preview_transform = transform * rasterio.Affine.scale(
        width / preview_width,
        height / preview_height,
    )
    return preview_transform, preview_width, preview_height


def _sharpness_value(nir: np.ndarray, valid: np.ndarray) -> float:
    values = []
    if nir.shape[1] > 1:
        mask_x = valid[:, 1:] & valid[:, :-1]
        if np.any(mask_x):
            values.append(np.abs(nir[:, 1:] - nir[:, :-1])[mask_x])
    if nir.shape[0] > 1:
        mask_y = valid[1:, :] & valid[:-1, :]
        if np.any(mask_y):
            values.append(np.abs(nir[1:, :] - nir[:-1, :])[mask_y])
    if not values:
        return 0.0
    return float(np.nanmedian(np.concatenate(values)))


def _radiometric_scores(
    brightness_arrays: list[np.ndarray],
    min_overlap_pixels: int,
    sigma: float,
) -> np.ndarray:
    """根据同月影像重叠区估计相对亮度，只惩罚系统性偏暗的影像。"""
    scene_count = len(brightness_arrays)
    if scene_count <= 1:
        return np.ones(scene_count, dtype=np.float64)

    rows = []
    values = []
    for i in range(scene_count):
        for j in range(i + 1, scene_count):
            first = brightness_arrays[i]
            second = brightness_arrays[j]
            overlap = (
                np.isfinite(first)
                & np.isfinite(second)
                & (first > 1e-4)
                & (second > 1e-4)
            )
            if int(overlap.sum()) < min_overlap_pixels:
                continue
            log_difference = float(
                np.median(np.log(first[overlap]) - np.log(second[overlap]))
            )
            row = np.zeros(scene_count, dtype=np.float64)
            row[i] = 1.0
            row[j] = -1.0
            rows.append(row)
            values.append(log_difference)

    if not rows:
        return np.ones(scene_count, dtype=np.float64)

    # 均值约束消除整体亮度平移，只比较同月各景之间的相对偏暗程度。
    rows.append(np.ones(scene_count, dtype=np.float64))
    values.append(0.0)
    offsets, *_ = np.linalg.lstsq(np.vstack(rows), np.asarray(values), rcond=None)
    darkness = np.maximum(0.0, -offsets)
    safe_sigma = max(float(sigma), 1e-3)
    return np.exp(-0.5 * (darkness / safe_sigma) ** 2)


def _assess_scenes(
    sources: list[rasterio.io.DatasetReader],
    source_paths: list[Path],
    crs,
    transform,
    width: int,
    height: int,
    config: QualityMosaicConfig,
) -> list[SceneQuality]:
    preview_transform, preview_width, preview_height = _preview_grid(
        transform, width, height, config.preview_size
    )
    preliminary = []
    brightness_arrays = []

    for scene_id, (src, path) in enumerate(zip(sources, source_paths), start=1):
        with WarpedVRT(
            src,
            crs=crs,
            transform=preview_transform,
            width=preview_width,
            height=preview_height,
            resampling=Resampling.nearest,
            nodata=np.nan,
            dtype="float32",
        ) as vrt:
            raw = vrt.read(source_band_indexes(config), masked=True).astype(np.float32).filled(np.nan)
        reflectance, coverage, clear_valid, cloud = _source_masks(raw, config)
        covered_count = int(coverage.sum())
        valid_ratio = float(clear_valid.sum() / covered_count) if covered_count else 0.0
        cloud_ratio = float(cloud.sum() / covered_count) if covered_count else 0.0
        brightness = np.where(
            clear_valid,
            np.mean(reflectance[:3], axis=0),
            np.nan,
        ).astype(np.float32)
        sharpness = _sharpness_value(reflectance[3], clear_valid)
        brightness_arrays.append(brightness)
        preliminary.append((scene_id, path, tuple(src.bounds), valid_ratio, cloud_ratio, sharpness))

    radiometric_scores = _radiometric_scores(
        brightness_arrays,
        config.min_overlap_pixels,
        config.radiometric_sigma,
    )
    sharpness_values = np.asarray([item[5] for item in preliminary], dtype=np.float64)
    if len(sharpness_values) <= 1 or np.ptp(sharpness_values) <= 1e-12:
        normalized_sharpness = np.ones_like(sharpness_values)
    else:
        low, high = np.percentile(sharpness_values, [10, 90])
        normalized_sharpness = 0.5 + 0.5 * np.clip(
            (sharpness_values - low) / max(high - low, 1e-12),
            0.0,
            1.0,
        )

    results = []
    for index, item in enumerate(preliminary):
        scene_id, path, bounds, valid_ratio, cloud_ratio, _ = item
        radiometric_score = float(np.clip(radiometric_scores[index], 0.0, 1.0))
        sharpness = float(np.clip(normalized_sharpness[index], 0.0, 1.0))
        # 有效率和辐射一致性占主要权重；清晰度只作次级排序，避免偏爱高纹理裸地。
        scene_score = float(
            np.clip(
                0.55 * valid_ratio
                + 0.30 * radiometric_score
                + 0.10 * sharpness
                + 0.05 * (1.0 - cloud_ratio),
                0.0,
                1.0,
            )
        )
        results.append(
            SceneQuality(
                scene_id=scene_id,
                path=path,
                bounds=bounds,
                valid_ratio=valid_ratio,
                cloud_ratio=cloud_ratio,
                radiometric_score=radiometric_score,
                sharpness=sharpness,
                scene_score=scene_score,
            )
        )
    return results


def _choose_parcel_primary(
    gdf: gpd.GeoDataFrame,
    scenes: list[SceneQuality],
    full_coverage: float,
) -> gpd.GeoDataFrame:
    """为每个地块选择主景；无效几何保留 source id=0，后续继续质量标记。"""
    footprints = {scene.scene_id: box(*scene.bounds) for scene in scenes}
    selected_ids = []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty or not geom.is_valid or geom.area <= 0:
            selected_ids.append(0)
            continue

        candidates = []
        centroid = geom.centroid
        for scene in scenes:
            footprint = footprints[scene.scene_id]
            if not footprint.intersects(geom):
                continue
            coverage = float(np.clip(footprint.intersection(geom).area / geom.area, 0.0, 1.0))
            if coverage <= 0:
                continue
            edge_score = 0.0
            if footprint.contains(centroid):
                diagonal = max(
                    np.hypot(scene.bounds[2] - scene.bounds[0], scene.bounds[3] - scene.bounds[1]),
                    1e-6,
                )
                edge_score = float(np.clip(centroid.distance(footprint.boundary) / diagonal, 0.0, 1.0))
            candidates.append((scene, coverage, edge_score))

        if not candidates:
            selected_ids.append(0)
            continue

        full_candidates = [item for item in candidates if item[1] >= full_coverage]
        if full_candidates:
            # 完整覆盖以后才比较有效率和辐射质量，避免用高分的残缺影像替代完整影像。
            best = max(
                full_candidates,
                key=lambda item: (
                    item[0].valid_ratio,
                    item[0].radiometric_score,
                    item[0].sharpness,
                    item[2],
                    item[1],
                    -item[0].scene_id,
                ),
            )
        else:
            # 没有完整覆盖时先保证覆盖面积最大，剩余缺口在像元阶段自动补景。
            best = max(
                candidates,
                key=lambda item: (
                    item[1],
                    item[0].valid_ratio,
                    item[0].radiometric_score,
                    item[0].sharpness,
                    item[2],
                    -item[0].scene_id,
                ),
            )
        selected_ids.append(best[0].scene_id)

    result = gdf.copy()
    result["_src_id"] = np.asarray(selected_ids, dtype=np.int32)
    return result


def _primary_map_for_window(gdf, spatial_index, window, transform) -> np.ndarray:
    height = int(window.height)
    width = int(window.width)
    window_transform = rasterio.windows.transform(window, transform)
    bounds = rasterio.windows.bounds(window, transform)
    block_geom = box(*bounds)
    candidate_indices = spatial_index.query(block_geom, predicate="intersects")
    shapes = []
    for index in sorted(candidate_indices.tolist()):
        row = gdf.iloc[index]
        geom = row.geometry
        source_id = int(row["_src_id"])
        if source_id <= 0 or geom is None or geom.is_empty or not geom.is_valid:
            continue
        shapes.append((geom, source_id))
    if not shapes:
        return np.zeros((height, width), dtype=np.int32)
    return rasterize(
        shapes,
        out_shape=(height, width),
        transform=window_transform,
        fill=0,
        all_touched=False,
        dtype="int32",
    )


def build_parcel_quality_mosaic(
    source_paths: list[str | Path],
    shp_path: str | Path,
    output_path: str | Path,
    config: QualityMosaicConfig,
    calc_version: str,
) -> dict:
    """构建版本专属月度质量镶嵌，并返回可写入运行清单的摘要。"""
    paths = sorted((Path(path).resolve() for path in source_paths), key=lambda path: path.name.lower())
    if not paths:
        raise ValueError("没有可用于质量镶嵌的原始影像。")
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f"{output_path.stem}.part.tif")

    sources = [rasterio.open(path) for path in paths]
    try:
        for src in sources:
            _validate_source_scale(src, config)
        crs, transform, width, height, max_grid_phase = _grid_spec(sources, config)
        scenes = _assess_scenes(sources, paths, crs, transform, width, height, config)
        gdf = gpd.read_file(shp_path)
        if "parcel_id" not in gdf.columns:
            raise ValueError(f"地块矢量缺少 parcel_id 字段：{shp_path}")
        if gdf.crs is None:
            raise ValueError(f"地块矢量缺少 CRS：{shp_path}")
        if gdf.crs != crs:
            gdf = gdf.to_crs(crs)
        gdf = _choose_parcel_primary(gdf, scenes, config.full_coverage)
        spatial_index = gdf.sindex

        global_order = sorted(
            scenes,
            key=lambda scene: (-scene.scene_score, scene.path.name.lower()),
        )
        vrt_lookup = {
            scene.scene_id: WarpedVRT(
                sources[scene.scene_id - 1],
                crs=crs,
                transform=transform,
                width=width,
                height=height,
                resampling=Resampling.nearest,
                nodata=np.nan,
                dtype="float32",
            )
            for scene in scenes
        }

        profile = sources[0].profile.copy()
        profile.update(
            driver="GTiff",
            count=len(FINAL_BAND_DESCRIPTIONS),
            dtype="float32",
            crs=crs,
            transform=transform,
            width=width,
            height=height,
            nodata=np.nan,
            compress="lzw",
            tiled=True,
            blockxsize=256,
            blockysize=256,
            BIGTIFF="YES",
        )

        source_manifest = [
            {
                "id": scene.scene_id,
                "file": scene.path.name,
                "valid": round(scene.valid_ratio, 6),
                "cloud": round(scene.cloud_ratio, 6),
                "rad": round(scene.radiometric_score, 6),
                "sharp": round(scene.sharpness, 6),
                "score": round(scene.scene_score, 6),
            }
            for scene in scenes
        ]
        primary_counts = {
            str(int(source_id)): int(count)
            for source_id, count in gdf.loc[gdf["_src_id"] > 0, "_src_id"].value_counts().items()
        }

        logging.info(
            f"      [*] 质量镶嵌网格: {width} x {height}；影像 {len(scenes)} 景；"
            f"地块 {len(gdf)} 个"
        )
        with rasterio.open(temporary_path, "w", **profile) as dst:
            dst.update_tags(
                calc_ver=calc_version,
                mosaic_mode="parcel_primary_quality_fill",
                source_count=str(len(scenes)),
                source_manifest=json.dumps(source_manifest, ensure_ascii=False, separators=(",", ":")),
                primary_counts=json.dumps(primary_counts, ensure_ascii=False, separators=(",", ":")),
                max_grid_phase=f"{max_grid_phase:.6f}",
                reflectance_scale=str(config.reflectance_scale),
                optical_sensor=config.sensor_name,
                band_map=(
                    f"blue={config.blue_band},green={config.green_band},"
                    f"red={config.red_band},nir={config.nir_band}"
                ),
                quality_config=json.dumps(vars(config), ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                px_qual_note="0..1=selected source radiometric score;-1=cloud residual;-2=invalid residual",
            )
            for band_index, description in enumerate(FINAL_BAND_DESCRIPTIONS, start=1):
                dst.set_band_description(band_index, description)

            processed_rows = 0
            for row_off in range(0, height, config.chunk_size):
                curr_h = min(config.chunk_size, height - row_off)
                for col_off in range(0, width, config.chunk_size):
                    curr_w = min(config.chunk_size, width - col_off)
                    window = Window(col_off, row_off, curr_w, curr_h)
                    primary_map = _primary_map_for_window(gdf, spatial_index, window, transform)
                    selected_reflectance = np.full((4, curr_h, curr_w), np.nan, dtype=np.float32)
                    selected_id = np.zeros((curr_h, curr_w), dtype=np.int32)
                    selected_rad = np.full((curr_h, curr_w), np.nan, dtype=np.float32)
                    any_coverage = np.zeros((curr_h, curr_w), dtype=bool)
                    any_cloud = np.zeros((curr_h, curr_w), dtype=bool)
                    block_bounds = rasterio.windows.bounds(window, transform)

                    # 全局高质量顺序负责补景；地块主景在其有效位置无条件覆盖补景结果。
                    for scene in global_order:
                        if (
                            scene.bounds[2] <= block_bounds[0]
                            or scene.bounds[0] >= block_bounds[2]
                            or scene.bounds[3] <= block_bounds[1]
                            or scene.bounds[1] >= block_bounds[3]
                        ):
                            continue
                        vrt = vrt_lookup[scene.scene_id]
                        raw = vrt.read(
                            source_band_indexes(config),
                            window=window,
                            masked=True,
                        ).astype(np.float32).filled(np.nan)
                        reflectance, coverage, clear_valid, cloud = _source_masks(raw, config)
                        any_coverage |= coverage
                        any_cloud |= cloud

                        fallback = (selected_id == 0) & clear_valid
                        primary = (primary_map == scene.scene_id) & clear_valid
                        take = fallback | primary
                        if np.any(take):
                            selected_reflectance[:, take] = reflectance[:, take]
                            selected_id[take] = scene.scene_id
                            selected_rad[take] = scene.radiometric_score

                    indices = calculate_final_indices(selected_reflectance)
                    source_band = np.where(selected_id > 0, selected_id, np.nan).astype(np.float32)
                    quality_band = selected_rad.copy()
                    missing = selected_id == 0
                    quality_band[missing & any_cloud] = -1.0
                    quality_band[missing & any_coverage & ~any_cloud] = -2.0
                    block = np.concatenate(
                        [indices, source_band[np.newaxis, ...], quality_band[np.newaxis, ...]],
                        axis=0,
                    )
                    dst.write(block.astype(np.float32), window=window)

                processed_rows += curr_h
                logging.info(f"        -> 已写入 {processed_rows}/{height} 行")

        temporary_path.replace(output_path)
    finally:
        # 中途异常时也要先关闭 VRT，再关闭其依赖的原始数据集。
        for vrt in locals().get("vrt_lookup", {}).values():
            try:
                vrt.close()
            except Exception:
                pass
        for src in sources:
            src.close()

    return {
        "mosaic_path": str(output_path),
        "width": width,
        "height": height,
        "source_count": len(scenes),
        "primary_counts": primary_counts,
        "source_manifest": source_manifest,
    }
