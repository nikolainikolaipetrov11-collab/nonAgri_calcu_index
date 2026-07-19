"""
    用于计算纹理指数
    extract_texture.py
"""
import os
import glob
import json
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from skimage.feature import local_binary_pattern
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_config import CONFIG
from feature_schema import (
    CALC_VERSION,
    TEXTURE_FEATURES,
    TEXTURE_QUALITY_FIELDS,
    validate_schema,
)

CONFIG.ensure_runtime_dirs()

PROCESS_DIR = str(CONFIG.date_process_dir)
OUT_DIR = str(CONFIG.feature_calc_dir)
SHP_PATH = str(CONFIG.parcel_shp)

MAX_WORKERS = CONFIG.get("processing", "max_workers")
FULL_MONTHS = [int(month) for month in CONFIG.get("processing", "full_months")]
MIN_TEXTURE_PIXELS = max(9, int(CONFIG.get("texture", "min_pixels")))
TEXTURE_LEVELS = int(np.clip(CONFIG.get("texture", "levels"), 8, 256))
TEXTURE_DISTANCES = [int(value) for value in CONFIG.get("texture", "distances")]

validate_schema(FULL_MONTHS)


def _paired_slices(shape, row_offset, col_offset):
    """返回一对不越界切片，用于只统计两端都在有效地块内的像元对。"""
    height, width = shape
    row_a = slice(max(0, -row_offset), min(height, height - row_offset))
    row_b = slice(max(0, row_offset), min(height, height + row_offset))
    col_a = slice(max(0, -col_offset), min(width, width - col_offset))
    col_b = slice(max(0, col_offset), min(width, width + col_offset))
    return (row_a, col_a), (row_b, col_b)


def _masked_glcm_properties(img_quantized, valid_mask):
    """计算掩膜 GLCM；地块外背景以及跨越地块边界的像元对完全不参与。"""
    contrasts = []
    correlations = []
    level_values = np.arange(TEXTURE_LEVELS, dtype=np.float64)
    ii, jj = np.meshgrid(level_values, level_values, indexing="ij")

    for distance in TEXTURE_DISTANCES:
        offsets = [(0, distance), (distance, distance), (distance, 0), (distance, -distance)]
        for row_offset, col_offset in offsets:
            slice_a, slice_b = _paired_slices(img_quantized.shape, row_offset, col_offset)
            valid_pairs = valid_mask[slice_a] & valid_mask[slice_b]
            if not np.any(valid_pairs):
                continue

            values_a = img_quantized[slice_a][valid_pairs].astype(np.int64)
            values_b = img_quantized[slice_b][valid_pairs].astype(np.int64)
            counts = np.bincount(
                values_a * TEXTURE_LEVELS + values_b,
                minlength=TEXTURE_LEVELS * TEXTURE_LEVELS,
            ).reshape(TEXTURE_LEVELS, TEXTURE_LEVELS)
            # 对称化后与原流程 symmetric=True 的含义一致。
            matrix = counts.astype(np.float64) + counts.T.astype(np.float64)
            total = matrix.sum()
            if total <= 0:
                continue
            probability = matrix / total
            contrasts.append(float(np.sum(probability * (ii - jj) ** 2)))

            mean_i = float(np.sum(probability * ii))
            mean_j = float(np.sum(probability * jj))
            std_i = float(np.sqrt(np.sum(probability * (ii - mean_i) ** 2)))
            std_j = float(np.sqrt(np.sum(probability * (jj - mean_j) ** 2)))
            if std_i <= 1e-12 or std_j <= 1e-12:
                correlations.append(1.0)
            else:
                correlations.append(
                    float(np.sum(probability * (ii - mean_i) * (jj - mean_j)) / (std_i * std_j))
                )

    if not contrasts:
        return np.nan, np.nan
    return float(np.mean(contrasts)), float(np.mean(correlations))


def _inner_valid_mask(valid_mask):
    """向内收缩 1 像元，保证 LBP 的 3x3 邻域全部位于有效地块内。"""
    height, width = valid_mask.shape
    inner = np.zeros_like(valid_mask, dtype=bool)
    if height < 3 or width < 3:
        return inner
    center = np.ones((height - 2, width - 2), dtype=bool)
    for row_offset in [-1, 0, 1]:
        for col_offset in [-1, 0, 1]:
            center &= valid_mask[
                1 + row_offset : height - 1 + row_offset,
                1 + col_offset : width - 1 + col_offset,
            ]
    inner[1:-1, 1:-1] = center
    return inner


def calculate_texture(img_2d, valid_mask=None):
    """在固定反射率分级下计算可跨地块、跨月份比较的掩膜纹理。"""
    if valid_mask is None:
        valid_mask = np.isfinite(img_2d)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(img_2d)

    valid_count = int(valid_mask.sum())
    empty = {"GLCcon": np.nan, "GLCcor": np.nan, "LBPvar": np.nan, "tex_n": valid_count, "tex_valid": 0.0}
    if valid_count < MIN_TEXTURE_PIXELS:
        return empty

    # NIR 已由光学脚本写成 0-1 反射率。采用固定分级而非每地块单独拉伸，
    # 防止低对比地块和高对比地块都被强制放大到相同的 0-255 范围。
    clipped = np.clip(np.nan_to_num(img_2d, nan=0.0), 0.0, 1.0)
    img_quantized = np.floor(clipped * (TEXTURE_LEVELS - 1)).astype(np.uint8)

    contrast, correlation = _masked_glcm_properties(img_quantized, valid_mask)
    inner_mask = _inner_valid_mask(valid_mask)
    if np.any(inner_mask):
        lbp = local_binary_pattern(img_quantized, 8, 1, method='uniform')
        lbp_variance = float(np.var(lbp[inner_mask]))
    else:
        lbp_variance = np.nan

    feature_values = [contrast, correlation, lbp_variance]
    valid_fraction = float(np.mean(np.isfinite(feature_values)))
    return {
        "GLCcon": contrast,
        "GLCcor": correlation,
        "LBPvar": lbp_variance,
        "tex_n": valid_count,
        "tex_valid": valid_fraction,
    }


def _extract_texture_chunk(args):
    gdf_chunk, tif_path = args
    results = []
    with rasterio.Env(NUM_THREADS='all_cpus', GDAL_CACHEMAX=512, GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',
                      CPL_DEBUG='OFF'):
        with rasterio.open(tif_path) as src:
            for _, row in gdf_chunk.iterrows():
                geom, pid = row.geometry, row.parcel_id
                if geom is None or geom.is_empty or not geom.is_valid:
                    # 与光学统计一致保留问题地块，纹理保持 NaN、有效率为 0。
                    results.append((pid, 0, 0.0, np.nan, np.nan, np.nan))
                    continue
                try:
                    out_image, _ = mask(src, [geom], crop=True, filled=False)
                    if out_image.shape[0] < 8:
                        results.append((pid, 0, 0.0, np.nan, np.nan, np.nan))
                        continue

                    img_2d = out_image[7]  # 第 8 波段为统一缩放后的 NIR 反射率
                    if np.all(img_2d.mask):
                        results.append((pid, 0, 0.0, np.nan, np.nan, np.nan))
                    else:
                        img_data = img_2d.filled(np.nan)
                        valid_mask = ~np.ma.getmaskarray(img_2d) & np.isfinite(img_data)
                        tex = calculate_texture(img_data, valid_mask)
                        results.append(
                            (
                                pid,
                                tex["tex_n"],
                                tex["tex_valid"],
                                tex["GLCcon"],
                                tex["GLCcor"],
                                tex["LBPvar"],
                            )
                        )
                except Exception:
                    results.append((pid, 0, 0.0, np.nan, np.nan, np.nan))
    return pd.DataFrame(
        results,
        columns=['parcel_id', *TEXTURE_QUALITY_FIELDS, *TEXTURE_FEATURES],
    )


def _texture_output_is_current(csv_path, source_metadata=None):
    path = Path(csv_path)
    metadata_path = path.with_suffix(".meta.json")
    if not path.exists() or path.stat().st_size == 0 or not metadata_path.exists():
        return False
    try:
        columns = pd.read_csv(path, nrows=0).columns.tolist()
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    parameters_current = (
        columns == ['parcel_id', *TEXTURE_QUALITY_FIELDS, *TEXTURE_FEATURES]
        and metadata.get("calc_version") == CALC_VERSION
        and metadata.get("levels") == TEXTURE_LEVELS
        and metadata.get("distances") == TEXTURE_DISTANCES
        and metadata.get("min_pixels") == MIN_TEXTURE_PIXELS
    )
    if not parameters_current:
        return False
    if source_metadata:
        return all(metadata.get(key) == value for key, value in source_metadata.items())
    return True


def extract_monthly_textures(
    shp_path=None,
    process_dir=None,
    out_dir=None,
    months=None,
    source_metadata_factory=None,
):
    """从共享镶嵌中为指定 shp 提取纹理，输出到当前版本目录。"""
    shp_path = str(shp_path or SHP_PATH)
    process_dir = str(process_dir or PROCESS_DIR)
    out_dir = str(out_dir or OUT_DIR)
    run_months = {int(month) for month in (months or FULL_MONTHS)}

    print("=" * 65)
    print(f"启动高阶空间纹理提取引擎 (全域防撞版 | 进程数: {MAX_WORKERS})")
    print("=" * 65)
    print(f"地块矢量 shp: {shp_path}")
    print(f"共享镶嵌 tif 读取目录: {process_dir}")
    print(f"当前版本纹理 CSV 输出目录: {out_dir}")

    errors = []
    if not Path(shp_path).is_file():
        errors.append(f"地块矢量 shp 不存在：{shp_path}")
    if not Path(process_dir).is_dir():
        errors.append(f"共享镶嵌目录不存在：{process_dir}")
    if errors:
        print(CONFIG.format_errors("启动失败：必要输入路径不完整。", errors))
        return

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    gdf = gpd.read_file(shp_path)
    if "parcel_id" not in gdf.columns:
        raise ValueError(f"地块矢量缺少 parcel_id 字段：{shp_path}")
    duplicate_count = int(gdf["parcel_id"].duplicated().sum())
    if duplicate_count:
        raise ValueError(f"地块矢量存在 {duplicate_count} 个重复 parcel_id，请先修正编号。")
    mosaic_tifs = sorted(glob.glob(os.path.join(process_dir, 'Optical_Mosaic_out_*.tif')))

    if not mosaic_tifs:
        print(f"未发现光学镶嵌 tif：{os.path.join(process_dir, 'Optical_Mosaic_out_*.tif')}")
        print("请先运行 fenqutongji_nonAgri.py 生成 Optical_Mosaic_out_月份.tif。")
        return

    for tif_path in mosaic_tifs:
        month_str = os.path.basename(tif_path).replace('Optical_Mosaic_', '').replace('.tif', '')
        try:
            month = int(month_str.replace("out_", ""))
        except ValueError:
            print(f"[跳过] 无法识别镶嵌月份：{tif_path}")
            continue
        if month not in run_months:
            continue
        out_csv = os.path.join(out_dir, f"Texture_Features_{month_str}.csv")
        source_metadata = (
            source_metadata_factory(month, Path(tif_path))
            if source_metadata_factory is not None
            else None
        )

        if _texture_output_is_current(out_csv, source_metadata):
            print(f"\n>>> [跳过] 月份 {month_str} 的 v4 纹理和版本元数据均完整。")
            continue

        print(f"\n>>> 正在挖掘纹理特征: 月份 {month_str}...")
        with rasterio.open(tif_path) as src:
            if gdf.crs != src.crs:
                gdf_aligned = gdf.to_crs(src.crs)
            else:
                gdf_aligned = gdf

        num_chunks = MAX_WORKERS * 4
        chunks = np.array_split(gdf_aligned, num_chunks)
        tasks = [(chunk, tif_path) for chunk in chunks]

        df_list = []
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            for i, df_res in enumerate(executor.map(_extract_texture_chunk, tasks), 1):
                df_list.append(df_res)

        df_texture = pd.concat(df_list, ignore_index=True)
        df_texture = df_texture[['parcel_id', *TEXTURE_QUALITY_FIELDS, *TEXTURE_FEATURES]]
        df_texture.to_csv(out_csv, index=False, encoding='utf-8-sig')
        metadata = {
            "calc_version": CALC_VERSION,
            "quantization": "fixed_nir_reflectance_0_1",
            "levels": TEXTURE_LEVELS,
            "distances": TEXTURE_DISTANCES,
            "min_pixels": MIN_TEXTURE_PIXELS,
            "row_count": int(len(df_texture)),
            "quality_fields": TEXTURE_QUALITY_FIELDS,
            "feature_count": len(TEXTURE_FEATURES),
            "features": TEXTURE_FEATURES,
        }
        # 与光学特征使用同一来源身份，保证纹理不会串到另一套 shp 版本。
        if source_metadata:
            metadata.update(source_metadata)
        Path(out_csv).with_suffix(".meta.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"  [√] 物理纹理特征已成功落盘 -> {out_csv}")


if __name__ == "__main__":
    extract_monthly_textures()
