"""按行政区边界批量裁切每月的 9 波段光学镶嵌影像。

本脚本用于解决 ``Optical_Mosaic_out_*.tif`` 整幅影像过大、在 GIS 软件中
浏览卡顿的问题。裁切过程按小窗口读写，不会把 9 个波段一次性全部载入内存；
输出仍保留原影像的坐标系、分辨率、波段顺序、波段名称和 NoData。

普通使用只需要修改下方“用户手动配置区”，然后在项目根目录运行：

    python index_calcu_nonAgri\\clip_monthly_mosaics.py

默认会处理 4—10 月全部 ``Optical_Mosaic_out_*.tif``。输出 TIFF 使用分块压缩，
并建立内部金字塔，使其在 ArcGIS/QGIS 中缩放和平移时更加流畅。
"""
from __future__ import annotations

import math
import re
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import WindowError
from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import Window


# ==================== 用户手动配置区 ====================
# 可填写相对项目根目录的路径，也可以填写绝对路径。
# 使用相对路径不会绑定 F: 盘；移动硬盘换盘符后无需修改。
MANUAL_INPUT_DIR = r"out_nonAgri\v2_corrected\process"
MANUAL_OUTPUT_DIR = r"out_nonAgri\v2_corrected\clip\三宫乡"
MANUAL_BOUNDARY_SHP = r"shp\clip\三宫乡边界.shp"

# 只处理符合该规则的 TIFF；默认匹配 4—10 月的月度镶嵌。
MANUAL_INPUT_GLOB = "Optical_Mosaic_out_*.tif"
# 例如 4 月输出为 Optical_Mosaic_out_4_三宫乡.tif。
MANUAL_OUTPUT_SUFFIX = "_三宫乡"

# 已有同名结果时默认跳过，避免误覆盖。确需重做时改为 True。
MANUAL_OVERWRITE_EXISTING = False
# 当前项目的光学镶嵌应为 9 波段。设为 None 可关闭波段数检查。
MANUAL_EXPECTED_BANDS: int | None = 9

# 512 像元分块可控制内存占用，并改善 GIS 的局部读取速度。
# 该值必须是不小于 16 的 16 倍数，一般无需修改。
MANUAL_BLOCK_SIZE = 512
MANUAL_COMPRESSION = "lzw"

# 金字塔只用于加速 GIS 显示，不改变原始分辨率数据。建议保持开启。
MANUAL_BUILD_OVERVIEWS = True
MANUAL_OVERVIEW_FACTORS = [2, 4, 8, 16, 32]

# None 表示优先沿用输入 NoData；若输入未定义，浮点影像用 NaN，整数影像用 0。
# 当前 9 波段指数镶嵌本身使用 NaN，因此通常不需要修改。
MANUAL_OUTPUT_NODATA: float | None = None
# ========================================================


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_path(value: str | Path) -> Path:
    """解析用户路径；相对路径始终以项目根目录为基准。"""
    text = str(value).strip()
    if not text:
        raise ValueError("配置中的路径不能为空。")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _load_boundary(shp_path: Path) -> gpd.GeoDataFrame:
    """读取并检查裁切边界，避免无投影或无效几何产生错误结果。"""
    if not shp_path.is_file():
        raise FileNotFoundError(f"裁切边界不存在：{shp_path}")

    boundary = gpd.read_file(shp_path)
    boundary = boundary.loc[
        boundary.geometry.notna() & ~boundary.geometry.is_empty
    ].copy()
    if boundary.empty:
        raise ValueError(f"裁切边界中没有可用几何：{shp_path}")
    if boundary.crs is None:
        raise ValueError(
            f"裁切边界缺少坐标系：{shp_path}\n"
            "请先在 GIS 中为 SHP 正确定义投影，不能仅凭坐标数值猜测。"
        )

    invalid_count = int((~boundary.geometry.is_valid).sum())
    if invalid_count:
        raise ValueError(
            f"裁切边界含 {invalid_count} 个无效几何。"
            "请先在 GIS 中运行“修复几何”，以免边界附近被错误裁切。"
        )
    return boundary


def _discover_inputs(input_dir: Path, file_glob: str) -> list[Path]:
    """查找月度 TIFF，并尽量按文件名中的月份自然排序。"""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"输入目录不存在：{input_dir}")
    if not file_glob.strip():
        raise ValueError("MANUAL_INPUT_GLOB 不能为空。")

    files = [
        path.resolve()
        for path in input_dir.glob(file_glob)
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    ]

    def month_sort_key(path: Path) -> tuple[int, str]:
        match = re.search(r"_(10|[1-9])$", path.stem)
        month = int(match.group(1)) if match else 99
        return month, path.name.lower()

    return sorted(set(files), key=month_sort_key)


def _choose_output_nodata(src: rasterio.io.DatasetReader) -> float | int:
    """选择输出 NoData，并检查该值是否能由输入数据类型表示。"""
    dtype_names = set(src.dtypes)
    if len(dtype_names) != 1:
        raise ValueError(f"同一 TIFF 的波段数据类型不一致：{sorted(dtype_names)}")
    dtype = np.dtype(src.dtypes[0])

    if MANUAL_OUTPUT_NODATA is not None:
        nodata: float | int = MANUAL_OUTPUT_NODATA
    elif src.nodata is not None:
        nodata = src.nodata
    elif np.issubdtype(dtype, np.floating):
        nodata = float("nan")
    else:
        nodata = 0

    if np.issubdtype(dtype, np.integer):
        if not np.isfinite(nodata) or not float(nodata).is_integer():
            raise ValueError(f"整数影像不能使用 NoData={nodata!r}。")
        limits = np.iinfo(dtype)
        if not limits.min <= int(nodata) <= limits.max:
            raise ValueError(
                f"NoData={nodata!r} 超出 {dtype.name} 的取值范围 "
                f"[{limits.min}, {limits.max}]。"
            )
        return int(nodata)

    return float(nodata)


def _copy_metadata(
    src: rasterio.io.DatasetReader,
    dst: rasterio.io.DatasetWriter,
    boundary_name: str,
) -> None:
    """保留后续识别波段含义所需的标签、波段名称、比例和单位。"""
    source_tags = src.tags()
    if source_tags:
        dst.update_tags(**source_tags)
    dst.update_tags(
        clip_shp=boundary_name,
        clip_mode="polygon_mask_blockwise",
    )

    for band_index in range(1, src.count + 1):
        description = src.descriptions[band_index - 1]
        if description:
            dst.set_band_description(band_index, description)
        band_tags = src.tags(band_index)
        if band_tags:
            dst.update_tags(band_index, **band_tags)

    # 比例、偏移和单位可能影响 GIS 中显示的实际数值，存在时一并保留。
    if src.scales:
        dst.scales = src.scales
    if src.offsets:
        dst.offsets = src.offsets
    if src.units and any(unit is not None for unit in src.units):
        dst.units = src.units


def _iter_blocks(width: int, height: int, block_size: int):
    """按固定大小生成输出窗口，边缘窗口自动缩小。"""
    for row_off in range(0, height, block_size):
        for col_off in range(0, width, block_size):
            yield Window(
                col_off=col_off,
                row_off=row_off,
                width=min(block_size, width - col_off),
                height=min(block_size, height - row_off),
            )


def _clip_one_raster(
    input_path: Path,
    output_path: Path,
    boundary: gpd.GeoDataFrame,
    boundary_path: Path,
) -> None:
    """将一幅多波段影像按边界分块裁切，并写为适合 GIS 浏览的 TIFF。"""
    if output_path == input_path:
        raise ValueError(
            "输出文件与输入文件相同。请修改 MANUAL_OUTPUT_DIR 或 "
            "MANUAL_OUTPUT_SUFFIX，避免覆盖巨幅原图。"
        )

    temporary_path = output_path.with_name(f"{output_path.stem}.part.tif")
    started_at = time.perf_counter()

    try:
        with rasterio.open(input_path) as src:
            if src.crs is None:
                raise ValueError(f"输入影像缺少坐标系：{input_path}")
            if MANUAL_EXPECTED_BANDS is not None and src.count != MANUAL_EXPECTED_BANDS:
                raise ValueError(
                    f"输入影像应为 {MANUAL_EXPECTED_BANDS} 波段，实际为 {src.count} 波段："
                    f"{input_path}"
                )

            # 每期影像都单独投影边界，避免不同 CRS 时直接套用坐标导致位置错误。
            raster_boundary = boundary.to_crs(src.crs)
            geometries = [
                geometry.__geo_interface__
                for geometry in raster_boundary.geometry
                if geometry is not None and not geometry.is_empty
            ]
            try:
                clip_window = geometry_window(src, geometries)
            except WindowError as exc:
                raise ValueError(
                    f"裁切边界与影像没有重叠：{input_path.name}\n"
                    f"影像范围：{tuple(round(value, 3) for value in src.bounds)}"
                ) from exc

            # geometry_window 返回覆盖边界的整数像元窗口，因此输出网格与原图严格对齐。
            clip_window = Window(
                int(clip_window.col_off),
                int(clip_window.row_off),
                int(clip_window.width),
                int(clip_window.height),
            )
            output_transform = src.window_transform(clip_window)
            output_nodata = _choose_output_nodata(src)

            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                width=int(clip_window.width),
                height=int(clip_window.height),
                transform=output_transform,
                nodata=output_nodata,
                tiled=True,
                blockxsize=MANUAL_BLOCK_SIZE,
                blockysize=MANUAL_BLOCK_SIZE,
                compress=MANUAL_COMPRESSION,
                BIGTIFF="IF_SAFER",
                predictor=3 if np.issubdtype(np.dtype(src.dtypes[0]), np.floating) else 2,
            )

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(temporary_path, "w", **profile) as dst:
                _copy_metadata(src, dst, boundary_path.name)

                total_blocks = math.ceil(dst.width / MANUAL_BLOCK_SIZE) * math.ceil(
                    dst.height / MANUAL_BLOCK_SIZE
                )
                report_every = max(1, total_blocks // 10)

                for block_number, output_window in enumerate(
                    _iter_blocks(dst.width, dst.height, MANUAL_BLOCK_SIZE), start=1
                ):
                    source_window = Window(
                        col_off=clip_window.col_off + output_window.col_off,
                        row_off=clip_window.row_off + output_window.row_off,
                        width=output_window.width,
                        height=output_window.height,
                    )

                    # masked=True 同时尊重原 TIFF 的 NoData 和内部掩膜。
                    data = src.read(window=source_window, masked=True).filled(output_nodata)
                    outside_boundary = geometry_mask(
                        geometries,
                        out_shape=(int(output_window.height), int(output_window.width)),
                        transform=dst.window_transform(output_window),
                        invert=False,
                        all_touched=False,
                    )
                    data[:, outside_boundary] = output_nodata
                    dst.write(data, window=output_window)

                    if block_number % report_every == 0 or block_number == total_blocks:
                        percent = block_number / total_blocks * 100.0
                        print(f"      裁切进度：{percent:5.1f}% ({block_number}/{total_blocks})")

                if MANUAL_BUILD_OVERVIEWS:
                    overview_factors = [
                        factor
                        for factor in MANUAL_OVERVIEW_FACTORS
                        if isinstance(factor, int)
                        and factor > 1
                        and factor < min(dst.width, dst.height)
                    ]
                    if overview_factors:
                        print(f"      正在建立 GIS 显示金字塔：{overview_factors}")
                        dst.build_overviews(overview_factors, Resampling.average)
                        dst.update_tags(ns="rio_overview", resampling="average")

        # 完整写完后才替换正式结果，避免中途报错留下一个看似完成的 TIFF。
        temporary_path.replace(output_path)
    except Exception:
        if temporary_path.is_file():
            # 这里只清理本次任务唯一、路径明确的临时文件，不会批量删除任何内容。
            temporary_path.unlink()
        raise

    elapsed = time.perf_counter() - started_at
    size_gb = output_path.stat().st_size / (1024**3)
    print(f"      完成：{output_path.name} | {size_gb:.2f} GB | {elapsed / 60:.1f} 分钟")


def _validate_manual_settings() -> None:
    """尽早发现容易误填的性能参数，避免长时间运行后才报错。"""
    if MANUAL_BLOCK_SIZE < 16 or MANUAL_BLOCK_SIZE % 16 != 0:
        raise ValueError("MANUAL_BLOCK_SIZE 必须是不小于 16 的 16 倍数，例如 256 或 512。")
    if not MANUAL_OUTPUT_SUFFIX.strip():
        print("[提醒] 输出后缀为空，请确认输出目录与输入目录不同。")


def main() -> None:
    """读取顶部手动配置，依次裁切发现的全部月度影像。"""
    _validate_manual_settings()
    input_dir = _resolve_path(MANUAL_INPUT_DIR)
    output_dir = _resolve_path(MANUAL_OUTPUT_DIR)
    boundary_path = _resolve_path(MANUAL_BOUNDARY_SHP)
    boundary = _load_boundary(boundary_path)
    input_files = _discover_inputs(input_dir, MANUAL_INPUT_GLOB)

    if not input_files:
        raise FileNotFoundError(
            f"没有找到待裁切 TIFF：{input_dir / MANUAL_INPUT_GLOB}\n"
            "请检查 MANUAL_INPUT_DIR 和 MANUAL_INPUT_GLOB。"
        )

    print("=" * 72)
    print("月度 9 波段光学镶嵌裁切")
    print(f"输入目录：{input_dir}")
    print(f"裁切边界：{boundary_path}")
    print(f"输出目录：{output_dir}")
    print(f"发现影像：{len(input_files)} 幅")
    print("=" * 72)

    completed = 0
    skipped = 0
    for index, input_path in enumerate(input_files, start=1):
        output_path = output_dir / f"{input_path.stem}{MANUAL_OUTPUT_SUFFIX}.tif"
        print(f"[{index}/{len(input_files)}] {input_path.name}")
        if output_path.exists() and not MANUAL_OVERWRITE_EXISTING:
            print(f"      [跳过] 已存在：{output_path}")
            skipped += 1
            continue
        _clip_one_raster(input_path, output_path, boundary, boundary_path)
        completed += 1

    print("=" * 72)
    print(f"全部处理结束：新生成 {completed} 幅，跳过 {skipped} 幅。")
    print(f"结果目录：{output_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[错误] {exc}")
        raise SystemExit(1) from exc
