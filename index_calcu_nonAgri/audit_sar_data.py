"""审计 4—10 月 SAR 栅格，为后续多源融合提供可靠的数据依据。

这个脚本只做只读检查，不计算正式 SAR 特征，也不会修改原始影像。它重点回答：

1. 七个月影像的投影、网格、波段数、数据类型是否一致；
2. 影像是否完整覆盖当前地块 SHP；
3. TIFF 是否记录了 HH、采集时间、NoData、单位、比例和偏移等元数据；
4. 像元值更像物理后向散射、线性功率，还是经过 0—255 拉伸的灰度；
5. 在真实地块范围内，各月像元分布是否存在明显差异或截断；
6. 下一步正式构建 SAR 特征前，还有哪些信息必须由数据提供方确认。

重要说明：
    影像数值范围只能提供“候选判断”，不能代替产品说明书。例如，负数浮点值可能
    是 dB，但只有 TIFF 标签或处理记录明确写出 dB/Sigma0/Gamma0 时，脚本才会把
    单位视为有证据。对于 Byte 影像，脚本会始终提示需要确认七个月是否使用同一个
    灰度映射，避免把每月独立拉伸的显示图误当成可比较的物理时序。

使用方法见项目根目录《SAR数据审计使用说明.md》。普通使用只需要修改下方
“用户手动配置区”的 MANUAL_SAR_ROOT，然后在项目根目录运行本脚本。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.windows import Window, bounds as window_bounds, from_bounds
from shapely.geometry import box


# 使用非交互后端，避免在无桌面环境或批量运行时弹出窗口。
matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402  必须在设置非交互后端后导入


# ==================== 用户手动配置区 ====================
# 只需把 MANUAL_SAR_ROOT 改成存放 4—10 月 SAR TIFF 的目录。
# 可以填写绝对路径，例如 r"D:\2025_04_10LT"；也可以填写相对项目根目录的路径。
# 脚本默认递归查找目录下所有 .tif/.tiff 文件，并从 pj_4_all.tif 这类文件名或
# 名为 4、5、...、10 的父目录中识别月份。
MANUAL_SAR_ROOT = r"D:/2025_04_10LT"

# 默认使用项目当前正式地块。相对路径统一按项目根目录解析，不依赖移动硬盘盘符。
MANUAL_SHP_PATH = r"shp/index/dk.shp"

# 审计结果独立保存，不会直接进入正式业务特征目录。
MANUAL_OUTPUT_DIR = r"out_nonAgri/sar_audit"

# 递归文件匹配规则。若数据目录里还有无关 TIFF，可改成 "**/pj_*_all.tif"。
MANUAL_FILE_GLOB = "**/*.tif*"
MANUAL_MONTHS = [4, 5, 6, 7, 8, 9, 10]

# 下面是审计抽样参数。脚本不会整幅读入约 5.87 GB 的影像，而是在 SHP 覆盖范围内
# 均匀选取窗口，并且只保留地块多边形内部的像元。
MANUAL_MAX_WINDOWS = 64
MANUAL_WINDOW_SIZE = 512
MANUAL_MAX_SAMPLES = 500_000

# 预览图只用于人工查看，不参与任何定量计算。关闭后运行会更快一些。
MANUAL_WRITE_PREVIEWS = True
# ========================================================


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIDECAR_SUFFIXES = {
    ".xml",
    ".json",
    ".txt",
    ".hdr",
    ".dim",
    ".par",
    ".rsc",
    ".met",
    ".yaml",
    ".yml",
}
# 附属文件只读前 2 MB，防止误把大型二进制产品当文本全部载入内存。
SIDECAR_READ_LIMIT = 2 * 1024 * 1024
SIDECAR_FILE_LIMIT = 5_000
SIDECAR_TERM_PATTERNS = {
    "polar": r"(?i)(?:\bHH\b|polarization|polarisation|极化)",
    "sigma": r"(?i)(?:sigma[_\s-]*0|sigma\s*nought|σ\s*0)",
    "gamma": r"(?i)(?:gamma[_\s-]*0|gamma\s*nought|γ\s*0)",
    "decibel": r"(?i)(?:\bdB\b|decibel)",
    "calib": r"(?i)(?:radiometric\s*calibration|calibration|辐射定标|定标)",
    "terrain": r"(?i)(?:terrain\s*(?:correction|flattening)|orthorect|\bRTC\b|地形校正|正射校正)",
    "speckle": r"(?i)(?:speckle|refined\s*lee|lee\s*filter|斑点滤波|相干斑)",
    "inc_ang": r"(?i)(?:incidence\s*angle|local\s*incidence|入射角)",
    "acq_time": r"(?i)(?:acquisition\s*(?:date|time)|sensing\s*(?:date|time|start)|scene\s*(?:date|time)|采集时间|成像时间)",
    "nodata": r"(?i)(?:no[_\s-]*data|fill[_\s-]*value|无效值)",
    "scale": r"(?i)(?:scale[_\s-]*factor|reflectance[_\s-]*scale|比例因子)",
    "offset": r"(?i)(?:add[_\s-]*offset|offset[_\s-]*value|偏移量)",
    "lut": r"(?i)(?:lookup\s*table|look-up\s*table|\bLUT\b|查找表)",
}
SUMMARY_COLUMNS = [
    "file",
    "path",
    "month",
    "band",
    "size_gb",
    "quick_sig",
    "width",
    "height",
    "bands",
    "driver",
    "dtype",
    "px_x",
    "px_y",
    "crs_name",
    "same_crs",
    "grid_same",
    "grid_algn",
    "nodata",
    "scale",
    "offset",
    "unit",
    "band_desc",
    "has_cmap",
    "mask_flag",
    "overviews",
    "shp_full",
    "shp_part",
    "shp_out",
    "samp_n",
    "vld_pct",
    "min",
    "p01",
    "p05",
    "p50",
    "p95",
    "p99",
    "max",
    "mean",
    "std",
    "zero_pct",
    "neg_pct",
    "edge_lo",
    "edge_hi",
    "uniq_n",
    "data_kind",
    "pol_hint",
    "acq_date",
    "warn_cnt",
]


def _crs_label(crs: Any) -> str:
    """返回便于比较和阅读的坐标系名称，兼容 rasterio 与 pyproj CRS。"""
    if crs is None:
        return ""
    name = getattr(crs, "name", None)
    if name:
        return str(name)
    try:
        return str(crs.to_string())
    except AttributeError:
        return str(crs)


def _resolve_path(value: str | Path, *, allow_empty: bool = False) -> Path | None:
    """把用户路径解析成绝对路径；相对路径始终以项目根目录为基准。"""
    text = str(value).strip()
    if not text:
        if allow_empty:
            return None
        raise ValueError("路径为空。")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _parse_months(value: str) -> list[int]:
    """解析 4,5,...,10 形式的月份参数，并拒绝生长季之外的月份。"""
    try:
        months = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("月份必须使用逗号分隔的整数，例如 4,5,6,7,8,9,10。") from exc
    invalid = [month for month in months if month < 1 or month > 12]
    if not months or invalid:
        raise argparse.ArgumentTypeError(f"月份参数无效：{invalid or value}")
    return months


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="只读审计 SAR TIFF，不构建正式 SAR 特征。命令行参数会覆盖脚本顶部的手动配置。"
    )
    parser.add_argument("--sar-root", help="SAR TIFF 所在目录或单个 TIFF 文件。")
    parser.add_argument("--shp", help="用于限定审计范围的地块 SHP。")
    parser.add_argument("--out", help="审计报告输出目录。")
    parser.add_argument("--glob", dest="file_glob", help="递归文件匹配规则，例如 **/pj_*_all.tif。")
    parser.add_argument(
        "--months",
        type=_parse_months,
        help="需要检查的月份，例如 4,5,6,7,8,9,10。",
    )
    parser.add_argument("--max-windows", type=int, help="每景影像最多读取的抽样窗口数。")
    parser.add_argument("--window-size", type=int, help="抽样窗口边长，单位为像元。")
    parser.add_argument("--max-samples", type=int, help="每个波段最多保留的地块内样本像元数。")
    parser.add_argument("--no-preview", action="store_true", help="不生成低分辨率预览图。")
    return parser


def _detect_month(path: Path) -> int | None:
    """优先从文件名识别月份，避免把根目录 2025_04_10LT 错当成具体日期。"""
    stem = path.stem
    patterns = [
        r"(?i)(?:^|[_-])M?(10|[1-9])(?:[_-]|$)",
        r"(?i)month[_-]?(10|[1-9])",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, stem)
        if len(matches) == 1:
            return int(matches[0])
    if path.parent.name.isdigit():
        month = int(path.parent.name)
        if 1 <= month <= 12:
            return month
    return None


def _detect_date(path: Path, tags: dict[str, Any] | None = None) -> str:
    """只从文件名或明确的采集/成像标签中提取日期。

    不能扫描全部标签文本：GDAL/PROJ 标签可能带 EPSG 数据库发布日期，附属数据集标签
    也可能包含 ``D:\2025_04_10LT`` 这类目录名。它们都不是 SAR 采集日期。
    """

    def trusted_tag_values(value: Any) -> list[str]:
        found: list[str] = []
        if isinstance(value, dict):
            for key, item in value.items():
                normalized = re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_")
                trusted = any(
                    token in normalized
                    for token in [
                        "acquisition_date",
                        "acquisition_time",
                        "acq_date",
                        "acq_time",
                        "sensing_date",
                        "sensing_time",
                        "sensing_start",
                        "scene_date",
                        "scene_time",
                        "imaging_date",
                        "imaging_time",
                    ]
                )
                if trusted and not isinstance(item, (dict, list, tuple)):
                    found.append(str(item))
                found.extend(trusted_tag_values(item))
        elif isinstance(value, (list, tuple)):
            for item in value:
                found.extend(trusted_tag_values(item))
        return found

    candidates = [path.stem, *trusted_tag_values(tags or {})]
    patterns = [
        (r"(?<!\d)(20\d{6})(?!\d)", "%Y%m%d"),
        (r"(?<!\d)(20\d{2}[-_/]\d{2}[-_/]\d{2})(?!\d)", "%Y-%m-%d"),
    ]
    for text in candidates:
        for pattern, date_format in patterns:
            for match in re.findall(pattern, text):
                normalized = match.replace("_", "-").replace("/", "-")
                try:
                    parse_value = normalized.replace("-", "") if date_format == "%Y%m%d" else normalized
                    return datetime.strptime(parse_value, date_format).date().isoformat()
                except ValueError:
                    continue
    return ""


def _discover_sidecar_files(root: Path) -> tuple[list[Path], bool]:
    """发现可能保存产品、定标和极化信息的文本附属文件。"""
    if root.is_file():
        candidates = root.parent.glob(f"{root.stem}*")
    else:
        candidates = root.rglob("*")
    files: list[Path] = []
    truncated = False
    for path in candidates:
        if not path.is_file() or path.suffix.lower() not in SIDECAR_SUFFIXES:
            continue
        files.append(path.resolve())
        if len(files) >= SIDECAR_FILE_LIMIT:
            truncated = True
            break
    return sorted(set(files), key=lambda item: str(item).lower()), truncated


def _decode_sidecar(data: bytes) -> tuple[str, str]:
    """依次尝试遥感元数据常见编码；latin-1 只作最后的无损字节映射。"""
    for encoding in ["utf-8-sig", "gb18030", "utf-16", "latin-1"]:
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return "", "unknown"


def _scan_sidecars(root: Path) -> dict[str, Any]:
    """从附属文本中寻找 HH、定标、单位、入射角和处理步骤线索。"""
    files, truncated = _discover_sidecar_files(root)
    inventory: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    for path in files:
        size = path.stat().st_size
        try:
            with path.open("rb") as stream:
                raw = stream.read(SIDECAR_READ_LIMIT)
            text, encoding = _decode_sidecar(raw)
            readable = bool(text)
            error = ""
        except OSError as exc:
            text, encoding, readable = "", "", False
            error = f"{type(exc).__name__}: {exc}"
        inventory.append(
            {
                "path": str(path),
                "size_bytes": int(size),
                "read_bytes": int(min(size, SIDECAR_READ_LIMIT)),
                "encoding": encoding,
                "readable": readable,
                "truncated_content": bool(size > SIDECAR_READ_LIMIT),
                "error": error,
            }
        )
        if not readable:
            continue
        # 每个文件、每类关键词最多保留 20 条，防止 XML 重复节点把报告淹没。
        term_counts = {term: 0 for term in SIDECAR_TERM_PATTERNS}
        for line_number, line in enumerate(text.splitlines(), 1):
            clean_line = " ".join(line.strip().split())
            if not clean_line:
                continue
            for term, pattern in SIDECAR_TERM_PATTERNS.items():
                if term_counts[term] >= 20 or re.search(pattern, clean_line) is None:
                    continue
                term_counts[term] += 1
                hits.append(
                    {
                        "file": path.name,
                        "path": str(path),
                        "ext": path.suffix.lower(),
                        "size_kb": round(size / 1024.0, 3),
                        "term": term,
                        "line": line_number,
                        "text": clean_line[:500],
                    }
                )
    return {
        "file_count": len(files),
        "inventory_truncated": truncated,
        "inventory": inventory,
        "hits": hits,
    }


def _discover_rasters(root: Path, file_glob: str) -> list[Path]:
    """发现 TIFF；只返回文件，不读取或修改任何原始数据。"""
    if root.is_file():
        if root.suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError(f"指定文件不是 TIFF：{root}")
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"SAR 路径不存在：{root}")
    files = [
        path.resolve()
        for path in root.glob(file_glob)
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    ]
    return sorted(set(files), key=lambda item: str(item).lower())


def _quick_signature(path: Path, block_size: int = 1024 * 1024) -> str:
    """快速计算文件身份，不遍历数 GB 全文件；它用于发现换图，不是安全校验。"""
    stat = path.stat()
    digest = hashlib.sha256()
    digest.update(str(stat.st_size).encode("ascii"))
    digest.update(str(stat.st_mtime_ns).encode("ascii"))
    with path.open("rb") as stream:
        digest.update(stream.read(block_size))
        if stat.st_size > block_size:
            stream.seek(max(0, stat.st_size - block_size))
            digest.update(stream.read(block_size))
    return digest.hexdigest()[:16]


def _json_safe(value: Any) -> Any:
    """把 rasterio/numpy 对象转换成 JSON 可以稳定保存的基础类型。"""
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        result = float(value)
        return result if math.isfinite(result) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def _load_shp(shp_path: Path) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """读取并检查地块；修复副本只用于审计掩膜，不会写回原 SHP。"""
    if not shp_path.is_file():
        raise FileNotFoundError(f"找不到地块 SHP：{shp_path}")
    gdf = gpd.read_file(shp_path)
    if gdf.empty:
        raise ValueError(f"地块 SHP 为空：{shp_path}")
    if gdf.crs is None:
        raise ValueError(f"地块 SHP 没有坐标系，无法与 SAR 判断覆盖关系：{shp_path}")

    missing_geom = gdf.geometry.isna() | gdf.geometry.is_empty
    invalid_geom = ~gdf.geometry.is_valid & ~missing_geom
    usable = gdf.loc[~missing_geom].copy()
    if usable.empty:
        raise ValueError("地块 SHP 没有可用于审计的几何。")
    if invalid_geom.any():
        # make_valid 只作用于内存副本，使少量无效地块不会中断整批数据审计。
        usable.geometry = usable.geometry.make_valid()
        usable = usable.loc[~usable.geometry.isna() & ~usable.geometry.is_empty].copy()

    info = {
        "path": str(shp_path),
        "feature_count": int(len(gdf)),
        "usable_count": int(len(usable)),
        "missing_geometry_count": int(missing_geom.sum()),
        "invalid_geometry_count": int(invalid_geom.sum()),
        "crs": gdf.crs.to_wkt(),
        "crs_name": _crs_label(gdf.crs),
        "bounds": [float(value) for value in usable.total_bounds],
    }
    return usable, info


def _align_shp(gdf: gpd.GeoDataFrame, raster_crs: Any) -> gpd.GeoDataFrame:
    """只在内存中转换 SHP；SAR 与 SHP 已同投影时不会发生重投影。"""
    if raster_crs is None:
        raise ValueError("SAR TIFF 没有坐标系，无法按 SHP 范围抽样。")
    if gdf.crs == raster_crs:
        return gdf
    return gdf.to_crs(raster_crs)


def _coverage_counts(gdf: gpd.GeoDataFrame, raster_bounds: Any) -> dict[str, Any]:
    """统计多少地块被完整覆盖、部分覆盖或完全不覆盖。"""
    raster_box = box(*raster_bounds)
    try:
        fully = gdf.geometry.covered_by(raster_box)
    except AttributeError:
        fully = gdf.geometry.apply(raster_box.covers)
    intersects = gdf.geometry.intersects(raster_box)
    full_count = int(fully.sum())
    part_count = int((intersects & ~fully).sum())
    out_count = int((~intersects).sum())
    total = max(1, len(gdf))
    return {
        "full_count": full_count,
        "partial_count": part_count,
        "outside_count": out_count,
        "full_ratio": full_count / total,
        "partial_ratio": part_count / total,
        "outside_ratio": out_count / total,
    }


def _candidate_windows(
    src: rasterio.io.DatasetReader,
    gdf: gpd.GeoDataFrame,
    max_windows: int,
    window_size: int,
) -> list[Window]:
    """组合均匀网格和地块内部点选择窗口，兼顾空间代表性与稳定取样。"""
    shp_bounds = gdf.total_bounds
    left = max(float(src.bounds.left), float(shp_bounds[0]))
    bottom = max(float(src.bounds.bottom), float(shp_bounds[1]))
    right = min(float(src.bounds.right), float(shp_bounds[2]))
    top = min(float(src.bounds.top), float(shp_bounds[3]))
    if left >= right or bottom >= top:
        return []

    grid_budget = max(1, max_windows // 2)
    side = max(1, int(math.ceil(math.sqrt(grid_budget))))
    xs = np.linspace(left, right, side + 2)[1:-1]
    ys = np.linspace(bottom, top, side + 2)[1:-1]
    windows: list[Window] = []
    seen: set[tuple[int, int, int, int]] = set()
    half = window_size // 2

    def add_window(x: float, y: float) -> None:
        if len(windows) >= max_windows:
            return
        row, col = src.index(float(x), float(y))
        col_off = max(0, min(src.width - 1, col - half))
        row_off = max(0, min(src.height - 1, row - half))
        width = min(window_size, src.width - col_off)
        height = min(window_size, src.height - row_off)
        if width <= 0 or height <= 0:
            return
        key = (int(col_off), int(row_off), int(width), int(height))
        if key in seen:
            return
        seen.add(key)
        windows.append(Window(*key))

    for y in ys:
        for x in xs:
            add_window(float(x), float(y))
            if len(windows) >= grid_budget:
                break
        if len(windows) >= grid_budget:
            break

    # 均匀网格有可能落在地块稀疏区。代表点一定位于真实地块内部，用它补足窗口，
    # 可以避免“影像明明覆盖地块，但审计没有抽到任何地块像元”的假失败。
    representative_points = gdf.geometry.representative_point()
    remaining = max_windows - len(windows)
    if remaining > 0 and len(representative_points):
        indexes = np.linspace(0, len(representative_points) - 1, min(remaining, len(representative_points)))
        for index in np.unique(indexes.astype(int)):
            point = representative_points.iloc[int(index)]
            add_window(float(point.x), float(point.y))
    return windows


def _query_geometries(gdf: gpd.GeoDataFrame, bounds_value: tuple[float, float, float, float]) -> list[Any]:
    """只取与当前小窗口相交的地块，减少几何掩膜计算量。"""
    query_box = box(*bounds_value)
    try:
        indexes = gdf.sindex.query(query_box, predicate="intersects")
        return [geom for geom in gdf.geometry.iloc[indexes] if geom is not None and not geom.is_empty]
    except Exception:
        return [geom for geom in gdf.loc[gdf.geometry.intersects(query_box), "geometry"]]


def _sample_band_in_shp(
    src: rasterio.io.DatasetReader,
    gdf: gpd.GeoDataFrame,
    band: int,
    max_windows: int,
    window_size: int,
    max_samples: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """在地块内部抽样；地块外背景和无效掩膜不会进入统计。"""
    windows = _candidate_windows(src, gdf, max_windows, window_size)
    per_window_cap = max(1_000, int(math.ceil(max_samples / max(1, len(windows)))))
    rng = np.random.default_rng(42)
    samples: list[np.ndarray] = []
    raw_inside_count = 0
    valid_count = 0
    windows_with_parcels = 0

    for window in windows:
        geoms = _query_geometries(gdf, window_bounds(window, src.transform))
        if not geoms:
            continue
        windows_with_parcels += 1
        data = src.read(band, window=window, masked=True)
        polygon_mask = geometry_mask(
            [geom.__geo_interface__ for geom in geoms],
            out_shape=data.shape,
            transform=src.window_transform(window),
            invert=True,
            all_touched=False,
        )
        base_mask = ~np.ma.getmaskarray(data)
        raw_inside_count += int(polygon_mask.sum())
        valid = polygon_mask & base_mask
        values = np.asarray(data.data)[valid]
        if np.issubdtype(values.dtype, np.floating):
            values = values[np.isfinite(values)]
        valid_count += int(values.size)
        if values.size > per_window_cap:
            indexes = rng.choice(values.size, size=per_window_cap, replace=False)
            values = values[indexes]
        if values.size:
            samples.append(np.asarray(values))

    if samples:
        combined = np.concatenate(samples)
        if combined.size > max_samples:
            indexes = rng.choice(combined.size, size=max_samples, replace=False)
            combined = combined[indexes]
    else:
        combined = np.array([], dtype=np.float64)

    info = {
        "candidate_window_count": int(len(windows)),
        "windows_with_parcels": int(windows_with_parcels),
        "inside_pixel_count_before_raster_mask": int(raw_inside_count),
        "valid_pixel_count_before_sample_cap": int(valid_count),
        "sample_count": int(combined.size),
        "valid_ratio_in_sample_windows": (
            float(valid_count / raw_inside_count) if raw_inside_count else 0.0
        ),
    }
    return combined, info


def _band_statistics(values: np.ndarray, dtype_name: str) -> dict[str, Any]:
    """计算抽样统计；分位数比单纯最小最大值更适合识别拉伸和极端值。"""
    if values.size == 0:
        return {
            key: None
            for key in [
                "min",
                "p01",
                "p05",
                "p50",
                "p95",
                "p99",
                "max",
                "mean",
                "std",
                "zero_pct",
                "neg_pct",
                "edge_lo",
                "edge_hi",
                "uniq_n",
            ]
        }

    numeric = values.astype(np.float64, copy=False)
    quantiles = np.quantile(numeric, [0.01, 0.05, 0.50, 0.95, 0.99])
    dtype = np.dtype(dtype_name)
    edge_lo: float | None = None
    edge_hi: float | None = None
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        edge_lo = float(np.mean(numeric == info.min) * 100.0)
        edge_hi = float(np.mean(numeric == info.max) * 100.0)

    unique_count = int(np.unique(values).size)
    return {
        "min": float(np.min(numeric)),
        "p01": float(quantiles[0]),
        "p05": float(quantiles[1]),
        "p50": float(quantiles[2]),
        "p95": float(quantiles[3]),
        "p99": float(quantiles[4]),
        "max": float(np.max(numeric)),
        "mean": float(np.mean(numeric)),
        "std": float(np.std(numeric)),
        "zero_pct": float(np.mean(numeric == 0) * 100.0),
        "neg_pct": float(np.mean(numeric < 0) * 100.0),
        "edge_lo": edge_lo,
        "edge_hi": edge_hi,
        "uniq_n": unique_count,
    }


def _flatten_metadata_text(*items: Any) -> str:
    return " ".join(json.dumps(_json_safe(item), ensure_ascii=False) for item in items).lower()


def _infer_data_kind(
    dtype_name: str,
    stats: dict[str, Any],
    unit: str,
    description: str,
    tags: dict[str, Any],
    has_colormap: bool,
) -> tuple[str, bool, str]:
    """给出保守的数值类型候选；第三个返回值是极化提示而非最终证明。"""
    text = _flatten_metadata_text(unit, description, tags)
    unit_text = unit.strip().lower()
    # gray、DN、digital number 等虽然也是“单位字段”，却不能证明物理后向散射。
    # 只有明确指向 dB、Sigma0、Gamma0 或 backscatter 的描述才视为已有证据。
    unit_proven = any(
        token in unit_text for token in ["db", "decibel", "sigma", "gamma", "backscatter"]
    ) or any(
        token in text
        for token in ["sigma0", "sigma_0", "gamma0", "gamma_0", "decibel", "backscatter"]
    )
    pol_hint = "HH" if re.search(r"(?:^|[^a-z])hh(?:[^a-z]|$)", text) else ""
    dtype = np.dtype(dtype_name)
    p01 = stats.get("p01")
    p99 = stats.get("p99")

    if has_colormap:
        return "palette", unit_proven, pol_hint
    if dtype == np.dtype("uint8"):
        return "byte_gray", unit_proven, pol_hint
    if "db" in text or "decibel" in text:
        return "db_meta", unit_proven, pol_hint
    if any(token in text for token in ["sigma0", "sigma_0", "gamma0", "gamma_0"]):
        return "backscat", unit_proven, pol_hint
    if p01 is not None and p99 is not None and np.issubdtype(dtype, np.floating):
        if p01 < -1.0 and p99 < 50.0:
            return "db_guess", unit_proven, pol_hint
        if p01 >= 0.0 and p99 <= 5.0:
            return "linear_gss", unit_proven, pol_hint
    return "unknown", unit_proven, pol_hint


def _collect_tags(src: rasterio.io.DatasetReader, band: int) -> dict[str, Any]:
    """保存常见及驱动自定义标签域；日期、定标和极化信息可能藏在其中。"""
    result: dict[str, Any] = {
        "dataset": src.tags(),
        "band": src.tags(band),
    }
    namespaces = {"IMAGE_STRUCTURE", "TIFF", "RPC", "GEOLOCATION"}
    try:
        namespaces.update(src.tag_namespaces())
        namespaces.update(src.tag_namespaces(band))
    except Exception:
        pass
    for namespace in sorted(namespaces):
        try:
            tags = src.tags(ns=namespace)
        except Exception:
            tags = {}
        if tags:
            result[namespace] = tags
    return result


def _write_preview(
    src: rasterio.io.DatasetReader,
    gdf: gpd.GeoDataFrame,
    values: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    """生成仅供目视检查的低分辨率预览；显示拉伸绝不写回原始影像。"""
    left = max(float(src.bounds.left), float(gdf.total_bounds[0]))
    bottom = max(float(src.bounds.bottom), float(gdf.total_bounds[1]))
    right = min(float(src.bounds.right), float(gdf.total_bounds[2]))
    top = min(float(src.bounds.top), float(gdf.total_bounds[3]))
    if left >= right or bottom >= top:
        return

    raw_window = from_bounds(left, bottom, right, top, src.transform)
    raw_window = raw_window.round_offsets().round_lengths()
    if raw_window.width <= 0 or raw_window.height <= 0:
        return
    max_side = 1200
    scale = min(max_side / raw_window.width, max_side / raw_window.height, 1.0)
    out_width = max(1, int(raw_window.width * scale))
    out_height = max(1, int(raw_window.height * scale))
    overview = src.read(
        1,
        window=raw_window,
        out_shape=(out_height, out_width),
        masked=True,
        resampling=Resampling.average,
    ).astype(np.float32)
    finite = overview.compressed()
    if finite.size:
        low, high = np.quantile(finite, [0.02, 0.98])
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            low, high = float(np.min(finite)), float(np.max(finite) + 1.0)
    else:
        low, high = 0.0, 1.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].imshow(
        overview,
        cmap="gray",
        vmin=low,
        vmax=high,
        extent=(left, right, bottom, top),
        origin="upper",
    )
    axes[0].set_title("SHP-bounds preview (display stretch only)")
    axes[0].set_xlabel("X")
    axes[0].set_ylabel("Y")

    if values.size:
        axes[1].hist(values.astype(np.float64), bins=128, color="#4C78A8", alpha=0.9)
    axes[1].set_title("Sampled pixels inside parcels")
    axes[1].set_xlabel("Stored pixel value")
    axes[1].set_ylabel("Count")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _audit_raster(
    path: Path,
    month: int | None,
    shp: gpd.GeoDataFrame,
    shp_info: dict[str, Any],
    output_dir: Path,
    max_windows: int,
    window_size: int,
    max_samples: int,
    write_previews: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """审计一景 TIFF，返回 CSV 摘要、JSON 详情和 Byte 直方图。"""
    summary_rows: list[dict[str, Any]] = []
    histogram_rows: list[dict[str, Any]] = []
    file_warnings: list[str] = []
    file_size_gb = path.stat().st_size / (1024**3)
    quick_sig = _quick_signature(path)

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_CACHEMAX=512):
        with rasterio.open(path) as src:
            if src.crs is None:
                raise ValueError(f"TIFF 没有坐标系：{path}")
            aligned = _align_shp(shp, src.crs)
            coverage = _coverage_counts(aligned, src.bounds)
            same_crs = bool(shp.crs == src.crs)
            if coverage["outside_count"]:
                file_warnings.append(f"有 {coverage['outside_count']} 个地块完全不在影像内。")
            if coverage["partial_count"]:
                file_warnings.append(f"有 {coverage['partial_count']} 个地块只被部分覆盖。")
            if not same_crs:
                file_warnings.append("SAR 与 SHP 坐标系不同；本次仅在内存中重投影 SHP 后审计。")
            if src.nodata is None:
                file_warnings.append("TIFF 未声明 NoData，不能擅自把 0 当背景。")
            if src.count != 1:
                file_warnings.append(f"TIFF 有 {src.count} 个波段，不是预期的单 HH 波段。")

            dataset_tag_bundle = _collect_tags(src, 1)
            acquisition_date = _detect_date(path, dataset_tag_bundle)
            detail: dict[str, Any] = {
                "path": str(path),
                "file_name": path.name,
                "month": month,
                "detected_acquisition_date": acquisition_date,
                "size_bytes": int(path.stat().st_size),
                "size_gb": file_size_gb,
                "modified_time": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                "quick_signature": quick_sig,
                "driver": src.driver,
                "width": int(src.width),
                "height": int(src.height),
                "band_count": int(src.count),
                "dtypes": list(src.dtypes),
                "transform": list(src.transform),
                "pixel_size": [abs(float(src.transform.a)), abs(float(src.transform.e))],
                "bounds": [
                    float(src.bounds.left),
                    float(src.bounds.bottom),
                    float(src.bounds.right),
                    float(src.bounds.top),
                ],
                "crs": src.crs.to_wkt(),
                "crs_name": _crs_label(src.crs),
                "same_crs_as_shp": same_crs,
                "nodata": src.nodata,
                "profile": _json_safe(dict(src.profile)),
                "dataset_tags": dataset_tag_bundle,
                "coverage": coverage,
                "warnings": file_warnings,
                "bands": [],
            }

            for band in range(1, src.count + 1):
                tags = _collect_tags(src, band)
                values, sample_info = _sample_band_in_shp(
                    src,
                    aligned,
                    band,
                    max_windows,
                    window_size,
                    max_samples,
                )
                stats = _band_statistics(values, src.dtypes[band - 1])
                description = src.descriptions[band - 1] or ""
                unit = src.units[band - 1] or ""
                scale = float(src.scales[band - 1])
                offset = float(src.offsets[band - 1])
                try:
                    colormap = src.colormap(band)
                except (ValueError, IndexError):
                    colormap = None
                has_colormap = bool(colormap)
                data_kind, unit_proven, pol_hint = _infer_data_kind(
                    src.dtypes[band - 1],
                    stats,
                    unit,
                    description,
                    tags,
                    has_colormap,
                )

                warnings = list(file_warnings)
                if values.size == 0:
                    warnings.append("没有在抽样窗口的地块内部读取到有效像元。")
                if np.dtype(src.dtypes[band - 1]) == np.dtype("uint8"):
                    warnings.append("数据类型为 Byte；必须确认是否按统一 dB 范围量化到 0—255。")
                if not unit_proven:
                    warnings.append("TIFF 标签没有证明物理单位，不能把像元值直接解释为 dB/Sigma0/Gamma0。")
                if not pol_hint:
                    warnings.append("TIFF 标签没有明确证明该波段为 HH。")
                if not acquisition_date:
                    warnings.append("文件名和 TIFF 标签未提供可自动识别的采集日期。")
                if description.strip().lower() in {"", "band 1", "band1"}:
                    warnings.append("波段描述为空或只是 Band 1，缺少业务含义。")

                mask_flags = ",".join(flag.name for flag in src.mask_flag_enums[band - 1])
                overviews = ",".join(str(value) for value in src.overviews(band))
                band_detail = {
                    "band": band,
                    "description": description,
                    "unit": unit,
                    "scale": scale,
                    "offset": offset,
                    "dtype": src.dtypes[band - 1],
                    "color_interpretation": src.colorinterp[band - 1].name,
                    "has_colormap": has_colormap,
                    "mask_flags": mask_flags,
                    "overviews": src.overviews(band),
                    "block_shape": list(src.block_shapes[band - 1]),
                    "tags": tags,
                    "sample": sample_info,
                    "statistics": stats,
                    "data_kind_candidate": data_kind,
                    "unit_proven_by_metadata": unit_proven,
                    "polarization_hint": pol_hint,
                    "warnings": warnings,
                }
                detail["bands"].append(band_detail)

                row = {
                    "file": path.name,
                    "path": str(path),
                    "month": month,
                    "band": band,
                    "size_gb": file_size_gb,
                    "quick_sig": quick_sig,
                    "width": src.width,
                    "height": src.height,
                    "bands": src.count,
                    "driver": src.driver,
                    "dtype": src.dtypes[band - 1],
                    "px_x": abs(float(src.transform.a)),
                    "px_y": abs(float(src.transform.e)),
                    "crs_name": _crs_label(src.crs),
                    "same_crs": int(same_crs),
                    "grid_same": "",
                    "nodata": src.nodata,
                    "scale": scale,
                    "offset": offset,
                    "unit": unit,
                    "band_desc": description,
                    "has_cmap": int(has_colormap),
                    "mask_flag": mask_flags,
                    "overviews": overviews,
                    "shp_full": coverage["full_ratio"],
                    "shp_part": coverage["partial_ratio"],
                    "shp_out": coverage["outside_ratio"],
                    "samp_n": sample_info["sample_count"],
                    "vld_pct": sample_info["valid_ratio_in_sample_windows"] * 100.0,
                    **stats,
                    "data_kind": data_kind,
                    "pol_hint": pol_hint,
                    "acq_date": acquisition_date,
                    "warn_cnt": len(warnings),
                }
                summary_rows.append(row)

                if np.dtype(src.dtypes[band - 1]) == np.dtype("uint8") and values.size:
                    counts = np.bincount(values.astype(np.uint8), minlength=256)
                    total = int(counts.sum())
                    histogram_rows.extend(
                        {
                            "file": path.name,
                            "month": month,
                            "band": band,
                            "value": value,
                            "count": int(count),
                            "pct": float(count / total * 100.0) if total else 0.0,
                        }
                        for value, count in enumerate(counts)
                    )

                if write_previews and band == 1:
                    month_label = f"M{month:02d}" if month is not None else "Mxx"
                    safe_stem = re.sub(r"[^0-9A-Za-z_-]+", "_", path.stem)[:60]
                    preview_path = output_dir / f"preview_{month_label}_{safe_stem}.png"
                    _write_preview(
                        src,
                        aligned,
                        values,
                        preview_path,
                        f"{month_label} | {path.name} | stored dtype={src.dtypes[0]}",
                    )

    return summary_rows, detail, histogram_rows


def _grid_key(detail: dict[str, Any]) -> tuple[Any, ...]:
    """用于判断七个月是否具有完全相同的范围、尺寸和像元网格。"""
    return (
        detail.get("crs"),
        tuple(round(float(value), 9) for value in detail.get("transform", [])),
        detail.get("width"),
        detail.get("height"),
    )


def _grid_is_aligned(reference: dict[str, Any], current: dict[str, Any], tolerance: float = 1e-7) -> bool:
    """判断两个影像在重叠区域能否像元对齐；范围大小不同不影响这个判断。"""
    if reference.get("crs") != current.get("crs"):
        return False
    ref = [float(value) for value in reference.get("transform", [])]
    cur = [float(value) for value in current.get("transform", [])]
    if len(ref) < 6 or len(cur) < 6:
        return False
    # a/e 是像元大小，b/d 是旋转。它们必须一致；左上角坐标差必须是整像元倍数。
    if any(abs(ref[index] - cur[index]) > tolerance for index in [0, 1, 3, 4]):
        return False
    if abs(ref[0]) <= tolerance or abs(ref[4]) <= tolerance:
        return False
    col_shift = (cur[2] - ref[2]) / ref[0]
    row_shift = (cur[5] - ref[5]) / abs(ref[4])
    return abs(col_shift - round(col_shift)) <= tolerance and abs(row_shift - round(row_shift)) <= tolerance


def _cross_month_summary(
    details: list[dict[str, Any]],
    expected_months: list[int],
) -> dict[str, Any]:
    month_counts: dict[int, int] = {month: 0 for month in expected_months}
    unknown_month_files: list[str] = []
    for detail in details:
        month = detail.get("month")
        if month in month_counts:
            month_counts[month] += 1
        elif month is None:
            unknown_month_files.append(detail["path"])

    missing_months = [month for month, count in month_counts.items() if count == 0]
    duplicate_months = {str(month): count for month, count in month_counts.items() if count > 1}
    grid_keys = {_grid_key(detail) for detail in details}
    reference = details[0] if details else {}
    same_alignment = bool(details) and all(_grid_is_aligned(reference, detail) for detail in details)
    dtype_sets = {tuple(detail.get("dtypes", [])) for detail in details}
    band_counts = {detail.get("band_count") for detail in details}
    all_byte = bool(details) and all(
        all(np.dtype(dtype) == np.dtype("uint8") for dtype in detail.get("dtypes", []))
        for detail in details
    )
    unit_proven = [
        bool(band.get("unit_proven_by_metadata"))
        for detail in details
        for band in detail.get("bands", [])
    ]
    hh_proven = [
        band.get("polarization_hint") == "HH"
        for detail in details
        for band in detail.get("bands", [])
    ]
    date_proven = [bool(detail.get("detected_acquisition_date")) for detail in details]

    actions: list[str] = []
    if missing_months:
        actions.append(f"补充或修正这些月份的文件识别：{missing_months}")
    if duplicate_months:
        actions.append(f"确认同月多个 TIFF 应该分别使用还是先合成：{duplicate_months}")
    if unknown_month_files:
        actions.append("为无法识别月份的文件规范命名，或通过命令行/目录结构明确月份。")
    if all_byte:
        actions.append("确认 4—10 月是否使用完全相同的 dB→0—255 映射，禁止仅回答‘都做过拉伸’。")
    if not unit_proven or not all(unit_proven):
        actions.append("提供处理软件、处理步骤、定标类型、物理单位以及灰度比例/偏移。")
    if not hh_proven or not all(hh_proven):
        actions.append("提供能证明当前单波段确实是 HH 的产品说明或处理记录。")
    if not date_proven or not all(date_proven):
        actions.append("补充每月原始影像的实际采集日期，而不只填写月份。")
    actions.append("确认是否完成辐射定标、斑点滤波、地形校正，以及各月参数是否相同。")
    actions.append("确认 0 是否为有效灰度、背景值或 NoData；在确认前程序不会自动删除 0。")

    return {
        "expected_months": expected_months,
        "month_file_counts": month_counts,
        "missing_months": missing_months,
        "duplicate_months": duplicate_months,
        "unknown_month_files": unknown_month_files,
        # “同网格”表示重叠区域像元可以直接对齐，不要求七个月覆盖范围完全一样。
        "same_grid_all_months": same_alignment,
        "same_extent_all_months": len(grid_keys) == 1 if details else False,
        "same_dtype_all_months": len(dtype_sets) == 1 if details else False,
        "same_band_count_all_months": len(band_counts) == 1 if details else False,
        "all_uint8": all_byte,
        "physical_unit_proven_all": bool(unit_proven) and all(unit_proven),
        "hh_proven_all": bool(hh_proven) and all(hh_proven),
        "acquisition_date_proven_all": bool(date_proven) and all(date_proven),
        "safe_for_physical_backscatter_features": (
            bool(unit_proven)
            and all(unit_proven)
            and bool(hh_proven)
            and all(hh_proven)
            and not all_byte
        ),
        "gray_feature_status": (
            "conditional_on_one_fixed_mapping" if all_byte else "not_applicable"
        ),
        "required_actions": actions,
    }


def _format_number(value: Any, digits: int = 4) -> str:
    if value is None or value == "":
        return "未知"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "未知"
    return f"{number:.{digits}f}"


def _write_text_report(
    path: Path,
    shp_info: dict[str, Any],
    details: list[dict[str, Any]],
    summary: pd.DataFrame,
    cross_month: dict[str, Any],
    sidecars: dict[str, Any],
    failures: list[dict[str, str]],
) -> None:
    """输出给非专业用户阅读和反馈的中文报告。"""
    lines: list[str] = [
        "SAR 数据审计报告",
        "=" * 72,
        f"生成时间：{datetime.now().isoformat(timespec='seconds')}",
        "本报告只来自 TIFF/SHP 文件和地块内抽样，不会臆测缺失的产品信息。",
        "",
        "一、地块范围",
        "-" * 72,
        f"SHP：{shp_info['path']}",
        f"坐标系：{shp_info['crs_name']}",
        f"地块数：{shp_info['feature_count']}，可用于审计：{shp_info['usable_count']}",
        f"空几何：{shp_info['missing_geometry_count']}，无效几何：{shp_info['invalid_geometry_count']}",
        f"范围：{shp_info['bounds']}",
        "",
        "二、月份完整性与一致性",
        "-" * 72,
        f"预期月份：{cross_month['expected_months']}",
        f"每月文件数：{cross_month['month_file_counts']}",
        f"缺失月份：{cross_month['missing_months'] or '无'}",
        f"同月多文件：{cross_month['duplicate_months'] or '无'}",
        f"所有月份同一像元网格：{cross_month['same_grid_all_months']}",
        f"所有月份覆盖范围和尺寸完全相同：{cross_month['same_extent_all_months']}",
        f"所有月份同一数据类型：{cross_month['same_dtype_all_months']}",
        f"所有月份都是 Byte：{cross_month['all_uint8']}",
        f"所有波段都有物理单位证据：{cross_month['physical_unit_proven_all']}",
        f"所有波段都有 HH 元数据证据：{cross_month['hh_proven_all']}",
        f"所有文件都有可识别采集日期：{cross_month['acquisition_date_proven_all']}",
        f"可直接构建物理后向散射特征：{cross_month['safe_for_physical_backscatter_features']}",
        f"灰度特征状态：{cross_month['gray_feature_status']}",
        "",
        "三、逐文件摘要（数值统计只使用 SHP 地块内部的抽样像元）",
        "-" * 72,
    ]

    for detail in details:
        month = detail.get("month")
        month_text = f"{month} 月" if month is not None else "月份未知"
        lines.extend(
            [
                f"[{month_text}] {detail['file_name']}",
                f"  路径：{detail['path']}",
                f"  大小：{detail['size_gb']:.3f} GB，网格：{detail['width']} × {detail['height']}",
                f"  波段：{detail['band_count']}，类型：{detail['dtypes']}，像元：{detail['pixel_size']} m",
                f"  投影：{detail['crs_name']}，与 SHP 相同：{detail['same_crs_as_shp']}",
                f"  NoData：{detail['nodata']}，采集日期：{detail['detected_acquisition_date'] or '未知'}",
                (
                    "  地块覆盖：完整 {full_count}，部分 {partial_count}，范围外 {outside_count}".format(
                        **detail["coverage"]
                    )
                ),
            ]
        )
        for band in detail.get("bands", []):
            stats = band["statistics"]
            lines.extend(
                [
                    f"  Band {band['band']}：描述={band['description'] or '未知'}，单位={band['unit'] or '未知'}，"
                    f"scale={band['scale']}，offset={band['offset']}",
                    f"    类型候选：{band['data_kind_candidate']}，HH提示：{band['polarization_hint'] or '无'}",
                    f"    抽样数：{band['sample']['sample_count']}，有效率："
                    f"{band['sample']['valid_ratio_in_sample_windows'] * 100.0:.2f}%",
                    "    分布：min={min}，p01={p01}，p50={p50}，p99={p99}，max={max}，mean={mean}，std={std}".format(
                        **{key: _format_number(stats.get(key)) for key in ["min", "p01", "p50", "p99", "max", "mean", "std"]}
                    ),
                    f"    0值比例：{_format_number(stats.get('zero_pct'))}%；负值比例：{_format_number(stats.get('neg_pct'))}%",
                ]
            )
            for warning in band.get("warnings", []):
                lines.append(f"    [提示] {warning}")
        lines.append("")

    lines.extend(["四、读取失败文件", "-" * 72])
    if failures:
        for failure in failures:
            lines.append(f"- {failure['path']}：{failure['error']}")
    else:
        lines.append("无")
    lines.append("")

    lines.extend(
        [
            "五、正式构建 SAR 特征前必须确认",
            "-" * 72,
        ]
    )
    for index, action in enumerate(cross_month["required_actions"], 1):
        lines.append(f"{index}. {action}")

    lines.extend(
        [
            "",
            "六、附属元数据文件扫描",
            "-" * 72,
            f"发现候选附属文件：{sidecars['file_count']}",
            f"关键词命中：{len(sidecars['hits'])}",
        ]
    )
    if sidecars["inventory_truncated"]:
        lines.append(f"[提示] 附属文件超过 {SIDECAR_FILE_LIMIT} 个，本次只检查前 {SIDECAR_FILE_LIMIT} 个。")
    if sidecars["hits"]:
        lines.append("以下只列前 40 条；完整结果见 sar_meta_hits.csv 和 sar_audit_details.json。")
        for hit in sidecars["hits"][:40]:
            lines.append(f"- [{hit['term']}] {hit['file']}:{hit['line']} {hit['text']}")
    else:
        lines.append("没有从附属文本中找到 HH、定标、dB、Sigma0/Gamma0 或处理步骤线索。")

    lines.extend(
        [
            "",
            "七、请反馈给 Codex 的文件",
            "-" * 72,
            "1. sar_audit_report.txt（本报告）",
            "2. sar_audit_summary.csv（逐月关键数值）",
            "3. sar_audit_details.json（完整 TIFF 标签和判断依据）",
            "4. sar_meta_hits.csv（附属产品文件中的关键词线索）",
            "5. 若方便，再附上 preview_Mxx_*.png，便于检查灰度和异常条带。",
            "",
            f"摘要行数：{len(summary)}；读取成功文件：{len(details)}；失败文件：{len(failures)}",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8-sig")


def audit_sar_data(
    sar_root: Path,
    shp_path: Path,
    output_dir: Path,
    file_glob: str,
    months: list[int],
    max_windows: int,
    window_size: int,
    max_samples: int,
    write_previews: bool,
) -> dict[str, Path]:
    """执行完整审计并生成 TXT、CSV、JSON 和可选预览图。"""
    if max_windows <= 0 or window_size <= 0 or max_samples <= 0:
        raise ValueError("抽样窗口数、窗口大小和最大样本数都必须大于 0。")
    output_dir.mkdir(parents=True, exist_ok=True)
    files = _discover_rasters(sar_root, file_glob)
    if not files:
        raise FileNotFoundError(f"没有在 {sar_root} 中找到匹配 {file_glob!r} 的 TIFF。")

    shp, shp_info = _load_shp(shp_path)
    sidecars = _scan_sidecars(sar_root)
    details: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    histogram_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    start = time.time()

    print("=" * 72)
    print("SAR 数据审计（只读，不构建正式特征）")
    print(f"SAR 输入：{sar_root}")
    print(f"地块 SHP：{shp_path}")
    print(f"发现 TIFF：{len(files)}")
    print(f"审计输出：{output_dir}")
    print("=" * 72)

    for index, path in enumerate(files, 1):
        month = _detect_month(path)
        if month is not None and month not in months:
            print(f"[{index}/{len(files)}] 跳过非目标月份 {month}：{path.name}")
            continue
        print(f"[{index}/{len(files)}] 审计：{path}")
        try:
            rows, detail, hist = _audit_raster(
                path,
                month,
                shp,
                shp_info,
                output_dir,
                max_windows,
                window_size,
                max_samples,
                write_previews,
            )
            summary_rows.extend(rows)
            details.append(detail)
            histogram_rows.extend(hist)
        except Exception as exc:
            failures.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            print(f"  [失败] {type(exc).__name__}: {exc}")

    if not details:
        raise RuntimeError(f"所有 TIFF 均读取失败：{failures}")

    cross_month = _cross_month_summary(details, months)
    canonical_grid = _grid_key(details[0])
    for row, detail in zip(summary_rows, [item for item in details for _ in item.get("bands", [])]):
        row["grid_same"] = int(_grid_key(detail) == canonical_grid)
        row["grid_algn"] = int(_grid_is_aligned(details[0], detail))

    summary_df = pd.DataFrame(summary_rows).reindex(columns=SUMMARY_COLUMNS)
    summary_path = output_dir / "sar_audit_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    histogram_path = output_dir / "sar_audit_hist.csv"
    pd.DataFrame(
        histogram_rows,
        columns=["file", "month", "band", "value", "count", "pct"],
    ).to_csv(histogram_path, index=False, encoding="utf-8-sig")

    sidecar_path = output_dir / "sar_meta_hits.csv"
    pd.DataFrame(
        sidecars["hits"],
        columns=["file", "path", "ext", "size_kb", "term", "line", "text"],
    ).to_csv(sidecar_path, index=False, encoding="utf-8-sig")

    details_path = output_dir / "sar_audit_details.json"
    details_payload = {
        "audit_version": "1.0.0",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "sar_root": str(sar_root),
        "file_glob": file_glob,
        "sampling": {
            "scope": "only pixels inside parcel polygons within sampled windows",
            "max_windows_per_raster": max_windows,
            "window_size_pixels": window_size,
            "max_samples_per_band": max_samples,
            "random_seed": 42,
        },
        "shp": shp_info,
        "cross_month": cross_month,
        "sidecar_scan": sidecars,
        "rasters": details,
        "failures": failures,
        "elapsed_seconds": time.time() - start,
    }
    details_path.write_text(
        json.dumps(_json_safe(details_payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report_path = output_dir / "sar_audit_report.txt"
    _write_text_report(report_path, shp_info, details, summary_df, cross_month, sidecars, failures)

    print("-" * 72)
    print(f"[完成] 中文报告：{report_path}")
    print(f"[完成] 关键摘要：{summary_path}")
    print(f"[完成] 完整详情：{details_path}")
    print(f"[完成] Byte直方图：{histogram_path}")
    print(f"[完成] 附属元数据命中：{sidecar_path}")
    if write_previews:
        print(f"[完成] 预览图目录：{output_dir}")
    print(f"耗时：{time.time() - start:.1f} 秒")
    print("请先把上述审计结果反馈给我；当前脚本没有生成任何正式 SAR 特征。")
    return {
        "report": report_path,
        "summary": summary_path,
        "details": details_path,
        "histogram": histogram_path,
        "sidecars": sidecar_path,
    }


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    sar_value = args.sar_root if args.sar_root is not None else MANUAL_SAR_ROOT
    sar_root = _resolve_path(sar_value, allow_empty=True)
    if sar_root is None:
        parser.error(
            "尚未配置 SAR 路径。请修改脚本顶部 MANUAL_SAR_ROOT，"
            "或运行时添加 --sar-root <SAR目录>。"
        )
    shp_path = _resolve_path(args.shp or MANUAL_SHP_PATH)
    output_dir = _resolve_path(args.out or MANUAL_OUTPUT_DIR)
    assert shp_path is not None and output_dir is not None

    try:
        audit_sar_data(
            sar_root=sar_root,
            shp_path=shp_path,
            output_dir=output_dir,
            file_glob=args.file_glob or MANUAL_FILE_GLOB,
            months=args.months or MANUAL_MONTHS,
            max_windows=args.max_windows or MANUAL_MAX_WINDOWS,
            window_size=args.window_size or MANUAL_WINDOW_SIZE,
            max_samples=args.max_samples or MANUAL_MAX_SAMPLES,
            write_previews=MANUAL_WRITE_PREVIEWS and not args.no_preview,
        )
        return 0
    except Exception as exc:
        print(f"[审计失败] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
