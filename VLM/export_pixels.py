"""按主动学习候选导出GF-1/HH像素时序，供EarthDial辅助判读。

关键原则：
1. 光学RGB从质量镶嵌的 SRC_ID 回到原始四波段场景读取，不从指数反算。
2. 所有月份使用固定反射率显示范围，禁止逐月或逐地块自动拉伸。
3. HH只按原0-255灰度显示，不转换成dB、含水率或其他物理量。
4. 输出只服务VLM判读，不修改47维特征和正式模型结果。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import CONFIG  # noqa: E402
from VLM.schema import INPUT_FIELDS, normalize_key_frame  # noqa: E402
from VLM.vlm_utils import (  # noqa: E402
    atomic_write_csv,
    atomic_write_json,
    load_json,
    month_folder,
    next_run_dir,
    resolve_feature_run,
    resolve_selftrain_run,
    safe_parcel_name,
)


IMAGE_VERSION = "1.0.0"
EXPECTED_BANDS = {"SRC_ID": 9}


def _fixed_stretch(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """固定范围转8位显示；相同反射率在所有月份得到相同灰度。"""
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        raise ValueError(f"显示范围无效：low={low}, high={high}")
    scaled = (values.astype(np.float32) - float(low)) / float(high - low)
    scaled = np.clip(scaled, 0.0, 1.0)
    scaled[~np.isfinite(scaled)] = 0.0
    return np.rint(scaled * 255.0).astype(np.uint8)


def _boundary(mask: np.ndarray) -> np.ndarray:
    """用8邻域内边界标出目标地块，不依赖额外图像处理包。"""
    mask = mask.astype(bool)
    eroded = mask.copy()
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    height, width = mask.shape
    for row_shift in range(3):
        for col_shift in range(3):
            eroded &= padded[row_shift:row_shift + height, col_shift:col_shift + width]
    return mask & ~eroded


def apply_target_focus(image: np.ndarray, mask: np.ndarray, outside_dim: float) -> np.ndarray:
    """保留地块邻域但适度压暗地块外，黄色边界明确模型判读目标。"""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("判读图必须是 H×W×3。")
    if mask.shape != image.shape[:2]:
        raise ValueError("地块掩膜尺寸与判读图不一致。")
    dim = float(np.clip(outside_dim, 0.0, 1.0))
    result = image.astype(np.float32)
    result[~mask] *= dim
    result = np.clip(result, 0, 255).astype(np.uint8)
    result[_boundary(mask)] = np.array([255, 220, 0], dtype=np.uint8)
    return result


def make_placeholder(size: int, title: str, detail: str = "") -> Image.Image:
    image = Image.new("RGB", (size, size), (55, 55, 55))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, size - 1, size - 1), outline=(180, 180, 180), width=3)
    draw.text((12, 12), title, fill=(255, 220, 0))
    if detail:
        draw.text((12, 34), detail[:52], fill=(230, 230, 230))
    return image


def build_temporal_sheet(
    month_images: dict[int, Image.Image],
    months: list[int],
    target_month: int,
    tile_size: int,
    title: str,
) -> Image.Image:
    """构建4×2月份面板；输出宽高比2:1，EarthDial会拆成两个方形视觉块。"""
    if len(months) > 7:
        raise ValueError("当前VLM时序面板最多支持7个月。")
    if tile_size < 2 or tile_size % 2:
        raise ValueError("时序面板尺寸必须是大于等于2的偶数。")
    cell = tile_size // 2
    sheet = Image.new("RGB", (tile_size * 2, tile_size), (32, 32, 32))
    draw = ImageDraw.Draw(sheet)
    for index, month in enumerate(months):
        row, col = divmod(index, 4)
        x0, y0 = col * cell, row * cell
        image = month_images.get(month) or make_placeholder(cell, f"M{month}", "MISSING")
        image = image.convert("RGB").resize((cell, cell), Image.Resampling.BILINEAR)
        sheet.paste(image, (x0, y0))
        color = (255, 40, 40) if month == target_month else (245, 245, 245)
        width = 5 if month == target_month else 2
        draw.rectangle((x0, y0, x0 + cell - 1, y0 + cell - 1), outline=color, width=width)
        draw.rectangle((x0 + 4, y0 + 4, x0 + 46, y0 + 24), fill=(0, 0, 0))
        draw.text((x0 + 8, y0 + 7), f"M{month}", fill=color)

    # 第8格只放说明，不伪造缺失月份影像。
    x0, y0 = 3 * cell, cell
    draw.rectangle((x0, y0, x0 + cell - 1, y0 + cell - 1), fill=(20, 20, 20))
    draw.text((x0 + 10, y0 + 12), title[:24], fill=(240, 240, 240))
    draw.text((x0 + 10, y0 + 34), f"TARGET M{target_month}", fill=(255, 60, 60))
    draw.text((x0 + 10, y0 + 56), "yellow=parcel", fill=(255, 220, 0))
    return sheet


def _save_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.png")
    image.save(temporary, format="PNG", optimize=True)
    temporary.replace(path)


def _find_band(dataset: Any, name: str) -> int:
    descriptions = [str(value or "").upper() for value in dataset.descriptions]
    if name.upper() in descriptions:
        return descriptions.index(name.upper()) + 1
    fallback = EXPECTED_BANDS.get(name.upper())
    if fallback is not None and dataset.count >= fallback:
        return fallback
    raise ValueError(f"镶嵌缺少 {name} 波段：{dataset.name}")


def _mosaic_path(feature_run: Path, month: int) -> Path:
    candidates = [
        feature_run / "mosaics" / f"Optical_Mosaic_out_{month}.tif",
        feature_run / "mosaics" / f"Optical_Mosaic_{month}.tif",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"{month}月质量镶嵌不存在：{candidates[0]}")


def _source_files(mosaic: Any, raw_root: Path, month: int) -> dict[int, Path]:
    raw_manifest = mosaic.tags().get("source_manifest")
    if not raw_manifest:
        raise ValueError(f"质量镶嵌缺少 source_manifest：{mosaic.name}")
    try:
        entries = json.loads(raw_manifest)
    except json.JSONDecodeError as exc:
        raise ValueError(f"source_manifest损坏：{mosaic.name}") from exc
    folder = month_folder(raw_root, month)
    if folder is None:
        raise FileNotFoundError(
            f"{month}月原始GF-1目录不存在：{raw_root}；可设置 NONAGRI_RAW_DIR。"
        )
    by_lower = {path.name.lower(): path.resolve() for path in folder.iterdir() if path.is_file()}
    result: dict[int, Path] = {}
    missing: list[str] = []
    for item in entries:
        try:
            source_id = int(item["id"])
            name = str(item["file"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"source_manifest条目无效：{item!r}") from exc
        path = by_lower.get(name.lower())
        if path is None:
            missing.append(name)
        else:
            result[source_id] = path
    if missing:
        raise FileNotFoundError(
            f"{month}月有 {len(missing)} 景原始影像缺失，例如：{missing[:3]}"
        )
    return result


def _sar_path(sar_root: Path, month: int) -> Path | None:
    folder = month_folder(sar_root, month)
    if folder is None:
        return None
    candidates = sorted(
        path.resolve()
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    )
    if len(candidates) > 1:
        raise ValueError(f"{month}月SAR必须恰好一幅，当前为 {len(candidates)} 幅：{folder}")
    return candidates[0] if candidates else None


def _crop_window(dataset: Any, geometry: Any, context_ratio: float, min_pixels: int) -> Any:
    from rasterio.windows import Window, from_bounds

    raw = from_bounds(*geometry.bounds, transform=dataset.transform)
    width = max(float(raw.width), float(min_pixels))
    height = max(float(raw.height), float(min_pixels))
    side = max(width, height) * (1.0 + 2.0 * max(0.0, float(context_ratio)))
    center_col = float(raw.col_off) + float(raw.width) / 2.0
    center_row = float(raw.row_off) + float(raw.height) / 2.0
    window = Window(
        math.floor(center_col - side / 2.0),
        math.floor(center_row - side / 2.0),
        math.ceil(side),
        math.ceil(side),
    )
    full = Window(0, 0, dataset.width, dataset.height)
    try:
        return window.intersection(full).round_offsets().round_lengths()
    except Exception as exc:
        raise ValueError("目标地块不在月度质量镶嵌范围内。") from exc


def _resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    image = image.resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(image) > 0


def _optical_views(
    reflectance: np.ndarray,
    valid: np.ndarray,
    target_mask: np.ndarray,
    size: int,
    settings: dict[str, float],
) -> tuple[Image.Image, Image.Image, float]:
    blue, green, red, nir = reflectance
    vis_low, vis_high = settings["vis_low"], settings["vis_high"]
    nir_low, nir_high = settings["nir_low"], settings["nir_high"]
    rgb = np.stack(
        [
            _fixed_stretch(red, vis_low, vis_high),
            _fixed_stretch(green, vis_low, vis_high),
            _fixed_stretch(blue, vis_low, vis_high),
        ],
        axis=-1,
    )
    fcc = np.stack(
        [
            _fixed_stretch(nir, nir_low, nir_high),
            _fixed_stretch(red, vis_low, vis_high),
            _fixed_stretch(green, vis_low, vis_high),
        ],
        axis=-1,
    )
    rgb[~valid] = 0
    fcc[~valid] = 0
    rgb_img = Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR)
    fcc_img = Image.fromarray(fcc).resize((size, size), Image.Resampling.BILINEAR)
    mask = _resize_mask(target_mask, size)
    rgb_img = Image.fromarray(apply_target_focus(np.asarray(rgb_img), mask, settings["outside_dim"]))
    fcc_img = Image.fromarray(apply_target_focus(np.asarray(fcc_img), mask, settings["outside_dim"]))
    inside = target_mask.astype(bool)
    ratio = float(valid[inside].mean()) if bool(inside.any()) else 0.0
    return rgb_img, fcc_img, ratio


def _sar_view(
    values: np.ndarray,
    valid: np.ndarray,
    target_mask: np.ndarray,
    size: int,
    outside_dim: float,
) -> tuple[Image.Image, float]:
    # 当前正式口径就是0-255灰度代理；这里只复制成RGB显示，不做直方图拉伸。
    gray = np.clip(values, 0, 255).astype(np.uint8)
    gray[~valid] = 0
    rgb = np.repeat(gray[..., np.newaxis], 3, axis=2)
    image = Image.fromarray(rgb).resize((size, size), Image.Resampling.NEAREST)
    mask = _resize_mask(target_mask, size)
    image = Image.fromarray(apply_target_focus(np.asarray(image), mask, outside_dim))
    inside = target_mask.astype(bool)
    ratio = float(valid[inside].mean()) if bool(inside.any()) else 0.0
    return image, ratio


def _export_month(
    month: int,
    parcel_geometries: dict[str, Any],
    feature_run: Path,
    raw_root: Path,
    sar_root: Path,
    views_root: Path,
    image_size: int,
    context_ratio: float,
    min_crop_pixels: int,
    settings: dict[str, float],
    reflectance_scale: float,
    min_opt_valid: float,
) -> dict[str, dict[str, Any]]:
    """一次打开一个月的场景，为所有候选地块导出三种基础视图。"""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import transform as window_transform

    result: dict[str, dict[str, Any]] = {}
    mosaic_path = _mosaic_path(feature_run, month)
    with ExitStack() as stack:
        mosaic = stack.enter_context(rasterio.open(mosaic_path))
        if mosaic.crs is None:
            raise ValueError(f"质量镶嵌缺少CRS：{mosaic_path}")
        src_band = _find_band(mosaic, "SRC_ID")
        source_paths = _source_files(mosaic, raw_root, month)
        source_vrts: dict[int, Any] = {}
        for source_id, source_path in source_paths.items():
            source = stack.enter_context(rasterio.open(source_path))
            if source.count < 4:
                raise ValueError(f"GF-1原始影像少于4波段：{source_path}")
            source_vrts[source_id] = stack.enter_context(
                WarpedVRT(
                    source,
                    crs=mosaic.crs,
                    transform=mosaic.transform,
                    width=mosaic.width,
                    height=mosaic.height,
                    resampling=Resampling.nearest,
                    nodata=np.nan,
                    dtype="float32",
                )
            )

        sar_vrt = None
        sar_error = ""
        try:
            sar_path = _sar_path(sar_root, month)
            if sar_path is not None:
                sar_source = stack.enter_context(rasterio.open(sar_path))
                if sar_source.count != 1 or sar_source.crs is None:
                    raise ValueError(f"SAR必须是有CRS的单波段影像：{sar_path}")
                sar_vrt = stack.enter_context(
                    WarpedVRT(
                        sar_source,
                        crs=mosaic.crs,
                        transform=mosaic.transform,
                        width=mosaic.width,
                        height=mosaic.height,
                        resampling=Resampling.nearest,
                    )
                )
            else:
                sar_error = f"M{month} SAR缺失"
        except Exception as exc:
            sar_error = str(exc)

        for parcel_id, geometry in parcel_geometries.items():
            record: dict[str, Any] = {"opt_ok": 0, "sar_ok": 0, "err": []}
            parcel_root = views_root / safe_parcel_name(parcel_id) / f"M{month}"
            try:
                window = _crop_window(mosaic, geometry, context_ratio, min_crop_pixels)
                win_transform = window_transform(window, mosaic.transform)
                target_mask = rasterize(
                    [(geometry, 1)],
                    out_shape=(int(window.height), int(window.width)),
                    transform=win_transform,
                    fill=0,
                    all_touched=False,
                    dtype="uint8",
                ).astype(bool)
                if not bool(target_mask.any()):
                    raise ValueError("目标地块在裁剪窗口内没有中心像元。")

                source_ids = mosaic.read(src_band, window=window, masked=True)
                source_values = source_ids.astype(np.float32).filled(np.nan)
                finite_source = np.isfinite(source_values)
                rounded_source = np.zeros(source_values.shape, dtype=np.int32)
                rounded_source[finite_source] = np.rint(source_values[finite_source]).astype(np.int32)
                reflectance = np.full((4, int(window.height), int(window.width)), np.nan, dtype=np.float32)
                for source_id in sorted(source_vrts):
                    take = finite_source & (rounded_source == source_id)
                    if not bool(take.any()):
                        continue
                    raw = source_vrts[source_id].read([1, 2, 3, 4], window=window, masked=True)
                    raw_values = raw.astype(np.float32).filled(np.nan) / float(reflectance_scale)
                    reflectance[:, take] = raw_values[:, take]
                valid = np.all(np.isfinite(reflectance), axis=0)
                rgb, fcc, opt_ratio = _optical_views(
                    reflectance, valid, target_mask, image_size, settings
                )
                rgb_path = parcel_root / "rgb.png"
                fcc_path = parcel_root / "fcc.png"
                _save_png(rgb, rgb_path)
                _save_png(fcc, fcc_path)
                record.update({"rgb": rgb_path, "fcc": fcc_path, "opt_ratio": opt_ratio})
                record["opt_ok"] = int(opt_ratio >= min_opt_valid)
                if not record["opt_ok"]:
                    record["err"].append(f"M{month}光学有效率{opt_ratio:.3f}")

                hh_path = parcel_root / "hh.png"
                if sar_vrt is not None:
                    sar = sar_vrt.read(1, window=window, masked=True)
                    sar_values = sar.astype(np.float32).filled(0.0)
                    sar_valid = ~np.ma.getmaskarray(sar)
                    hh, sar_ratio = _sar_view(
                        sar_values, sar_valid, target_mask, image_size, settings["outside_dim"]
                    )
                    record["sar_ok"] = int(sar_ratio >= min_opt_valid)
                    if not record["sar_ok"]:
                        record["err"].append(f"M{month}SAR覆盖率{sar_ratio:.3f}")
                else:
                    hh = make_placeholder(image_size, f"HH M{month}", sar_error or "MISSING")
                    record["err"].append(sar_error or f"M{month} SAR缺失")
                _save_png(hh, hh_path)
                record["hh"] = hh_path
            except Exception as exc:
                record["err"].append(str(exc))
                for name, title in [("rgb", "RGB"), ("fcc", "NIR-R-G"), ("hh", "HH")]:
                    path = parcel_root / f"{name}.png"
                    _save_png(make_placeholder(image_size, f"{title} M{month}", "EXPORT ERROR"), path)
                    record[name] = path
            result[parcel_id] = record
    return result


def _load_parcel_geometries(shp_path: Path, parcel_ids: list[str]) -> tuple[Any, dict[str, Any]]:
    import geopandas as gpd

    gdf = gpd.read_file(shp_path)
    if "parcel_id" not in gdf.columns:
        raise ValueError(f"地块SHP缺少 parcel_id：{shp_path}")
    if gdf.crs is None:
        raise ValueError(f"地块SHP缺少CRS：{shp_path}")
    gdf["parcel_id"] = gdf["parcel_id"].astype("string").str.replace(r"\.0$", "", regex=True).str.strip()
    selected = gdf[gdf["parcel_id"].isin(parcel_ids)].copy()
    missing = sorted(set(parcel_ids) - set(selected["parcel_id"].tolist()))
    if missing:
        raise ValueError(f"有 {len(missing)} 个候选地块不在SHP中，例如：{missing[:5]}")
    bad = selected.geometry.isna() | selected.geometry.is_empty | ~selected.geometry.is_valid
    if bool(bad.any()):
        ids = selected.loc[bad, "parcel_id"].tolist()
        raise ValueError(f"候选中有 {len(ids)} 个空/无效几何，例如：{ids[:5]}")
    return gdf.crs, dict(zip(selected["parcel_id"], selected.geometry))


def export_vlm_inputs(
    candidate_csv: Path,
    feature_run: Path,
    shp_path: Path,
    raw_root: Path,
    sar_root: Path,
    output_dir: Path,
    months: list[int],
    limit: int | None = None,
) -> Path:
    """导出候选像素并返回 input_manifest.csv 路径。"""
    import geopandas as gpd
    import rasterio

    candidates = pd.read_csv(
        candidate_csv,
        encoding="utf-8-sig",
        usecols=lambda name: name in {"parcel_id", "month"},
        dtype={"parcel_id": "string"},
    )
    candidates = normalize_key_frame(candidates, "VLM候选清单")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit 必须大于0。")
        candidates = candidates.head(limit).copy()
    parcel_ids = candidates["parcel_id"].tolist()
    shp_crs, base_geometries = _load_parcel_geometries(shp_path, sorted(set(parcel_ids)))

    image_size = int(CONFIG.get("vlm", "image_size"))
    if image_size < 2 or image_size % 2:
        raise ValueError("NONAGRI_VLM_IMAGE_SIZE 必须是大于等于2的偶数。")
    settings = {
        "vis_low": float(CONFIG.get("vlm", "vis_low")),
        "vis_high": float(CONFIG.get("vlm", "vis_high")),
        "nir_low": float(CONFIG.get("vlm", "nir_low")),
        "nir_high": float(CONFIG.get("vlm", "nir_high")),
        "outside_dim": float(CONFIG.get("vlm", "outside_dim")),
    }
    context_ratio = float(CONFIG.get("vlm", "context_ratio"))
    min_crop_pixels = int(CONFIG.get("vlm", "min_crop_pixels"))
    reflectance_scale = float(CONFIG.get("indices", "reflectance_scale"))
    min_opt_valid = float(CONFIG.get("indices", "min_index_valid"))
    views_root = output_dir / "views"

    month_records: dict[tuple[str, int], dict[str, Any]] = {}
    month_errors: dict[int, str] = {}
    for month in months:
        try:
            mosaic_path = _mosaic_path(feature_run, month)
            with rasterio.open(mosaic_path) as mosaic:
                target_crs = mosaic.crs
            if target_crs is None:
                raise ValueError(f"{month}月镶嵌缺少CRS：{mosaic_path}")
            month_gdf = gpd.GeoDataFrame(
                {"parcel_id": list(base_geometries), "geometry": list(base_geometries.values())},
                crs=shp_crs,
            )
            if month_gdf.crs != target_crs:
                month_gdf = month_gdf.to_crs(target_crs)
            geometries = dict(zip(month_gdf["parcel_id"], month_gdf.geometry))
            records = _export_month(
                month,
                geometries,
                feature_run,
                raw_root,
                sar_root,
                views_root,
                image_size,
                context_ratio,
                min_crop_pixels,
                settings,
                reflectance_scale,
                min_opt_valid,
            )
            for parcel_id, record in records.items():
                month_records[(parcel_id, month)] = record
        except Exception as exc:
            month_errors[month] = str(exc)
            for parcel_id in sorted(set(parcel_ids)):
                parcel_root = views_root / safe_parcel_name(parcel_id) / f"M{month}"
                record = {"opt_ok": 0, "sar_ok": 0, "err": [str(exc)]}
                for name, title in [("rgb", "RGB"), ("fcc", "NIR-R-G"), ("hh", "HH")]:
                    path = parcel_root / f"{name}.png"
                    _save_png(make_placeholder(image_size, f"{title} M{month}", "SOURCE MISSING"), path)
                    record[name] = path
                month_records[(parcel_id, month)] = record

    rows: list[dict[str, Any]] = []
    for row in candidates.itertuples(index=False):
        parcel_id, target_month = str(row.parcel_id), int(row.month)
        temporal_root = output_dir / "inputs" / safe_parcel_name(parcel_id) / f"T{target_month}"
        modality_paths: dict[str, Path] = {}
        for modality, title in [("rgb", "RGB"), ("fcc", "NIR-R-G"), ("hh", "HH 0-255")]:
            images = {
                month: Image.open(month_records[(parcel_id, month)][modality]).convert("RGB")
                for month in months
            }
            sheet = build_temporal_sheet(images, months, target_month, image_size, title)
            path = temporal_root / f"{modality}_seq.png"
            _save_png(sheet, path)
            modality_paths[modality] = path
            for image in images.values():
                image.close()

        optical_ok = all(int(month_records[(parcel_id, month)]["opt_ok"]) == 1 for month in months)
        sar_ok = all(int(month_records[(parcel_id, month)]["sar_ok"]) == 1 for month in months)
        errors = []
        for month in months:
            errors.extend(month_records[(parcel_id, month)].get("err", []))
        errors = list(dict.fromkeys(str(value).replace("\r", " ").replace("\n", " ") for value in errors if value))
        rows.append(
            {
                "parcel_id": parcel_id,
                "month": target_month,
                "rgb_seq": modality_paths["rgb"].relative_to(output_dir).as_posix(),
                "fcc_seq": modality_paths["fcc"].relative_to(output_dir).as_posix(),
                "hh_seq": modality_paths["hh"].relative_to(output_dir).as_posix(),
                "opt_ok": int(optical_ok),
                "sar_ok": int(sar_ok),
                # SAR缺失时仍允许进行纯光学影子判读，但会在提示和清单中明确标记。
                "inp_ok": int(optical_ok),
                "feat_run": feature_run.name,
                "img_ver": IMAGE_VERSION,
                "err_msg": " | ".join(errors)[:2000],
            }
        )

    manifest_frame = pd.DataFrame(rows, columns=INPUT_FIELDS)
    manifest_path = output_dir / "input_manifest.csv"
    atomic_write_csv(manifest_frame, manifest_path)
    atomic_write_json(
        output_dir / "input_manifest.json",
        {
            "image_version": IMAGE_VERSION,
            "feature_run": feature_run.name,
            "candidate_csv": str(candidate_csv),
            "shp_path": str(shp_path),
            "raw_root": str(raw_root),
            "sar_root": str(sar_root),
            "months": months,
            "rows": int(len(manifest_frame)),
            "input_valid": int(manifest_frame["inp_ok"].sum()),
            "sar_complete": int(manifest_frame["sar_ok"].sum()),
            "month_errors": {str(key): value for key, value in month_errors.items()},
            "display": {
                **settings,
                "context_ratio": context_ratio,
                "min_crop_pixels": min_crop_pixels,
                "image_size": image_size,
                "hh_mapping": "original_byte_gray_0_255_no_month_stretch",
            },
        },
    )
    return manifest_path


def _resolve_shp(feature_run: Path) -> Path:
    run_manifest = load_json(feature_run / "run_manifest.json")
    value = run_manifest.get("shp_path")
    if not value:
        return CONFIG.parcel_shp
    path = Path(str(value))
    if not path.is_absolute():
        return (PROJECT_ROOT / path).resolve()
    if path.is_file():
        return path.resolve()
    # 移动硬盘盘符变化后，旧清单可能保留 E:\...\shp\...。只重定位到
    # 当前项目的 shp 目录，不把任意旧绝对路径名称拼入项目。
    lowered = [part.lower() for part in path.parts]
    if "shp" in lowered:
        index = lowered.index("shp")
        relocated = CONFIG.shp_root.joinpath(*path.parts[index + 1:]).resolve()
        if relocated.is_file():
            return relocated
    return CONFIG.parcel_shp.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="导出EarthDial所需的GF-1/HH时序像素面板")
    parser.add_argument("--candidate-csv", type=Path, help="候选CSV；默认使用最新自训练iter_al_query.csv")
    parser.add_argument("--selftrain-run", help="自训练版本名或目录；默认读取latest_run.txt")
    parser.add_argument("--feature-run", help="47维特征版本名或目录；默认自动选择最新完整版本")
    parser.add_argument("--shp", type=Path, help="地块SHP；默认读取特征版本清单")
    parser.add_argument("--raw-dir", type=Path, help="GF-1原始月份目录；默认读取项目配置")
    parser.add_argument("--sar-dir", type=Path, help="HH月份目录；默认读取项目配置")
    parser.add_argument("--output-dir", type=Path, help="显式输出空目录；不填则创建VLM/runs/run_###")
    parser.add_argument("--limit", type=int, help="仅导出前N条，用于首次冒烟测试")
    args = parser.parse_args()

    months = [int(value) for value in CONFIG.get("processing", "full_months")]
    feature_run = resolve_feature_run(CONFIG.index_runs_dir, months, args.feature_run)
    selftrain_run = resolve_selftrain_run(CONFIG.iter_selftrain_dir, args.selftrain_run)
    candidate_csv = (args.candidate_csv or selftrain_run / "iter_al_query.csv").resolve()
    if not candidate_csv.is_file():
        raise FileNotFoundError(f"候选CSV不存在：{candidate_csv}")
    shp_path = (args.shp or _resolve_shp(feature_run)).resolve()
    raw_root = (args.raw_dir or CONFIG.date_raw_dir).resolve()
    sar_root = (args.sar_dir or CONFIG.sar_raw_dir).resolve()

    if args.output_dir:
        output_dir = args.output_dir.resolve()
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"显式输出目录必须为空，防止覆盖历史结果：{output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = next_run_dir(CONFIG.vlm_runs_dir)

    manifest = export_vlm_inputs(
        candidate_csv=candidate_csv,
        feature_run=feature_run,
        shp_path=shp_path,
        raw_root=raw_root,
        sar_root=sar_root,
        output_dir=output_dir,
        months=months,
        limit=args.limit,
    )
    summary = load_json(output_dir / "input_manifest.json")
    print(f"[完成] VLM像素清单：{manifest}")
    print(
        f"[汇总] 候选 {summary['rows']} 条；可推理 {summary['input_valid']} 条；"
        f"七个月SAR完整 {summary['sar_complete']} 条。"
    )
    if summary["month_errors"]:
        print("[提示] 部分月份缺少当前盘符可访问的镶嵌或原始影像，请查看 input_manifest.json。")


if __name__ == "__main__":
    main()
