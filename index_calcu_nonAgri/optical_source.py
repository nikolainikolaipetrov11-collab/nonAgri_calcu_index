"""光学源影像发现、波段映射解析和轻量检查。

GF-1 旧流程使用 ``月份/*.dat``，Planet 常见交付使用 ``月份/*.tif``。
本模块把两类文件统一发现，并把 B/G/R/NIR 的实际波段号作为显式配置处理。
波段语义无法从 TIFF 元数据可靠识别时会停止，而不会按文件顺序猜测。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio


OPTICAL_BAND_NAMES = ("blue", "green", "red", "nir")
SUPPORTED_OPTICAL_SUFFIXES = (".dat", ".tif", ".tiff")
_PLANET_ANCILLARY_PATTERN = re.compile(
    r"(?:^|[_-])(udm2?|qa|cloud_?mask|scene_?mask|visual)(?:[_-]|$)",
    re.IGNORECASE,
)


def resolve_source_dir(project_root: Path, value: str | Path) -> Path:
    """解析光学源目录；相对路径统一按项目根目录解释。"""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else project_root / path).resolve()


def month_folder(raw_dir: Path, month: int) -> Path | None:
    """兼容 ``4`` 和 ``out_4`` 两种既有月份目录名。"""
    for name in (str(month), f"out_{month}"):
        candidate = raw_dir / name
        if candidate.is_dir():
            return candidate
    return None


def _month_raster_candidates(raw_dir: Path, month: int) -> list[Path]:
    folder = month_folder(raw_dir, month)
    if folder is None:
        return []
    files = [
        path.resolve()
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_OPTICAL_SUFFIXES
    ]
    return sorted(set(files), key=lambda path: path.name.lower())


def ignored_month_files(raw_dir: Path, month: int) -> list[Path]:
    """返回不会作为四波段反射率读取的 Planet QA/UDM/Visual TIFF。"""
    return [
        path
        for path in _month_raster_candidates(raw_dir, month)
        if _PLANET_ANCILLARY_PATTERN.search(path.stem)
    ]


def optical_month_files(raw_dir: Path, month: int) -> list[Path]:
    """返回一个月份内的四波段候选影像，不混入 Planet QA/UDM/Visual。"""
    return [
        path
        for path in _month_raster_candidates(raw_dir, month)
        if not _PLANET_ANCILLARY_PATTERN.search(path.stem)
    ]


def parse_band_map(value: str | None) -> dict[str, int] | None:
    """解析 ``auto``、``1,2,3,4`` 或带名称的波段映射。

    返回顺序固定为 blue/green/red/nir 的字典；``None`` 表示稍后从栅格
    元数据自动识别。显式映射必须使用四个互不重复的正整数。
    """
    text = (value or "").strip().lower()
    if text in {"", "auto"}:
        return None

    if "=" not in text:
        parts = [item.strip() for item in text.split(",") if item.strip()]
        if len(parts) != 4:
            raise ValueError(
                "--band-map 必须写为 1,2,3,4，或 "
                "blue=1,green=2,red=3,nir=4，或 auto。"
            )
        try:
            mapping = dict(zip(OPTICAL_BAND_NAMES, (int(item) for item in parts)))
        except ValueError as exc:
            raise ValueError("--band-map 中的波段号必须是正整数。") from exc
    else:
        mapping: dict[str, int] = {}
        for item in text.split(","):
            if "=" not in item:
                raise ValueError(
                    "--band-map 的命名格式应为 blue=1,green=2,red=3,nir=4。"
                )
            name, raw_index = (part.strip() for part in item.split("=", 1))
            if name not in OPTICAL_BAND_NAMES:
                raise ValueError(f"--band-map 含未知名称 {name!r}；只允许 {OPTICAL_BAND_NAMES}。")
            if name in mapping:
                raise ValueError(f"--band-map 重复填写了 {name}。")
            try:
                mapping[name] = int(raw_index)
            except ValueError as exc:
                raise ValueError(f"{name} 的波段号必须是正整数：{raw_index!r}") from exc
        missing = [name for name in OPTICAL_BAND_NAMES if name not in mapping]
        if missing:
            raise ValueError(f"--band-map 缺少这些波段：{missing}")

    indexes = [mapping[name] for name in OPTICAL_BAND_NAMES]
    if any(index <= 0 for index in indexes):
        raise ValueError("--band-map 的波段号必须从 1 开始。")
    if len(set(indexes)) != 4:
        raise ValueError("B/G/R/NIR 必须对应四个不同的波段号。")
    return {name: mapping[name] for name in OPTICAL_BAND_NAMES}


def band_map_text(mapping: dict[str, int] | None) -> str:
    if mapping is None:
        return "auto"
    return ",".join(f"{name}={mapping[name]}" for name in OPTICAL_BAND_NAMES)


def band_indexes(mapping: dict[str, int]) -> list[int]:
    """按指数公式要求返回 B/G/R/NIR 的 Rasterio 波段号。"""
    return [int(mapping[name]) for name in OPTICAL_BAND_NAMES]


def _semantic_band(text: str) -> str | None:
    """从波段描述或标签中识别一个明确的光谱语义。"""
    normalized = re.sub(r"[_\-/]+", " ", str(text).strip().lower())
    normalized = re.sub(r"\s+", " ", normalized)
    if re.search(r"\b(nir|near infrared|nearinfrared)\b", normalized):
        return "nir"
    if re.search(r"\bblue\b", normalized):
        return "blue"
    if re.search(r"\bgreen\b", normalized):
        return "green"
    # Red-edge 不是红光，不能因为包含 red 就误判。
    if "red edge" not in normalized and "rededge" not in normalized and re.search(
        r"\bred\b", normalized
    ):
        return "red"
    return None


def detect_band_map(src: rasterio.io.DatasetReader) -> dict[str, int] | None:
    """尝试从 description、band tags 和 ColorInterp 识别 B/G/R/NIR。"""
    candidates: dict[str, set[int]] = {name: set() for name in OPTICAL_BAND_NAMES}
    for index in range(1, src.count + 1):
        description = src.descriptions[index - 1] or ""
        tag_text = " ".join(
            f"{key} {value}" for key, value in sorted(src.tags(index).items())
        )
        semantic = _semantic_band(f"{description} {tag_text}")
        if semantic:
            candidates[semantic].add(index)

        color_name = src.colorinterp[index - 1].name.lower()
        if color_name in {"blue", "green", "red"}:
            candidates[color_name].add(index)

    # 用户已经确认输入只包含蓝、绿、红、近红外四种波段。因此当 RGB 可由
    # 元数据确认且整幅恰好四波段时，唯一剩余波段可以安全确定为 NIR。
    known_visible = set().union(
        candidates["blue"], candidates["green"], candidates["red"]
    )
    if src.count == 4 and all(len(candidates[name]) == 1 for name in ("blue", "green", "red")):
        remaining = set(range(1, 5)) - known_visible
        if len(remaining) == 1 and not candidates["nir"]:
            candidates["nir"] = remaining

    if not all(len(candidates[name]) == 1 for name in OPTICAL_BAND_NAMES):
        return None
    mapping = {name: next(iter(candidates[name])) for name in OPTICAL_BAND_NAMES}
    if len(set(mapping.values())) != 4:
        return None
    return mapping


def _small_sample(src: rasterio.io.DatasetReader, mapping: dict[str, int]) -> dict[str, float | None]:
    height = min(src.height, 128)
    width = min(src.width, 128)
    sample = src.read(
        band_indexes(mapping),
        out_shape=(4, height, width),
        masked=True,
    ).astype(np.float32).filled(np.nan)
    values = sample[np.isfinite(sample)]
    if not values.size:
        return {"p02": None, "p50": None, "p98": None}
    p02, p50, p98 = np.percentile(values, [2, 50, 98])
    return {"p02": float(p02), "p50": float(p50), "p98": float(p98)}


@dataclass
class OpticalSourceInspection:
    """统一入口在创建版本前得到的光学源检查结果。"""

    raw_dir: Path
    requested_band_map: dict[str, int] | None
    band_map: dict[str, int] | None
    month_files: dict[int, list[Path]]
    ignored_files: dict[int, list[Path]]
    records: list[dict[str, Any]]
    warnings: list[str]
    errors: list[str]


def inspect_optical_source(
    raw_dir: Path,
    months: list[int],
    requested_band_map: dict[str, int] | None,
    reflectance_scale: float,
) -> OpticalSourceInspection:
    """读取小型 TIFF/DAT 头信息，解析波段并检查来源的一致性。

    每个月只对第一景读取 128×128 的降采样样本用于量纲提示；不会加载整幅影像。
    所有文件仍会检查能否打开、波段数量及显式映射是否与可识别元数据冲突。
    """
    raw_dir = raw_dir.resolve()
    warnings: list[str] = []
    errors: list[str] = []
    month_files = {int(month): optical_month_files(raw_dir, int(month)) for month in months}
    ignored_files = {int(month): ignored_month_files(raw_dir, int(month)) for month in months}
    records: list[dict[str, Any]] = []
    detected_maps: list[tuple[Path, dict[str, int]]] = []

    if not raw_dir.is_dir():
        errors.append(f"光学源目录不存在：{raw_dir}")

    for month in months:
        files = month_files[int(month)]
        if ignored_files[int(month)]:
            warnings.append(
                f"{month} 月忽略 Planet 辅助/显示 TIFF："
                f"{[path.name for path in ignored_files[int(month)]]}"
            )
        if not files:
            continue
        month_reference: dict[str, Any] | None = None
        for file_index, path in enumerate(files):
            try:
                with rasterio.open(path) as src:
                    detected = detect_band_map(src)
                    if detected is not None:
                        detected_maps.append((path, detected))
                    if requested_band_map is not None:
                        largest = max(band_indexes(requested_band_map))
                        if src.count < largest:
                            errors.append(
                                f"影像只有 {src.count} 个波段，但映射需要波段 {largest}：{path}"
                            )
                        if detected is not None and detected != requested_band_map:
                            errors.append(
                                "显式 --band-map 与影像元数据冲突："
                                f"{path}；配置={band_map_text(requested_band_map)}；"
                                f"元数据={band_map_text(detected)}"
                            )

                    grid = {
                        "crs": str(src.crs) if src.crs else None,
                        "resolution": [float(abs(src.res[0])), float(abs(src.res[1]))],
                        "count": int(src.count),
                    }
                    if month_reference is None:
                        month_reference = grid
                    elif grid != month_reference:
                        errors.append(
                            f"{month} 月影像的 CRS、分辨率或波段数不一致：{path}"
                        )

                    if file_index == 0:
                        record = {
                            "month": int(month),
                            "file": str(path),
                            **grid,
                            "dtype": list(src.dtypes),
                            "descriptions": [value or "" for value in src.descriptions],
                            "colorinterp": [value.name for value in src.colorinterp],
                            "scales": [float(value) for value in src.scales],
                            "offsets": [float(value) for value in src.offsets],
                            "detected_band_map": detected,
                            "sample": None,
                        }
                        records.append(record)
            except Exception as exc:
                errors.append(f"无法打开光学影像 {path}：{exc}")

    resolved = requested_band_map
    if resolved is None:
        unique_maps = {
            tuple(mapping[name] for name in OPTICAL_BAND_NAMES)
            for _, mapping in detected_maps
        }
        if len(unique_maps) == 1:
            values = next(iter(unique_maps))
            resolved = dict(zip(OPTICAL_BAND_NAMES, values))
        elif len(unique_maps) > 1:
            examples = [f"{path.name}: {band_map_text(mapping)}" for path, mapping in detected_maps[:5]]
            errors.append(f"不同影像识别出的波段顺序不一致：{examples}")
        elif any(month_files.values()):
            errors.append(
                "无法从影像元数据自动确认 B/G/R/NIR 波段顺序。"
                "请查阅该批 Planet 产品说明后显式填写 --band-map；程序不会猜测。"
            )

    if resolved is not None:
        for record in records:
            path = Path(record["file"])
            try:
                with rasterio.open(path) as src:
                    if src.count >= max(band_indexes(resolved)):
                        record["sample"] = _small_sample(src, resolved)
            except Exception:
                continue
            sample = record.get("sample") or {}
            p98 = sample.get("p98")
            if p98 is not None and reflectance_scale > 0:
                normalized_p98 = float(p98) / float(reflectance_scale)
                record["normalized_p98"] = normalized_p98
                if normalized_p98 < 0.005:
                    warnings.append(
                        f"{record['month']} 月抽样反射率接近 0；当前 scale={reflectance_scale:g} 可能过大。"
                    )
                elif normalized_p98 > 3.0:
                    warnings.append(
                        f"{record['month']} 月抽样反射率过大；当前 scale={reflectance_scale:g} 可能过小。"
                    )

    return OpticalSourceInspection(
        raw_dir=raw_dir,
        requested_band_map=requested_band_map,
        band_map=resolved,
        month_files=month_files,
        ignored_files=ignored_files,
        records=records,
        warnings=warnings,
        errors=errors,
    )


def inspection_lines(inspection: OpticalSourceInspection) -> list[str]:
    """生成人工可读的轻量检查摘要。"""
    lines = [
        f"光学源目录: {inspection.raw_dir}",
        f"波段映射: {band_map_text(inspection.band_map)}",
    ]
    for month in sorted(inspection.month_files):
        files = inspection.month_files[month]
        if not files:
            lines.append(f"  M{month}: 未发现 .dat/.tif/.tiff")
            continue
        record = next((item for item in inspection.records if item["month"] == month), None)
        if record is None:
            lines.append(f"  M{month}: {len(files)} 景；首景无法读取")
            continue
        sample = record.get("sample") or {}
        sample_text = ""
        if sample.get("p98") is not None:
            sample_text = (
                f"；抽样原值 P02/P50/P98="
                f"{sample['p02']:.3g}/{sample['p50']:.3g}/{sample['p98']:.3g}"
            )
        lines.append(
            f"  M{month}: {len(files)} 景；{Path(record['file']).name}；"
            f"{record['count']} 波段；分辨率={record['resolution']}；CRS={record['crs']}"
            f"{sample_text}"
        )
        lines.append(
            f"       descriptions={record['descriptions']}；colorinterp={record['colorinterp']}"
        )
    lines.extend(f"  [提示] {message}" for message in inspection.warnings)
    lines.extend(f"  [错误] {message}" for message in inspection.errors)
    return lines
