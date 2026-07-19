"""指数序列版本运行上下文。

这个模块只负责输入校验、版本目录、来源指纹和运行清单，不包含具体指数公式。
把这些职责集中起来，可以保证不同 shp 的结果不会因为复用同一输出目录而串用。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd


VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
SHAPEFILE_PARTS = (".shp", ".dbf", ".shx", ".prj", ".cpg")


def _now_text() -> str:
    """使用带时区时间，方便移动到其他电脑后仍能正确比较运行记录。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """先写临时文件再替换，避免程序中断时留下半截 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"JSON 清单损坏，无法安全继续运行：{path}；{exc}") from exc


def resolve_local_shp(project_root: Path, shp_root: Path, value: str | Path) -> Path:
    """把相对路径按项目根目录解析，并限制在项目本地 shp 目录内。"""
    path = Path(value).expanduser()
    path = (path if path.is_absolute() else project_root / path).resolve()
    if path.suffix.lower() != ".shp":
        raise ValueError(f"地块矢量必须是 .shp 文件：{path}")
    try:
        path.relative_to(shp_root.resolve())
    except ValueError as exc:
        raise ValueError(f"地块矢量必须位于项目本地目录 {shp_root} 中：{path}") from exc
    return path


def shapefile_family(shp_path: Path) -> list[Path]:
    """返回参与来源指纹计算的 Shapefile 同名文件。"""
    files = [shp_path.with_suffix(suffix) for suffix in SHAPEFILE_PARTS]
    required = files[:4]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Shapefile 缺少必要配套文件：{missing}")
    return [path for path in files if path.exists()]


def shapefile_fingerprint(shp_path: Path) -> str:
    """综合几何、属性表、空间索引和坐标系文件计算 SHA256。"""
    digest = hashlib.sha256()
    for path in shapefile_family(shp_path):
        digest.update(path.suffix.lower().encode("ascii"))
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def validate_shapefile(shp_path: Path) -> dict[str, Any]:
    """检查指数统计依赖的关键字段、坐标系、编号唯一性和几何有效性。"""
    family = shapefile_family(shp_path)
    gdf = gpd.read_file(shp_path)
    if gdf.empty:
        raise ValueError(f"地块矢量没有任何记录：{shp_path}")
    if gdf.crs is None:
        raise ValueError(f"地块矢量缺少坐标系，请补齐 .prj：{shp_path}")
    if "parcel_id" not in gdf.columns:
        raise ValueError(f"地块矢量缺少 parcel_id 字段：{shp_path}")

    parcel_ids = gdf["parcel_id"]
    normalized = parcel_ids.astype("string").str.replace(r"\.0$", "", regex=True).str.strip()
    empty_ids = parcel_ids.isna() | normalized.isna() | normalized.eq("")
    if bool(empty_ids.any()):
        raise ValueError(f"地块矢量存在 {int(empty_ids.sum())} 条空 parcel_id，请先补齐编号。")
    duplicate_count = int(normalized.duplicated().sum())
    if duplicate_count:
        raise ValueError(f"地块矢量存在 {duplicate_count} 个重复 parcel_id，请先修正编号。")

    empty_geometry = gdf.geometry.isna() | gdf.geometry.is_empty
    # 空/无效几何仍保留 parcel_id；提取阶段写 NaN 和质量标记，便于回到 GIS 精确修复。
    invalid_geometry = (~empty_geometry) & (~gdf.geometry.is_valid)

    return {
        "parcel_count": int(len(gdf)),
        "crs": str(gdf.crs),
        "bounds": [float(value) for value in gdf.total_bounds],
        "empty_geometry_count": int(empty_geometry.sum()),
        "invalid_geometry_count": int(invalid_geometry.sum()),
        "files": [str(path) for path in family],
    }


def _month_folder(raw_dir: Path, month: int) -> Path | None:
    """兼容现有原始数据中的 4 和 out_4 两种月份目录名。"""
    for name in (str(month), f"out_{month}"):
        candidate = raw_dir / name
        if candidate.is_dir():
            return candidate
    return None


def raw_month_signature(raw_dir: Path, month: int) -> str | None:
    """按文件名、大小和修改时间记录原始数据版本，避免对大影像做全量哈希。"""
    folder = _month_folder(raw_dir, month)
    if folder is None:
        return None
    dat_files = sorted(folder.glob("*.dat"), key=lambda path: path.name.lower())
    if not dat_files:
        return None
    digest = hashlib.sha256()
    for path in dat_files:
        stat = path.stat()
        digest.update(path.name.encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def sar_month_files(sar_raw_dir: Path, month: int) -> list[Path]:
    """返回一个月份目录中的 SAR TIFF；不把 .ovr/.pyr 等金字塔当作原始影像。"""
    folder = _month_folder(sar_raw_dir, month)
    if folder is None:
        return []
    files = [
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    ]
    return sorted({path.resolve() for path in files}, key=lambda path: path.name.lower())


def sar_month_signature(sar_raw_dir: Path, month: int) -> str | None:
    """记录月度 SAR 文件身份；大影像只使用文件名、大小和时间，不做全量哈希。"""
    files = sar_month_files(sar_raw_dir, month)
    if not files:
        return None
    digest = hashlib.sha256()
    for path in files:
        stat = path.stat()
        digest.update(path.name.encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def file_identity(path: Path) -> str | None:
    """为大型版本质量镶嵌生成轻量身份标记，不重新读取整幅 TIFF。"""
    if not path.exists():
        return None
    stat = path.stat()
    payload = f"{path.name}|{stat.st_size}|{stat.st_mtime_ns}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class IndexRunContext:
    """一套 shp 对应的一次可追溯指数序列运行。"""

    project_root: Path
    shp_root: Path
    index_runs_dir: Path
    process_dir: Path
    mosaic_dir: Path
    raw_dir: Path
    sar_raw_dir: Path
    shp_path: Path
    run_id: str
    months: list[int]
    calc_version: str
    output_dir: Path
    shp_hash: str
    parcel_info: dict[str, Any]
    raw_signatures: dict[str, str | None]
    sar_signatures: dict[str, str | None]
    manifest_path: Path
    manifest: dict[str, Any] = field(default_factory=dict)

    def source_metadata(self, month: int, mosaic_path: Path | None = None) -> dict[str, Any]:
        """写入月度 CSV 元数据，并供跳过逻辑核对来源。"""
        try:
            relative_shp = self.shp_path.relative_to(self.project_root).as_posix()
        except ValueError:
            relative_shp = str(self.shp_path)
        metadata: dict[str, Any] = {
            "run_id": self.run_id,
            "shp_path": relative_shp,
            "shp_hash": self.shp_hash,
            "raw_signature": self.raw_signatures.get(str(month)),
        }
        if mosaic_path is not None:
            metadata["mosaic_identity"] = file_identity(mosaic_path)
        return metadata

    def sar_source_metadata(self, month: int, raster_path: Path | None = None) -> dict[str, Any]:
        """写入 SAR CSV 元数据，明确灰度代理口径并防止串用另一版影像。"""
        try:
            relative_shp = self.shp_path.relative_to(self.project_root).as_posix()
        except ValueError:
            relative_shp = str(self.shp_path)
        metadata: dict[str, Any] = {
            "run_id": self.run_id,
            "shp_path": relative_shp,
            "shp_hash": self.shp_hash,
            "sar_signature": self.sar_signatures.get(str(month)),
        }
        if raster_path is not None:
            metadata["sar_identity"] = file_identity(raster_path)
        return metadata

    def mark_stage(self, name: str, status: str, details: dict[str, Any] | None = None) -> None:
        stages = self.manifest.setdefault("stages", {})
        stage = stages.setdefault(name, {})
        stage.update({"status": status, "updated_at": _now_text()})
        if details:
            stage.update(details)
        if status == "running":
            self.manifest["status"] = "running"
            self.manifest.pop("error", None)
        elif self.manifest.get("status") != "complete":
            self.manifest["status"] = "partial"
        self.manifest["updated_at"] = _now_text()
        _write_json(self.manifest_path, self.manifest)

    def mark_complete(self) -> None:
        self.manifest["status"] = "complete"
        self.manifest.pop("error", None)
        self.manifest["completed_at"] = _now_text()
        self.manifest["updated_at"] = _now_text()
        _write_json(self.manifest_path, self.manifest)

    def mark_failed(self, error: Exception) -> None:
        self.manifest["status"] = "failed"
        self.manifest["error"] = str(error)
        self.manifest["updated_at"] = _now_text()
        _write_json(self.manifest_path, self.manifest)


def create_index_run(
    config: Any,
    shp_value: str | Path,
    run_id: str,
    months: list[int],
    calc_version: str,
    processing_config: dict[str, Any] | None = None,
) -> IndexRunContext:
    """校验输入并创建或安全恢复一个版本目录。"""
    if not VERSION_PATTERN.fullmatch(run_id):
        raise ValueError("版本名只能包含英文字母、数字、下划线和连字符，且长度不超过 64。")
    normalized_months = sorted(set(int(month) for month in months))
    configured_months = {int(month) for month in config.get("processing", "full_months")}
    invalid_months = [month for month in normalized_months if month not in configured_months]
    if invalid_months or not normalized_months:
        raise ValueError(f"月份必须来自 {sorted(configured_months)}；当前无效值：{invalid_months}")

    shp_path = resolve_local_shp(config.project_root, config.shp_root, shp_value)
    parcel_info = validate_shapefile(shp_path)
    shp_hash = shapefile_fingerprint(shp_path)
    output_dir = (config.index_runs_dir / run_id).resolve()
    output_dir.relative_to(config.index_runs_dir.resolve())
    manifest_path = output_dir / "run_manifest.json"
    raw_signatures = {
        str(month): raw_month_signature(config.date_raw_dir, month)
        for month in normalized_months
    }
    sar_signatures = {
        str(month): sar_month_signature(config.sar_raw_dir, month)
        for month in normalized_months
    }

    existing = _load_json(manifest_path)
    if existing is None and output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            f"版本目录已存在但没有 run_manifest.json，无法确认来源，请换一个版本名：{output_dir}"
        )
    relative_shp = str(shp_path.relative_to(config.project_root)).replace("\\", "/")
    compatibility = {
        "run_id": run_id,
        "shp_path": relative_shp,
        "shp_hash": shp_hash,
        "months": normalized_months,
        "calc_version": calc_version,
        "processing_config": processing_config or {},
    }
    if existing is not None:
        mismatches = {
            key: {"existing": existing.get(key), "current": value}
            for key, value in compatibility.items()
            if existing.get(key) != value
        }
        if existing.get("raw_signatures") != raw_signatures:
            completed_stage = any(
                stage.get("status") == "complete"
                for stage in existing.get("stages", {}).values()
            )
            monthly_outputs_exist = any(output_dir.glob("Optical_Features_out_*.csv"))
            if not completed_stage and not monthly_outputs_exist:
                # 只做过 --check-only 或输入检查失败时尚无计算成果，允许原始数据补齐后
                # 刷新清单；一旦生成月度结果就必须换版本，不能改变其数据来源。
                existing["raw_signatures"] = raw_signatures
                existing.pop("error", None)
                existing["updated_at"] = _now_text()
                _write_json(manifest_path, existing)
            else:
                mismatches["raw_signatures"] = {
                    "existing": existing.get("raw_signatures"),
                    "current": raw_signatures,
                }
        if existing.get("sar_signatures") != sar_signatures:
            sar_complete = existing.get("stages", {}).get("sar", {}).get("status") == "complete"
            sar_outputs_exist = any(output_dir.glob("SAR_Features_out_*.csv"))
            if not sar_complete and not sar_outputs_exist:
                # 允许先完成光学、后补 SAR；一旦已有 SAR 结果则必须换版本名。
                existing["sar_signatures"] = sar_signatures
                existing["sar_raw_dir"] = str(config.sar_raw_dir)
                existing.pop("error", None)
                existing["updated_at"] = _now_text()
                _write_json(manifest_path, existing)
            else:
                mismatches["sar_signatures"] = {
                    "existing": existing.get("sar_signatures"),
                    "current": sar_signatures,
                }
        if mismatches:
            raise ValueError(
                "同一版本名对应的输入已经变化，为防止混入旧结果，请使用新的 --version。"
                f"差异：{mismatches}"
            )
        manifest = existing
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            **compatibility,
            "status": "prepared",
            "created_at": _now_text(),
            "updated_at": _now_text(),
            "shp_files": parcel_info["files"],
            "parcel_count": parcel_info["parcel_count"],
            "crs": parcel_info["crs"],
            "bounds": parcel_info["bounds"],
            "empty_geometry_count": parcel_info["empty_geometry_count"],
            "invalid_geometry_count": parcel_info["invalid_geometry_count"],
            "raw_dir": str(config.date_raw_dir),
            "raw_signatures": raw_signatures,
            "sar_raw_dir": str(config.sar_raw_dir),
            "sar_signatures": sar_signatures,
            # 地块主景选择依赖当前 shp，因此最终月度镶嵌必须放在版本目录内。
            "process_dir": str(config.date_process_dir),
            "mosaic_dir": str(output_dir / "mosaics"),
            "output_dir": str(output_dir),
            "stages": {},
        }
        _write_json(manifest_path, manifest)

    return IndexRunContext(
        project_root=config.project_root,
        shp_root=config.shp_root,
        index_runs_dir=config.index_runs_dir,
        process_dir=config.date_process_dir,
        mosaic_dir=output_dir / "mosaics",
        raw_dir=config.date_raw_dir,
        sar_raw_dir=config.sar_raw_dir,
        shp_path=shp_path,
        run_id=run_id,
        months=normalized_months,
        calc_version=calc_version,
        output_dir=output_dir,
        shp_hash=shp_hash,
        parcel_info=parcel_info,
        raw_signatures=raw_signatures,
        sar_signatures=sar_signatures,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def update_raster_cache_manifest(context: IndexRunContext) -> Path:
    """在光学阶段成功后登记当前 shp 版本的质量镶嵌及原始数据版本。"""
    cache_path = context.mosaic_dir / "raster_cache_manifest.json"
    cache = _load_json(cache_path) or {"calc_version": context.calc_version, "months": {}}
    cache["calc_version"] = context.calc_version
    cache["processing_config"] = context.manifest.get("processing_config", {})
    cache["updated_at"] = _now_text()
    months_payload = cache.setdefault("months", {})
    for month in context.months:
        mosaic = context.mosaic_dir / f"Optical_Mosaic_out_{month}.tif"
        if mosaic.exists():
            months_payload[str(month)] = {
                "raw_signature": context.raw_signatures.get(str(month)),
                "mosaic_path": str(mosaic),
                "mosaic_identity": file_identity(mosaic),
                "updated_at": _now_text(),
            }
    _write_json(cache_path, cache)
    return cache_path
