"""VLM模块共用的路径解析和安全写出工具。"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"缺少JSON文件：{path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON文件损坏：{path}；{exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"JSON顶层必须是对象：{path}")
    return payload


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """先写临时文件再替换，避免中断后留下半截运行记录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def next_run_dir(root: Path) -> Path:
    """为VLM运行生成递增目录，历史结果不会被覆盖。"""
    root.mkdir(parents=True, exist_ok=True)
    existing = []
    for path in root.iterdir():
        match = re.fullmatch(r"run_(\d+)", path.name)
        if path.is_dir() and match:
            existing.append(int(match.group(1)))
    result = root / f"run_{(max(existing, default=0) + 1):03d}"
    result.mkdir(parents=False, exist_ok=False)
    (root / "latest_run.txt").write_text(result.name + "\n", encoding="utf-8")
    return result


def latest_run_dir(root: Path) -> Path:
    pointer = root / "latest_run.txt"
    if not pointer.is_file():
        raise FileNotFoundError(f"没有VLM运行指针：{pointer}；请先执行像素导出。")
    name = pointer.read_text(encoding="utf-8").strip()
    path = (root / name).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"VLM运行指针越出运行目录：{pointer}") from exc
    if not path.is_dir():
        raise FileNotFoundError(f"VLM运行目录不存在：{path}")
    return path


def resolve_selftrain_run(iter_root: Path, requested: str | Path | None = None) -> Path:
    if requested:
        value = Path(requested)
        path = value if value.is_absolute() else iter_root / value
    else:
        pointer = iter_root / "latest_run.txt"
        if not pointer.is_file():
            raise FileNotFoundError(f"缺少自训练运行指针：{pointer}")
        path = iter_root / pointer.read_text(encoding="utf-8").strip()
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"自训练运行目录不存在：{path}")
    return path


def _feature_run_is_usable(path: Path, months: list[int]) -> bool:
    try:
        run_manifest = load_json(path / "run_manifest.json")
        feature_manifest = load_json(path / "feature_manifest.json")
    except (FileNotFoundError, ValueError):
        return False
    try:
        run_months = sorted(int(value) for value in run_manifest.get("months", []))
    except (TypeError, ValueError):
        return False
    return (
        run_manifest.get("status") == "complete"
        and run_months == sorted(months)
        and feature_manifest.get("feature_count") == 47
    )


def resolve_feature_run(
    index_runs_dir: Path,
    months: list[int],
    requested: str | Path | None = None,
) -> Path:
    """选择完整47维版本；显式指定错误时立即报错，不悄悄换版本。"""
    root = index_runs_dir.resolve()
    if requested:
        value = Path(requested)
        path = (value if value.is_absolute() else root / value).resolve()
        if not _feature_run_is_usable(path, months):
            raise ValueError(f"指定的特征版本不完整或口径不符：{path}")
        return path

    candidates = [
        path
        for path in root.iterdir()
        if path.is_dir() and _feature_run_is_usable(path, months)
    ] if root.is_dir() else []
    if not candidates:
        raise FileNotFoundError(f"没有发现完整47维特征版本：{root}")
    return max(
        candidates,
        key=lambda path: (
            (path / "Dynamic_TimeSeries_LongTable.csv").stat().st_mtime
            if (path / "Dynamic_TimeSeries_LongTable.csv").exists()
            else path.stat().st_mtime,
            path.name,
        ),
    )


def month_folder(root: Path, month: int) -> Path | None:
    for name in (str(int(month)), f"out_{int(month)}"):
        candidate = root / name
        if candidate.is_dir():
            return candidate
    return None


def safe_parcel_name(parcel_id: str) -> str:
    """把业务编号转换为安全目录名，同时用哈希避免清洗后重名。"""
    cleaned = re.sub(r"[^0-9A-Za-z_-]+", "_", str(parcel_id)).strip("_") or "parcel"
    digest = hashlib.sha1(str(parcel_id).encode("utf-8")).hexdigest()[:8]
    return f"{cleaned[:32]}_{digest}"
