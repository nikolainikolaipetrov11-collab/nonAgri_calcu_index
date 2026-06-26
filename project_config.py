"""
非农化指数计算项目的统一路径与运行参数配置。

这个文件放在项目根目录，三个脚本都会从这里读取路径。
默认约定：
1. GF-1 原始影像只读取 F:/test/date/raw，不在本项目中复制原始影像。
2. 中间镶嵌结果和最终 CSV/NPY 输出都写到本项目 out_nonAgri 目录下。
3. 地块矢量 shp 如不在默认位置，请用 NONAGRI_PARCEL_SHP 环境变量指定。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def _env_path(name: str, default: Path) -> Path:
    """读取路径类环境变量；未设置时使用默认路径。"""
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


def _env_int(name: str, default: int) -> int:
    """读取整数类环境变量；填写错误时退回默认值，避免脚本直接崩溃。"""
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


class ProjectConfig:
    """集中管理本项目脚本需要使用的路径和处理参数。"""

    def __init__(self) -> None:
        self.project_root = Path(__file__).resolve().parent

        # 原非粮化项目的数据根目录。GF-1 原始影像统一从 date_root/raw 读取。
        self.date_root = _env_path("NONAGRI_DATE_ROOT", Path("F:/test/date"))
        self.date_raw_dir = _env_path("NONAGRI_RAW_DIR", self.date_root / "raw")

        # 本项目独立运行时，派生数据都放回当前项目目录，避免污染原项目目录。
        self.date_out_non_agri_dir = _env_path(
            "NONAGRI_OUT_DIR",
            self.project_root / "out_nonAgri",
        )
        self.date_process_dir = _env_path(
            "NONAGRI_PROCESS_DIR",
            self.date_out_non_agri_dir / "process",
        )

        self.parcel_shp = self._detect_parcel_shp()

        cpu_count = os.cpu_count() or 4
        default_workers = max(1, min(cpu_count - 1, 8))
        self._settings: dict[str, dict[str, Any]] = {
            "processing": {
                "chunk_size": _env_int("NONAGRI_CHUNK_SIZE", 1024),
                "mosaic_chunk_size": _env_int("NONAGRI_MOSAIC_CHUNK_SIZE", 4096),
                "max_workers": _env_int("NONAGRI_MAX_WORKERS", default_workers),
                # 现有张量构建逻辑按 7 个月时序预留维度。
                "full_months": [1, 2, 3, 4, 5, 6, 7],
            }
        }

    def _detect_parcel_shp(self) -> Path:
        env_value = os.environ.get("NONAGRI_PARCEL_SHP")
        if env_value:
            return Path(env_value).expanduser().resolve()

        candidates = [
            self.date_root / "parcel.shp",
            self.date_root / "shp" / "parcel.shp",
            self.date_root / "vector" / "parcel.shp",
            self.project_root / "data" / "parcel.shp",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()

        # 找不到时返回最常见的默认位置，校验函数会给出明确错误说明。
        return candidates[0].resolve()

    def get(self, section: str, key: str) -> Any:
        return self._settings[section][key]

    def ensure_runtime_dirs(self) -> None:
        """创建脚本输出目录；不会创建或复制 raw 原始影像目录。"""
        self.date_out_non_agri_dir.mkdir(parents=True, exist_ok=True)
        self.date_process_dir.mkdir(parents=True, exist_ok=True)

    def validate_for_optical(self) -> list[str]:
        errors = self._validate_common_inputs()
        if self.date_raw_dir.exists():
            month_dirs = [p for p in self.date_raw_dir.iterdir() if p.is_dir()]
            if not month_dirs:
                errors.append(
                    f"GF-1 原始影像目录没有月份子目录：{self.date_raw_dir}"
                )
        return errors

    def validate_for_texture(self) -> list[str]:
        return self._validate_common_inputs()

    def _validate_common_inputs(self) -> list[str]:
        errors: list[str] = []
        if not self.date_raw_dir.exists():
            errors.append(f"GF-1 原始影像目录不存在：{self.date_raw_dir}")
        if not self.parcel_shp.exists():
            errors.append(
                "地块矢量 shp 不存在："
                f"{self.parcel_shp}。请设置环境变量 NONAGRI_PARCEL_SHP 指向实际 shp 文件。"
            )
        return errors

    def format_errors(self, title: str, errors: list[str]) -> str:
        lines = [title]
        lines.extend(f"  - {error}" for error in errors)
        lines.append("当前路径配置：")
        lines.extend(f"  {line}" for line in self.summary_lines())
        return "\n".join(lines)

    def summary_lines(self) -> list[str]:
        return [
            f"project_root = {self.project_root}",
            f"date_root = {self.date_root}",
            f"date_raw_dir = {self.date_raw_dir}",
            f"date_process_dir = {self.date_process_dir}",
            f"date_out_non_agri_dir = {self.date_out_non_agri_dir}",
            f"parcel_shp = {self.parcel_shp}",
            f"max_workers = {self.get('processing', 'max_workers')}",
        ]


CONFIG = ProjectConfig()


if __name__ == "__main__":
    print("非农化指数计算项目路径配置：")
    for item in CONFIG.summary_lines():
        print(f"  {item}")
