"""非农化指数计算项目的统一路径与运行参数配置。

这个文件放在项目根目录，供特征计算、样本划分、模型训练和迭代自训练脚本统一读取路径。
项目部署在移动硬盘上，盘符可能变化，所以默认路径都按当前 project_config.py 所在盘符自动推导。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


# ==================== 用户手动配置区 ====================
# 分区统计使用的地块 shp。这里只需要修改引号中的“路径 + 文件名”。
# 写相对路径时，会自动使用项目当前所在移动硬盘的盘符，例如：
#   r"test\shp\new_parcel.shp" -> F:\test\shp\new_parcel.shp（项目在 F: 盘时）
# 也可以填写完整绝对路径，例如：r"D:\vector\new_parcel.shp"。
# 临时设置的 NONAGRI_PARCEL_SHP 环境变量优先级更高，不会改动这里的长期配置。
MANUAL_PARCEL_SHP = r"test\shp\dk.shp"


def _env_path(name: str, default: Path) -> Path:
    """读取路径类环境变量；未设置时使用默认路径。"""
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


def _same_drive_path(project_root: Path, *parts: str) -> Path:
    """按项目当前盘符拼接路径，用于适配移动硬盘盘符变化。"""
    if project_root.drive:
        return Path(project_root.drive + "\\").joinpath(*parts)
    return project_root.parent.joinpath(*parts)


def _env_int(name: str, default: int) -> int:
    """读取整数环境变量；填写错误时回退到默认值。"""
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """读取小数环境变量；填写错误时回退到默认值。"""
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_optional_float(name: str, default: float | None) -> float | None:
    """读取可为空的小数；设置为 none/null 时表示不额外指定 NoData。"""
    value = os.environ.get(name)
    if not value:
        return default
    if value.strip().lower() in {"none", "null", "nan"}:
        return None
    try:
        return float(value)
    except ValueError:
        return default


def _env_int_list(name: str, default: list[int]) -> list[int]:
    """读取逗号分隔的整数列表，例如纹理计算距离 1,2。"""
    value = os.environ.get(name)
    if not value:
        return default
    try:
        parsed = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError:
        return default
    return [item for item in parsed if item > 0] or default


def _env_float_list(name: str, default: list[float]) -> list[float]:
    """读取逗号分隔的小数列表，用于统一配置多轮阈值。"""
    value = os.environ.get(name)
    if not value:
        return default
    try:
        parsed = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError:
        return default
    return parsed or default


class ProjectConfig:
    """集中管理本项目脚本需要使用的路径和处理参数。"""

    def __init__(self) -> None:
        self.project_root = Path(__file__).resolve().parent
        self.project_drive = self.project_root.drive

        default_test_root = _same_drive_path(self.project_root, "test")
        self.test_root = _env_path("NONAGRI_TEST_ROOT", default_test_root)
        self.date_root = _env_path("NONAGRI_DATE_ROOT", self.test_root / "date")
        self.date_raw_dir = _env_path("NONAGRI_RAW_DIR", self.date_root / "raw")

        self.date_out_non_agri_dir = _env_path(
            "NONAGRI_OUT_DIR",
            self.project_root / "out_nonAgri",
        )
        # 修正版默认写入独立目录，保留旧版大文件用于对照，也避免误覆盖历史结果。
        self.feature_calc_dir = _env_path(
            "NONAGRI_FEATURE_DIR",
            self.date_out_non_agri_dir / "v2_corrected",
        )
        self.date_process_dir = _env_path(
            "NONAGRI_PROCESS_DIR",
            self.feature_calc_dir / "process",
        )

        self.raw_data_dir = _env_path("NONAGRI_RAW_DATA_DIR", self.project_root / "data" / "raw")
        self.raw_export_wide_csv = _env_path(
            "NONAGRI_RAW_EXPORT_CSV",
            self.raw_data_dir / "Export_Output.csv",
        )
        self.raw_export_long_csv = _env_path(
            "NONAGRI_RAW_EXPORT_LONG_CSV",
            self.raw_data_dir / "Export_Output_LongFormat.csv",
        )

        self.sample_dir = _env_path("NONAGRI_SAMPLE_DIR", self.project_root / "data" / "sample")
        self.prediction_out_dir = _env_path("NONAGRI_PRED_OUT_DIR", self.project_root / "data" / "out")
        self.train_long_csv = _env_path(
            "NONAGRI_TRAIN_LONG_CSV",
            self.sample_dir / "Train_LongFormat_HighConf.csv",
        )
        self.test_long_csv = _env_path(
            "NONAGRI_TEST_LONG_CSV",
            self.sample_dir / "Test_LongFormat_LowConf.csv",
        )
        self.test_prediction_csv = _env_path(
            "NONAGRI_TEST_PRED_CSV",
            self.prediction_out_dir / "Test_LongFormat_LowConf_pred.csv",
        )

        self.threshold_result_csv = _env_path(
            "NONAGRI_THRESHOLD_RESULT_CSV",
            self.raw_data_dir / "阈值分割结果.csv",
        )
        self.gold_sample_csv = _env_path(
            "NONAGRI_GOLD_SAMPLE_CSV",
            self.sample_dir / "Gold_Samples.csv",
        )
        self.iter_selftrain_dir = _env_path(
            "NONAGRI_ITER_SELFTRAIN_DIR",
            self.prediction_out_dir / "iter_selftrain",
        )

        self.feature_long_csv = _env_path(
            "NONAGRI_FEATURE_LONG_CSV",
            self.feature_calc_dir / "Dynamic_TimeSeries_LongTable.csv",
        )
        self.feature_wide_csv = _env_path(
            "NONAGRI_FEATURE_WIDE_CSV",
            self.feature_calc_dir / "Dynamic_TimeSeries_WideTable_Mutation.csv",
        )
        self.feature_tensor_npy = _env_path(
            "NONAGRI_FEATURE_TENSOR_NPY",
            self.feature_calc_dir / "Dynamic_TimeSeries_Tensor.npy",
        )
        self.feature_quality_npy = _env_path(
            "NONAGRI_FEATURE_QUALITY_NPY",
            self.feature_calc_dir / "Dynamic_TimeSeries_Quality.npy",
        )
        self.feature_manifest_json = _env_path(
            "NONAGRI_FEATURE_MANIFEST",
            self.feature_calc_dir / "feature_manifest.json",
        )

        self.parcel_shp = self._detect_parcel_shp()

        cpu_count = os.cpu_count() or 4
        default_workers = max(1, min(cpu_count - 1, 8))
        self._settings: dict[str, dict[str, Any]] = {
            "processing": {
                "chunk_size": _env_int("NONAGRI_CHUNK_SIZE", 1024),
                "mosaic_chunk_size": _env_int("NONAGRI_MOSAIC_CHUNK_SIZE", 4096),
                "max_workers": _env_int("NONAGRI_MAX_WORKERS", default_workers),
                "full_months": [4, 5, 6, 7, 8, 9, 10],
            },
            "indices": {
                # GF-1 预处理成果通常把表面反射率放大 10000 倍；运行时仍会做范围校验。
                "reflectance_scale": _env_float("NONAGRI_REFLECTANCE_SCALE", 10000.0),
                # 数据集未写入 nodata 元数据时，用 0 识别四波段同时为零的背景像元。
                "input_nodata": _env_optional_float("NONAGRI_INPUT_NODATA", 0.0),
                "reflectance_min": _env_float("NONAGRI_REFLECTANCE_MIN", -0.10),
                "reflectance_max": _env_float("NONAGRI_REFLECTANCE_MAX", 1.50),
                "min_stats_pixels": _env_int("NONAGRI_MIN_STATS_PIXELS", 9),
                "min_coverage": _env_float("NONAGRI_MIN_COVERAGE", 0.80),
                "min_index_valid": _env_float("NONAGRI_MIN_INDEX_VALID", 0.80),
            },
            "texture": {
                "min_pixels": _env_int("NONAGRI_TEX_MIN_PIXELS", 9),
                "levels": _env_int("NONAGRI_TEX_LEVELS", 32),
                "distances": _env_int_list("NONAGRI_TEX_DISTANCES", [1, 2]),
            },
            "quality": {
                "min_quality": _env_float("NONAGRI_MIN_QUALITY", 0.05),
            },
            "model": {
                "random_state": _env_int("NONAGRI_RANDOM_STATE", 42),
                "n_estimators": _env_int("NONAGRI_RF_TREES", 500),
                "min_samples_leaf": _env_int("NONAGRI_RF_MIN_LEAF", 3),
                "high_confidence_threshold": _env_float("NONAGRI_HIGH_CONF_THRESHOLD", 0.80),
                "high_confidence_margin": _env_float("NONAGRI_HIGH_CONF_MARGIN", 0.30),
            },
            "self_training": {
                # 初始阈值
                "init_conf": _env_float("NONAGRI_ST_INIT_CONF", 0.95),
                # 迭代阈值
                "iter_confs": _env_float_list("NONAGRI_ST_ITER_CONFS", [0.90, 0.85, 0.80]),
                # 自选样本阈值分割置信度门槛
                "model_conf": _env_float("NONAGRI_ST_MODEL_CONF", 0.75),
                # 最大似然概率差
                "model_margin": _env_float("NONAGRI_ST_MODEL_MARGIN", 0.20),
                "gold_weight": _env_float("NONAGRI_ST_GOLD_WEIGHT", 3.0),
                "rule_weight": _env_float("NONAGRI_ST_RULE_WEIGHT", 1.0),
                # 伪样本权重分布
                "pseudo_weights": _env_float_list("NONAGRI_ST_PSEUDO_WEIGHTS", [0.80, 0.50, 0.30]),
                "balance_min_per_class": _env_int("NONAGRI_ST_BAL_MIN_PER_CLASS", 300),
                "balance_majority_ratio": _env_int("NONAGRI_ST_BAL_MAJORITY_RATIO", 8),
                "balance_max_per_group": _env_int("NONAGRI_ST_BAL_MAX_PER_GROUP", 3000),
            },
        }

    def _detect_parcel_shp(self) -> Path:
        """确定分区统计 shp，优先级为环境变量、手动配置、自动候选路径。"""
        env_value = os.environ.get("NONAGRI_PARCEL_SHP")
        if env_value:
            return Path(env_value).expanduser().resolve()

        manual_value = MANUAL_PARCEL_SHP.strip()
        if manual_value:
            manual_path = Path(manual_value).expanduser()
            if manual_path.is_absolute():
                return manual_path.resolve()
            # 相对路径按移动硬盘根目录解析，项目盘符变化后无需再次改配置。
            return _same_drive_path(self.project_root, *manual_path.parts).resolve()

        candidates = [
            self.test_root / "shp" / "dk.shp",
            self.date_root / "parcel.shp",
            self.test_root / "shp" / "parcel.shp",
            self.date_root / "shp" / "parcel.shp",
            self.date_root / "vector" / "parcel.shp",
            self.project_root / "data" / "parcel.shp",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        return candidates[0].resolve()

    def get(self, section: str, key: str) -> Any:
        return self._settings[section][key]

    def ensure_runtime_dirs(self) -> None:
        """创建脚本输出目录，不会复制或改动原始影像数据。"""
        self.date_out_non_agri_dir.mkdir(parents=True, exist_ok=True)
        self.feature_calc_dir.mkdir(parents=True, exist_ok=True)
        self.date_process_dir.mkdir(parents=True, exist_ok=True)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.sample_dir.mkdir(parents=True, exist_ok=True)
        self.prediction_out_dir.mkdir(parents=True, exist_ok=True)
        self.iter_selftrain_dir.mkdir(parents=True, exist_ok=True)
        self.feature_long_csv.parent.mkdir(parents=True, exist_ok=True)
        self.feature_wide_csv.parent.mkdir(parents=True, exist_ok=True)
        self.feature_tensor_npy.parent.mkdir(parents=True, exist_ok=True)
        self.feature_quality_npy.parent.mkdir(parents=True, exist_ok=True)
        self.feature_manifest_json.parent.mkdir(parents=True, exist_ok=True)

    def validate_for_optical(self) -> list[str]:
        errors = self._validate_common_inputs()
        if self.date_raw_dir.exists():
            month_dirs = [p for p in self.date_raw_dir.iterdir() if p.is_dir()]
            if not month_dirs:
                errors.append(f"GF-1 原始影像目录没有月份子目录：{self.date_raw_dir}")
        return errors

    def validate_for_texture(self) -> list[str]:
        return self._validate_common_inputs()

    def validate_for_monthly_model(self) -> list[str]:
        """检查逐月标签训练和预测需要的长表 CSV 是否存在。"""
        errors: list[str] = []
        if not self.train_long_csv.exists():
            errors.append(f"训练集 CSV 不存在：{self.train_long_csv}")
        if not self.test_long_csv.exists():
            errors.append(f"测试集 CSV 不存在：{self.test_long_csv}")
        return errors

    def validate_for_self_training(self) -> list[str]:
        """检查迭代自训练所需的阈值分割结果是否存在。"""
        errors: list[str] = []
        if not self.threshold_result_csv.exists():
            errors.append(f"阈值分割结果 CSV 不存在：{self.threshold_result_csv}")
        return errors

    def _validate_common_inputs(self) -> list[str]:
        errors: list[str] = []
        if not self.date_raw_dir.exists():
            errors.append(f"GF-1 原始影像目录不存在：{self.date_raw_dir}")
        if not self.parcel_shp.exists():
            errors.append(
                "地块矢量 shp 不存在："
                f"{self.parcel_shp}。请修改 project_config.py 顶部的 MANUAL_PARCEL_SHP，"
                "或设置环境变量 NONAGRI_PARCEL_SHP 指向实际 shp 文件。"
            )
        elif self.parcel_shp.suffix.lower() != ".shp":
            errors.append(f"地块矢量文件必须是 .shp：{self.parcel_shp}")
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
            f"project_drive = {self.project_drive or '(无盘符路径)'}",
            f"test_root = {self.test_root}",
            f"date_root = {self.date_root}",
            f"date_raw_dir = {self.date_raw_dir}",
            f"date_process_dir = {self.date_process_dir}",
            f"date_out_non_agri_dir = {self.date_out_non_agri_dir}",
            f"feature_calc_dir = {self.feature_calc_dir}",
            f"raw_export_wide_csv = {self.raw_export_wide_csv}",
            f"raw_export_long_csv = {self.raw_export_long_csv}",
            f"sample_dir = {self.sample_dir}",
            f"prediction_out_dir = {self.prediction_out_dir}",
            f"train_long_csv = {self.train_long_csv}",
            f"test_long_csv = {self.test_long_csv}",
            f"test_prediction_csv = {self.test_prediction_csv}",
            f"threshold_result_csv = {self.threshold_result_csv}",
            f"gold_sample_csv = {self.gold_sample_csv}",
            f"iter_selftrain_dir = {self.iter_selftrain_dir}",
            f"feature_long_csv = {self.feature_long_csv}",
            f"feature_wide_csv = {self.feature_wide_csv}",
            f"feature_tensor_npy = {self.feature_tensor_npy}",
            f"feature_quality_npy = {self.feature_quality_npy}",
            f"feature_manifest_json = {self.feature_manifest_json}",
            f"parcel_shp = {self.parcel_shp}",
            f"max_workers = {self.get('processing', 'max_workers')}",
            f"reflectance_scale = {self.get('indices', 'reflectance_scale')}",
        ]


CONFIG = ProjectConfig()


if __name__ == "__main__":
    print("非农化指数计算项目路径配置：")
    for item in CONFIG.summary_lines():
        print(f"  {item}")
