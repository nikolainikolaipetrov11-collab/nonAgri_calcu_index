"""非农化指数计算项目的统一路径与运行参数配置。

这个文件放在项目根目录，供特征计算、样本划分、模型训练和迭代自训练脚本统一读取路径。
项目部署在移动硬盘上，盘符可能变化，所以默认路径都按当前 project_config.py 所在盘符自动推导。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


# ==================== 用户手动配置区 ====================
# 分区统计使用的地块 shp。相对路径统一按“项目根目录”解析，确保所有 shp
# 都随项目一起保存在本地 shp 目录中，移动硬盘盘符变化后无需修改。
# 例如 r"shp\index\dk.shp" 会解析为 <项目根目录>\shp\index\dk.shp。
# 临时设置的 NONAGRI_PARCEL_SHP 环境变量优先级更高，不会改动这里的长期配置。
MANUAL_PARCEL_SHP = r"shp\index\dk.shp"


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
        # 除 GF-1 原始影像外，地块矢量统一放在项目内，方便移动硬盘整体迁移。
        self.shp_root = (self.project_root / "shp").resolve()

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
        # 共享镶嵌只依赖原始影像；不同 shp 的地块统计结果写入独立版本目录。
        self.index_runs_dir = _env_path(
            "NONAGRI_INDEX_RUNS_DIR",
            self.date_out_non_agri_dir / "index_runs",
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
            "active_learning": {
                # 每次主动推送给人工核查的样本数；也可用命令行 --query-size 临时覆盖。
                "query_size": _env_int("NONAGRI_AL_QUERY_SIZE", 20),
                # 评分同时考虑模型不确定性、规则/模型冲突、稀缺类别和影像可判读质量。
                # 权重不要求手工加和为 1，脚本运行时会自动归一化。
                "entropy_weight": _env_float("NONAGRI_AL_ENTROPY_W", 0.35),
                "margin_weight": _env_float("NONAGRI_AL_MARGIN_W", 0.20),
                "conflict_weight": _env_float("NONAGRI_AL_CONFLICT_W", 0.20),
                "rarity_weight": _env_float("NONAGRI_AL_RARITY_W", 0.15),
                "quality_weight": _env_float("NONAGRI_AL_QUALITY_W", 0.10),
                # 有上一冠军模型时，用新旧模型分歧发现预测不稳定、值得核查的样本。
                "drift_weight": _env_float("NONAGRI_AL_DRIFT_W", 0.15),
                # 先从高价值样本中扩大候选范围，再做特征去相似和月-类别覆盖。
                "preselect_multiplier": _env_int("NONAGRI_AL_PRESELECT", 5),
                "select_value_weight": _env_float("NONAGRI_AL_SELECT_VALUE_W", 0.65),
                "select_diversity_weight": _env_float("NONAGRI_AL_SELECT_DIVERSITY_W", 0.20),
                "select_group_weight": _env_float("NONAGRI_AL_SELECT_GROUP_W", 0.15),
                # 防止人工一次请求数千条时，逐点去相似计算随 N 平方增长。
                "diversity_query_cap": _env_int("NONAGRI_AL_DIVERSE_CAP", 1000),
                "diversity_candidate_cap": _env_int("NONAGRI_AL_CANDIDATE_CAP", 5000),
            },
            "champion": {
                # 黄金样本按 parcel_id 稳定划分，避免同一地块跨月份泄漏到训练和验证两侧。
                "validation_ratio": _env_float("NONAGRI_CHAMP_VAL_RATIO", 0.20),
                "min_validation_rows": _env_int("NONAGRI_CHAMP_MIN_VAL", 40),
                "min_validation_per_class": _env_int("NONAGRI_CHAMP_MIN_CLASS", 3),
                "min_macro_f1_gain": _env_float("NONAGRI_CHAMP_MACRO_GAIN", 0.005),
                "min_minority_recall_gain": _env_float("NONAGRI_CHAMP_MINORITY_GAIN", 0.01),
                "max_macro_f1_drop": _env_float("NONAGRI_CHAMP_MAX_MACRO_DROP", 0.002),
                "max_minority_recall_drop": _env_float("NONAGRI_CHAMP_MAX_RECALL_DROP", 0.02),
                "max_log_loss_rise": _env_float("NONAGRI_CHAMP_MAX_LOSS_RISE", 0.01),
            },
        }

    def _detect_parcel_shp(self) -> Path:
        """确定分区统计 shp；相对路径始终按项目根目录解析。"""
        env_value = os.environ.get("NONAGRI_PARCEL_SHP")
        if env_value:
            env_path = Path(env_value).expanduser()
            return (env_path if env_path.is_absolute() else self.project_root / env_path).resolve()

        manual_value = MANUAL_PARCEL_SHP.strip()
        if manual_value:
            manual_path = Path(manual_value).expanduser()
            if manual_path.is_absolute():
                return manual_path.resolve()
            return (self.project_root / manual_path).resolve()

        candidates = [
            self.shp_root / "index" / "dk.shp",
            self.shp_root / "dk.shp",
            self.shp_root / "index" / "parcel.shp",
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
        self.shp_root.mkdir(parents=True, exist_ok=True)
        (self.shp_root / "index").mkdir(parents=True, exist_ok=True)
        self.index_runs_dir.mkdir(parents=True, exist_ok=True)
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
        else:
            try:
                self.parcel_shp.resolve().relative_to(self.shp_root)
            except ValueError:
                errors.append(
                    "地块矢量必须位于项目本地 shp 目录中："
                    f"{self.shp_root}；当前为 {self.parcel_shp}"
                )

            # Shapefile 是一组同名文件，缺少属性表、索引或坐标系都会导致结果不可追溯。
            required_sidecars = [".dbf", ".shx", ".prj"]
            missing_sidecars = [
                str(self.parcel_shp.with_suffix(suffix))
                for suffix in required_sidecars
                if not self.parcel_shp.with_suffix(suffix).exists()
            ]
            if missing_sidecars:
                errors.append(f"地块矢量缺少配套文件：{missing_sidecars}")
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
            f"shp_root = {self.shp_root}",
            f"test_root = {self.test_root}",
            f"date_root = {self.date_root}",
            f"date_raw_dir = {self.date_raw_dir}",
            f"date_process_dir = {self.date_process_dir}",
            f"index_runs_dir = {self.index_runs_dir}",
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
