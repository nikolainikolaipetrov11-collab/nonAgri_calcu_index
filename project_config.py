"""非农化指数计算项目的统一路径与运行参数配置。

这个文件放在项目根目录，供特征计算、样本划分、模型训练和迭代自训练脚本统一读取路径。
项目部署在移动硬盘上，盘符可能变化，所以默认路径都按当前 project_config.py 所在盘符自动推导。
"""
from __future__ import annotations

import json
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


def _env_choice(name: str, default: str, choices: set[str]) -> str:
    """读取枚举配置；填写错误时使用默认值，避免隐式切换处理口径。"""
    value = os.environ.get(name, default).strip().lower()
    return value if value in choices else default


class ProjectConfig:
    """集中管理本项目脚本需要使用的路径和处理参数。"""

    def __init__(self) -> None:
        self.project_root = Path(__file__).resolve().parent
        self.project_drive = self.project_root.drive
        # 光学原始影像可放在项目外的工作站数据盘；地块矢量统一放在项目内，
        # 方便移动硬盘整体迁移。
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
        # 保留旧版 process 路径用于兼容；v4 地块主景质量镶嵌写入各版本 mosaics 目录。
        self.index_runs_dir = _env_path(
            "NONAGRI_INDEX_RUNS_DIR",
            self.date_out_non_agri_dir / "index_runs",
        )

        self.raw_data_dir = _env_path("NONAGRI_RAW_DATA_DIR", self.project_root / "data" / "raw")
        # SAR 与阈值分割结果共同放在项目 data/raw 下；路径仍可通过环境变量临时覆盖。
        self.sar_raw_dir = _env_path("NONAGRI_SAR_DIR", self.raw_data_dir / "sar")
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
        # 视觉语言模型保持为独立辅助模块。运行产物和大模型权重都放在 VLM
        # 目录下，不进入47维特征版本，也不会覆盖现有随机森林结果。
        self.vlm_root = (self.project_root / "VLM").resolve()
        self.vlm_runs_dir = _env_path("NONAGRI_VLM_RUNS_DIR", self.vlm_root / "runs")
        self.vlm_model_dir = _env_path("NONAGRI_VLM_MODEL_DIR", self.vlm_root / "models")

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
        # 显式路径必须始终优先。只有用户没有指定路径时，自训练才允许从
        # index_runs 中自动选择已完整完成、并且对应当前 SHP 的最新47维版本。
        self._feature_path_explicit = bool(
            os.environ.get("NONAGRI_FEATURE_DIR")
            or os.environ.get("NONAGRI_FEATURE_LONG_CSV")
        )
        self.requested_feature_run = os.environ.get("NONAGRI_FEATURE_RUN", "").strip()
        self.feature_run_id: str | None = None

        self.parcel_shp = self._detect_parcel_shp()

        cpu_count = os.cpu_count() or 4
        default_workers = max(1, min(cpu_count - 1, 8))
        self._settings: dict[str, dict[str, Any]] = {
            "processing": {
                "chunk_size": _env_int("NONAGRI_CHUNK_SIZE", 1024),
                "mosaic_chunk_size": _env_int("NONAGRI_MOSAIC_CHUNK_SIZE", 4096),
                # 质量镶嵌同时保留 4 波段反射率和 10 波段输出，默认块不宜过大。
                "quality_chunk_size": _env_int("NONAGRI_QUALITY_CHUNK_SIZE", 1024),
                "max_workers": _env_int("NONAGRI_MAX_WORKERS", default_workers),
                "full_months": [4, 5, 6, 7, 8, 9, 10],
            },
            "indices": {
                # 光学数据源名称只用于日志和来源追溯，不会据此猜测波段顺序。
                # 切换到 Planet 等数据时，仍应通过命令行 --band-map 或以下环境变量
                # 明确 B/G/R/NIR 的实际波段号。
                "sensor_name": os.environ.get("NONAGRI_OPTICAL_SENSOR", "gf1").strip() or "gf1",
                "blue_band": _env_int("NONAGRI_BLUE_BAND", 1),
                "green_band": _env_int("NONAGRI_GREEN_BAND", 2),
                "red_band": _env_int("NONAGRI_RED_BAND", 3),
                "nir_band": _env_int("NONAGRI_NIR_BAND", 4),
                # GF-1 和常见 Planet 表面反射率产品通常把反射率放大 10000 倍；
                # 不同产品仍可能不同，因此运行时必须做抽样范围校验。
                "reflectance_scale": _env_float("NONAGRI_REFLECTANCE_SCALE", 10000.0),
                # 数据集未写入 nodata 元数据时，用 0 识别四波段同时为零的背景像元。
                "input_nodata": _env_optional_float("NONAGRI_INPUT_NODATA", 0.0),
                "reflectance_min": _env_float("NONAGRI_REFLECTANCE_MIN", -0.10),
                "reflectance_max": _env_float("NONAGRI_REFLECTANCE_MAX", 1.50),
                "min_stats_pixels": _env_int("NONAGRI_MIN_STATS_PIXELS", 9),
                "min_coverage": _env_float("NONAGRI_MIN_COVERAGE", 0.80),
                "min_index_valid": _env_float("NONAGRI_MIN_INDEX_VALID", 0.80),
                # 一景基本完整覆盖地块后，才进入有效率、辐射质量和清晰度排序。
                "primary_full_coverage": _env_float("NONAGRI_PRIMARY_FULL_COVERAGE", 0.98),
                # 只掩膜非常明显的亮白云；薄云和云影留给质量分及后续 SAR 处理。
                "cloud_brightness": _env_float("NONAGRI_CLOUD_BRIGHTNESS", 0.45),
                "cloud_whiteness": _env_float("NONAGRI_CLOUD_WHITENESS", 0.25),
                "cloud_nir_min": _env_float("NONAGRI_CLOUD_NIR_MIN", 0.25),
                "cloud_ndvi_max": _env_float("NONAGRI_CLOUD_NDVI_MAX", 0.35),
                # 低分辨率预览只用于景间质量比较，不参与最终指数值计算。
                "quality_preview_size": _env_int("NONAGRI_QUALITY_PREVIEW_SIZE", 512),
                "quality_min_overlap": _env_int("NONAGRI_QUALITY_MIN_OVERLAP", 100),
                # 对重叠区相对偏暗的容忍尺度（对数反射率）；越小越严格。
                "radiometric_sigma": _env_float("NONAGRI_RADIOMETRIC_SIGMA", 0.18),
                "low_radiometric_score": _env_float("NONAGRI_LOW_RAD_SCORE", 0.60),
                "max_mix_ratio": _env_float("NONAGRI_MAX_MIX_RATIO", 0.20),
                "max_cloud_ratio": _env_float("NONAGRI_MAX_CLOUD_RATIO", 0.05),
            },
            "texture": {
                "min_pixels": _env_int("NONAGRI_TEX_MIN_PIXELS", 9),
                "levels": _env_int("NONAGRI_TEX_LEVELS", 32),
                "distances": _env_int_list("NONAGRI_TEX_DISTANCES", [1, 2]),
            },
            "sar": {
                # 当前成果为采用统一灰度映射假设的 8 位 HH 代理，不能解释为 dB/Sigma0。
                "mode": "byte_gray_proxy",
                "mapping_assumption": "fixed_4_10_user_assumed",
                "input_nodata": _env_optional_float("NONAGRI_SAR_NODATA", None),
                "levels": _env_int("NONAGRI_SAR_LEVELS", 32),
                "distances": _env_int_list("NONAGRI_SAR_DISTANCES", [1, 2]),
                "min_stats_pixels": _env_int("NONAGRI_SAR_MIN_STATS", 9),
                "min_texture_pixels": _env_int("NONAGRI_SAR_MIN_TEXTURE", 25),
                "min_coverage": _env_float("NONAGRI_SAR_MIN_COVERAGE", 0.80),
                "saturation_value": _env_int("NONAGRI_SAR_SAT_VALUE", 255),
                "max_saturation": _env_float("NONAGRI_SAR_MAX_SAT", 0.10),
                "max_zero_ratio": _env_float("NONAGRI_SAR_MAX_ZERO", 0.25),
                "crop_buffer_pixels": _env_int("NONAGRI_SAR_CROP_BUFFER", 2),
                # 下列光学/纹理阈值仅为旧版清单兼容保留；v2.0 相对水分算法
                # 使用同一地块全部有效 HH 月份，不再根据这些阈值过滤。
                "wet_ndvi_max": _env_float("NONAGRI_SAR_WET_NDVI", 0.25),
                "wet_savi_max": _env_float("NONAGRI_SAR_WET_SAVI", 0.20),
                "wet_ndwi_max": _env_float("NONAGRI_SAR_WET_NDWI", 0.10),
                "wet_texture_quantile": _env_float("NONAGRI_SAR_WET_TEX_Q", 0.70),
                "wet_min_months": _env_int("NONAGRI_SAR_WET_MIN_MONTHS", 3),
                "wet_min_span": _env_float("NONAGRI_SAR_WET_MIN_SPAN", 5.0),
                # 常规灰度图中亮值表示强回波；若工作站成果方向相反可显式切换。
                "wet_direction": _env_choice(
                    "NONAGRI_SAR_WET_DIRECTION", "high", {"high", "low"}
                ),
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
                # fusion=47维多源特征；optical=保留原38维基线用于消融对照。
                "feature_set": _env_choice(
                    "NONAGRI_FEATURE_SET", "fusion", {"fusion", "optical"}
                ),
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
                # 少数类样本只能有限重复。旧流程会把5条记录直接复制到300条，
                # 容易让随机森林记住个别地块并产生虚高置信度。
                "balance_max_repeat": _env_int("NONAGRI_ST_BAL_MAX_REPEAT", 5),
                "balance_warn_min_unique": _env_int("NONAGRI_ST_BAL_WARN_UNIQUE", 20),
                # standard 保留最终结果、训练池、均衡表、核查表和每轮接收/拒绝表；
                # full 额外保存每轮全量预测、每轮完整训练池和主动学习全量评分池。
                "output_level": _env_choice(
                    "NONAGRI_ST_OUTPUT_LEVEL", "standard", {"standard", "full"}
                ),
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
                # 给永久验证地块适度加分，逐步积累从未进入训练的独立真值。
                "validation_weight": _env_float("NONAGRI_AL_VALIDATION_W", 0.15),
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
                "min_validation_rows": _env_int("NONAGRI_CHAMP_MIN_VAL", 80),
                "min_validation_per_class": _env_int("NONAGRI_CHAMP_MIN_CLASS", 10),
                "min_validation_parcels_per_class": _env_int(
                    "NONAGRI_CHAMP_MIN_PARCELS", 10
                ),
                "min_macro_f1_gain": _env_float("NONAGRI_CHAMP_MACRO_GAIN", 0.005),
                "min_minority_recall_gain": _env_float("NONAGRI_CHAMP_MINORITY_GAIN", 0.01),
                "max_macro_f1_drop": _env_float("NONAGRI_CHAMP_MAX_MACRO_DROP", 0.002),
                "max_minority_recall_drop": _env_float("NONAGRI_CHAMP_MAX_RECALL_DROP", 0.02),
                "max_log_loss_rise": _env_float("NONAGRI_CHAMP_MAX_LOSS_RISE", 0.01),
            },
            "vlm": {
                # EarthDial 使用448像素视觉输入；三种模态各做成4-10月双列切片，
                # 既保留时序上下文，也避免把21幅影像一次性塞给模型。
                "image_size": _env_int("NONAGRI_VLM_IMAGE_SIZE", 448),
                "context_ratio": _env_float("NONAGRI_VLM_CONTEXT_RATIO", 0.25),
                "min_crop_pixels": _env_int("NONAGRI_VLM_MIN_CROP_PIXELS", 32),
                # 光学显示使用固定反射率范围，禁止按月或按地块各自拉伸，
                # 否则会把显示差异误当成真实月际变化。
                "vis_low": _env_float("NONAGRI_VLM_VIS_LOW", 0.02),
                "vis_high": _env_float("NONAGRI_VLM_VIS_HIGH", 0.40),
                "nir_low": _env_float("NONAGRI_VLM_NIR_LOW", 0.02),
                "nir_high": _env_float("NONAGRI_VLM_NIR_HIGH", 0.60),
                "outside_dim": _env_float("NONAGRI_VLM_OUTSIDE_DIM", 0.65),
                "max_input_tiles": _env_int("NONAGRI_VLM_MAX_TILES", 6),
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
        self.vlm_runs_dir.mkdir(parents=True, exist_ok=True)
        self.vlm_model_dir.mkdir(parents=True, exist_ok=True)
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
                errors.append(f"光学原始影像目录没有月份子目录：{self.date_raw_dir}")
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
        if self.get("model", "feature_set") == "fusion":
            # 新版指数流程把每套 SHP 的成果放在 index_runs/<版本名>；旧默认目录
            # v2_corrected 只为兼容保留。训练时自动发现版本，避免用户每次手动改路径。
            self.resolve_self_training_feature_run()
            if not self.feature_long_csv.exists():
                requested = (
                    f"请求的版本 NONAGRI_FEATURE_RUN={self.requested_feature_run!r} 不可用；"
                    if self.requested_feature_run
                    else "没有发现可自动使用的完整版本；"
                )
                errors.append(
                    "多源模式的47维长表不存在："
                    f"{self.feature_long_csv}。{requested}可设置 NONAGRI_FEATURE_RUN 为版本名，"
                    "或设置 NONAGRI_FEATURE_LONG_CSV 指向版本结果；"
                    "仅做38维基线时可设置 NONAGRI_FEATURE_SET=optical。"
                )
        return errors

    def resolve_self_training_feature_run(self) -> Path | None:
        """解析融合训练版本；显式路径优先，自动选择只处理新版版本目录。"""
        if self.get("model", "feature_set") != "fusion" or self._feature_path_explicit:
            return self.feature_long_csv.parent if self.feature_long_csv.exists() else None
        selected = self._select_completed_feature_run()
        if selected is not None:
            self._apply_feature_run(selected)
        return selected

    def _select_completed_feature_run(self) -> Path | None:
        """查找与当前 SHP 对应、结构完整的最新47维版本目录。

        自动选择只在没有显式 FEATURE_DIR/FEATURE_LONG_CSV 时使用。候选版本必须：
        运行状态为 complete、月份完整、包含九个 HH 业务字段，并且长表非空。
        """
        root = self.index_runs_dir.resolve()
        if not root.exists():
            return None

        if self.requested_feature_run:
            requested = (root / self.requested_feature_run).resolve()
            try:
                requested.relative_to(root)
            except ValueError:
                return None
            return requested if self._is_compatible_feature_run(requested) else None

        candidates = [
            directory
            for directory in root.iterdir()
            if directory.is_dir() and self._is_compatible_feature_run(directory)
        ]
        if not candidates:
            return None
        # 长表可能在 assemble --resume 后更新，使用其修改时间比目录时间更可靠。
        return max(
            candidates,
            key=lambda directory: (
                directory.joinpath("Dynamic_TimeSeries_LongTable.csv").stat().st_mtime,
                directory.name,
            ),
        )

    def _is_compatible_feature_run(self, run_dir: Path) -> bool:
        """验证版本来源和字段结构，防止训练误读另一套 SHP 或旧版特征。"""
        run_manifest_path = run_dir / "run_manifest.json"
        feature_manifest_path = run_dir / "feature_manifest.json"
        long_csv = run_dir / "Dynamic_TimeSeries_LongTable.csv"
        if not (
            run_manifest_path.is_file()
            and feature_manifest_path.is_file()
            and long_csv.is_file()
            and long_csv.stat().st_size > 0
        ):
            return False
        try:
            run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
            feature_manifest = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False

        if run_manifest.get("status") != "complete":
            return False
        expected_months = sorted(int(month) for month in self.get("processing", "full_months"))
        try:
            run_months = sorted(int(month) for month in run_manifest.get("months", []))
        except (TypeError, ValueError):
            return False
        if run_months != expected_months:
            return False

        manifest_shp = run_manifest.get("shp_path")
        if not manifest_shp:
            return False
        manifest_shp_path = Path(str(manifest_shp))
        if not manifest_shp_path.is_absolute():
            manifest_shp_path = self.project_root / manifest_shp_path
        if os.path.normcase(str(manifest_shp_path.resolve())) != os.path.normcase(
            str(self.parcel_shp.resolve())
        ):
            return False

        required_sar = {
            "HH_mn",
            "HH_md",
            "HH_cv",
            "HH_95",
            "HH_con",
            "HH_ent",
            "HH_hom",
            "HH_cor",
            "HH_wet",
        }
        features = set(feature_manifest.get("features", []))
        return feature_manifest.get("feature_count") == 47 and required_sar.issubset(features)

    def _apply_feature_run(self, run_dir: Path) -> None:
        """把训练相关路径统一切换到同一版本，避免长表和清单跨版本混用。"""
        selected = run_dir.resolve()
        self.feature_calc_dir = selected
        self.feature_long_csv = selected / "Dynamic_TimeSeries_LongTable.csv"
        self.feature_wide_csv = selected / "Dynamic_TimeSeries_WideTable_Mutation.csv"
        self.feature_tensor_npy = selected / "Dynamic_TimeSeries_Tensor.npy"
        self.feature_quality_npy = selected / "Dynamic_TimeSeries_Quality.npy"
        self.feature_manifest_json = selected / "feature_manifest.json"
        self.feature_run_id = selected.name

    def _validate_common_inputs(self) -> list[str]:
        errors: list[str] = []
        if not self.date_raw_dir.exists():
            errors.append(f"光学原始影像目录不存在：{self.date_raw_dir}")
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
            f"sar_raw_dir = {self.sar_raw_dir}",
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
            f"feature_run_id = {self.feature_run_id or '(未自动选择)'}",
            f"model_feature_set = {self.get('model', 'feature_set')}",
            f"selftrain_output_level = {self.get('self_training', 'output_level')}",
            f"selftrain_max_repeat = {self.get('self_training', 'balance_max_repeat')}",
            f"champion_validation_ratio = {self.get('champion', 'validation_ratio')}",
            f"parcel_shp = {self.parcel_shp}",
            f"max_workers = {self.get('processing', 'max_workers')}",
            f"optical_sensor = {self.get('indices', 'sensor_name')}",
            "optical_band_map = "
            f"blue={self.get('indices', 'blue_band')},"
            f"green={self.get('indices', 'green_band')},"
            f"red={self.get('indices', 'red_band')},"
            f"nir={self.get('indices', 'nir_band')}",
            f"reflectance_scale = {self.get('indices', 'reflectance_scale')}",
        ]


CONFIG = ProjectConfig()


if __name__ == "__main__":
    # 路径检查也显示训练实际会使用的版本，避免仍看到旧兼容目录而产生误解。
    CONFIG.resolve_self_training_feature_run()
    print("非农化指数计算项目路径配置：")
    for item in CONFIG.summary_lines():
        print(f"  {item}")
