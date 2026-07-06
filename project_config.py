"""非农化指数计算项目的统一路径与运行参数配置。

这个文件放在项目根目录，供特征计算、汇总、训练预测脚本统一读取路径。
默认约定：
1. GF-1 原始影像只从项目所在盘符的 test/date/raw 读取，不复制到本项目目录。
   例如移动硬盘当前识别为 E:/ 时，默认读取 E:/test/date/raw；
   下次插到另一台电脑变成 F:/ 时，会自动改读 F:/test/date/raw。
2. 中间结果默认写入 out_nonAgri/process。
3. 样本训练和预测结果默认放在 data/sample 与 data/out。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def _env_path(name: str, default: Path) -> Path:
    """读取路径类环境变量；未设置时使用默认路径。"""
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


def _same_drive_path(project_root: Path, *parts: str) -> Path:
    """按项目当前盘符拼接路径，用于适配可移动硬盘盘符变化。"""
    if project_root.drive:
        return Path(project_root.drive + "\\").joinpath(*parts)
    # 理论上 Windows 可移动硬盘都有盘符；这里兜底兼容无盘符路径。
    return project_root.parent.joinpath(*parts)


def _env_int(name: str, default: int) -> int:
    """读取整数类环境变量；填写错误时回退到默认值，避免脚本直接崩溃。"""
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
        self.project_drive = self.project_root.drive

        # 原始数据默认放在项目同一盘符的 test 目录下。
        # 这样可移动硬盘插到不同电脑后，只要保持 test/date/raw 目录结构不变，
        # 脚本就会跟随当前盘符自动寻找原始影像和默认 shp 文件。
        default_test_root = _same_drive_path(self.project_root, "test")
        self.test_root = _env_path("NONAGRI_TEST_ROOT", default_test_root)

        # 原始 GF-1 影像统一从 date_root/raw 读取。
        self.date_root = _env_path("NONAGRI_DATE_ROOT", self.test_root / "date")
        self.date_raw_dir = _env_path("NONAGRI_RAW_DIR", self.date_root / "raw")

        # 派生数据写回当前项目目录，避免污染原始影像目录。
        self.date_out_non_agri_dir = _env_path(
            "NONAGRI_OUT_DIR",
            self.project_root / "out_nonAgri",
        )
        self.date_process_dir = _env_path(
            "NONAGRI_PROCESS_DIR",
            self.date_out_non_agri_dir / "process",
        )

        # 人工导出的样本原始表放在项目 data/raw 中。Export_Output.csv 是宽表，
        # 转换后的 Export_Output_LongFormat.csv 才给后续样本划分和模型训练使用。
        self.raw_data_dir = _env_path("NONAGRI_RAW_DATA_DIR", self.project_root / "data" / "raw")
        self.raw_export_wide_csv = _env_path(
            "NONAGRI_RAW_EXPORT_CSV",
            self.raw_data_dir / "Export_Output.csv",
        )
        self.raw_export_long_csv = _env_path(
            "NONAGRI_RAW_EXPORT_LONG_CSV",
            self.raw_data_dir / "Export_Output_LongFormat.csv",
        )

        # 本次随机森林逐月标签训练使用的样本路径。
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
        # 特征合成结果仍放在 out_nonAgri，和逐月光学/纹理 CSV、宽表结果放在一起，便于检查。
        self.feature_long_csv = _env_path(
            "NONAGRI_FEATURE_LONG_CSV",
            self.date_out_non_agri_dir / "Dynamic_TimeSeries_LongTable.csv",
        )
        self.feature_wide_csv = _env_path(
            "NONAGRI_FEATURE_WIDE_CSV",
            self.date_out_non_agri_dir / "Dynamic_TimeSeries_WideTable_Mutation.csv",
        )
        self.feature_tensor_npy = _env_path(
            "NONAGRI_FEATURE_TENSOR_NPY",
            self.date_out_non_agri_dir / "Dynamic_TimeSeries_Tensor.npy",
        )

        self.parcel_shp = self._detect_parcel_shp()

        cpu_count = os.cpu_count() or 4
        default_workers = max(1, min(cpu_count - 1, 8))
        self._settings: dict[str, dict[str, Any]] = {
            "processing": {
                "chunk_size": _env_int("NONAGRI_CHUNK_SIZE", 1024),
                "mosaic_chunk_size": _env_int("NONAGRI_MOSAIC_CHUNK_SIZE", 4096),
                "max_workers": _env_int("NONAGRI_MAX_WORKERS", default_workers),
                # 4-10 月一共 7 个月，后续序列平滑会按这个长度组织结果。
                "full_months": [4, 5, 6, 7, 8, 9, 10],
            },
            "model": {
                "random_state": _env_int("NONAGRI_RANDOM_STATE", 42),
                "n_estimators": _env_int("NONAGRI_RF_TREES", 300),
                "min_samples_leaf": _env_int("NONAGRI_RF_MIN_LEAF", 2),
                # 高置信预测不是把概率硬调高，而是筛选“最高概率高、且第一第二类别差距大”的结果。
                "high_confidence_threshold": float(os.environ.get("NONAGRI_HIGH_CONF_THRESHOLD", "0.80")),
                "high_confidence_margin": float(os.environ.get("NONAGRI_HIGH_CONF_MARGIN", "0.30")),
            },
        }

    def _detect_parcel_shp(self) -> Path:
        env_value = os.environ.get("NONAGRI_PARCEL_SHP")
        if env_value:
            return Path(env_value).expanduser().resolve()

        candidates = [
            self.test_root / "shp" / "huocheng_dk_260605.shp",
            self.date_root / "parcel.shp",
            self.test_root / "shp" / "parcel.shp",
            self.date_root / "shp" / "parcel.shp",
            self.date_root / "vector" / "parcel.shp",
            self.project_root / "data" / "parcel.shp",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()

        # 找不到时返回项目固定的 shp 名称位置，校验函数会给出明确错误说明。
        return candidates[0].resolve()

    def get(self, section: str, key: str) -> Any:
        return self._settings[section][key]

    def ensure_runtime_dirs(self) -> None:
        """创建脚本输出目录；不会创建或复制 raw 原始影像目录。"""
        self.date_out_non_agri_dir.mkdir(parents=True, exist_ok=True)
        self.date_process_dir.mkdir(parents=True, exist_ok=True)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.prediction_out_dir.mkdir(parents=True, exist_ok=True)
        # 这些是脚本生成的派生结果；创建父目录即可，不会提前创建或覆盖文件。
        self.feature_long_csv.parent.mkdir(parents=True, exist_ok=True)
        self.feature_wide_csv.parent.mkdir(parents=True, exist_ok=True)
        self.feature_tensor_npy.parent.mkdir(parents=True, exist_ok=True)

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
            f"project_drive = {self.project_drive or '(无盘符路径)'}",
            f"test_root = {self.test_root}",
            f"date_root = {self.date_root}",
            f"date_raw_dir = {self.date_raw_dir}",
            f"date_process_dir = {self.date_process_dir}",
            f"date_out_non_agri_dir = {self.date_out_non_agri_dir}",
            f"raw_export_wide_csv = {self.raw_export_wide_csv}",
            f"raw_export_long_csv = {self.raw_export_long_csv}",
            f"sample_dir = {self.sample_dir}",
            f"prediction_out_dir = {self.prediction_out_dir}",
            f"train_long_csv = {self.train_long_csv}",
            f"test_long_csv = {self.test_long_csv}",
            f"test_prediction_csv = {self.test_prediction_csv}",
            f"feature_long_csv = {self.feature_long_csv}",
            f"feature_wide_csv = {self.feature_wide_csv}",
            f"feature_tensor_npy = {self.feature_tensor_npy}",
            f"parcel_shp = {self.parcel_shp}",
            f"max_workers = {self.get('processing', 'max_workers')}",
        ]


CONFIG = ProjectConfig()


if __name__ == "__main__":
    print("非农化指数计算项目路径配置：")
    for item in CONFIG.summary_lines():
        print(f"  {item}")
