"""非农化指数计算流程共用的字段模式。

业务模型仍使用固定的 38 维遥感特征。覆盖率、有效像元数和质量标记属于
可追溯元数据，不计入 38 维特征，避免模型把“影像缺失”误学成某一地物类别。

本文件集中维护字段名，所有写入 CSV 的字段都不超过 10 个字符，防止后续
写入 shapefile/dbf 时被 GIS 软件自动截断并产生重名。
"""
from __future__ import annotations


CALC_VERSION = "2.0.1"

INDEX_PREFIXES = {
    "NDVI": "NDV",
    "EVI": "EVI",
    "GCVI": "GCV",
    "SAVI": "SAV",
    # 为兼容旧流程继续保留 ISI 字段名；其公式实际对应 PISI。
    "ISI": "ISI",
    "UBI": "UBI",
    "NDWI": "NDW",
}

STAT_SUFFIXES = {
    "mean": "mn",
    "median": "md",
    "cv": "cv",
    # 分位数表头不保留 q：例如 NDVI 第 10 分位数写为 NDV_10，宽表写为 NDV10_M4。
    "q05": "05",
    "q10": "10",
    "q90": "90",
    "q95": "95",
}

VEGETATION_INDICES = ["NDVI", "EVI", "GCVI", "SAVI"]
NON_VEGETATION_INDICES = ["ISI", "UBI", "NDWI"]
INDEX_NAMES = [*VEGETATION_INDICES, *NON_VEGETATION_INDICES]


def short_feature_name(index_name: str, statistic: str) -> str:
    """把完整指数名和统计量转换为稳定的 <=10 字符字段名。"""
    return f"{INDEX_PREFIXES[index_name]}_{STAT_SUFFIXES[statistic]}"


OPTICAL_FEATURES = [
    *[
        short_feature_name(index_name, statistic)
        for index_name in VEGETATION_INDICES
        for statistic in ["mean", "median", "cv", "q05", "q10"]
    ],
    *[
        short_feature_name(index_name, statistic)
        for index_name in NON_VEGETATION_INDICES
        for statistic in ["mean", "median", "cv", "q90", "q95"]
    ],
]

TEXTURE_FEATURES = ["GLCcon", "GLCcor", "LBPvar"]
FEATURE_ORDER = [*OPTICAL_FEATURES, *TEXTURE_FEATURES]

# 质量字段仅用于降权、人工核查和定位问题，不计入上面的 38 维业务特征。
OPTICAL_QUALITY_FIELDS = ["px_total", "px_cover", "cov_ratio", "idx_valid", "qa_flag"]
TEXTURE_QUALITY_FIELDS = ["tex_n", "tex_valid"]
QUALITY_FIELDS = [*OPTICAL_QUALITY_FIELDS, *TEXTURE_QUALITY_FIELDS, "q_score"]

# 兼容人工指定旧输出目录时的旧字段名。新版文件始终直接写短字段名。
LEGACY_TO_SHORT: dict[str, str] = {}
for _index_name in VEGETATION_INDICES:
    for _statistic in ["mean", "median", "cv", "q05", "q10"]:
        LEGACY_TO_SHORT[f"{_index_name}_{_statistic}"] = short_feature_name(_index_name, _statistic)
for _index_name in NON_VEGETATION_INDICES:
    for _statistic in ["mean", "median", "cv", "q90", "q95"]:
        LEGACY_TO_SHORT[f"{_index_name}_{_statistic}"] = short_feature_name(_index_name, _statistic)

# 兼容读取旧版中间表的 NDV_q10、UBI_q95 等字段；新版输出一律不再带 q。
for _index_name in INDEX_NAMES:
    _statistics = ["q05", "q10"] if _index_name in VEGETATION_INDICES else ["q90", "q95"]
    for _statistic in _statistics:
        _old_short = f"{INDEX_PREFIXES[_index_name]}_{_statistic}"
        LEGACY_TO_SHORT[_old_short] = short_feature_name(_index_name, _statistic)
LEGACY_TO_SHORT.update(
    {
        "GLCM_Contrast": "GLCcon",
        "GLCM_Correlation": "GLCcor",
        "LBP_Variance": "LBPvar",
        "parcel_pixel_count": "px_total",
        "covered_pixel_count": "px_cover",
        "coverage_ratio": "cov_ratio",
        "core_index_valid_ratio": "idx_valid",
    }
)

# 宽表还需要附加月份。先压缩基础名，确保加上 _M10 后仍不超过 10 字符。
WIDE_BASE_NAMES: dict[str, str] = {
    **{
        feature_name: feature_name.replace("_", "")
        for feature_name in OPTICAL_FEATURES
    },
    "GLCcon": "GLCcon",
    "GLCcor": "GLCcor",
    "LBPvar": "LBPvar",
    "px_total": "pxTot",
    "px_cover": "pxCov",
    "cov_ratio": "covRat",
    "idx_valid": "idxVal",
    "qa_flag": "qaFlg",
    "tex_n": "texN",
    "tex_valid": "texVal",
    "q_score": "qScore",
}

# 长表可能直接使用规范名，也可能由宽表去掉 _M4 后缀得到紧凑名；两种都不得
# 被动态特征选择误当成 38 维业务特征。
QUALITY_NON_FEATURE_FIELDS = {
    *QUALITY_FIELDS,
    *[WIDE_BASE_NAMES[field_name] for field_name in QUALITY_FIELDS],
}


def monthly_field_name(field_name: str, month: int) -> str:
    """生成宽表月度字段名，并在开发阶段立即拦截超长字段。"""
    if field_name not in WIDE_BASE_NAMES:
        raise KeyError(f"没有为字段 {field_name!r} 配置宽表缩写。")
    result = f"{WIDE_BASE_NAMES[field_name]}_M{int(month)}"
    if len(result) > 10:
        raise ValueError(f"宽表字段名超过 10 字符：{result}")
    return result


def delta_field_name(kind: str, previous_month: int, current_month: int) -> str:
    """生成相邻月份差分字段名；月份统一补成两位，含义稳定且不会超长。"""
    prefixes = {
        "ubi_95": "dU95",
        "ndw_95": "dW95",
        "ndv_05": "dV05",
        "glc_con": "dGC",
    }
    if kind not in prefixes:
        raise KeyError(f"未知差分类型：{kind}")
    result = f"{prefixes[kind]}_{int(previous_month):02d}{int(current_month):02d}"
    if len(result) > 10:
        raise ValueError(f"差分字段名超过 10 字符：{result}")
    return result


def validate_schema(full_months: list[int] | tuple[int, ...]) -> None:
    """在脚本启动时检查维度、重名和字段长度，避免错误输出到大文件后才发现。"""
    if len(FEATURE_ORDER) != 38:
        raise ValueError(f"业务特征必须保持 38 维，当前为 {len(FEATURE_ORDER)} 维。")
    all_long_fields = ["parcel_id", "month", *QUALITY_FIELDS, *FEATURE_ORDER]
    duplicates = {name for name in all_long_fields if all_long_fields.count(name) > 1}
    if duplicates:
        raise ValueError(f"字段模式存在重名：{sorted(duplicates)}")
    too_long = [name for name in all_long_fields if len(name) > 10]
    if too_long:
        raise ValueError(f"字段名超过 10 字符：{too_long}")
    for month in full_months:
        for field_name in [*QUALITY_FIELDS, *FEATURE_ORDER]:
            monthly_field_name(field_name, int(month))
