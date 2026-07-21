"""多源汇总阶段的 HH 相对湿润度与质量分计算。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from project_config import CONFIG  # noqa: E402
from feature_schema import (  # noqa: E402
    OPTICAL_FEATURES,
    SAR_DIRECT_FEATURES,
    TEXTURE_FEATURES,
)


WET_ALGORITHM_VERSION = "2.0.0"


def _numeric(values: pd.Series, default: float = 0.0) -> pd.Series:
    return (
        pd.to_numeric(values, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(default)
    )


def derive_relative_wetness(long_df: pd.DataFrame) -> pd.DataFrame:
    """使用同一地块全部有效月份的 HH 中位数计算 0—1 相对水分代理。

    SAR 用来补充光学信息，因此这里不再使用 NDVI、SAVI、NDWI 或纹理阈值
    筛选月份。每个地块独立按 P10—P90 归一化，表示该地块在 4—10 月中的
    相对 HH 回波强弱。它没有物理含水率单位，也会受到植被和地表结构影响。

    只有 HH 本身缺失、有效月份不足，或 P90-P10 跨度太小而无法稳定归一化时
    才保留 NaN；不能把无法计算的记录伪装成真实水分值 0。
    """
    out = long_df.copy()
    out["HH_wet"] = np.nan
    out["wet_valid"] = 0.0
    required = ["parcel_id", "month", "HH_md"]
    if any(field not in out.columns for field in required):
        return out

    hh_median = pd.to_numeric(out["HH_md"], errors="coerce")

    min_months = max(2, int(CONFIG.get("sar", "wet_min_months")))
    min_span = max(0.0, float(CONFIG.get("sar", "wet_min_span")))
    valid_hh = hh_median.notna()
    for _, indices in out.loc[valid_hh].groupby("parcel_id", sort=False).groups.items():
        index = list(indices)
        values = hh_median.loc[index].to_numpy(dtype=float)
        if len(values) < min_months:
            continue
        low, high = np.percentile(values, [10, 90])
        span = float(high - low)
        if not np.isfinite(span) or span < min_span:
            continue
        relative = np.clip((values - low) / span, 0.0, 1.0)
        if CONFIG.get("sar", "wet_direction") == "low":
            relative = 1.0 - relative
        out.loc[index, "HH_wet"] = relative
        out.loc[index, "wet_valid"] = 1.0
    return out


def apply_multisource_quality(df: pd.DataFrame) -> pd.DataFrame:
    """记录多源数据完整性；SAR强度质量分不参与业务降权。

    SAR不受光学云层遮挡；按当前业务口径，不使用 ``sar_q`` 对结果降权。这里
    只检查 HH/HH_wet 是否实际存在。回波仍会受湿润地表、植被、粗糙度、成像
    几何和处理差异影响，因此 ``HH_wet`` 只能解释为季节内相对HH响应。
    """
    out = df.copy()
    for field in [
        "cov_ratio",
        "idx_valid",
        "mix_ratio",
        "rad_score",
        "cld_ratio",
        "tex_valid",
        "sar_cov",
        "sar_valid",
        "sar_q",
        "wet_valid",
    ]:
        if field not in out.columns:
            out[field] = 0.0
        out[field] = _numeric(out[field]).clip(0.0, 1.0)

    if "src_n" not in out.columns:
        out["src_n"] = 0.0
    out["src_n"] = _numeric(out["src_n"])

    mix_factor = 1.0 - 0.25 * out["mix_ratio"]
    optical_quality = (
        out["cov_ratio"] * out["idx_valid"] * out["rad_score"] * mix_factor
    ).clip(0.0, 1.0)
    texture_quality = optical_quality * out["tex_valid"]
    if "HH_md" in out.columns:
        sar_available = pd.to_numeric(out["HH_md"], errors="coerce").notna().astype(float)
    else:
        sar_available = pd.Series(0.0, index=out.index)
    if "HH_wet" in out.columns:
        wet_available = pd.to_numeric(out["HH_wet"], errors="coerce").notna().astype(float)
    else:
        wet_available = pd.Series(0.0, index=out.index)

    weighted = (
        len(OPTICAL_FEATURES) * optical_quality
        + len(TEXTURE_FEATURES) * texture_quality
        + len(SAR_DIRECT_FEATURES) * sar_available
        + wet_available
    )
    dimension_count = (
        len(OPTICAL_FEATURES) + len(TEXTURE_FEATURES) + len(SAR_DIRECT_FEATURES) + 1
    )
    out["q_score"] = (weighted / dimension_count).clip(0.0, 1.0)
    return out
