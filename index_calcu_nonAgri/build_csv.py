"""
    非农化突变检测引擎
    build_tensor.py
"""
import os
import glob
import json
import pandas as pd
import numpy as np
import warnings
import logging
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_config import CONFIG
from build_long_csv import read_month_table
from feature_schema import (
    CALC_VERSION,
    FEATURE_ORDER,
    QUALITY_FIELDS,
    delta_field_name,
    monthly_field_name,
    validate_schema,
)
from sar_fusion import (
    WET_ALGORITHM_VERSION,
    apply_multisource_quality,
    derive_relative_wetness,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format='%(message)s')

CONFIG.ensure_runtime_dirs()
OUT_DIR = str(CONFIG.feature_calc_dir)
OUT_PATH = Path(OUT_DIR)


FULL_MONTHS = CONFIG.get("processing", "full_months")
FULL_MONTHS = [int(month) for month in FULL_MONTHS]
# 优先使用新版 project_config.py 的集中输出路径；若配置文件未同步，回退到 out_nonAgri 默认文件名。
FEATURE_WIDE_CSV = Path(
    getattr(CONFIG, "feature_wide_csv", OUT_PATH / "Dynamic_TimeSeries_WideTable_Mutation.csv")
)
FEATURE_TENSOR_NPY = Path(
    getattr(CONFIG, "feature_tensor_npy", OUT_PATH / "Dynamic_TimeSeries_Tensor.npy")
)
FEATURE_QUALITY_NPY = Path(
    getattr(CONFIG, "feature_quality_npy", OUT_PATH / "Dynamic_TimeSeries_Quality.npy")
)
FEATURE_MANIFEST_JSON = Path(
    getattr(CONFIG, "feature_manifest_json", OUT_PATH / "feature_manifest.json")
)

validate_schema(FULL_MONTHS)


def _normalize_parcel_id(df, source_path):
    if "parcel_id" not in df.columns:
        raise ValueError(f"缺少 parcel_id 字段：{source_path}")
    out = df.copy()
    out["parcel_id"] = out["parcel_id"].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
    duplicate_count = int(out["parcel_id"].duplicated().sum())
    if duplicate_count:
        logging.warning(f"  [警告] {source_path} 有 {duplicate_count} 条重复 parcel_id，保留第一条。")
        out = out.drop_duplicates(subset=["parcel_id"], keep="first")
    return out


def _read_month_table(month, input_dir=None):
    """复用长表的月度融合逻辑，保证长表、宽表和张量字段完全一致。"""
    source_dir = Path(input_dir or OUT_PATH)
    table = read_month_table(int(month), source_dir)
    if table is None:
        return None
    return table.drop(columns="month")[["parcel_id", *QUALITY_FIELDS, *FEATURE_ORDER]]


def _missing_month_table(parcel_ids):
    """整月缺失时仍保留地块-月份位置，用 qa_flag=16 明确标记，特征保持 NaN。"""
    result = pd.DataFrame({"parcel_id": parcel_ids})
    for field in QUALITY_FIELDS:
        result[field] = 0.0
    result["qa_flag"] = 16
    result["sar_flag"] = 16
    for field in FEATURE_ORDER:
        result[field] = np.nan
    return result[["parcel_id", *QUALITY_FIELDS, *FEATURE_ORDER]]


def _tensor_values(series):
    """只在写入张量副本时按列中位数补值；宽表继续保留原始 NaN。"""
    numeric = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    median_value = numeric.median()
    if pd.isna(median_value):
        median_value = 0.0
    return numeric.fillna(median_value).to_numpy(dtype=np.float32)


def build_mutation_tensor(input_dir=None, output_dir=None, months=None, run_info=None):
    """把指定版本目录中的月度特征汇总为宽表、张量和质量矩阵。"""
    source_dir = Path(input_dir or OUT_PATH)
    run_months = [int(month) for month in (months or FULL_MONTHS)]
    validate_schema(run_months)

    if input_dir is not None or output_dir is not None:
        destination_dir = Path(output_dir or source_dir)
        feature_wide_csv = destination_dir / "Dynamic_TimeSeries_WideTable_Mutation.csv"
        feature_tensor_npy = destination_dir / "Dynamic_TimeSeries_Tensor.npy"
        feature_quality_npy = destination_dir / "Dynamic_TimeSeries_Quality.npy"
        feature_manifest_json = destination_dir / "feature_manifest.json"
    else:
        feature_wide_csv = FEATURE_WIDE_CSV
        feature_tensor_npy = FEATURE_TENSOR_NPY
        feature_quality_npy = FEATURE_QUALITY_NPY
        feature_manifest_json = FEATURE_MANIFEST_JSON

    logging.info("=" * 70)
    logging.info("启动多源流程：47维时序张量、质量矩阵与可追溯宽表")
    logging.info("=" * 70)
    logging.info(f"特征读取目录: {source_dir}")
    logging.info(f"汇总结果输出目录: {feature_wide_csv.parent}")

    month_tables = {}
    for month in run_months:
        table = _read_month_table(month, source_dir)
        if table is not None:
            month_tables[month] = table
            logging.info(f"  [+] {month} 月：{len(table)} 个地块")
        else:
            logging.warning(f"  [缺失] {month} 月没有有效光学/SAR CSV，将写入缺月质量标记。")

    if not month_tables:
        raise FileNotFoundError(
            f"未在 {source_dir} 找到任何月度光学或 SAR 特征 CSV。"
        )

    parcel_ids = sorted(
        set().union(*(set(table["parcel_id"].tolist()) for table in month_tables.values())),
        key=lambda value: (not str(value).isdigit(), int(value) if str(value).isdigit() else str(value)),
    )
    # 每个月都对齐到同一个地块全集。缺失仍为 NaN，并通过质量标记明确记录。
    aligned_month_tables = {}
    for month in run_months:
        source = month_tables.get(month)
        if source is None:
            aligned = _missing_month_table(parcel_ids)
        else:
            aligned = pd.DataFrame({"parcel_id": parcel_ids}).merge(source, on="parcel_id", how="left")
            missing_rows = aligned["qa_flag"].isna()
            aligned.loc[missing_rows, QUALITY_FIELDS] = 0.0
            aligned.loc[missing_rows, "qa_flag"] = 16
            aligned.loc[missing_rows, "sar_flag"] = 16
        aligned_month_tables[month] = aligned

    # HH_wet 必须先看到同一地块的完整月份序列，不能在单月 CSV 中伪造。
    long_parts = []
    for month in run_months:
        part = aligned_month_tables[month].copy()
        part["month"] = int(month)
        long_parts.append(part)
    fused_long = derive_relative_wetness(pd.concat(long_parts, ignore_index=True))
    fused_long = apply_multisource_quality(fused_long)

    global_df = pd.DataFrame({"parcel_id": parcel_ids})
    for month in run_months:
        aligned = fused_long.loc[fused_long["month"] == month].drop(columns="month")
        aligned = pd.DataFrame({"parcel_id": parcel_ids}).merge(
            aligned, on="parcel_id", how="left", validate="one_to_one"
        )
        aligned_month_tables[month] = aligned
        rename_map = {
            field: monthly_field_name(field, month)
            for field in [*QUALITY_FIELDS, *FEATURE_ORDER]
        }
        global_df = global_df.merge(aligned.rename(columns=rename_map), on="parcel_id", how="left")

    parcel_count = len(global_df)
    tensor_3d = np.zeros((parcel_count, len(run_months), len(FEATURE_ORDER)), dtype=np.float32)
    quality_matrix = np.zeros((parcel_count, len(run_months)), dtype=np.float32)

    for month_index, month in enumerate(run_months):
        aligned = aligned_month_tables[month]
        for feature_index, feature_name in enumerate(FEATURE_ORDER):
            tensor_3d[:, month_index, feature_index] = _tensor_values(aligned[feature_name])
        quality_matrix[:, month_index] = (
            pd.to_numeric(aligned["q_score"], errors="coerce")
            .fillna(0.0)
            .clip(0.0, 1.0)
            .to_numpy(dtype=np.float32)
        )

    logging.info("正在计算只针对相邻月份的一阶差分；任一月份缺失时差分保持 NaN。")
    delta_groups = {"ubi": [], "ndw": [], "ndv": [], "glc": []}
    for previous_month, current_month in zip(run_months[:-1], run_months[1:]):
        definitions = [
            ("ubi", "ubi_95", "UBI_95"),
            ("ndw", "ndw_95", "NDW_95"),
            ("ndv", "ndv_05", "NDV_05"),
            ("glc", "glc_con", "GLCcon"),
        ]
        for group_name, delta_kind, feature_name in definitions:
            previous_field = monthly_field_name(feature_name, previous_month)
            current_field = monthly_field_name(feature_name, current_month)
            delta_field = delta_field_name(delta_kind, previous_month, current_month)
            global_df[delta_field] = global_df[current_field] - global_df[previous_field]
            delta_groups[group_name].append(delta_field)

    if delta_groups["ubi"]:
        global_df["mxU95"] = global_df[delta_groups["ubi"]].max(axis=1, skipna=True)
        global_df["mxW95"] = global_df[delta_groups["ndw"]].max(axis=1, skipna=True)
        global_df["mnV05"] = global_df[delta_groups["ndv"]].min(axis=1, skipna=True)
        global_df["mxDglc"] = global_df[delta_groups["glc"]].abs().max(axis=1, skipna=True)
    else:
        # 单月试运行没有相邻月差分，保留汇总字段为 NaN，不能伪造为真实 0。
        for field in ["mxU95", "mxW95", "mnV05", "mxDglc"]:
            global_df[field] = np.nan

    long_field_violations = [column for column in global_df.columns if len(column) > 10]
    if long_field_violations:
        raise ValueError(f"宽表仍有超过 10 字符的字段：{long_field_violations}")

    feature_wide_csv.parent.mkdir(parents=True, exist_ok=True)
    global_df.to_csv(feature_wide_csv, index=False, encoding='utf-8-sig')
    np.save(feature_tensor_npy, tensor_3d)
    np.save(feature_quality_npy, quality_matrix)

    manifest = {
        "calc_version": CALC_VERSION,
        "months": run_months,
        "parcel_count": parcel_count,
        "feature_count": len(FEATURE_ORDER),
        "features": FEATURE_ORDER,
        "quality_fields": QUALITY_FIELDS,
        "sar_mode": CONFIG.get("sar", "mode"),
        "sar_mapping_assumption": CONFIG.get("sar", "mapping_assumption"),
        "calibrated_backscatter": False,
        "relative_moisture_only": True,
        "relative_moisture_direction": CONFIG.get("sar", "wet_direction"),
        "wet_algorithm_version": WET_ALGORITHM_VERSION,
        "wet_reference": "same_parcel_all_valid_months_p10_p90",
        "tensor_shape": list(tensor_3d.shape),
        "quality_shape": list(quality_matrix.shape),
        "missing_policy": "CSV keeps NaN; tensor uses per-month per-feature median; all-missing column uses 0",
    }
    if run_info:
        manifest["run_source"] = run_info
    feature_manifest_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    logging.info("\n" + "=" * 70)
    logging.info(f"完成：{parcel_count} 个地块，固定 47 维多源特征")
    logging.info(f"  -> 宽表（保留 NaN）: {feature_wide_csv}")
    logging.info(f"  -> 张量（中位数补值）: {feature_tensor_npy} {tensor_3d.shape}")
    logging.info(f"  -> 质量矩阵: {feature_quality_npy} {quality_matrix.shape}")
    logging.info(f"  -> 字段与版本清单: {feature_manifest_json}")
    logging.info("=" * 70)
    return {
        "wide_csv": feature_wide_csv,
        "tensor_npy": feature_tensor_npy,
        "quality_npy": feature_quality_npy,
        "manifest_json": feature_manifest_json,
    }

if __name__ == "__main__":
    build_mutation_tensor()
