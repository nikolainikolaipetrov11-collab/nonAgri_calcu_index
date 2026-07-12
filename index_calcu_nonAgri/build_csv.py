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
from feature_schema import (
    CALC_VERSION,
    FEATURE_ORDER,
    LEGACY_TO_SHORT,
    OPTICAL_FEATURES,
    OPTICAL_QUALITY_FIELDS,
    QUALITY_FIELDS,
    TEXTURE_FEATURES,
    TEXTURE_QUALITY_FIELDS,
    delta_field_name,
    monthly_field_name,
    validate_schema,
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


def _numeric_quality(values, default=0.0):
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(default)


def _read_month_table(month):
    opt_path = OUT_PATH / f"Optical_Features_out_{month}.csv"
    tex_path = OUT_PATH / f"Texture_Features_out_{month}.csv"
    if not opt_path.exists() or opt_path.stat().st_size == 0:
        return None

    df_opt = _normalize_parcel_id(pd.read_csv(opt_path, encoding="utf-8-sig"), opt_path)
    df_opt.rename(columns={name: short for name, short in LEGACY_TO_SHORT.items() if name in df_opt.columns}, inplace=True)
    missing_optical = [field for field in OPTICAL_FEATURES if field not in df_opt.columns]
    if missing_optical:
        raise ValueError(f"{opt_path} 缺少光学特征：{missing_optical}")
    for field in OPTICAL_QUALITY_FIELDS:
        if field not in df_opt.columns:
            df_opt[field] = 0.0 if field != "qa_flag" else 16
    df_opt = df_opt[["parcel_id", *OPTICAL_QUALITY_FIELDS, *OPTICAL_FEATURES]]

    if tex_path.exists() and tex_path.stat().st_size > 0:
        df_tex = _normalize_parcel_id(pd.read_csv(tex_path, encoding="utf-8-sig"), tex_path)
        df_tex.rename(columns={name: short for name, short in LEGACY_TO_SHORT.items() if name in df_tex.columns}, inplace=True)
        for field in TEXTURE_QUALITY_FIELDS:
            if field not in df_tex.columns:
                df_tex[field] = 0.0
        for field in TEXTURE_FEATURES:
            if field not in df_tex.columns:
                df_tex[field] = np.nan
        df_tex = df_tex[["parcel_id", *TEXTURE_QUALITY_FIELDS, *TEXTURE_FEATURES]]
        df_month = pd.merge(df_opt, df_tex, on="parcel_id", how="left")
    else:
        logging.warning(f"  [质量提示] 缺少 {month} 月纹理文件；纹理保留 NaN，tex_valid=0。")
        df_month = df_opt.copy()
        df_month["tex_n"] = 0
        df_month["tex_valid"] = 0.0
        for field in TEXTURE_FEATURES:
            df_month[field] = np.nan

    for field in ["cov_ratio", "idx_valid", "tex_valid"]:
        df_month[field] = _numeric_quality(df_month[field], default=0.0).clip(0.0, 1.0)
    df_month["tex_n"] = _numeric_quality(df_month["tex_n"], default=0.0)
    df_month["qa_flag"] = _numeric_quality(df_month["qa_flag"], default=16).astype(int)

    # 纹理只有 3/38 维，因此纹理缺失不能把光学质量整体归零；按维度占比折算。
    optical_quality = df_month["cov_ratio"] * df_month["idx_valid"]
    texture_factor = (len(OPTICAL_FEATURES) + len(TEXTURE_FEATURES) * df_month["tex_valid"]) / len(FEATURE_ORDER)
    df_month["q_score"] = (optical_quality * texture_factor).clip(0.0, 1.0)
    return df_month[["parcel_id", *QUALITY_FIELDS, *FEATURE_ORDER]]


def _missing_month_table(parcel_ids):
    """整月缺失时仍保留地块-月份位置，用 qa_flag=16 明确标记，特征保持 NaN。"""
    result = pd.DataFrame({"parcel_id": parcel_ids})
    for field in QUALITY_FIELDS:
        result[field] = 0.0
    result["qa_flag"] = 16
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


def build_mutation_tensor():
    logging.info("=" * 70)
    logging.info("启动 v2 修正流程：38维时序张量、质量矩阵与可追溯宽表")
    logging.info("=" * 70)
    logging.info(f"特征读取/输出目录: {OUT_DIR}")

    month_tables = {}
    for month in FULL_MONTHS:
        table = _read_month_table(month)
        if table is not None:
            month_tables[month] = table
            logging.info(f"  [+] {month} 月：{len(table)} 个地块")
        else:
            logging.warning(f"  [缺失] {month} 月没有有效光学 CSV，将写入缺月质量标记。")

    if not month_tables:
        raise FileNotFoundError(
            f"未在 {OUT_DIR} 找到 Optical_Features_out_4.csv 等 v2 光学特征文件。"
        )

    parcel_ids = sorted(
        set().union(*(set(table["parcel_id"].tolist()) for table in month_tables.values())),
        key=lambda value: (not str(value).isdigit(), int(value) if str(value).isdigit() else str(value)),
    )
    global_df = pd.DataFrame({"parcel_id": parcel_ids})

    # 每个月都对齐到同一个地块全集。缺失仍为 NaN，并通过 qa_flag/q_score 明确记录。
    aligned_month_tables = {}
    for month in FULL_MONTHS:
        source = month_tables.get(month)
        if source is None:
            aligned = _missing_month_table(parcel_ids)
        else:
            aligned = pd.DataFrame({"parcel_id": parcel_ids}).merge(source, on="parcel_id", how="left")
            missing_rows = aligned["qa_flag"].isna()
            aligned.loc[missing_rows, QUALITY_FIELDS] = 0.0
            aligned.loc[missing_rows, "qa_flag"] = 16
        aligned_month_tables[month] = aligned
        rename_map = {
            field: monthly_field_name(field, month)
            for field in [*QUALITY_FIELDS, *FEATURE_ORDER]
        }
        global_df = global_df.merge(aligned.rename(columns=rename_map), on="parcel_id", how="left")

    parcel_count = len(global_df)
    tensor_3d = np.zeros((parcel_count, len(FULL_MONTHS), len(FEATURE_ORDER)), dtype=np.float32)
    quality_matrix = np.zeros((parcel_count, len(FULL_MONTHS)), dtype=np.float32)

    for month_index, month in enumerate(FULL_MONTHS):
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
    for previous_month, current_month in zip(FULL_MONTHS[:-1], FULL_MONTHS[1:]):
        definitions = [
            ("ubi", "ubi_q95", "UBI_q95"),
            ("ndw", "ndw_q95", "NDW_q95"),
            ("ndv", "ndv_q05", "NDV_q05"),
            ("glc", "glc_con", "GLCcon"),
        ]
        for group_name, delta_kind, feature_name in definitions:
            previous_field = monthly_field_name(feature_name, previous_month)
            current_field = monthly_field_name(feature_name, current_month)
            delta_field = delta_field_name(delta_kind, previous_month, current_month)
            global_df[delta_field] = global_df[current_field] - global_df[previous_field]
            delta_groups[group_name].append(delta_field)

    global_df["mxU95"] = global_df[delta_groups["ubi"]].max(axis=1, skipna=True)
    global_df["mxW95"] = global_df[delta_groups["ndw"]].max(axis=1, skipna=True)
    global_df["mnV05"] = global_df[delta_groups["ndv"]].min(axis=1, skipna=True)
    global_df["mxDglc"] = global_df[delta_groups["glc"]].abs().max(axis=1, skipna=True)

    long_field_violations = [column for column in global_df.columns if len(column) > 10]
    if long_field_violations:
        raise ValueError(f"宽表仍有超过 10 字符的字段：{long_field_violations}")

    FEATURE_WIDE_CSV.parent.mkdir(parents=True, exist_ok=True)
    global_df.to_csv(FEATURE_WIDE_CSV, index=False, encoding='utf-8-sig')
    np.save(FEATURE_TENSOR_NPY, tensor_3d)
    np.save(FEATURE_QUALITY_NPY, quality_matrix)

    manifest = {
        "calc_version": CALC_VERSION,
        "months": FULL_MONTHS,
        "parcel_count": parcel_count,
        "feature_count": len(FEATURE_ORDER),
        "features": FEATURE_ORDER,
        "quality_fields": QUALITY_FIELDS,
        "tensor_shape": list(tensor_3d.shape),
        "quality_shape": list(quality_matrix.shape),
        "missing_policy": "CSV keeps NaN; tensor uses per-month per-feature median; all-missing column uses 0",
    }
    FEATURE_MANIFEST_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    logging.info("\n" + "=" * 70)
    logging.info(f"完成：{parcel_count} 个地块，固定 38 维特征")
    logging.info(f"  -> 宽表（保留 NaN）: {FEATURE_WIDE_CSV}")
    logging.info(f"  -> 张量（中位数补值）: {FEATURE_TENSOR_NPY} {tensor_3d.shape}")
    logging.info(f"  -> 质量矩阵: {FEATURE_QUALITY_NPY} {quality_matrix.shape}")
    logging.info(f"  -> 字段与版本清单: {FEATURE_MANIFEST_JSON}")
    logging.info("=" * 70)

if __name__ == "__main__":
    build_mutation_tensor()
