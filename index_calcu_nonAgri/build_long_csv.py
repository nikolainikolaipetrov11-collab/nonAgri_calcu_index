"""把 v2 月度光学、纹理和质量字段汇总为逐地块逐月份长表。

输出固定包含 38 维业务特征，并保留 NaN 和质量元数据。字段统一使用
``month``，所有 CSV 字段名均不超过 10 个字符。
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_config import CONFIG
from feature_schema import (
    FEATURE_ORDER,
    LEGACY_TO_SHORT,
    OPTICAL_FEATURES,
    OPTICAL_QUALITY_FIELDS,
    QUALITY_FIELDS,
    TEXTURE_FEATURES,
    TEXTURE_QUALITY_FIELDS,
    validate_schema,
)


logging.basicConfig(level=logging.INFO, format="%(message)s")

CONFIG.ensure_runtime_dirs()
OUT_DIR = CONFIG.feature_calc_dir
FULL_MONTHS = [int(month) for month in CONFIG.get("processing", "full_months")]
OUTPUT_CSV = Path(getattr(CONFIG, "feature_long_csv", OUT_DIR / "Dynamic_TimeSeries_LongTable.csv"))

validate_schema(FULL_MONTHS)


def normalize_parcel_id(df: pd.DataFrame, source_path: Path) -> pd.DataFrame:
    """Keep parcel_id as clean text so monthly tables can be merged reliably."""
    if "parcel_id" not in df.columns:
        raise ValueError(f"Missing parcel_id column: {source_path}")

    df = df.copy()
    df["parcel_id"] = (
        df["parcel_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    )
    return df.drop_duplicates(subset=["parcel_id"], keep="first")


def read_month_table(month: int, input_dir: Path | None = None) -> pd.DataFrame | None:
    """读取一个月并计算质量分；缺失特征保持 NaN。"""
    source_dir = Path(input_dir or OUT_DIR)
    optical_csv = source_dir / f"Optical_Features_out_{month}.csv"
    texture_csv = source_dir / f"Texture_Features_out_{month}.csv"

    if not optical_csv.exists():
        logging.warning(f"[-] Missing optical CSV for month {month}: {optical_csv}")
        return None

    df_optical = normalize_parcel_id(pd.read_csv(optical_csv, encoding="utf-8-sig"), optical_csv)
    df_optical.rename(
        columns={name: short for name, short in LEGACY_TO_SHORT.items() if name in df_optical.columns},
        inplace=True,
    )
    missing_optical = [field for field in OPTICAL_FEATURES if field not in df_optical.columns]
    if missing_optical:
        raise ValueError(f"{optical_csv} 缺少光学特征：{missing_optical}")
    for field in OPTICAL_QUALITY_FIELDS:
        if field not in df_optical.columns:
            df_optical[field] = 0.0 if field != "qa_flag" else 16
    df_optical = df_optical[["parcel_id", *OPTICAL_QUALITY_FIELDS, *OPTICAL_FEATURES]]

    if texture_csv.exists() and texture_csv.stat().st_size > 0:
        df_texture = normalize_parcel_id(pd.read_csv(texture_csv, encoding="utf-8-sig"), texture_csv)
        df_texture.rename(
            columns={name: short for name, short in LEGACY_TO_SHORT.items() if name in df_texture.columns},
            inplace=True,
        )
        for field in TEXTURE_QUALITY_FIELDS:
            if field not in df_texture.columns:
                df_texture[field] = 0.0
        for field in TEXTURE_FEATURES:
            if field not in df_texture.columns:
                df_texture[field] = np.nan
        df_texture = df_texture[["parcel_id", *TEXTURE_QUALITY_FIELDS, *TEXTURE_FEATURES]]
        df_month = pd.merge(df_optical, df_texture, on="parcel_id", how="left")
    else:
        logging.warning(f"[-] Missing texture CSV for month {month}: {texture_csv}")
        df_month = df_optical.copy()
        df_month["tex_n"] = 0
        df_month["tex_valid"] = 0.0
        for field in TEXTURE_FEATURES:
            df_month[field] = np.nan

    for field in ["cov_ratio", "idx_valid", "tex_valid"]:
        df_month[field] = (
            pd.to_numeric(df_month[field], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .clip(0.0, 1.0)
        )
    optical_quality = df_month["cov_ratio"] * df_month["idx_valid"]
    texture_factor = (len(OPTICAL_FEATURES) + len(TEXTURE_FEATURES) * df_month["tex_valid"]) / len(FEATURE_ORDER)
    df_month["q_score"] = (optical_quality * texture_factor).clip(0.0, 1.0)
    df_month["month"] = int(month)
    return df_month[["parcel_id", "month", *QUALITY_FIELDS, *FEATURE_ORDER]]


def build_long_csv(input_dir=None, output_csv=None, months=None) -> Path:
    """汇总完整 4-10 月；整月缺失时生成带 qa_flag=16 的 NaN 记录。"""
    source_dir = Path(input_dir or OUT_DIR)
    run_months = [int(month) for month in (months or FULL_MONTHS)]
    if output_csv is not None:
        destination = Path(output_csv)
    elif input_dir is not None:
        destination = source_dir / "Dynamic_TimeSeries_LongTable.csv"
    else:
        destination = OUTPUT_CSV

    logging.info("=" * 70)
    logging.info("正在构建非农化 v2 逐地块逐月份长表...")
    logging.info(f"输入目录: {source_dir}")

    month_tables: dict[int, pd.DataFrame] = {}

    for month in run_months:
        df_month = read_month_table(int(month), source_dir)
        if df_month is not None:
            month_tables[int(month)] = df_month
            logging.info(f"[+] 月份 {month}: {len(df_month)} 行")

    if not month_tables:
        raise FileNotFoundError(
            f"No monthly Optical_Features_out_*.csv files were found in {source_dir}"
        )

    parcel_ids = sorted(
        set().union(*(set(table["parcel_id"].tolist()) for table in month_tables.values())),
        key=lambda value: (not str(value).isdigit(), int(value) if str(value).isdigit() else str(value)),
    )
    base_ids = pd.DataFrame({"parcel_id": parcel_ids})
    aligned_tables = []
    final_columns = ["parcel_id", "month", *QUALITY_FIELDS, *FEATURE_ORDER]
    for month in run_months:
        if month in month_tables:
            aligned = base_ids.merge(month_tables[month], on="parcel_id", how="left")
            missing_rows = aligned["month"].isna()
            aligned.loc[missing_rows, "month"] = int(month)
            aligned.loc[missing_rows, QUALITY_FIELDS] = 0.0
            aligned.loc[missing_rows, "qa_flag"] = 16
        else:
            aligned = base_ids.copy()
            aligned["month"] = int(month)
            for field in QUALITY_FIELDS:
                aligned[field] = 0.0
            aligned["qa_flag"] = 16
            for field in FEATURE_ORDER:
                aligned[field] = np.nan
            logging.warning(f"[缺失] 月份 {month} 整月无光学特征，已写入缺月记录。")
        aligned_tables.append(aligned.reindex(columns=final_columns))

    long_df = pd.concat(aligned_tables, ignore_index=True)
    long_df["month"] = long_df["month"].astype(int)
    long_names = [column for column in long_df.columns if len(column) > 10]
    if long_names:
        raise ValueError(f"输出字段超过 10 字符：{long_names}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(destination, index=False, encoding="utf-8-sig")

    logging.info("-" * 70)
    logging.info(f"[完成] 输出 CSV: {destination}")
    logging.info(f"[完成] {len(long_df)} 行，固定 38 维特征 + {len(QUALITY_FIELDS)} 个质量字段")
    logging.info("[完成] 缺失特征保留 NaN，所有字段名均不超过 10 字符。")
    logging.info("=" * 70)
    return destination


if __name__ == "__main__":
    build_long_csv()
