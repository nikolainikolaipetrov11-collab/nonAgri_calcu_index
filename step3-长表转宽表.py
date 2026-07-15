"""把逐月长表转换回宽表。

输入、输出和月份均在代码开头的“手动配置区”中设置。
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd


# ============================================================================
# 手动配置区
# ============================================================================
INPUT_CSV = Path("out_nonAgri\v2_corrected\Dynamic_TimeSeries_LongTable.csv")
OUTPUT_CSV = Path("data/out/Train_LongFormat_HighConf_WideFormat.csv")
MONTHS = [4, 5, 6, 7, 8, 9, 10]


ID_CANDIDATES = ["FID", "OBJECTID", "parcel_id"]
REQUIRED_COLUMNS = ["parcel_id", "month"]


def resolve_manual_path(path: Path) -> Path:
    """将手动填写的相对路径定位到脚本目录；绝对路径保持不变。"""
    path = path.expanduser()
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parent / path


def resolve_output_path(input_path: Path, output_path: Path) -> Path:
    """支持把 OUTPUT_CSV 写成目录；目录模式下自动生成宽表文件名。"""
    output_path = output_path.expanduser()
    if output_path.suffix.lower() == ".csv":
        return output_path.resolve()
    return (output_path / f"{input_path.stem}_WideFormat.csv").resolve()


def read_long_csv(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"找不到长表输入文件：{input_path}")

    df = pd.read_csv(input_path, encoding="utf-8-sig", low_memory=False)

    # 有些 CSV 末尾会多出连续逗号，pandas 会读成 Unnamed 空列。
    # 这些列没有业务含义，必须在转宽表前清掉，避免生成 Unnamed_M4 之类的字段。
    # pandas 会把空表头自动命名为 Unnamed: 42 这类字段。
    # 项目特征没有这种字段名，因此一律视为 CSV 尾部空列并忽略。
    unnamed_columns = [
        column
        for column in df.columns
        if str(column).startswith("Unnamed:") or str(column).strip() == ""
    ]
    if unnamed_columns:
        df = df.drop(columns=unnamed_columns)
        print(f"[提示] 已忽略 {len(unnamed_columns)} 个 CSV 末尾空列。")

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"长表缺少必要字段：{missing}")

    df = df.copy()
    df["parcel_id"] = (
        df["parcel_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    )
    df["month"] = pd.to_numeric(df["month"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["parcel_id", "month"]).copy()
    df["month"] = df["month"].astype(int)
    dropped = before - len(df)
    if dropped:
        print(f"[提示] 已跳过 {dropped} 行 parcel_id 或 month 缺失记录。")

    return df


def choose_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """拆出编号列、标签置信度列、遥感特征列，并保留原始表头顺序。"""
    id_columns = [column for column in ID_CANDIDATES if column in df.columns]
    if "parcel_id" not in id_columns:
        raise ValueError("长表缺少 parcel_id，无法按地块拼回宽表。")

    label_conf_columns = [column for column in ["label", "conf"] if column in df.columns]
    feature_columns = [
        column
        for column in df.columns
        if column not in set(id_columns + ["month"] + label_conf_columns)
    ]
    if not label_conf_columns and not feature_columns:
        raise ValueError("除 parcel_id/month 外没有可转换的字段。")

    return id_columns, label_conf_columns, feature_columns


def build_wide_table(df: pd.DataFrame, months: list[int]) -> pd.DataFrame:
    id_columns, label_conf_columns, feature_columns = choose_columns(df)
    value_columns = [*label_conf_columns, *feature_columns]

    # 如果同一个地块同一个月份出现多条记录，保留第一条。
    # step2 已按 conf 从高到低排序训练集，因此这里保留第一条通常就是更高置信度记录。
    duplicate_count = int(df.duplicated(subset=["parcel_id", "month"]).sum())
    if duplicate_count:
        print(f"[提示] 发现 {duplicate_count} 条重复 parcel_id + month 记录，已保留每组第一条。")
        df = df.drop_duplicates(subset=["parcel_id", "month"], keep="first").copy()

    parcel_frame = df[id_columns].drop_duplicates(subset=["parcel_id"], keep="first").copy()
    wide_df = parcel_frame.reset_index(drop=True)

    output_order = [*id_columns]
    month_distribution = df["month"].value_counts().sort_index()
    print("[月份] 输入长表月份分布：")
    print(month_distribution.to_string())

    # 先输出 label/conf_M4...label/conf_M10，方便快速检查每个月的样本标签与置信度。
    for month in months:
        month_df = df.loc[df["month"] == month, ["parcel_id", *label_conf_columns]].copy()
        month_df = month_df.rename(
            columns={column: f"{column}_M{month}" for column in label_conf_columns}
        )
        if label_conf_columns:
            wide_df = wide_df.merge(month_df, on="parcel_id", how="left")
            output_order.extend(f"{column}_M{month}" for column in label_conf_columns)

    # 再按月份输出 38 个遥感/纹理特征，与原始宽表的字段后缀规则保持一致。
    for month in months:
        month_df = df.loc[df["month"] == month, ["parcel_id", *feature_columns]].copy()
        month_df = month_df.rename(
            columns={column: f"{column}_M{month}" for column in feature_columns}
        )
        if feature_columns:
            wide_df = wide_df.merge(month_df, on="parcel_id", how="left")
            output_order.extend(f"{column}_M{month}" for column in feature_columns)

    return wide_df.reindex(columns=output_order)


def long_to_wide_csv(input_path: Path, output_path: Path, months: list[int]) -> Path:
    start_time = time.time()
    input_path = input_path.expanduser().resolve()
    output_path = resolve_output_path(input_path, output_path)

    print(f"[读取] 长表：{input_path}")
    print(f"[输出] 宽表：{output_path}")
    print(f"[月份] 计划展开：{months}")

    df = read_long_csv(input_path)
    wide_df = build_wide_table(df, months)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wide_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    elapsed = time.time() - start_time
    print(f"[完成] 长表 {len(df)} 行 -> 宽表 {len(wide_df)} 行，用时 {elapsed:.2f} 秒")
    print(f"[字段] 宽表列数：{len(wide_df.columns)}")
    return output_path


def main() -> None:
    if not MONTHS:
        raise ValueError("手动配置区中的 MONTHS 不能为空。")
    long_to_wide_csv(
        resolve_manual_path(INPUT_CSV),
        resolve_manual_path(OUTPUT_CSV),
        [int(month) for month in MONTHS],
    )


if __name__ == "__main__":
    main()
