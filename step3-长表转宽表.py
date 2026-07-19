"""把逐月长表转换回宽表。

输入、输出和月份均在代码开头的“手动配置区”中设置。
"""
from __future__ import annotations

import time
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
from index_calcu_nonAgri.feature_schema import (  # noqa: E402
    LEGACY_TO_SHORT,
    WIDE_BASE_NAMES,
    monthly_field_name,
)


# ============================================================================
# 手动配置区
# ============================================================================
INPUT_CSV = Path("data/raw\阈值分割结果.csv")
OUTPUT_CSV = Path("temp")
MONTHS = [4, 5, 6, 7, 8, 9, 10]


ID_CANDIDATES = ["FID", "OBJECTID", "parcel_id"]
REQUIRED_COLUMNS = ["parcel_id", "month"]
EXTRA_WIDE_BASE_NAMES = {
    "label": "label",
    "conf": "conf",
    "conf_veg": "cfVeg",
    "conf_build": "cfBld",
    "conf_water": "cfWat",
    "conf_soil": "cfSoil",
    # 迭代训练的来源、预测和核查字段。基础名最多6字符，确保追加 _M10
    # 后仍满足 shapefile/dbf 的10字符限制；不要在写出阶段临时截断。
    "row_fill": "rowFil",
    "src_lbl": "srcLbl",
    "src_conf": "srcCnf",
    "src_valid": "srcVld",
    "row_key": "rowKey",
    "pred_lbl": "prdLbl",
    "mdl_conf": "mdlCnf",
    "snd_lbl": "sndLbl",
    "snd_prob": "sndPrb",
    "p_margin": "pMarg",
    "p3_soil": "p3Soil",
    "need_chk": "needCk",
    "chk_rsn": "chkRsn",
    "lab_src": "labSrc",
    "smp_wgt": "smpWgt",
    "pse_iter": "pseItr",
    # 主动学习和多轮模型比较字段也可能作为该脚本输入，一并稳定缩写。
    "human_lbl": "humLbl",
    "is_query": "isQry",
    "sel_order": "selOrd",
    "sel_score": "selScr",
    "al_munc": "alMunc",
    "al_qual": "alQual",
    "al_rank": "alRank",
    "al_rare": "alRare",
    "al_score": "alScr",
    "chg_any": "chgAny",
    "chg_cnt": "chgCnt",
    "i1_conf": "i1Cnf",
    "i1_marg": "i1Marg",
    "i2_conf": "i2Cnf",
    "i2_marg": "i2Marg",
    "i3_conf": "i3Cnf",
    "i3_marg": "i3Marg",
}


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
    df.rename(
        columns={name: short for name, short in LEGACY_TO_SHORT.items() if name in df.columns},
        inplace=True,
    )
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


def compact_month_field(column: str, month: int) -> str:
    """生成稳定的 <=10 字符宽表名；未知超长字段必须显式配置，禁止自动截断。"""
    if column in WIDE_BASE_NAMES:
        return monthly_field_name(column, month)
    base_name = EXTRA_WIDE_BASE_NAMES.get(column, column)
    result = f"{base_name}_M{int(month)}"
    if len(result) > 10:
        raise ValueError(
            f"字段 {column!r} 展开为 {result!r} 后超过10字符。"
            "请在 EXTRA_WIDE_BASE_NAMES 中配置稳定缩写，不能依赖GIS自动截断。"
        )
    return result


def validate_month_field_names(columns: list[str], months: list[int]) -> None:
    """在开始拼宽表前一次检查全部字段，避免运行到中途才逐个发现问题。"""
    missing_mappings: list[str] = []
    generated: list[str] = []
    for column in columns:
        for month in months:
            try:
                generated.append(compact_month_field(column, month))
            except ValueError:
                missing_mappings.append(column)
                break

    if missing_mappings:
        raise ValueError(
            "下列字段追加月份后超过10字符，需在 EXTRA_WIDE_BASE_NAMES 中配置缩写："
            f"{sorted(set(missing_mappings))}"
        )

    # DBF字段不区分大小写，因此按大写检查，避免大小写不同的缩写被GIS视为重名。
    normalized = [name.upper() for name in generated]
    duplicate = sorted({name for name in normalized if normalized.count(name) > 1})
    if duplicate:
        raise ValueError(f"月份字段缩写存在重名：{duplicate}")


def build_wide_table(df: pd.DataFrame, months: list[int]) -> pd.DataFrame:
    id_columns, label_conf_columns, feature_columns = choose_columns(df)
    value_columns = [*label_conf_columns, *feature_columns]
    validate_month_field_names(value_columns, months)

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
            columns={column: compact_month_field(column, month) for column in label_conf_columns}
        )
        if label_conf_columns:
            wide_df = wide_df.merge(month_df, on="parcel_id", how="left")
            output_order.extend(compact_month_field(column, month) for column in label_conf_columns)

    # 再按月份输出遥感、纹理和质量字段；融合模式为47维业务特征。
    for month in months:
        month_df = df.loc[df["month"] == month, ["parcel_id", *feature_columns]].copy()
        month_df = month_df.rename(
            columns={column: compact_month_field(column, month) for column in feature_columns}
        )
        if feature_columns:
            wide_df = wide_df.merge(month_df, on="parcel_id", how="left")
            output_order.extend(compact_month_field(column, month) for column in feature_columns)

    wide_df = wide_df.reindex(columns=output_order)
    too_long = [column for column in wide_df.columns if len(str(column)) > 10]
    duplicate = wide_df.columns[wide_df.columns.duplicated()].tolist()
    if too_long or duplicate:
        raise ValueError(f"宽表字段校验失败：超长={too_long}，重名={duplicate}")
    return wide_df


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
