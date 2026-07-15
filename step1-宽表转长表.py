"""把 data/raw/Export_Output.csv 从宽表转换为逐地块、逐月份长表。

原始宽表中，同一地块的 4-10 月信息放在同一行，例如：
    label_M4, conf_M4, NDVmn_M4, ...
    label_M5, conf_M5, NDVmn_M5, ...

长表转换后，每一行只代表“一个地块 + 一个月份”，字段变为：
    FID, parcel_id, month, label, conf, NDVmn, ...

注意：
    本脚本只展开带 _M4 到 _M10 后缀的月度字段。
    dUBI_45、mxJ_UBI 这类跨月份或全时段字段不会重复写入每个月，
    避免单月模型提前看到未来月份变化信息。
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd


# ============================================================================
# 路径建议统一使用 /，例如 Path("out_nonAgri/v2_corrected/文件.csv")。
# 请勿在普通字符串中直接写 \v、\t 等反斜杠组合，它们会被 Python 当成转义字符。
# ============================================================================
INPUT_CSV = Path("data/raw/Export_Output.csv")
OUTPUT_CSV = Path("data/raw/Export_Output_LongFormat.csv")
MONTHS = [4, 5, 6, 7, 8, 9, 10]
CHUNK_SIZE = 50_000  # 大文件分块读取行数；内存不足时可调小。


MONTH_SUFFIX_RE = re.compile(r"^(?P<base>.+)_M(?P<month>4|5|6|7|8|9|10)$")
ID_COLUMNS = ["FID", "parcel_id"]

def resolve_manual_path(path: Path) -> Path:
    """将手动填写的相对路径定位到脚本目录；绝对路径保持不变。"""
    path = path.expanduser()
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parent / path


def collect_month_columns(columns: list[str], months: list[int]) -> tuple[dict[int, list[tuple[str, str]]], list[str]]:
    """解析表头，找出每个月对应的源字段和长表字段名。"""
    month_set = set(months)
    month_columns: dict[int, list[tuple[str, str]]] = {month: [] for month in months}
    feature_order: list[str] = []

    for column in columns:
        match = MONTH_SUFFIX_RE.match(column)
        if not match:
            continue

        month = int(match.group("month"))
        if month not in month_set:
            continue

        base_name = match.group("base")
        output_name = base_name
        month_columns[month].append((column, output_name))

        if output_name not in {"label", "conf"} and output_name not in feature_order:
            feature_order.append(output_name)

    missing_required: list[str] = []
    for month in months:
        names = {output_name for _, output_name in month_columns[month]}
        if "label" not in names:
            missing_required.append(f"label_M{month}")
        if "conf" not in names:
            missing_required.append(f"conf_M{month}")

    if missing_required:
        raise ValueError(f"宽表缺少必要月度字段：{missing_required}")
    if not feature_order:
        raise ValueError("没有识别到任何月度特征字段，请检查字段是否带有 _M4 到 _M10 后缀。")

    return month_columns, feature_order


def normalize_id_columns(chunk: pd.DataFrame) -> pd.DataFrame:
    """地块编号统一转成文本，避免 1001 和 1001.0 在不同步骤里对不上。"""
    chunk = chunk.copy()
    if "parcel_id" in chunk.columns:
        chunk["parcel_id"] = (
            chunk["parcel_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        )
    return chunk


def reshape_chunk(
    chunk: pd.DataFrame,
    id_columns: list[str],
    months: list[int],
    month_columns: dict[int, list[tuple[str, str]]],
    output_columns: list[str],
) -> pd.DataFrame:
    """把一个宽表分块展开成长表分块。"""
    chunk = normalize_id_columns(chunk)
    long_parts: list[pd.DataFrame] = []

    for month in months:
        part = pd.DataFrame(index=chunk.index)
        for id_column in id_columns:
            part[id_column] = chunk[id_column]

        part["month"] = month

        for source_column, output_name in month_columns[month]:
            values = chunk[source_column]
            if output_name == "label":
                part["label"] = pd.to_numeric(values, errors="coerce")
            elif output_name == "conf":
                part["conf"] = pd.to_numeric(values, errors="coerce")
            else:
                # 月度遥感特征参与模型训练，统一转成数值；异常文本转为空值，后续训练脚本会用中位数填补。
                part[output_name] = pd.to_numeric(values, errors="coerce")

        long_parts.append(part.reindex(columns=output_columns))

    return pd.concat(long_parts, ignore_index=True)


def wide_to_long_csv(
    input_csv: Path,
    output_csv: Path,
    months: list[int],
    chunksize: int,
) -> Path:
    """分块读取宽表并写出长表，适合处理几百 MB 的 CSV。"""
    if not input_csv.exists():
        raise FileNotFoundError(f"找不到宽表输入文件：{input_csv}")

    header = pd.read_csv(input_csv, encoding="utf-8-sig", nrows=0).columns.tolist()
    id_columns = [column for column in ID_COLUMNS if column in header]
    if "parcel_id" not in id_columns:
        raise ValueError("宽表缺少 parcel_id 字段，无法追踪地块。")

    month_columns, feature_order = collect_month_columns(header, months)
    output_columns = [*id_columns, "month", "label", "conf", *feature_order]

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    wide_rows = 0
    long_rows = 0
    first_chunk = True

    print(f"[读取] 宽表：{input_csv}")
    print(f"[输出] 长表：{output_csv}")
    print(f"[月份] 将展开月份：{months}")
    print(f"[字段] 月度特征数：{len(feature_order)}")

    for chunk_index, chunk in enumerate(
        pd.read_csv(input_csv, encoding="utf-8-sig", chunksize=chunksize, low_memory=False),
        start=1,
    ):
        long_chunk = reshape_chunk(
            chunk=chunk,
            id_columns=id_columns,
            months=months,
            month_columns=month_columns,
            output_columns=output_columns,
        )

        # 第一块用 utf-8-sig 方便 Excel 识别中文/表头；追加块用 utf-8，避免文件中间重复写入 BOM。
        long_chunk.to_csv(
            output_csv,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
            encoding="utf-8-sig" if first_chunk else "utf-8",
        )

        first_chunk = False
        wide_rows += len(chunk)
        long_rows += len(long_chunk)
        print(f"[进度] 第 {chunk_index} 块：累计宽表 {wide_rows} 行，长表 {long_rows} 行")

    elapsed = time.time() - start_time
    print(f"[完成] 宽表 {wide_rows} 行 -> 长表 {long_rows} 行，用时 {elapsed:.2f} 秒")
    print("[提示] 下一步运行：python step2-样本划分.py")
    return output_csv


def main() -> None:
    wide_to_long_csv(
        input_csv=resolve_manual_path(INPUT_CSV),
        output_csv=resolve_manual_path(OUTPUT_CSV),
        months=MONTHS,
        chunksize=max(1, int(CHUNK_SIZE)),
    )


if __name__ == "__main__":
    main()
