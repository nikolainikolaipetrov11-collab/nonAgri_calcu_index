"""VLM输入、输出字段和固定四分类标签。

项目后续还需要写入DBF，所以这里同样把业务字段控制在10个字符以内。
模型原始回答只用于排错，不会作为正式类别依据。
"""
from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd


LABEL_NAMES = {
    0: "vegetation",
    1: "building",
    2: "water",
    3: "soil",
}
LABEL_VALUES = tuple(LABEL_NAMES)

INPUT_FIELDS = [
    "parcel_id",
    "month",
    "rgb_seq",
    "fcc_seq",
    "hh_seq",
    "opt_ok",
    "sar_ok",
    "inp_ok",
    "feat_run",
    "img_ver",
    "err_msg",
]

PREDICTION_FIELDS = [
    "parcel_id",
    "month",
    "vlm_lbl",
    "vlm_p0",
    "vlm_p1",
    "vlm_p2",
    "vlm_p3",
    "vlm_ok",
    "vlm_ver",
    "raw_txt",
    "err_msg",
]

SHADOW_FIELDS = [
    "parcel_id",
    "month",
    "src_lbl",
    "rf_lbl",
    "rf_conf",
    "rf_p0",
    "rf_p1",
    "rf_p2",
    "rf_p3",
    "vlm_lbl",
    "vlm_p0",
    "vlm_p1",
    "vlm_p2",
    "vlm_p3",
    "vlm_ok",
    "vlm_ver",
    "vlm_agr",
    "need_chk",
    "chk_rsn",
]


def validate_short_fields(fields: list[str]) -> None:
    """提前阻止字段超长或不区分大小写重名。"""
    long_fields = [field for field in fields if len(field) > 10]
    if long_fields:
        raise ValueError(f"VLM表格字段超过10字符：{long_fields}")
    lowered = [field.lower() for field in fields]
    duplicates = sorted({field for field in lowered if lowered.count(field) > 1})
    if duplicates:
        raise ValueError(f"VLM表格字段存在不区分大小写重名：{duplicates}")


def normalize_parcel_id(values: pd.Series) -> pd.Series:
    """统一CSV和SHP中的地块编号，避免整数被读成带 .0 的文本。"""
    normalized = values.astype("string").str.replace(r"\.0$", "", regex=True).str.strip()
    return normalized.mask(normalized.eq(""))


def normalize_key_frame(frame: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """校验并规范化 parcel_id + month 主键。"""
    missing = [field for field in ["parcel_id", "month"] if field not in frame.columns]
    if missing:
        raise ValueError(f"{source_name} 缺少字段：{missing}")
    out = frame.copy()
    out["parcel_id"] = normalize_parcel_id(out["parcel_id"])
    out["month"] = pd.to_numeric(out["month"], errors="coerce").astype("Int64")
    bad = out["parcel_id"].isna() | out["month"].isna()
    if bool(bad.any()):
        raise ValueError(f"{source_name} 有 {int(bad.sum())} 行 parcel_id/month 无效。")
    invalid_month = ~out["month"].isin(range(4, 11))
    if bool(invalid_month.any()):
        values = sorted(out.loc[invalid_month, "month"].astype(int).unique().tolist())
        raise ValueError(f"{source_name} 含项目范围外月份：{values}")
    duplicate_count = int(out.duplicated(["parcel_id", "month"]).sum())
    if duplicate_count:
        raise ValueError(f"{source_name} 有 {duplicate_count} 条重复 parcel_id+month。")
    out["month"] = out["month"].astype(int)
    return out


def _json_object_from_text(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        # 只允许从附加说明中提取一个JSON对象；不能根据自然语言猜标签。
        match = re.search(r"\{[^{}]*\}", cleaned, flags=re.DOTALL)
        if match is None:
            raise ValueError("模型回答不是可解析的JSON对象。")
        payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("模型回答JSON必须是对象。")
    return payload


def parse_label_response(text: str) -> int:
    """解析 EarthDial 的严格分类结果，只接受固定标签0/1/2/3。"""
    payload = _json_object_from_text(text)
    if "label" not in payload:
        raise ValueError("模型回答缺少 label。")
    value = payload["label"]
    if isinstance(value, bool):
        raise ValueError("label 不能是布尔值。")
    try:
        label = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"label 不是整数：{value!r}") from exc
    if str(value).strip() not in {str(label), f"{label}.0"}:
        raise ValueError(f"label 不是严格整数：{value!r}")
    if label not in LABEL_VALUES:
        raise ValueError(f"label 必须为0/1/2/3，实际为 {label}。")
    return label


for _fields in [INPUT_FIELDS, PREDICTION_FIELDS, SHADOW_FIELDS]:
    validate_short_fields(_fields)
