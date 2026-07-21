"""把VLM月度标签与随机森林结果做影子对照，不修改正式预测。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import CONFIG  # noqa: E402
from VLM.schema import (  # noqa: E402
    LABEL_VALUES,
    PREDICTION_FIELDS,
    SHADOW_FIELDS,
    normalize_key_frame,
)
from VLM.vlm_utils import (  # noqa: E402
    atomic_write_csv,
    atomic_write_json,
    latest_run_dir,
    load_json,
    resolve_selftrain_run,
)


RF_COLUMNS = [
    "parcel_id",
    "month",
    "src_lbl",
    "pred_lbl",
    "mdl_conf",
    "p0_veg",
    "p1_bld",
    "p2_wat",
    "p3_soil",
    "need_chk",
    "chk_rsn",
]


def _as_bool(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip().str.lower()
    return text.isin({"1", "1.0", "true", "yes", "y"})


def _combine_reason(existing: object, extra: str) -> str:
    existing_text = "" if pd.isna(existing) else str(existing)
    parts = [part for part in existing_text.split("+") if part and part.lower() != "nan"]
    if extra and extra not in parts:
        parts.append(extra)
    return "+".join(parts) or "ok"


def build_shadow_frame(rf: pd.DataFrame, vlm: pd.DataFrame) -> pd.DataFrame:
    """构建紧凑对照表；VLM冲突只提升影子need_chk，不回写正式文件。"""
    rf = normalize_key_frame(rf, "随机森林预测")
    vlm = normalize_key_frame(vlm, "VLM预测")
    missing_rf = [field for field in RF_COLUMNS if field not in rf.columns]
    missing_vlm = [field for field in PREDICTION_FIELDS if field not in vlm.columns]
    if missing_rf:
        raise ValueError(f"随机森林预测缺少字段：{missing_rf}")
    if missing_vlm:
        raise ValueError(f"VLM预测缺少字段：{missing_vlm}")

    vlm_ok = pd.to_numeric(vlm["vlm_ok"], errors="coerce").fillna(0).astype(int)
    vlm_label = pd.to_numeric(vlm["vlm_lbl"], errors="coerce")
    bad_label = vlm_ok.eq(1) & ~vlm_label.isin(LABEL_VALUES)
    if bool(bad_label.any()):
        raise ValueError(f"VLM预测有 {int(bad_label.sum())} 条成功行标签不在0/1/2/3。")

    merged = rf[RF_COLUMNS].merge(
        vlm[PREDICTION_FIELDS],
        on=["parcel_id", "month"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(vlm):
        missing = len(vlm) - len(merged)
        raise ValueError(f"有 {missing} 条VLM预测无法关联随机森林结果，请检查版本和地块边界。")

    rf_label = pd.to_numeric(merged["pred_lbl"], errors="coerce")
    ok = pd.to_numeric(merged["vlm_ok"], errors="coerce").fillna(0).eq(1)
    vlm_label = pd.to_numeric(merged["vlm_lbl"], errors="coerce")
    conflict = ok & rf_label.ne(vlm_label)
    agreement = pd.Series(np.nan, index=merged.index, dtype=float)
    agreement.loc[ok] = (~conflict.loc[ok]).astype(int)
    prior_check = _as_bool(merged["need_chk"])

    shadow = pd.DataFrame(
        {
            "parcel_id": merged["parcel_id"],
            "month": merged["month"].astype(int),
            "src_lbl": pd.to_numeric(merged["src_lbl"], errors="coerce"),
            "rf_lbl": rf_label,
            "rf_conf": pd.to_numeric(merged["mdl_conf"], errors="coerce"),
            "rf_p0": pd.to_numeric(merged["p0_veg"], errors="coerce"),
            "rf_p1": pd.to_numeric(merged["p1_bld"], errors="coerce"),
            "rf_p2": pd.to_numeric(merged["p2_wat"], errors="coerce"),
            "rf_p3": pd.to_numeric(merged["p3_soil"], errors="coerce"),
            "vlm_lbl": vlm_label,
            "vlm_p0": pd.to_numeric(merged["vlm_p0"], errors="coerce"),
            "vlm_p1": pd.to_numeric(merged["vlm_p1"], errors="coerce"),
            "vlm_p2": pd.to_numeric(merged["vlm_p2"], errors="coerce"),
            "vlm_p3": pd.to_numeric(merged["vlm_p3"], errors="coerce"),
            "vlm_ok": ok.astype(int),
            "vlm_ver": merged["vlm_ver"].astype("string"),
            "vlm_agr": agreement,
            "need_chk": (prior_check | conflict).astype(int),
        }
    )
    reasons = []
    for index, row in merged.iterrows():
        if conflict.loc[index]:
            extra = "vlm_dis"
        elif not ok.loc[index]:
            extra = "vlm_err"
        else:
            extra = ""
        reasons.append(_combine_reason(row.get("chk_rsn", ""), extra))
    shadow["chk_rsn"] = reasons
    return shadow[SHADOW_FIELDS]


def build_shadow(
    rf_csv: Path,
    vlm_csv: Path,
    output_csv: Path,
    overwrite: bool = False,
) -> Path:
    if output_csv.exists() and not overwrite:
        raise FileExistsError(f"影子结果已存在；如确认重建请加 --overwrite：{output_csv}")
    rf = pd.read_csv(
        rf_csv,
        encoding="utf-8-sig",
        usecols=lambda field: field in set(RF_COLUMNS),
        dtype={"parcel_id": "string"},
    )
    vlm = pd.read_csv(vlm_csv, encoding="utf-8-sig", dtype={"parcel_id": "string"})
    shadow = build_shadow_frame(rf, vlm)
    atomic_write_csv(shadow, output_csv)

    valid = shadow["vlm_ok"].eq(1)
    conflict = valid & shadow["vlm_agr"].eq(0)
    by_pair = (
        shadow.loc[conflict]
        .groupby(["rf_lbl", "vlm_lbl"], dropna=False)
        .size()
        .sort_values(ascending=False)
    )
    pair_counts = {
        f"rf{int(rf_label)}_vlm{int(vlm_label)}": int(count)
        for (rf_label, vlm_label), count in by_pair.items()
    }
    atomic_write_json(
        output_csv.with_suffix(".json"),
        {
            "mode": "shadow_only_no_official_prediction_mutation",
            "rf_csv": str(rf_csv),
            "vlm_csv": str(vlm_csv),
            "rows": int(len(shadow)),
            "vlm_valid": int(valid.sum()),
            "agreements": int((valid & shadow["vlm_agr"].eq(1)).sum()),
            "conflicts": int(conflict.sum()),
            "conflict_pairs": pair_counts,
            "probability_note": "VLM probabilities remain NaN until local gold calibration",
        },
    )
    return output_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="生成VLM与随机森林的影子对照表")
    parser.add_argument("--run-dir", type=Path, help="VLM运行目录；默认读取最新运行")
    parser.add_argument("--selftrain-run", help="自训练版本名或目录；默认读取最新运行")
    parser.add_argument("--rf-csv", type=Path, help="随机森林全量预测；默认iter_final_pred.csv")
    parser.add_argument("--vlm-csv", type=Path, help="VLM预测；默认当前运行vlm_predictions.csv")
    parser.add_argument("--output", type=Path, help="输出CSV；默认当前运行vlm_shadow.csv")
    parser.add_argument("--overwrite", action="store_true", help="明确重建已有影子结果")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve() if args.run_dir else latest_run_dir(CONFIG.vlm_runs_dir)
    selftrain_run = resolve_selftrain_run(CONFIG.iter_selftrain_dir, args.selftrain_run)
    rf_csv = (args.rf_csv or selftrain_run / "iter_final_pred.csv").resolve()
    vlm_csv = (args.vlm_csv or run_dir / "vlm_predictions.csv").resolve()
    output = (args.output or run_dir / "vlm_shadow.csv").resolve()
    for path, name in [(rf_csv, "随机森林预测"), (vlm_csv, "VLM预测")]:
        if not path.is_file():
            raise FileNotFoundError(f"{name}不存在：{path}")
    result = build_shadow(rf_csv, vlm_csv, output, overwrite=args.overwrite)
    summary = load_json(result.with_suffix(".json"))
    print(f"[完成] 影子对照表：{result}")
    print(
        f"[汇总] VLM有效 {int(summary['vlm_valid'])} 条；一致 {int(summary['agreements'])} 条；"
        f"冲突 {int(summary['conflicts'])} 条。"
    )
    print("[安全] 未修改 iter_final_pred.csv、iter_need_check.csv 或 Gold_Samples.csv。")


if __name__ == "__main__":
    main()
