"""对已导出的候选时序面板运行EarthDial，并保存严格月度预测表。"""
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
from VLM.earthdial_backend import EarthDialBackend  # noqa: E402
from VLM.schema import (  # noqa: E402
    PREDICTION_FIELDS,
    normalize_key_frame,
    parse_label_response,
)
from VLM.vlm_utils import atomic_write_csv, atomic_write_json, latest_run_dir  # noqa: E402


DEFAULT_MODEL_VERSION = "ed4b_ms"


def _resolve_image(run_dir: Path, value: object) -> Path:
    path = Path(str(value))
    resolved = (path if path.is_absolute() else run_dir / path).resolve()
    try:
        resolved.relative_to(run_dir.resolve())
    except ValueError as exc:
        raise ValueError(f"输入图路径越出当前VLM运行目录：{value}") from exc
    return resolved


def _empty_prediction(row: pd.Series, version: str, error: str) -> dict[str, object]:
    return {
        "parcel_id": str(row["parcel_id"]),
        "month": int(row["month"]),
        "vlm_lbl": np.nan,
        "vlm_p0": np.nan,
        "vlm_p1": np.nan,
        "vlm_p2": np.nan,
        "vlm_p3": np.nan,
        "vlm_ok": 0,
        "vlm_ver": version,
        "raw_txt": "",
        "err_msg": str(error).replace("\r", " ").replace("\n", " ")[:2000],
    }


def run_inference(
    run_dir: Path,
    model_path: str,
    device: str,
    load_8bit: bool,
    version: str,
    load_4bit: bool = False,
    limit: int | None = None,
    resume: bool = False,
    flush_every: int = 5,
) -> Path:
    manifest_path = run_dir / "input_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少输入清单：{manifest_path}")
    inputs = pd.read_csv(manifest_path, encoding="utf-8-sig", dtype={"parcel_id": "string"})
    inputs = normalize_key_frame(inputs, "VLM输入清单")
    required = ["rgb_seq", "fcc_seq", "hh_seq", "inp_ok", "sar_ok"]
    missing = [field for field in required if field not in inputs.columns]
    if missing:
        raise ValueError(f"VLM输入清单缺少字段：{missing}")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit 必须大于0。")
        inputs = inputs.head(limit).copy()

    output_path = run_dir / "vlm_predictions.csv"
    completed: dict[tuple[str, int], dict[str, object]] = {}
    if output_path.exists():
        if not resume:
            raise FileExistsError(f"预测表已存在；如需续跑请加 --resume：{output_path}")
        previous = pd.read_csv(output_path, encoding="utf-8-sig", dtype={"parcel_id": "string"})
        previous = normalize_key_frame(previous, "已有VLM预测表")
        missing_output = [field for field in PREDICTION_FIELDS if field not in previous.columns]
        if missing_output:
            raise ValueError(f"已有VLM预测表字段不完整：{missing_output}")
        # 续跑只跳过真正成功的记录；模型加载或单条推理失败的vlm_ok=0行必须重试。
        previous_ok = pd.to_numeric(previous["vlm_ok"], errors="coerce").fillna(0) == 1
        previous = previous.loc[previous_ok].copy()
        completed = {
            (str(row["parcel_id"]), int(row["month"])): row.to_dict()
            for _, row in previous.iterrows()
        }

    rows: list[dict[str, object]] = list(completed.values())
    pending_valid = []
    for _, row in inputs.iterrows():
        key = (str(row["parcel_id"]), int(row["month"]))
        if key in completed:
            continue
        if int(row["inp_ok"]) != 1:
            rows.append(_empty_prediction(row, version, row.get("err_msg", "VLM输入无效")))
        else:
            pending_valid.append(row)

    # 没有可用输入时不加载8GB模型，仍写出可追溯的失败行。
    backend = None
    if pending_valid:
        backend = EarthDialBackend(
            model_path=model_path,
            device=device,
            load_4bit=load_4bit,
            load_8bit=load_8bit,
            image_size=int(CONFIG.get("vlm", "image_size")),
            max_input_tiles=int(CONFIG.get("vlm", "max_input_tiles")),
        )

    processed_since_flush = 0
    for row in pending_valid:
        result = _empty_prediction(row, version, "")
        try:
            paths = [
                _resolve_image(run_dir, row["rgb_seq"]),
                _resolve_image(run_dir, row["fcc_seq"]),
                _resolve_image(run_dir, row["hh_seq"]),
            ]
            raw_text = backend.predict(paths, int(row["month"]), int(row["sar_ok"]) == 1)
            label = parse_label_response(raw_text)
            result.update(
                {
                    "vlm_lbl": label,
                    # 生成式回答没有经过本地黄金样本校准，不能伪装成四类概率。
                    "vlm_p0": np.nan,
                    "vlm_p1": np.nan,
                    "vlm_p2": np.nan,
                    "vlm_p3": np.nan,
                    "vlm_ok": 1,
                    "raw_txt": raw_text[:2000],
                    "err_msg": "",
                }
            )
        except Exception as exc:
            result["err_msg"] = str(exc).replace("\r", " ").replace("\n", " ")[:2000]
        rows.append(result)
        processed_since_flush += 1
        if processed_since_flush >= max(1, int(flush_every)):
            current = pd.DataFrame(rows, columns=PREDICTION_FIELDS)
            current = current.drop_duplicates(["parcel_id", "month"], keep="last")
            atomic_write_csv(current, output_path)
            processed_since_flush = 0

    predictions = pd.DataFrame(rows, columns=PREDICTION_FIELDS)
    predictions = predictions.drop_duplicates(["parcel_id", "month"], keep="last")
    predictions = predictions.sort_values(["parcel_id", "month"], kind="stable")
    atomic_write_csv(predictions, output_path)
    atomic_write_json(
        run_dir / "vlm_predictions.json",
        {
            "backend": "EarthDial_4B_MS",
            "vlm_version": version,
            "model_path": model_path,
            "device": device,
            "load_4bit": bool(load_4bit),
            "load_8bit": bool(load_8bit),
            "requested_rows": int(len(inputs)),
            "prediction_rows": int(len(predictions)),
            "valid_rows": int(pd.to_numeric(predictions["vlm_ok"], errors="coerce").fillna(0).sum()),
            "probability_policy": "NaN until calibrated on local human gold validation data",
        },
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="运行EarthDial月度辅助判读")
    parser.add_argument("--run-dir", type=Path, help="VLM运行目录；默认读取VLM/runs/latest_run.txt")
    parser.add_argument(
        "--model-path",
        required=True,
        help="本地EarthDial_4B_MS目录；也可显式填写Hugging Face模型ID触发下载",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    quant_group = parser.add_mutually_exclusive_group()
    quant_group.add_argument(
        "--load-4bit",
        action="store_true",
        help="使用bitsandbytes NF4加载；8GB显存工作站推荐",
    )
    quant_group.add_argument("--load-8bit", action="store_true", help="使用bitsandbytes 8位加载")
    parser.add_argument("--version", default=DEFAULT_MODEL_VERSION, help="写入vlm_ver的短版本名")
    parser.add_argument("--limit", type=int, help="只运行前N条，用于首次测试")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="保留vlm_ok=1的已有行，并重试失败或未完成记录",
    )
    parser.add_argument("--flush-every", type=int, default=5, help="每处理N条安全落盘一次")
    args = parser.parse_args()
    if len(args.version) > 10:
        raise ValueError("--version 必须不超过10字符。")
    run_dir = (args.run_dir.resolve() if args.run_dir else latest_run_dir(CONFIG.vlm_runs_dir))
    output = run_inference(
        run_dir=run_dir,
        model_path=args.model_path,
        device=args.device,
        load_4bit=args.load_4bit,
        load_8bit=args.load_8bit,
        version=args.version,
        limit=args.limit,
        resume=args.resume,
        flush_every=args.flush_every,
    )
    frame = pd.read_csv(output, encoding="utf-8-sig")
    print(f"[完成] EarthDial预测表：{output}")
    print(f"[汇总] 共 {len(frame)} 条；成功 {int(frame['vlm_ok'].fillna(0).sum())} 条。")
    failed = frame[pd.to_numeric(frame["vlm_ok"], errors="coerce").fillna(0) != 1]
    if not failed.empty:
        print("[失败明细] 以下内容同时保存在vlm_predictions.csv的err_msg字段：")
        for _, row in failed.head(5).iterrows():
            error = str(row.get("err_msg", "")).replace("\r", " ").replace("\n", " ")
            print(f"  parcel={row.get('parcel_id')} M{row.get('month')}: {error[:500]}")
    print("[安全] 当前只生成影子预测，没有修改随机森林结果或Gold_Samples.csv。")


if __name__ == "__main__":
    main()
