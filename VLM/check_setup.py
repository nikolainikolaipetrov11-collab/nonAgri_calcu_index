"""只读检查VLM试运行所需的数据、版本和模型路径。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import CONFIG  # noqa: E402
from VLM.export_pixels import _mosaic_path, _resolve_shp  # noqa: E402
from VLM.vlm_utils import month_folder, resolve_feature_run, resolve_selftrain_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="检查VLM小规模试运行条件，不修改任何文件")
    parser.add_argument("--feature-run", help="47维特征版本名或目录")
    parser.add_argument("--selftrain-run", help="自训练版本名或目录")
    parser.add_argument("--model-path", type=Path, help="可选：本地EarthDial模型目录")
    parser.add_argument("--raw-dir", type=Path, help="可选：GF-1原始影像根目录")
    parser.add_argument("--sar-dir", type=Path, help="可选：HH影像根目录")
    args = parser.parse_args()

    months = [int(value) for value in CONFIG.get("processing", "full_months")]
    problems: list[str] = []
    feature_run = resolve_feature_run(CONFIG.index_runs_dir, months, args.feature_run)
    selftrain_run = resolve_selftrain_run(CONFIG.iter_selftrain_dir, args.selftrain_run)
    raw_root = (args.raw_dir or CONFIG.date_raw_dir).resolve()
    sar_root = (args.sar_dir or CONFIG.sar_raw_dir).resolve()
    shp_path = _resolve_shp(feature_run)
    candidate_csv = selftrain_run / "iter_al_query.csv"

    print(f"[特征版本] {feature_run}")
    print(f"[自训练版本] {selftrain_run}")
    print(f"[地块SHP] {shp_path} | {'OK' if shp_path.is_file() else '缺失'}")
    if not shp_path.is_file():
        problems.append(f"地块SHP缺失：{shp_path}")
    if candidate_csv.is_file():
        count = len(pd.read_csv(candidate_csv, usecols=["parcel_id", "month"], encoding="utf-8-sig"))
        print(f"[候选清单] {candidate_csv} | {count} 条")
    else:
        problems.append(f"候选清单缺失：{candidate_csv}")

    print(f"[GF-1原始目录] {raw_root}")
    print(f"[HH原始目录] {sar_root}")
    for month in months:
        try:
            mosaic = _mosaic_path(feature_run, month)
            mosaic_text = f"OK {mosaic.name}"
        except FileNotFoundError:
            mosaic_text = "缺失"
            problems.append(f"M{month}质量镶嵌缺失")
        raw_folder = month_folder(raw_root, month)
        raw_count = len(list(raw_folder.glob("*.dat"))) if raw_folder else 0
        if raw_count == 0:
            problems.append(f"M{month}原始GF-1 .dat缺失")
        sar_folder = month_folder(sar_root, month)
        sar_count = (
            len([path for path in sar_folder.iterdir() if path.suffix.lower() in {".tif", ".tiff"}])
            if sar_folder else 0
        )
        if sar_count != 1:
            problems.append(f"M{month} SAR应为1幅，当前{sar_count}幅")
        print(f"  M{month}: mosaic={mosaic_text}; GF-1={raw_count}景; SAR={sar_count}幅")

    if args.model_path:
        model_path = args.model_path.resolve()
        config_ok = (model_path / "config.json").is_file()
        weights_ok = bool(list(model_path.glob("*.safetensors")))
        print(f"[EarthDial模型] {model_path} | config={config_ok}; weights={weights_ok}")
        if not (config_ok and weights_ok):
            problems.append(f"EarthDial模型目录不完整：{model_path}")

    if problems:
        print("\n[未就绪] 发现以下问题：")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)
    print("\n[就绪] 可以先用 --limit 2 导出并检查影像，再扩大到20条。")


if __name__ == "__main__":
    main()
