r"""按 shp 版本运行 GF-1 + HH SAR 多源时序特征完整流程。

示例：
    python index_calcu_nonAgri\run_index_pipeline.py ^
        --shp shp\index\dk.shp --version index_dk_v1
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from project_config import CONFIG
from build_csv import build_mutation_tensor
from build_long_csv import build_long_csv
from extract_sar_nonAgri import extract_monthly_sar, get_sar_processing_config
from extract_texture_nonAgri import extract_monthly_textures
from feature_schema import CALC_VERSION
from fenqutongji_nonAgri import get_optical_processing_config, main_pipeline
from index_run_context import (
    create_index_run,
    update_raster_cache_manifest,
)


def _parse_months(value: str) -> list[int]:
    try:
        months = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("月份必须用逗号分隔，例如 4,5,6,7,8,9,10") from exc
    if not months:
        raise argparse.ArgumentTypeError("月份不能为空。")
    return months


def _build_parser() -> argparse.ArgumentParser:
    full_months = ",".join(str(month) for month in CONFIG.get("processing", "full_months"))
    parser = argparse.ArgumentParser(
        description="针对不同 shp，生成相互隔离且可追溯的光学-HH多源时序特征版本。"
    )
    parser.add_argument(
        "--shp",
        default=str(CONFIG.parcel_shp),
        help="项目内 shp 路径；默认使用 shp/index/dk.shp。",
    )
    parser.add_argument(
        "--version",
        required=True,
        help="输出版本名，例如 index_dk_v1；只能使用字母、数字、下划线和连字符。",
    )
    parser.add_argument(
        "--months",
        type=_parse_months,
        default=_parse_months(full_months),
        help=f"需要处理的月份，默认 {full_months}。单月测试可写 --months 4。",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "optical", "texture", "sar", "assemble"],
        default="all",
        help="运行全部流程，或只运行光学、纹理、SAR、汇总阶段。",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="明确表示继续同一版本；流程本身默认会校验来源并跳过完整月度成果。",
    )
    parser.add_argument(
        "--rebuild-mosaic",
        type=_parse_months,
        default=[],
        help="明确重建当前版本指定月份的质量镶嵌，例如 4,5；通常不需要使用。",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="只校验 shp、parcel_id、版本名和来源清单，不计算指数。",
    )
    return parser


def _require_files(paths: list[Path], title: str) -> None:
    missing = [str(path) for path in paths if not path.exists() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"{title}未完整生成：{missing}")


def _setup_run_log(output_dir: Path) -> None:
    log_path = output_dir / "run.log"
    root_logger = logging.getLogger()
    if any(isinstance(handler, logging.FileHandler) and Path(handler.baseFilename) == log_path for handler in root_logger.handlers):
        return
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    root_logger.addHandler(handler)


def _run_optical(context, forced_months: set[int]) -> None:
    missing_raw = [month for month in context.months if context.raw_signatures.get(str(month)) is None]
    if missing_raw:
        raise FileNotFoundError(
            f"原始影像目录 {context.raw_dir} 中缺少这些月份的 .dat 文件：{missing_raw}"
        )
    context.mark_stage("optical", "running")
    main_pipeline(
        shp_path=context.shp_path,
        process_dir=context.mosaic_dir,
        out_dir=context.output_dir,
        raw_dir=context.raw_dir,
        months=context.months,
        source_metadata_factory=context.source_metadata,
        # 质量镶嵌依赖当前 shp；仅显式 --rebuild-mosaic 才重建同版本已有 TIF。
        force_mosaic_months=forced_months,
    )
    expected = [context.output_dir / f"Optical_Features_out_{month}.csv" for month in context.months]
    _require_files(expected, "月度光学特征")
    cache_manifest = update_raster_cache_manifest(context)
    context.mark_stage(
        "optical",
        "complete",
        {"month_count": len(context.months), "raster_cache_manifest": str(cache_manifest)},
    )


def _run_texture(context) -> None:
    mosaics = [context.mosaic_dir / f"Optical_Mosaic_out_{month}.tif" for month in context.months]
    _require_files(mosaics, "当前版本月度质量镶嵌")
    context.mark_stage("texture", "running")
    extract_monthly_textures(
        shp_path=context.shp_path,
        process_dir=context.mosaic_dir,
        out_dir=context.output_dir,
        months=context.months,
        source_metadata_factory=context.source_metadata,
    )
    expected = [context.output_dir / f"Texture_Features_out_{month}.csv" for month in context.months]
    _require_files(expected, "月度纹理特征")
    context.mark_stage("texture", "complete", {"month_count": len(context.months)})


def _run_sar(context) -> None:
    """生成月度 HH 灰度代理特征；原始影像缺月时保留 NaN 和 sar_flag=16。"""
    context.mark_stage("sar", "running")
    outputs = extract_monthly_sar(
        shp_path=context.shp_path,
        sar_root=context.sar_raw_dir,
        out_dir=context.output_dir,
        cache_dir=context.output_dir / "sar_cache",
        months=context.months,
        source_metadata_factory=context.sar_source_metadata,
    )
    _require_files(outputs, "月度 SAR 特征")
    missing_months = [
        month for month in context.months if context.sar_signatures.get(str(month)) is None
    ]
    context.mark_stage(
        "sar",
        "complete",
        {
            "month_count": len(context.months),
            "missing_months": missing_months,
            "sar_mode": CONFIG.get("sar", "mode"),
            "mapping_assumption": CONFIG.get("sar", "mapping_assumption"),
        },
    )


def _run_assemble(context) -> None:
    optical = [context.output_dir / f"Optical_Features_out_{month}.csv" for month in context.months]
    sar = [context.output_dir / f"SAR_Features_out_{month}.csv" for month in context.months]
    _require_files(optical, "汇总所需月度光学特征")
    _require_files(sar, "汇总所需月度 SAR 特征")
    context.mark_stage("assemble", "running")
    long_csv = build_long_csv(
        input_dir=context.output_dir,
        output_csv=context.output_dir / "Dynamic_TimeSeries_LongTable.csv",
        months=context.months,
    )
    run_info = {
        "run_id": context.run_id,
        "shp_path": str(context.shp_path.relative_to(context.project_root)).replace("\\", "/"),
        "shp_hash": context.shp_hash,
        "calc_version": context.calc_version,
    }
    outputs = build_mutation_tensor(
        input_dir=context.output_dir,
        output_dir=context.output_dir,
        months=context.months,
        run_info=run_info,
    )
    expected = [long_csv, *outputs.values()]
    _require_files([Path(path) for path in expected], "指数序列汇总结果")
    context.mark_stage(
        "assemble",
        "complete",
        {
            "long_csv": str(long_csv),
            "wide_csv": str(outputs["wide_csv"]),
            "tensor_npy": str(outputs["tensor_npy"]),
            "quality_npy": str(outputs["quality_npy"]),
        },
    )


def run(args: argparse.Namespace) -> int:
    context = create_index_run(
        config=CONFIG,
        shp_value=args.shp,
        run_id=args.version,
        months=args.months,
        calc_version=CALC_VERSION,
        processing_config={
            "optical": get_optical_processing_config(),
            "sar": get_sar_processing_config(),
        },
    )
    _setup_run_log(context.output_dir)

    print("=" * 72)
    print(f"指数序列版本: {context.run_id}")
    print(f"地块 shp: {context.shp_path}")
    print(f"地块数量: {context.parcel_info['parcel_count']}")
    if context.parcel_info["empty_geometry_count"]:
        print(
            f"[质量提示] 空几何 {context.parcel_info['empty_geometry_count']} 条："
            "将保留 parcel_id，特征写为 NaN 并标记 qa_flag=8。"
        )
    if context.parcel_info["invalid_geometry_count"]:
        print(
            f"[质量提示] 无效几何 {context.parcel_info['invalid_geometry_count']} 条："
            "将保留 parcel_id，特征写为 NaN 并标记 qa_flag=8。"
        )
    print(f"当前版本质量镶嵌目录: {context.mosaic_dir}")
    print(f"SAR 原始目录: {context.sar_raw_dir}")
    print(f"版本输出目录: {context.output_dir}")
    print(f"月份: {context.months}")
    print("=" * 72)

    if args.check_only:
        missing_raw = [month for month in context.months if context.raw_signatures.get(str(month)) is None]
        missing_sar = [month for month in context.months if context.sar_signatures.get(str(month)) is None]
        if missing_raw or missing_sar:
            print(
                f"[检查未通过] 原始影像目录 {context.raw_dir} 中缺少这些月份的 .dat 文件："
                f"{missing_raw}"
            )
            print(f"[检查未通过] SAR 目录 {context.sar_raw_dir} 缺少月份：{missing_sar}")
            print("SHP 校验已经完成；补齐数据后可继续使用该版本名重新检查。")
            return 1
        print("[检查完成] SHP、光学、SAR、版本名和来源清单均通过校验，未计算特征。")
        return 0

    final_outputs = [
        *[context.mosaic_dir / f"Optical_Mosaic_out_{month}.tif" for month in context.months],
        *[context.output_dir / f"SAR_Features_out_{month}.csv" for month in context.months],
        context.output_dir / "Dynamic_TimeSeries_LongTable.csv",
        context.output_dir / "Dynamic_TimeSeries_WideTable_Mutation.csv",
        context.output_dir / "Dynamic_TimeSeries_Tensor.npy",
        context.output_dir / "Dynamic_TimeSeries_Quality.npy",
        context.output_dir / "feature_manifest.json",
    ]
    if args.stage == "all" and context.manifest.get("status") == "complete" and all(path.exists() for path in final_outputs):
        print("[无需重复运行] 该版本已经完整完成。需要使用变化后的 shp 或原始数据时，请创建新版本名。")
        return 0

    forced_months = set(args.rebuild_mosaic)
    invalid_forced = sorted(forced_months - set(context.months))
    if invalid_forced:
        raise ValueError(f"--rebuild-mosaic 包含未在 --months 中选择的月份：{invalid_forced}")

    try:
        if args.stage in {"all", "optical"}:
            _run_optical(context, forced_months)
        if args.stage in {"all", "texture"}:
            _run_texture(context)
        if args.stage in {"all", "sar"}:
            _run_sar(context)
        if args.stage in {"all", "assemble"}:
            _run_assemble(context)
        stage_states = context.manifest.get("stages", {})
        if all(
            stage_states.get(name, {}).get("status") == "complete"
            for name in ["optical", "texture", "sar", "assemble"]
        ):
            context.mark_complete()
        print(f"[完成] 当前版本结果：{context.output_dir}")
        return 0
    except Exception as exc:
        context.mark_failed(exc)
        raise


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        return run(args)
    except Exception as exc:
        print(f"[运行失败] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
