r"""按 shp 版本运行 GF-1/Planet + HH SAR 多源时序特征完整流程。

示例：
    python index_calcu_nonAgri\run_index_pipeline.py ^
        --shp shp\index\dk.shp --version index_dk_v1
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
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
from fenqutongji_nonAgri import (
    QUALITY_MOSAIC_CONFIG,
    get_optical_processing_config,
    main_pipeline,
)
from index_run_context import (
    create_index_run,
    update_raster_cache_manifest,
)
from optical_source import (
    band_map_text,
    inspect_optical_source,
    inspection_lines,
    parse_band_map,
    resolve_source_dir,
)


def _parse_months(value: str) -> list[int]:
    try:
        months = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("月份必须用逗号分隔，例如 4,5,6,7,8,9,10") from exc
    if not months:
        raise argparse.ArgumentTypeError("月份不能为空。")
    return months


def _parse_optional_float(value: str) -> float | None:
    """命令行中允许用 none 表示不额外指定输入 NoData。"""
    if value.strip().lower() in {"none", "null", "nan"}:
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须填写数字，或填写 none。") from exc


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
        "--raw-dir",
        default=str(CONFIG.date_raw_dir),
        help=(
            "光学源影像月份根目录；相对路径按项目根目录解析。"
            "目录内使用 4、5、…、10 子目录，可放 .dat、.tif 或 .tiff。"
        ),
    )
    parser.add_argument(
        "--sensor",
        default=str(CONFIG.get("indices", "sensor_name")),
        help=(
            "光学传感器/数据源名称，仅用于日志和来源追溯，例如 gf1、planet；"
            "不会仅凭名称自动改变指数公式或波段映射。"
        ),
    )
    parser.add_argument(
        "--band-map",
        default=None,
        help=(
            "源影像 B/G/R/NIR 波段号，例如 blue=1,green=2,red=3,nir=4。"
            "也可写 auto 从 TIFF 元数据识别。gf1 未填写时沿用项目默认 1,2,3,4；"
            "其他传感器未填写时默认 auto，识别不清会停止。"
        ),
    )
    parser.add_argument(
        "--reflectance-scale",
        type=float,
        default=float(CONFIG.get("indices", "reflectance_scale")),
        help="反射率缩放系数，默认读取项目配置（当前为 10000）。",
    )
    parser.add_argument(
        "--input-nodata",
        type=_parse_optional_float,
        default=CONFIG.get("indices", "input_nodata"),
        help="额外 NoData 值；默认 0，写 none 时只使用影像自身掩膜。",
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
        help="只检查光学头信息/小样本、shp、parcel_id、版本名和来源清单，不计算指数。",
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


def _run_optical(context, forced_months: set[int], mosaic_config) -> None:
    missing_raw = [month for month in context.months if context.raw_signatures.get(str(month)) is None]
    if missing_raw:
        raise FileNotFoundError(
            f"原始影像目录 {context.raw_dir} 中缺少这些月份的 .dat/.tif/.tiff 文件："
            f"{missing_raw}"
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
        mosaic_config=mosaic_config,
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
    raw_dir = resolve_source_dir(CONFIG.project_root, args.raw_dir)
    sensor_name = str(args.sensor).strip() or "custom"

    # 保持现有 GF-1 命令向后兼容；Planet/其他新源默认先读元数据自动识别。
    # 如果自动识别失败，用户必须依据产品说明显式给出映射，不能靠猜测继续。
    if args.band_map is None and sensor_name.lower() == "gf1":
        requested_band_map = {
            "blue": int(CONFIG.get("indices", "blue_band")),
            "green": int(CONFIG.get("indices", "green_band")),
            "red": int(CONFIG.get("indices", "red_band")),
            "nir": int(CONFIG.get("indices", "nir_band")),
        }
    else:
        requested_band_map = parse_band_map(args.band_map)

    if args.reflectance_scale <= 0:
        raise ValueError("--reflectance-scale 必须大于 0。")
    inspection = inspect_optical_source(
        raw_dir=raw_dir,
        months=args.months,
        requested_band_map=requested_band_map,
        reflectance_scale=args.reflectance_scale,
    )
    print("=" * 72)
    print("光学源轻量检查（只读取头信息和小型降采样样本）")
    for line in inspection_lines(inspection):
        print(line)
    print("=" * 72)
    if inspection.errors:
        raise ValueError("光学源检查未通过，请先处理上面列出的错误。")
    if inspection.band_map is None:
        raise ValueError("没有得到可用的 B/G/R/NIR 波段映射。")

    mapping = inspection.band_map
    mosaic_config = replace(
        QUALITY_MOSAIC_CONFIG,
        sensor_name=sensor_name,
        blue_band=mapping["blue"],
        green_band=mapping["green"],
        red_band=mapping["red"],
        nir_band=mapping["nir"],
        reflectance_scale=float(args.reflectance_scale),
        input_nodata=args.input_nodata,
    )
    context = create_index_run(
        config=CONFIG,
        shp_value=args.shp,
        raw_dir=raw_dir,
        run_id=args.version,
        months=args.months,
        calc_version=CALC_VERSION,
        processing_config={
            "optical": get_optical_processing_config(mosaic_config),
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
    print(f"光学数据源: {mosaic_config.sensor_name}")
    print(f"光学原始目录: {context.raw_dir}")
    print(f"B/G/R/NIR 波段映射: {band_map_text(mapping)}")
    print(f"反射率缩放系数: {mosaic_config.reflectance_scale:g}")
    print(f"SAR 原始目录: {context.sar_raw_dir}")
    print(f"版本输出目录: {context.output_dir}")
    print(f"月份: {context.months}")
    print("=" * 72)

    if args.check_only:
        missing_raw = [month for month in context.months if context.raw_signatures.get(str(month)) is None]
        missing_sar = [month for month in context.months if context.sar_signatures.get(str(month)) is None]
        check_optical = args.stage in {"all", "optical"}
        check_sar = args.stage in {"all", "sar"}
        failed = False
        if check_optical and missing_raw:
            print(
                f"[检查未通过] 原始影像目录 {context.raw_dir} 中缺少这些月份的 "
                ".dat/.tif/.tiff 文件："
                f"{missing_raw}"
            )
            failed = True
        if check_sar and missing_sar:
            print(f"[检查未通过] SAR 目录 {context.sar_raw_dir} 缺少月份：{missing_sar}")
            failed = True
        if failed:
            print("SHP 校验已经完成；补齐数据后可继续使用该版本名重新检查。")
            return 1
        checked = []
        if check_optical:
            checked.append("光学")
        if check_sar:
            checked.append("SAR")
        print(
            f"[检查完成] SHP、{'、'.join(checked) or '版本'}、版本名和来源清单"
            "均通过校验，未计算特征。"
        )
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
            _run_optical(context, forced_months, mosaic_config)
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
