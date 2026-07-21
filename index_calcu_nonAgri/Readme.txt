非农化 GF-1 / Planet + HH 多源时序特征 v4 使用说明
=========================================

推荐运行方式：

1. conda activate nonAgri
2. python project_config.py
3. python index_calcu_nonAgri\run_index_pipeline.py --shp shp\index\dk.shp --version index_dk_v1

切换 Planet TIFF 前先检查数据源和波段顺序：

python index_calcu_nonAgri\run_index_pipeline.py --shp shp\index\dk.shp --raw-dir "E:\planet_25_4_10" --sensor planet --band-map auto --stage optical --version planet_2025_probe --check-only

Planet 目录内应有 4、5、...、10 七个月份子目录。自动检查无法从 TIFF 元数据
确认 B/G/R/NIR 时会停止；必须依据产品说明显式填写 --band-map，不能猜测。

统一入口会依次完成光学指数、NIR纹理、HH灰度/结构特征、长表、宽表、
47维张量和质量矩阵。真实大影像建议只在工作站运行。详细用法见项目根目录：

指数序列模块使用指南.md

手动修改分区统计 shp：

打开项目根目录中的 project_config.py，只修改顶部这一行引号内的内容：

MANUAL_PARCEL_SHP = r"shp\index\dk.shp"

- 所有 shp 必须复制到项目根目录的 shp 文件夹内；相对路径按项目根目录解析。例如 r"shp\survey_2026\new_parcel.shp"。
- 路径和文件名均可修改，但必须指向 .shp 文件；同目录下配套的 .dbf、.shx、.prj 等文件也应保留。
- 计算不同 shp 时推荐使用统一入口的 --shp 和 --version，不必反复修改 project_config.py。
- 修改默认值后先运行 python project_config.py，检查输出中的 parcel_shp 是否正确。

每个 shp 版本的输出位置：

out_nonAgri\index_runs\<版本名>

旧版 out_nonAgri 根目录和 v2_corrected 中已有的 CSV/NPY 不会被删除。每个版本目录主要包括：

- Dynamic_TimeSeries_WideTable_Mutation.csv：宽表，保留原始 NaN 和相邻月份差分。
- Dynamic_TimeSeries_LongTable.csv：逐地块逐月份长表，月份字段固定为 month。
- Dynamic_TimeSeries_Tensor.npy：固定 47 维多源张量，仅在写张量副本时按月度中位数补值。
- Dynamic_TimeSeries_Quality.npy：地块-月份质量矩阵，范围 0-1。
- feature_manifest.json：版本、月份、47维字段顺序、SAR口径和缺失值策略。
- mosaics\Optical_Mosaic_out_月份.tif：当前地块版本的 10 波段质量镶嵌。
- SAR_Features_out_月份.csv：8个直接HH灰度/纹理特征和SAR质量字段。
- sar_cache\SAR_Clip_out_月份.tif：按SHP外接矩形裁剪的缓存，不修改原始SAR。

47维业务特征 = 原38维光学/NIR纹理 + 9维HH特征：

- HH_mn、HH_md、HH_cv、HH_95：HH灰度强度及离散程度。
- HH_con、HH_ent、HH_hom、HH_cor：固定灰度映射下的SAR-GLCM纹理。
- HH_wet：同一地块全部有效HH月份按P10—P90归一化的季节内相对HH响应，不使用光学或纹理条件过滤；不能比较不同地块的绝对水分。

当前SAR影像没有可靠的dB、Sigma0或Gamma0物理单位，因此上述字段都属于
8位灰度代理。HH_wet没有体积含水率单位，不能解释为“土壤含水率百分比”；
它还会受到植被、粗糙度、耕作、建筑结构、成像几何和处理差异影响。

质量字段说明（不计入47维模型特征）：

- px_total：完整地块估算像元数。
- px_cover：该月影像实际覆盖的有效像元数。
- cov_ratio：影像覆盖率。
- idx_valid：核心指数有效率。
- src_n：地块实际使用的影像来源数量。
- mix_ratio：非主来源补景像元比例。
- rad_score：所选来源的平均辐射一致性分数。
- cld_ratio：所有候选景均无法补齐的明显云像元比例。
- qa_flag：质量位标记；1=低覆盖，2=低指数有效率，4=像元过少，8=处理异常，16=整月/整行缺失，32=辐射质量低，64=多景混合比例高，128=残留明显云比例高。多个问题可相加。
- tex_n：纹理有效像元数。
- tex_valid：3个纹理特征的有效比例。
- sar_n、sar_cov、sar_valid：SAR有效像元数、覆盖率和特征有效率。
- sar_sat、sar_zero：255饱和比例和0值比例。
- sar_flag：1=低覆盖，2=像元/纹理不足，4=饱和严重，8=处理异常，16=缺月，32=零值异常。
- sar_q：SAR技术诊断分，不参与业务降权；wet_valid：HH_wet是否能完成时序归一化。
- q_score：多源数据完整性分；SAR部分只判断HH值是否实际存在。质量字段不进入
  当前47维随机森林输入，也没有作为当前模型样本权重。

关键环境变量：

- NONAGRI_RAW_DIR：默认光学月份根目录；统一入口更推荐临时使用 --raw-dir。
- NONAGRI_OPTICAL_SENSOR：光学源名称，仅用于日志和来源追溯。
- NONAGRI_BLUE_BAND / GREEN_BAND / RED_BAND / NIR_BAND：旧分步脚本的波段映射；统一入口更推荐 --band-map。
- NONAGRI_REFLECTANCE_SCALE：反射率缩放，GF-1 uint16 默认 10000；若输入已是 0-1 反射率，设置为 1。
- NONAGRI_INPUT_NODATA：输入 NoData，默认 0；设置 none 可只使用影像元数据。
- NONAGRI_FEATURE_DIR：兼容旧分步脚本时临时指定特征目录；统一版本入口优先使用版本目录。
- NONAGRI_MIN_STATS_PIXELS：地块统计最少有效像元，默认 9。
- NONAGRI_PRIMARY_FULL_COVERAGE：主景基本完整覆盖阈值，默认 0.98。
- NONAGRI_CLOUD_BRIGHTNESS：明显亮白云的可见光亮度阈值，默认 0.45。
- NONAGRI_QUALITY_CHUNK_SIZE：质量镶嵌分块大小，默认 1024。
- NONAGRI_TEX_DISTANCES：纹理距离，默认 1,2。
- NONAGRI_SAR_DIR：SAR月份根目录，默认 data\raw\sar。
- NONAGRI_SAR_LEVELS：SAR-GLCM灰度级，默认32。
- NONAGRI_SAR_DISTANCES：SAR-GLCM距离，默认1,2。
- NONAGRI_SAR_NODATA：仅在确认NoData值后设置；默认不把0当NoData。
- NONAGRI_SAR_WET_DIRECTION：默认high，表示更亮的HH灰度对应更湿润；反向成果可设low。
- NONAGRI_FEATURE_SET：fusion使用47维多源特征；optical运行原38维消融基线。
- NONAGRI_FEATURE_LONG_CSV：融合训练时指向具体版本的多源长表。

注意：

- 光学脚本会抽样检查反射率量纲，发现 scale 明显不合理时会停止并给出提示。
- 同月各景 CRS 和分辨率必须一致。质量镶嵌以排序后的第一景为参考网格做最近邻对齐；这只统一像元网格，不能代替控制点配准精度检查。
- 缺失值不会再自动写成真实 0；必须结合 qa_flag、q_score 和质量矩阵判断。
- 指数在最终选中的反射率上分块计算，不再生成单景临时指数 TIFF。
- SAR按SHP外接矩形流式裁剪，保持原始网格、像元值和分辨率，不做重采样。
- 所有CSV字段名均在写出前检查为不超过10字符；10月宽表例：HHcon_M10、HHwet_M10。
