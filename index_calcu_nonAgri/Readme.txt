非农化 GF-1 指数计算 v2 使用说明
=================================

运行顺序：

1. python project_config.py
2. python index_calcu_nonAgri\fenqutongji_nonAgri.py
3. python index_calcu_nonAgri\extract_texture_nonAgri.py
4. python index_calcu_nonAgri\build_csv.py
5. python index_calcu_nonAgri\build_long_csv.py

手动修改分区统计 shp：

打开项目根目录中的 project_config.py，只修改顶部这一行引号内的内容：

MANUAL_PARCEL_SHP = r"test\shp\huocheng_dk_260605.shp"

- shp 与项目位于同一块移动硬盘时，建议填写从盘符根目录开始的相对路径，不要写盘符。例如改为 r"test\shp\new_parcel.shp"。移动硬盘盘符从 F: 变成 E: 后仍能自动定位。
- shp 位于其他磁盘时，可以填写完整路径，例如 r"D:\vector\new_parcel.shp"。
- 路径和文件名均可修改，但必须指向 .shp 文件；同目录下配套的 .dbf、.shx、.prj 等文件也应保留。
- 临时使用其他 shp 时，仍可设置 NONAGRI_PARCEL_SHP；环境变量会优先于上述手动配置。
- 修改后先运行 python project_config.py，检查输出中的 parcel_shp 是否正确，再运行指数和纹理脚本。

默认输出位置：

out_nonAgri\v2_corrected

旧版 out_nonAgri 根目录中的 CSV/NPY 不会被覆盖。v2_corrected 中主要文件包括：

- Dynamic_TimeSeries_WideTable_Mutation.csv：宽表，保留原始 NaN 和相邻月份差分。
- Dynamic_TimeSeries_LongTable.csv：逐地块逐月份长表，月份字段固定为 month。
- Dynamic_TimeSeries_Tensor.npy：固定 38 维张量，仅在写张量副本时按月度中位数补值。
- Dynamic_TimeSeries_Quality.npy：地块-月份质量矩阵，范围 0-1。
- feature_manifest.json：版本、月份、38 维字段顺序和缺失值策略。

质量字段说明（不计入 38 维模型特征）：

- px_total：完整地块估算像元数。
- px_cover：该月影像实际覆盖的有效像元数。
- cov_ratio：影像覆盖率。
- idx_valid：核心指数有效率。
- qa_flag：质量位标记；1=低覆盖，2=低指数有效率，4=像元过少，8=处理异常，16=整月/整行缺失。多个问题可相加。
- tex_n：纹理有效像元数。
- tex_valid：3个纹理特征的有效比例。
- q_score：综合质量分。

关键环境变量：

- NONAGRI_REFLECTANCE_SCALE：反射率缩放，GF-1 uint16 默认 10000；若输入已是 0-1 反射率，设置为 1。
- NONAGRI_INPUT_NODATA：输入 NoData，默认 0；设置 none 可只使用影像元数据。
- NONAGRI_FEATURE_DIR：临时指定 v2 输出目录。
- NONAGRI_MIN_STATS_PIXELS：地块统计最少有效像元，默认 9。
- NONAGRI_TEX_DISTANCES：纹理距离，默认 1,2。

注意：

- 光学脚本会抽样检查反射率量纲，发现 scale 明显不合理时会停止并给出提示。
- 同月各景 CRS 和分辨率必须一致。若正射结果的像元起点存在亚像元相位差，镶嵌会以排序后的第一景为参考网格进行最近邻对齐，并在日志中打印行、列相位差；这只统一像元网格，不能代替控制点配准精度检查。
- 缺失值不会再自动写成真实 0；必须结合 qa_flag、q_score 和质量矩阵判断。
- 单景临时 tif 按项目安全规则保留，不会由脚本批量删除。
