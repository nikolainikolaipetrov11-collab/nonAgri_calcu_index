非农化 GF-1 指数计算 v2 使用说明
=================================

运行顺序：

1. python project_config.py
2. python index_calcu_nonAgri\fenqutongji_nonAgri.py
3. python index_calcu_nonAgri\extract_texture_nonAgri.py
4. python index_calcu_nonAgri\build_csv.py
5. python index_calcu_nonAgri\build_long_csv.py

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
- 缺失值不会再自动写成真实 0；必须结合 qa_flag、q_score 和质量矩阵判断。
- 单景临时 tif 按项目安全规则保留，不会由脚本批量删除。
