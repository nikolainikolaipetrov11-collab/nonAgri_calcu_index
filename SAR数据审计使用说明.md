# SAR 数据审计使用说明

## 1. 当前阶段要做什么

当前阶段只检查 SAR 数据是否适合进入项目，不计算正式 SAR 特征，也不修改现有 38 维光学时序流程。

审计脚本会自动检查：

- 4—10 月文件是否齐全，能否正确识别月份；
- 每月 TIFF 的坐标系、分辨率、尺寸、像元网格和波段数；
- SAR 是否完整覆盖 `shp\index\dk.shp` 中的地块；
- TIFF 是否记录 HH、采集日期、NoData、比例、偏移和物理单位；
- 同目录 XML、HDR、JSON、TXT 等附属文件中是否保存 HH、定标和处理步骤；
- 数据是浮点后向散射、线性功率，还是 0—255 的 Byte 灰度；
- 地块内部的最小值、分位数、平均值、标准差和 0 值比例；
- 七个月是否存在网格、数据类型或数值范围不一致；
- 构建 SAR 特征前还必须向数据处理人员确认哪些信息。

审计使用分窗口读取。即使单月 TIFF 约为 5.87 GB，也不会把整景影像加载到内存，更不会先生成七个大体积裁剪副本。读取窗口被限制在 SHP 覆盖范围内，并且统计时只保留真实地块多边形内部像元。

## 2. 第一次运行只需要修改一个位置

打开：

```text
index_calcu_nonAgri\audit_sar_data.py
```

在文件顶部找到：

```python
MANUAL_SAR_ROOT = r""
```

把引号内改成 SAR 数据总目录。例如数据实际在：

```text
D:\2025_04_10LT
```

则改为：

```python
MANUAL_SAR_ROOT = r"D:\2025_04_10LT"
```

路径前面的 `r` 不要删除。它可以避免 Windows 路径中的反斜杠被误解释。

默认脚本会递归寻找所有 `.tif/.tiff`。如果 SAR 目录还有大量无关 TIFF，可把：

```python
MANUAL_FILE_GLOB = "**/*.tif*"
```

改为：

```python
MANUAL_FILE_GLOB = "**/pj_*_all.tif"
```

默认地块文件已经配置为：

```python
MANUAL_SHP_PATH = r"shp\index\dk.shp"
```

它与项目一起移动，不需要填写 `F:`、`E:` 等盘符。

## 3. 运行命令

在 PowerShell 中进入当前项目根目录，然后运行：

```powershell
conda activate nonAgri
python index_calcu_nonAgri\audit_sar_data.py
```

如果不想修改脚本，也可以临时通过命令行指定：

```powershell
python index_calcu_nonAgri\audit_sar_data.py --sar-root "<SAR数据目录>"
```

第一次建议保留默认参数。七个月影像较大，运行时间取决于硬盘读取速度和地块数量。

## 4. 月份识别规则

脚本优先从文件名识别月份，例如：

```text
pj_4_all.tif   -> 4月
pj_5_all.tif   -> 5月
pj_10_all.tif  -> 10月
```

如果文件名没有月份，也会检查父目录是否直接命名为 `4`、`5`、……、`10`。

不要只依靠总目录名 `2025_04_10LT` 表示月份范围，因为它不能证明每一个 TIFF 实际属于哪个月。

## 5. 输出文件

结果默认写到：

```text
out_nonAgri\sar_audit
```

主要文件包括：

### `sar_audit_report.txt`

中文审计报告。优先阅读这个文件，其中会明确写出：

- 哪些信息已经从 TIFF 中得到证明；
- 哪些只是根据数值分布推测；
- 哪些信息仍然未知；
- 是否可以开始构建物理后向散射特征。

### `sar_audit_summary.csv`

每个文件、每个波段一行的关键结果，字段名均不超过 10 个字符。它用于比较七个月的数据类型、网格和数值分布。

其中几个重要字段：

| 字段 | 含义 |
| --- | --- |
| `dtype` | TIFF 中真实存储的数据类型 |
| `nodata` | TIFF 是否声明 NoData |
| `scale` | TIFF 记录的比例因子；默认 1 不代表一定有定标信息 |
| `offset` | TIFF 记录的偏移量 |
| `unit` | TIFF 记录的波段单位 |
| `band_desc` | 波段描述，理想情况下应能看到 HH、Sigma0 等信息 |
| `data_kind` | 脚本给出的保守类型候选，不等于产品证明 |
| `pol_hint` | 元数据中是否找到了 HH 提示 |
| `shp_full` | 被影像完整覆盖的地块比例 |
| `samp_n` | 实际参与统计的地块内抽样像元数 |
| `p01/p50/p99` | 地块内像元的 1%、50%、99% 分位数 |
| `zero_pct` | 0 值比例；没有确认 NoData 前不会自动剔除 0 |
| `edge_lo` | 等于整数类型最小值的比例；Byte 时就是 0 |
| `edge_hi` | 等于整数类型最大值的比例；Byte 时就是 255 |

### `sar_audit_details.json`

完整机器可读结果，包含 TIFF 数据集标签、波段标签、图像结构、抽样参数、错误信息和跨月份判断。后续编写正式 SAR 预处理代码时将以这个文件为依据。

### `sar_audit_hist.csv`

当影像为 Byte 时，记录 0—255 每一个灰度在地块抽样像元中的数量和比例。它有助于判断是否存在大量 0/255 截断，以及不同月份灰度分布是否异常。

### `sar_meta_hits.csv`

脚本会继续检查 SAR 总目录中的 XML、HDR、JSON、TXT、DIM、PAR、RSC、MET、YAML 等附属文本，搜索 HH、Sigma0、Gamma0、dB、辐射定标、地形校正、斑点滤波、入射角和采集时间等关键词。

关键词命中只是线索。例如某个说明文件提到 HH，并不能自动证明全部七个月 TIFF 都是 HH；仍需结合文件对应关系和产品说明判断。

### `preview_Mxx_*.png`

低分辨率目视预览，左侧是 SHP 包围范围内的影像，右侧是地块内部抽样直方图。预览图为了方便查看使用了显示拉伸，只能用于发现黑边、异常条带或明显月份差异，不能当作定量数据。

如果只想生成报告、不生成预览图，可以运行：

```powershell
python index_calcu_nonAgri\audit_sar_data.py --no-preview
```

## 6. 为什么现在不直接裁剪并保存七个月 TIFF

影像范围比 SHP 大并不影响地块统计。审计阶段直接按 SHP 范围分窗口读取，有三个好处：

1. 不会额外产生几十 GB 的裁剪副本；
2. 不会在 NoData 尚未确认时错误写入背景值；
3. 不会在定标单位、比例因子和灰度映射尚未确认时产生看似正式、实际上不可追溯的新影像。

审计确认后，正式 SAR 准备脚本可以再决定：

- 是否需要生成按 SHP 外包矩形裁剪的共享缓存；
- 是否保留原始 3 m 网格；
- 是否需要恢复 dB；
- 是否需要斑点滤波；
- 如何保存 NoData 和质量掩膜。

正式裁剪时会在 SHP 范围外增加少量缓冲区，避免靠近地块边界的 GLCM 邻域被截断。

## 7. 报告里出现 Byte 应该怎么理解

`Byte` 表示 TIFF 实际只保存 0—255。它本身不能证明影像不可用，但必须确认生成方式。

### 可以继续的情况

七个月都使用同一个明确映射，例如：

```text
-30 dB -> 0
  5 dB -> 255
```

只要知道固定上下限，就能把灰度恢复成近似 dB，并保持月际可比。

### 只能作为灰度实验的情况

不知道具体 dB 上下限，但能确认七个月使用完全相同的固定处理参数。此时只能暂时构建 `HHg_*` 灰度特征，不能把数值解释成物理后向散射。

### 不应进入时序强度特征的情况

每个月都根据自己的最小最大值自动拉伸到 0—255。此时相同灰度不代表相同散射强度，月际变化没有统一物理含义，应回到定标后的浮点影像重新导出。

## 8. 运行后请反馈什么

请至少把下面三个文件提供给 Codex：

```text
out_nonAgri\sar_audit\sar_audit_report.txt
out_nonAgri\sar_audit\sar_audit_summary.csv
out_nonAgri\sar_audit\sar_audit_details.json
out_nonAgri\sar_audit\sar_meta_hits.csv
```

如果方便，再提供 4 月和另外一个月份的预览图。

拿到审计结果并经你确认后，下一阶段才会编写：

1. SAR 标准化和裁剪缓存脚本；
2. HH 强度与 GLCM 纹理特征脚本；
3. 月度 `SAR_Features_out_月份.csv`；
4. 38 维与多源特征版本共存的融合逻辑。

在审计结果确认前，不修改 `feature_schema.py`、`build_csv.py`、训练脚本或现有 38 维特征定义。
