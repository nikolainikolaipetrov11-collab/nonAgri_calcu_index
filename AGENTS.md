# AGENTS.md

本文件用于约束和指导后续参与本仓库工作的 AI 助手或自动化代理。修改代码、运行命令、整理文件前，请先阅读本文件，并优先遵守这里的项目思路和工程规则。

## 项目核心思路

本项目面向新疆霍城县 GF-1 号 4-10 月遥感时序数据，目标不是只判断某一张影像或某一个月份，而是根据一个地块在整个生长季内的连续变化，识别其是否存在非农化或非粮化风险。

本项目使用的 GF-1 影像预处理工作包括：辐射校正、大气校正、正射校正、影像融合、几何或辐射校准，以及影像质量评估。后续代码默认输入已经完成这些预处理步骤的影像或可直接用于指数计算的影像数据。

项目应先为每个地块、每个月构建遥感特征。特征重点包括：

- 植被状态：`NDVI`、`EVI`、`GCVI`、`SAVI`
- 水体状态：`NDWI`
- 建筑或裸露建设相关状态：`UBI`、`ISI`
- 土壤和裸地状态：可结合光谱指数、裸地特征和月份变化判断
- 纹理状态：`GLCM`、`LBP`
- 时序变化：`delta_NDVI` 等月际变化特征

这些特征用于描述同一地块在 4-10 月每个月的植被、水体、建筑、土壤和纹理状态。后续模型应基于这些特征学习“某个地块某个月属于哪种地表覆盖类型”。

当前代码中的特征总维度按 38 维口径说明。后续如果新增、删除或重命名特征，应同步更新特征构建脚本、训练输入列、输出字段说明和本文档中的维度描述，避免说明文档与代码不一致。

### 影像来源、多源配准与特征质量控制

现阶段，项目主要基于高分一号光学遥感时序数据，围绕地块尺度构建植被、水体、建筑/裸地、土壤及纹理等多维特征体系。主要用于表征不同月份地块的植被长势、水体变化、裸土暴露及建设扰动等信息。后续可结合 Sentinel-1 等雷达数据，作为光学特征的多源补充。

在影像配准方面，项目以霍城县底图和矢量地块数据作为空间基准，通过图像校准与空间重采样，将不同时相影像统一到相同的坐标系统、空间分辨率和像元网格下，保证多时相、多源数据在地块尺度上的空间一致性。按照地块级统计和变化检测的精度要求，影像配准误差控制在 1 个像元以内。对于边界破碎、面积较小、影像质量较差的地块，则单独进行质量标记。

在特征筛选方面，重点围绕异常值、缺失值、极端值和时序突变值开展质量控制。针对已构建的光学指数特征、纹理特征和月际变化特征，综合考虑指数合理取值范围、影像质量、同月份统计分布、前后月份变化趋势以及地块边界完整性等因素，对异常特征进行识别、剔除或标记。

## 月度标签定义

当前月度地表覆盖标签固定为：

```text
0 = 植被
1 = 建筑
2 = 水体
3 = 土壤
```

后续修改代码时，不要随意改变这四类标签的含义。如果确实需要新增类别或调整编码，必须同步修改训练、预测、后处理、字段说明和结果解释，并在回复中清楚说明影响范围。

## 模型输出要求

模型可以使用随机森林或 XGBoost。训练与预测逻辑可以随着实验优化，但必须遵守以下原则：

- 模型学习的是“单个地块在单个月份的地表覆盖类型”。
- 模型不应直接输出完整的 4-10 月标签串。
- 模型必须输出每个月四个类别的概率。
- 模型必须保留每个月的原始预测标签。

也就是说，模型阶段应输出类似“4 月属于植被/建筑/水体/土壤的概率、5 月属于四类的概率……”这样的月度概率结果。完整标签串应由后处理阶段基于各月原始标签组合得到，而不是由模型一次性直接生成。

## 时序平滑与后处理

月度模型结果可能会出现不稳定跳变，例如 `1212342` 这类噪声型序列。后处理阶段应使用规则平滑或 HMM/Viterbi 等方法，根据地块状态在时间上的连续性修正异常结果。

示例：

```text
raw_seq    = 1212342
smooth_seq = 0002222
```

上面的例子只表示“噪声序列需要被修正为更稳定的序列”，不代表所有相似序列都必须修正成 `0002222`。实际平滑结果应结合月度概率、状态转移合理性、物候规律和影像质量综合判断。

平滑逻辑应尽量可解释。修改这部分代码时，要用注释说明规则含义，例如为什么限制频繁跳变、为什么某些转移需要降低权重、为什么低置信度月份不能强行定类。

## 非农/非粮判定逻辑

最终非农或非粮判断不能简单等同于某一个月的标签。应综合考虑：

- 4-10 月平滑后的标签串 `smooth_seq`
- 前期 4-6 月主状态
- 后期 7-10 月主状态
- 各月类别概率
- 整体置信度
- 序列稳定性
- 是否存在影像质量差、缺失值或异常跳变

典型规则包括：

- 前期主状态为植被、后期主状态为建筑：通常判为疑似农地转建设，属于非农风险。
- 前期主状态为植被、后期主状态为水体：通常判为疑似农地转水体或坑塘，属于非农风险。
- 前期主状态为植被、后期主状态为土壤：可能是撂荒、翻耕或收割后裸地，不能直接简单判定，应结合物候规律和人工核查。

如果前后阶段主状态不明确、概率很低、跳变过多或影像质量较差，应优先标记为需要人工核查，而不是强行给出确定结论。

## 结果字段要求

工程上必须保留可追溯字段，方便解释、核查和继续训练。输出结果至少应包含：

- `raw_seq`：4-10 月模型原始预测标签串
- `smooth_seq`：平滑后的标签串
- 各月四类概率：例如 4 月到 10 月每个月对应 `0/1/2/3` 四类概率
- `final_type`：最终非农、非粮或其他业务分类结果
- `confidence`：最终判定置信度
- `stab_score`：时序稳定性分数，原含义为 `stability_score`
- `need_check`：是否需要人工核查

如果新增输出文件或修改 CSV 字段，必须确保这些字段不被丢弃。若字段命名需要调整，应同步更新读取、保存、README 或说明文档，避免后续脚本找不到列。

### 表格字段名长度与缩写规则

所有写入 CSV、Excel、dbf 或其他表格型文件的字段名都必须控制在 10 个字符以内。这样做是为了兼容 shapefile/dbf 等对字段名长度有限制的格式，避免后续 GIS 软件读取时自动截断字段名，导致不同字段互相覆盖或脚本找不到列。

新增或修改字段时，应先判断字段名长度是否超过 10 个字符；如果超过，必须使用稳定、可解释的缩写，并同步更新读取脚本、保存脚本、README 或字段说明文档。不要只在输出阶段临时截断字段名，因为自动截断很容易产生重复列名。

遇到下列含义或特征名冲突时，统一使用以下缩写：

| 原含义 | 新缩写 |
| --- | --- |
| mean | `mn` |
| median / media / med | `md` |
| cv | `cv` |
| q05 / q10 / q90 / q95 | 保留 |
| NDVI | `NDV` |
| GCVI | `GCV` |
| SAVI | `SAV` |
| NDWI | `NDW` |
| GLCM_Contrast | `GLCcon` |
| GLCM_Correlation | `GLCcor` |
| LBP_Variance | `LBPvar` |

例如，原始含义 `NDVI_mean` 写入表格时应缩写为 `NDV_mn`；原始含义 `GLCM_Contrast` 应缩写为 `GLCcon`。如果缩写后仍可能与已有字段重名，应优先调整月份、类别或统计量后缀，而不是改变上表中固定缩写的含义。

修正版指数流程还会输出下列质量元数据，它们用于降权和人工核查，不计入固定的 38 维业务特征：

- `px_total`：完整地块估算像元数。
- `px_cover`：当月实际覆盖的有效像元数。
- `cov_ratio`：地块影像覆盖率。
- `idx_valid`：NDVI、EVI、GCVI、SAVI、NDWI 核心指数平均有效率。
- `tex_n`：纹理有效像元数。
- `tex_valid`：三个纹理特征的有效比例。
- `q_score`：综合质量分，范围 0-1。
- `qa_flag`：质量位标记；`1` 为低覆盖、`2` 为低指数有效率、`4` 为像元过少、`8` 为处理异常、`16` 为整月或整行缺失。多个问题同时存在时数值相加。

CSV 应保留缺失特征为 NaN。只有构建不能包含 NaN 的 NPY 张量或模型输入副本时，才允许按同月份、同特征中位数补值；同时必须保留 `qa_flag`、`q_score` 或独立质量矩阵，不能再次把缺失静默当成真实 0。

## 人工核查与训练回流

以下地块应进入人工核查：

- 最终置信度较低
- 月度标签跳变过多
- 影像质量差或关键月份缺失
- 前期 4-6 月主状态不明确
- 后期 7-10 月主状态不明确
- 规则判定和模型概率明显冲突
- 疑似撂荒、翻耕、收割后裸地等需要结合物候解释的情况

人工核查结果应尽量回流训练集，用于继续优化随机森林、XGBoost 或后续模型。不要把人工核查只当作最终展示字段，它也是改进模型的重要数据来源。

### 黄金样本库与迭代自训练

当前四分类样本存在明显类别不均衡，尤其建筑 `1`、水体 `2` 样本较少。现阶段主流程使用 `03_iter_self_training.py` 进行“阈值分割结果 + 伪标签迭代 + 黄金样本库”的受控自训练，`02_train_rf.py` 保留为旧版单次训练或对照实验脚本，默认不作为主流程。

黄金样本库固定为 `data\sample\Gold_Samples.csv`，用于存放人工核查确认的真实样本。表头必须保持简单，人工只需要填写：

```csv
parcel_id,month,label
```

例如：

```csv
12345,7,1
```

表示地块 `12345` 在 7 月人工确认属于建筑。黄金样本不受阈值分割 `conf`、模型预测概率或伪标签接收阈值限制。脚本会自动按 `parcel_id + month` 从 `data\raw\阈值分割结果.csv` 补齐遥感特征，并赋予高权重。后续如果人工表中已经带有特征列，也应优先保留人工表中的特征值，缺失部分再从阈值分割结果中补齐。

迭代自训练的默认流程为：

1. 从 `conf >= 0.95` 的阈值分割结果启动初始训练集。
2. 依次处理 `0.90 <= conf < 0.95`、`0.85 <= conf < 0.90`、`0.80 <= conf < 0.85` 的候选样本。
3. 只有当 `src_lbl == pred_lbl`、`mdl_conf` 达到模型置信度阈值、`p_margin` 达到第一第二类别概率差阈值时，候选样本才能作为伪标签加入训练池。
4. 每轮训练前必须按 `month + label` 做均衡采样，多数类 `0/3` 下采样，少数类 `1/2` 可重复采样；黄金样本应始终保留。
5. 每轮输出的 `iter*_accepted.csv` 是该轮自动接收的伪标签样本，`iter*_review.csv` 是该轮未接收、可供观察或核查的样本。
6. 最终优先查看 `iter_need_check.csv`，人工核查后把确认结果追加到 `Gold_Samples.csv`，再重新运行 `03_iter_self_training.py`，形成“自动迭代 -> 人工补黄金样本 -> 再迭代”的循环。

关键字段含义：

- `src_lbl`：原始阈值分割标签。
- `src_conf`：原始阈值分割置信度。
- `pred_lbl`：模型预测标签。
- `mdl_conf`：模型对 `pred_lbl` 的概率。
- `snd_lbl` / `snd_prob`：模型第二可能类别及其概率。
- `p_margin`：`mdl_conf - snd_prob`，越大表示第一类别优势越明显。
- `p0_veg`、`p1_bld`、`p2_wat`、`p3_soil`：四类预测概率。
- `lab_src`：训练标签来源，`rule` 为初始高置信规则样本，`pseudo` 为迭代伪标签，`gold` 为人工黄金样本。
- `smp_wgt`：训练权重，黄金样本应高于规则样本和伪标签样本。
- `pse_iter`：样本加入训练池的轮次，`0` 为初始规则样本，`1/2/3` 为迭代轮次，`-1` 为黄金样本。
- `need_chk`：是否建议人工核查。
- `chk_rsn`：核查原因，`conflict` 表示阈值标签和模型预测冲突，`lowmdl` 表示模型不够确定，`unused` 表示未进入训练池，`ok` 表示暂不优先核查。

所有自训练阈值和权重必须集中从 `project_config.py` 读取，并允许通过环境变量临时调整。常用配置包括：

```powershell
$env:NONAGRI_ST_INIT_CONF="0.95"
$env:NONAGRI_ST_ITER_CONFS="0.90,0.85,0.80"
$env:NONAGRI_ST_MODEL_CONF="0.75"
$env:NONAGRI_ST_MODEL_MARGIN="0.20"
$env:NONAGRI_ST_GOLD_WEIGHT="3.0"
```

## 项目文件与运行命令

主要代码位于 `index_calcu_nonAgri` 目录，统一路径配置位于根目录的 `project_config.py`。修改输入、输出、并行进程数、分块大小等路径或参数时，应优先复用 `project_config.py`，不要在多个脚本中重复硬编码路径。

常见流程脚本包括：

1. `index_calcu_nonAgri\fenqutongji_nonAgri.py`：读取 GF-1 原始影像，进行分区统计、指数计算和中间结果输出。
2. `index_calcu_nonAgri\extract_texture_nonAgri.py`：提取纹理相关指标。
3. `index_calcu_nonAgri\build_csv.py`：汇总前面步骤结果，生成时序宽表 CSV、固定 38 维 3D 张量 NPY、质量矩阵 NPY 和字段版本清单。
4. `index_calcu_nonAgri\build_long_csv.py`：汇总前面步骤结果，生成逐地块、逐月份的长表 CSV；月份字段统一为 `month`，缺失特征保留 NaN。
5. `03_iter_self_training.py`：当前主线训练脚本，读取 `data\raw\阈值分割结果.csv` 和 `data\sample\Gold_Samples.csv`，进行迭代自训练、均衡采样、全量预测和人工核查样本输出。
6. `02_train_rf.py`：旧版单次随机森林训练脚本，主要用于对照实验或兼容旧流程；如继续使用，仍应保留月度概率、原始标签和后处理所需字段。

当前推荐的模型迭代流程：

```powershell
python 03_iter_self_training.py
```

运行后结果会自动写入版本目录，目录从 `run_001` 开始递增，例如：

```text
data\out\iter_selftrain\run_001
data\out\iter_selftrain\run_002
data\out\iter_selftrain\run_003
```

每次新增黄金样本后重新运行 `03_iter_self_training.py`，应保留旧版本目录，用于对比人工样本回流前后的模型变化。`data\out\iter_selftrain\latest_run.txt` 会记录最近一次运行的版本目录名。

运行后重点查看当前版本目录中的文件：

- `iter_final_pred.csv`：最终全量预测结果。
- `iter_need_check.csv`：优先人工核查清单。
- `iter_final_train.csv`：最终训练池。
- `iter_final_balanced.csv`：最终实际喂给模型训练的均衡样本。
- `iter_metrics.json`：每轮接收数量、训练分布和均衡分布统计。

人工核查时优先筛选 `iter_need_check.csv` 中 `chk_rsn = conflict`，且 `src_lbl` 或 `pred_lbl` 为 `1/2` 的样本。核查确认后，只把 `parcel_id,month,label` 追加到 `data\sample\Gold_Samples.csv`，再运行 `03_iter_self_training.py`。

请在当前移动固态硬盘中的项目根目录下运行。真实使用中，这块硬盘插到不同电脑后盘符可能变成 `E:`、`F:` 或其他盘符，因此不要把运行命令或代码路径写死为某一个固定盘符。先进入当前实际盘符下的项目目录，例如 `<当前盘符>:\nonAgri_calcu_Index`：

```powershell
python project_config.py
python index_calcu_nonAgri\fenqutongji_nonAgri.py
python index_calcu_nonAgri\extract_texture_nonAgri.py
python index_calcu_nonAgri\build_csv.py
python index_calcu_nonAgri\build_long_csv.py
```

如果需要临时指定地块矢量文件，可以在 PowerShell 中设置环境变量：

```powershell
$env:NONAGRI_PARCEL_SHP="E:\test\shp\huocheng_dk_260605.shp"
```

## 路径与数据约定

- 项目真实部署在可移动固态硬盘上，Windows 分配的盘符会随电脑变化。代码必须按“当前项目所在盘符”自动定位路径，不能假定永远是 `E:` 或 `F:`。
- 项目根目录：默认使用当前 `project_config.py` 所在目录，例如 `<当前盘符>:\nonAgri_calcu_Index`。
- `project_config.py` 会读取自身所在目录，得到当前项目盘符 `project_drive`，再自动拼出同盘符的 `test` 数据目录。
- 主要代码目录：`<项目根目录>\index_calcu_nonAgri`
- 默认输出根目录：`<项目根目录>\out_nonAgri`
- 修正版特征默认输出目录：`<项目根目录>\out_nonAgri\v2_corrected`。旧版 `out_nonAgri` 根目录中的结果保留用于对照，不覆盖、不批量删除。
- 修正版中间过程输出通常放在：`<项目根目录>\out_nonAgri\v2_corrected\process`
- GF-1 原始影像默认从项目当前盘符下的 `<当前盘符>:\test\date\raw` 读取，不会复制到本项目目录。例如项目当前在 `F:\nonAgri_calcu_Index`，就读取 `F:\test\date\raw`；换电脑后如果项目变成 `E:\nonAgri_calcu_Index`，就自动读取 `E:\test\date\raw`。
- 地块 shp 默认使用项目当前盘符下的 `<当前盘符>:\test\shp\huocheng_dk_260605.shp`。需要长期修改路径或文件名时，编辑 `project_config.py` 顶部的 `MANUAL_PARCEL_SHP`；写成 `test\shp\文件名.shp` 这类相对路径可自动适配移动硬盘盘符变化。临时切换时可用 `NONAGRI_PARCEL_SHP` 覆盖。
- 宽表默认输出：`<项目根目录>\out_nonAgri\v2_corrected\Dynamic_TimeSeries_WideTable_Mutation.csv`
- 长表默认输出：`<项目根目录>\out_nonAgri\v2_corrected\Dynamic_TimeSeries_LongTable.csv`
- 张量默认输出：`<项目根目录>\out_nonAgri\v2_corrected\Dynamic_TimeSeries_Tensor.npy`
- 地块-月份质量矩阵默认输出：`<项目根目录>\out_nonAgri\v2_corrected\Dynamic_TimeSeries_Quality.npy`
- 特征版本与字段清单默认输出：`<项目根目录>\out_nonAgri\v2_corrected\feature_manifest.json`

输入数据、输出目录、矢量文件位置等应通过 `project_config.py` 或环境变量控制。除非用户明确要求，不要把本机临时路径直接写死到多个脚本中。若某台电脑的数据没有放在同盘符的 `test` 目录下，应优先临时设置 `NONAGRI_TEST_ROOT`、`NONAGRI_RAW_DIR` 或 `NONAGRI_PARCEL_SHP`，而不是修改多个脚本里的路径。

`build_csv.py` 和 `build_long_csv.py` 优先使用 `feature_wide_csv`、`feature_long_csv`、`feature_tensor_npy`、`feature_quality_npy` 等集中配置。可用 `NONAGRI_FEATURE_DIR` 临时指定修正版特征目录。实际部署时应同步最新版 `project_config.py`，避免不同脚本读到不一致的路径配置。

## 代码修改原则

- 修改前先阅读相关文件，理解现有流程后再动手。
- 改动应尽量小而清楚，只修改完成当前任务所必需的文件。
- 保持现有代码风格，不做无关重构。
- 涉及路径、输入输出、数据格式、并行参数时，要优先使用 `project_config.py` 中已有的配置函数或常量。
- 涉及模型、标签、概率、平滑和最终判定时，要优先保证结果可解释、可追溯、可人工核查。
- 用户专业知识较弱，给出的方案、风险和验证结果要尽量解释清楚。
- 修改代码时，关键逻辑应添加简洁注释，说明“为什么这样做”或“这段逻辑解决什么问题”。
- 不要添加空泛注释，例如“给变量赋值”“调用函数”这类没有帮助的说明。
- 如需新增依赖，应先说明原因，并尽量选择项目已有生态中常见、稳定的库。

## 文件删除规则

严禁批量删除文件或目录。

禁止使用以下命令或等价写法：

```powershell
del /s
rd /s
rmdir /s
Remove-Item -Recurse
rm -rf
```

如果确实需要删除文件，只能一次删除一个明确路径的文件，例如：

```powershell
Remove-Item "C:\path\to\file.txt"
```

如果任务需要批量删除多个文件，必须停止操作并询问用户，让用户手动确认或手动删除。不要自行编写循环、通配符、递归命令来批量删除。

## 测试与验证

修改后应根据改动范围选择合适的验证方式：

- 只改配置或说明文档：检查文件内容是否清晰、路径是否准确。
- 改 Python 代码：优先运行相关脚本或至少运行语法检查。
- 改特征或建模逻辑：检查训练输入列、标签编码、概率输出列和结果字段是否完整。
- 改平滑或判定逻辑：用少量典型序列验证 `raw_seq`、`smooth_seq`、`final_type`、`confidence`、`stab_score` 和 `need_check` 是否符合预期。
- 改完整流程：按顺序运行核心脚本，并检查 `out_nonAgri` 中是否生成预期文件。

可使用的基础检查命令：

```powershell
python -m py_compile project_config.py 03_iter_self_training.py 02_train_rf.py index_calcu_nonAgri\feature_schema.py index_calcu_nonAgri\fenqutongji_nonAgri.py index_calcu_nonAgri\extract_texture_nonAgri.py index_calcu_nonAgri\build_csv.py
python -m py_compile index_calcu_nonAgri\build_long_csv.py
```

如果刚修改过路径配置，建议先运行：

```powershell
python project_config.py
```

确认 `date_raw_dir`、`parcel_shp`、`feature_wide_csv`、`feature_long_csv` 和 `feature_tensor_npy` 都指向预期位置，再运行完整流程。

如果因为缺少外部影像、矢量文件、Python 包、训练数据或运行环境导致无法完整验证，应在回复中明确说明没有验证到哪一步，以及缺少什么条件。

## 输出与沟通要求

- 回复用户时尽量使用中文。
- 不要只说“已修复”，要说明改了哪个文件、为什么这样改、如何验证。
- 当用户给出的要求可能有风险时，应先解释风险，再给出稳妥做法。
- 如果发现 README、路径说明或代码注释存在乱码、过时信息或与代码不一致，应提醒用户；若任务相关，可以一并修正。
- 不要隐藏失败的命令或不确定的结果。遇到报错时，应摘出关键报错信息并说明下一步建议。
