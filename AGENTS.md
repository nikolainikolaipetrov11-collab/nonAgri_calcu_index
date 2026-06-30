# AGENTS.md

本文件用于约束和指导后续参与本仓库工作的 AI 助手或自动化代理。请在修改代码、运行命令、整理文件前先阅读本文件，并优先遵守这里的规则。

## 项目概况

本仓库是“非农化指数计算”项目，主要代码位于 `index_calcu_nonAgri` 目录。

核心流程通常包括：

1. `fenqutongji_nonAgri.py`：读取 GF-1 原始影像并进行分区统计、指数计算和中间结果输出。
2. `extract_texture_nonAgri.py`：从影像或中间结果中提取纹理相关指标。
3. `build_csv.py`：汇总前面步骤的结果，生成最终 CSV / NPY 等输出文件。

统一路径配置位于根目录的 `project_config.py`。修改输入、输出、并行进程数、分块大小等路径或参数时，应优先检查并复用该配置文件，不要在业务脚本中重复硬编码路径。

## 常用运行命令

请在项目根目录 `F:\nonAgri_calcu_Index` 下运行：

```powershell
python project_config.py
python index_calcu_nonAgri\fenqutongji_nonAgri.py
python index_calcu_nonAgri\extract_texture_nonAgri.py
python index_calcu_nonAgri\build_csv.py
```

如果需要临时指定地块矢量文件，可以在 PowerShell 中设置环境变量：

```powershell
$env:NONAGRI_PARCEL_SHP="F:\你的路径\parcel.shp"
```

## 路径与数据约定

- 项目根目录：`F:\nonAgri_calcu_Index`
- 主要代码目录：`F:\nonAgri_calcu_Index\index_calcu_nonAgri`
- 默认输出目录：`F:\nonAgri_calcu_Index\out_nonAgri`
- 中间过程输出通常放在：`F:\nonAgri_calcu_Index\out_nonAgri\process`
- GF-1 原始影像默认从外部数据目录读取，不应复制进本仓库。

输入数据、输出目录、矢量文件位置等应通过 `project_config.py` 或环境变量控制。除非用户明确要求，不要把本机临时路径直接写死到多个脚本中。

## 代码修改原则

- 修改前先阅读相关文件，理解现有流程后再动手。
- 改动应尽量小而清楚，只修改完成当前任务所必需的文件。
- 保持现有代码风格，不做无关重构。
- 涉及路径、输入输出、数据格式、并行参数时，要优先使用 `project_config.py` 中已有的配置函数或常量。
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
- 改完整流程：按顺序运行三个核心脚本，并检查 `out_nonAgri` 中是否生成预期文件。

可使用的基础检查命令：

```powershell
python -m py_compile project_config.py index_calcu_nonAgri\fenqutongji_nonAgri.py index_calcu_nonAgri\extract_texture_nonAgri.py index_calcu_nonAgri\build_csv.py
```

如果因为缺少外部影像、矢量文件、Python 包或运行环境导致无法完整验证，应在回复中明确说明没有验证到哪一步，以及缺少什么条件。

## 输出与沟通要求

- 回复用户时尽量使用中文。
- 不要只说“已修复”，要说明改了哪个文件、为什么这样改、如何验证。
- 当用户给出的要求可能有风险时，应先解释风险，再给出稳妥做法。
- 如果发现 README、路径说明或代码注释存在乱码、过时信息或与代码不一致，应提醒用户；若任务相关，可以一并修正。
- 不要隐藏失败的命令或不确定的结果。遇到报错时，应摘出关键报错信息并说明下一步建议。

