# 非农化指数计算项目

本项目是从非粮化项目中剥离出来的非农化指数计算流程。路径已经集中到根目录的 `project_config.py`，三个脚本会统一读取这个配置。

## 默认路径

- 项目根目录：`F:\nonAgri_calcu_Index`
- GF-1 原始影像读取目录：`F:\test\date\raw`
- 中间镶嵌 tif 输出目录：`F:\nonAgri_calcu_Index\out_nonAgri\process`
- 最终 CSV / NPY 输出目录：`F:\nonAgri_calcu_Index\out_nonAgri`
- 地块矢量 shp：默认尝试查找 `F:\test\date\parcel.shp`

GF-1 原始影像只从 `F:\test\date\raw` 读取，不会复制到本项目目录。

## 输入数据组织

`raw` 目录下需要按月份建子目录，子目录名会进入输出文件名。例如：

```text
F:\test\date\raw
  out_1
    xxx.dat
  out_2
    xxx.dat
```

如果你的地块 shp 不在默认位置，请在 PowerShell 里先设置环境变量，再运行脚本：

```powershell
$env:NONAGRI_PARCEL_SHP="F:\你的路径\parcel.shp"
```

## 运行顺序

在项目根目录 `F:\nonAgri_calcu_Index` 下依次运行：

```powershell
python index_calcu_nonAgri\fenqutongji_nonAgri.py
python index_calcu_nonAgri\extract_texture_nonAgri.py
python index_calcu_nonAgri\build_csv.py
```

也可以先查看当前路径配置：

```powershell
python project_config.py
```

## 可选环境变量

- `NONAGRI_DATE_ROOT`：原始项目数据根目录，默认 `F:\test\date`
- `NONAGRI_RAW_DIR`：GF-1 原始影像目录，默认 `F:\test\date\raw`
- `NONAGRI_PROCESS_DIR`：中间镶嵌 tif 输出目录
- `NONAGRI_OUT_DIR`：最终 CSV / NPY 输出目录
- `NONAGRI_PARCEL_SHP`：地块矢量 shp 文件路径
- `NONAGRI_MAX_WORKERS`：并行进程数
- `NONAGRI_CHUNK_SIZE`：单景指数计算窗口大小
- `NONAGRI_MOSAIC_CHUNK_SIZE`：镶嵌窗口大小
