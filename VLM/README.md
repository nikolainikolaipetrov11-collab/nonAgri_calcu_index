# VLM 遥感辅助判读模块

本目录把 EarthDial-4B-MS 作为“第二判读器”接入现有项目。它读取 GF-1 和 HH
像素时序，只输出月度四分类辅助标签；当前随机森林、47维特征、时序平滑和正式
非农判定保持不变。

## 1. 安全边界

- 固定标签仍为：`0=植被、1=建筑、2=水体、3=土壤`。
- 不把VLM中间向量加入47维张量。
- 不修改 `iter_final_pred.csv`、`iter_need_check.csv`。
- 不自动写入 `Gold_Samples.csv`。VLM预测不是人工真值。
- 生成式模型没有天然校准的四类概率。首版只保存硬标签，`vlm_p0`—`vlm_p3`
  保持 NaN，禁止使用模型自己说出的“置信度百分比”。
- HH只显示当前0—255灰度代理，不转换成dB、Sigma0或含水率；所有月份禁止单独拉伸。

## 2. 文件与流程

```text
iter_al_query.csv
        ↓
export_pixels.py    从SRC_ID回到原始GF-1场景读取B/G/R/NIR，并读取HH
        ↓
input_manifest.csv + RGB/假彩色/HH七个月面板
        ↓
run_inference.py   EarthDial严格输出 {"label": 0/1/2/3}
        ↓
vlm_predictions.csv
        ↓
build_shadow.py    与随机森林比较，只生成影子核查表
        ↓
vlm_shadow.csv
```

运行结果默认保存在：

```text
VLM\runs\run_001
VLM\runs\run_002
...
```

每次像素导出新建一个版本，不覆盖旧结果。大模型权重默认放在 `VLM\models`，
`runs` 和 `models` 都被 Git 忽略。

## 3. 为什么不能直接使用现有10波段镶嵌

现有质量镶嵌保存指数、NIR、`SRC_ID` 和质量信息，没有保存B/G/R。导出脚本不会
从NDVI等指数反算RGB，而是读取 `SRC_ID`，找到该像元原先选中的GF-1场景，再从
原始场景读取真实B/G/R/NIR。这保证VLM看到的光学像素与指数流程使用同一景来源。

项目移动到新盘符后，旧 `run_manifest.json` 可能仍记录旧盘符。VLM模块不采用其中
的绝对输出路径，而按当前项目目录重新定位版本、SHP和月份目录。原始GF-1如果没有
放在当前盘符的 `test\date\raw`，请临时设置：

```powershell
$env:NONAGRI_RAW_DIR="<实际目录>\date\raw"
```

## 4. 第一步：只读诊断

在现有 `nonAgri` 环境执行：

```powershell
conda activate nonAgri
python VLM\check_setup.py --feature-run index_v2
```

诊断必须看到4—10月每个月：

- 一幅版本质量镶嵌；
- 至少一景GF-1 `.dat` 原始影像；
- 恰好一幅HH TIFF。

缺少任何光学月份时，该候选不能进入VLM推理；HH缺失允许做纯光学影子判读，
但 `sar_ok=0`，提示词会明确告诉模型不要利用缺失的雷达面板。

## 5. 第二步：先导出2条检查图像

```powershell
python VLM\export_pixels.py --feature-run index_v2 --limit 2
```

检查最新 `VLM\runs\run_###\inputs` 中的三种面板：

- `rgb_seq.png`：4—10月真彩色；
- `fcc_seq.png`：4—10月 NIR-R-G 假彩色；
- `hh_seq.png`：4—10月原始0—255 HH灰度。

红框是本条候选需要预测的月份；黄色线是目标地块边界，边界外仍保留邻域上下文。
确认月份、地块和配准正确后，再执行完整20条：

```powershell
python VLM\export_pixels.py --feature-run index_v2
```

显示参数集中在 `project_config.py` 的 `vlm` 配置段，可用环境变量临时覆盖，例如：

```powershell
$env:NONAGRI_VLM_CONTEXT_RATIO="0.25"
$env:NONAGRI_VLM_VIS_HIGH="0.40"
$env:NONAGRI_VLM_NIR_HIGH="0.60"
```

不要为了让某个月“更好看”而单独调整拉伸范围。

## 6. 第三步：准备独立EarthDial环境

模型依赖版本与主项目不同，建议与 `nonAgri` 环境隔离。RTX 3070 的8GB显存装不下
约8.29GB的原始权重以及推理中间量，因此本工作站优先使用4位NF4量化：

```powershell
conda create -n nonAgri_vlm python=3.10 -y
conda activate nonAgri_vlm
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r VLM\requirements-vlm.txt
```

安装后先确认CUDA和4位量化库可见：

```powershell
python -c "import torch, bitsandbytes as bnb; print('torch=', torch.__version__); print('bnb=', bnb.__version__); print('cuda=', torch.cuda.is_available()); print('gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
```

EarthDial权重仓库不包含完整的InternVL模型结构代码。还需要在联网电脑把官方源码下载到
项目内部；工作站离线推理时会从该目录直接导入，不安装训练组件：

```powershell
git clone --depth 1 https://github.com/hiyamdebary/EarthDial.git VLM\vendor\EarthDial
```

当前验证的源码提交和目录说明见 `VLM\vendor\README.md`。

从官方页面下载 `EarthDial_4B_MS` 到：

```text
VLM\models\EarthDial_4B_MS
```

官方模型：<https://huggingface.co/akshaydudhane/EarthDial_4B_MS>

可在项目根目录执行下面的命令下载，使用相对路径以兼容移动硬盘盘符变化：

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('akshaydudhane/EarthDial_4B_MS', local_dir=r'VLM\models\EarthDial_4B_MS', max_workers=1)"
```

如果日志在连接 `huggingface.co:443` 时出现 `WinError 10060`，说明网络尚未连到模型站点，
不是项目代码或显卡故障。可在启动Python之前临时指定可访问的镜像，并降低并发数以适应
不稳定连接：

```powershell
conda activate nonAgri_vlm
$env:HF_ENDPOINT="https://hf-mirror.com"
$env:HF_HUB_DOWNLOAD_TIMEOUT="300"
python -c "from huggingface_hub import snapshot_download; snapshot_download('akshaydudhane/EarthDial_4B_MS', local_dir=r'VLM\models\EarthDial_4B_MS', max_workers=1)"
```

`HF_ENDPOINT` 只影响当前PowerShell窗口。镜像属于第三方服务；如果工作站已有可访问
Hugging Face 的网络代理，应优先使用官方站点。下载中断时不要删除模型目录内的
`.cache\huggingface`，原命令重跑会利用元数据和已完成文件继续下载，而不是全部重来。
若大权重出现 `IncompleteRead` 或 `ChunkedEncodingError`，仍保留缓存并重跑同一条单并发
命令；每次会从已有 `.incomplete` 文件继续，而不是手工删除后重下。

### 完全无外网工作站

模型下载不需要GPU。可在一台能联网的Windows电脑上，把移动硬盘项目中的模型直接
下载到 `VLM\models\EarthDial_4B_MS`，再把硬盘接回工作站。工作站运行前设置：

```powershell
conda activate nonAgri_vlm
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
```

推理脚本检测到 `--model-path` 指向真实本地目录后，也会自动传入
`local_files_only=True`，不会向Hugging Face检查更新。移动硬盘更换盘符不受影响，
命令继续使用项目根目录下的相对路径即可。

模型之外，工作站还需要事先安装 `nonAgri_vlm` 环境。先在工作站执行下面的只读检查：

```powershell
conda activate nonAgri_vlm
python -c "import torch, transformers, bitsandbytes, google.protobuf, peft; print(torch.__version__); print(transformers.__version__); print(bitsandbytes.__version__); print(google.protobuf.__version__); print(peft.__version__); print(torch.cuda.is_available())"
```

如果环境不存在或依赖导入失败，需要在联网Windows电脑上另行制作离线环境包；不要在
工作站反复运行 `pip install` 等待网络超时。

项目已经在 `VLM\offline_wheels` 准备了 `protobuf` 和 `peft` 的Windows离线包。若工作站
日志提示缺少这两个模块，可在当前VLM环境中执行：

```powershell
python -m pip install --no-index --no-deps --find-links VLM\offline_wheels protobuf==4.25.3 peft==0.7.1
```

该命令只从移动硬盘读取安装包，不访问外网。若工作站已有独立的 `nonAgri_vlm`，应先
激活它；如果仍沿用现有 `nonAgri` 做首次冒烟测试，则安装和推理必须在同一个环境进行。

当前 `run_001` 已经只有2条检查样例，直接用4位模式运行：

```powershell
python VLM\run_inference.py `
  --run-dir VLM\runs\run_001 `
  --model-path VLM\models\EarthDial_4B_MS `
  --device auto `
  --load-4bit
```

确认 `vlm_predictions.csv` 两条都为 `vlm_ok=1` 后，回到 `nonAgri` 环境生成影子对照。
以后导出完整20条会产生新的 `run_###`，推理脚本默认读取最新运行目录：

```powershell
python VLM\run_inference.py `
  --model-path VLM\models\EarthDial_4B_MS `
  --device auto `
  --load-4bit
```

若推理中断或已有 `vlm_ok=0` 失败行，原命令追加 `--resume` 即可续跑；脚本只跳过
`vlm_ok=1` 的成功行，会自动重试失败记录。`--load-8bit` 仍保留作显存更大的设备对照，
但不能和 `--load-4bit` 同时使用。无量化BF16模式不适合当前8GB显卡。

加载日志中的 `FlashAttention is not installed` 和 `use_flash_attn is set to False` 是性能
提示，Windows会自动退回普通注意力实现，不属于失败。加载器还处理了 Transformers
4.37 与较新 Accelerate 在单GPU量化模型上重复调用 `.to()` 的兼容差异；不需要为了该
错误重新下载权重或改装Flash-Attention。

脚本默认温度为0，并严格解析 `{"label": N}`。回答无法解析、标签超出0—3、输入图
缺失或推理异常时，写 `vlm_ok=0` 和 `err_msg`，不会猜测模型意图。

## 7. 第四步：生成影子对照

```powershell
conda activate nonAgri
python VLM\build_shadow.py
```

重点查看：

- `vlm_agr=1`：VLM与随机森林一致；
- `vlm_agr=0`：两者冲突，影子表中追加 `vlm_dis`；
- `vlm_ok=0`：VLM无有效结果，原因在预测表 `err_msg`；
- `need_chk=1`：原本需要核查，或者出现VLM冲突。

该文件只是核查建议，不会回写正式预测。人工确认后，仍只把
`parcel_id,month,label` 三列追加到 `data\sample\Gold_Samples.csv`。

## 8. 首轮评价标准

当前黄金样本为空，因此20条只能验证工程是否跑通，不能证明模型精度。至少建立按
月份、类别均衡的人工验证集后，再比较：

- 宏平均F1；
- 建筑和水体召回率；
- 建筑—土壤混淆；
- VLM冲突是否真正提高人工核查命中率。

在这些指标得到证据前，不进行概率融合，也不让VLM自动接受伪标签。
