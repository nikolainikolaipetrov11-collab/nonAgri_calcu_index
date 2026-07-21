# EarthDial 官方运行源码

EarthDial 的 Hugging Face 权重目录不包含完整的 `InternVLChatModel` 运行代码。本项目把
官方源码作为本地运行依赖放在下列目录，但不把第三方嵌套 Git 仓库提交到主项目：

```text
VLM\vendor\EarthDial
```

在可联网电脑的项目根目录执行：

```powershell
git clone --depth 1 https://github.com/hiyamdebary/EarthDial.git VLM\vendor\EarthDial
```

当前已验证的官方源码提交为：

```text
92c1260703ae8b3ddcac17fce6e8234de717308b
```

工作站离线运行时必须同时携带该源码目录和 `VLM\models` 下的模型权重。推理加载器会
直接把 `VLM\vendor\EarthDial\src` 加入 Python 路径，不需要安装官方项目中仅供训练、
网页演示使用的 DeepSpeed、Flash-Attention 或 Gradio 依赖。
