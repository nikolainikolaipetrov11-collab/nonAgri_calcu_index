"""EarthDial-4B本地推理适配器。

模型和权重不随项目代码分发。本文件按EarthDial官方InternVL推理方式加载本地
checkpoint，并只返回严格的月度四分类标签。生成式模型没有天然校准概率，因而
这里不会把模型口头声称的“置信度”写成概率。
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import inspect
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image


SYSTEM_PROMPT = (
    "You are a remote-sensing land-cover classifier. Follow the four project labels exactly: "
    "0=vegetation, 1=building or built-up surface, 2=water, 3=bare soil. "
    "Classify the marked parcel, not the whole surrounding image."
)


@contextmanager
def _quantized_dispatch_compat(enabled: bool):
    """兼容Transformers 4.37与较新Accelerate对4位模型移动规则的差异。

    新版Accelerate在单GPU映射时可能再次调用 ``model.to()``，而Transformers
    4.37会拒绝移动bitsandbytes量化模型。这里使用Accelerate公开的
    ``force_hooks`` 参数，让模型保持在权重加载时已经分配好的设备上。
    """
    if not enabled:
        yield
        return

    from transformers import modeling_utils

    original_dispatch = modeling_utils.dispatch_model
    if "force_hooks" not in inspect.signature(original_dispatch).parameters:
        yield
        return

    @wraps(original_dispatch)
    def dispatch_with_quantized_hooks(model, *args, **kwargs):
        is_quantized = (
            getattr(model, "is_quantized", False)
            or getattr(model, "is_loaded_in_4bit", False)
            or getattr(model, "is_loaded_in_8bit", False)
        )
        if is_quantized:
            kwargs["force_hooks"] = True
        return original_dispatch(model, *args, **kwargs)

    modeling_utils.dispatch_model = dispatch_with_quantized_hooks
    try:
        yield
    finally:
        # 只恢复本上下文安装的包装器，避免覆盖同进程中其他代码的显式修改。
        if modeling_utils.dispatch_model is dispatch_with_quantized_hooks:
            modeling_utils.dispatch_model = original_dispatch


def build_prompt(target_month: int, sar_complete: bool) -> str:
    sar_note = (
        "Image-3 contains the original 0-255 HH gray proxy without monthly stretching."
        if sar_complete
        else "Image-3 contains missing-HH placeholders; do not infer radar evidence from it."
    )
    return (
        # EarthDial会按num_patches_list依次替换每个<image>。三幅时序面板必须提供
        # 三个占位符，否则文本视觉令牌数量会少于实际6个视觉块。
        "Image-1: <image>\nChronological RGB panels for April through October.\n"
        "Image-2: <image>\nChronological NIR-R-G false-color panels for the same parcel.\n"
        "Image-3: <image>\nChronological HH panels for the same parcel.\n"
        f"The red frame marks the target month M{int(target_month)}. "
        "The yellow polygon boundary marks the target parcel; nearby pixels are context only. "
        f"{sar_note} "
        "Classify only the target parcel in the target month. "
        "Return exactly one JSON object and no explanation: {\"label\": 0} where label is 0, 1, 2, or 3."
    )


def _split_sheet(image: Image.Image, tile_size: int) -> list[Image.Image]:
    """把896×448时序面板拆成两个448方块，避免模型缩小全部七个月。"""
    image = image.convert("RGB")
    expected = (tile_size * 2, tile_size)
    if image.size != expected:
        image = image.resize(expected, Image.Resampling.BICUBIC)
    return [
        image.crop((0, 0, tile_size, tile_size)),
        image.crop((tile_size, 0, tile_size * 2, tile_size)),
    ]


class EarthDialBackend:
    """一次加载EarthDial，在同一进程中顺序处理候选样本。"""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "auto",
        load_4bit: bool = False,
        load_8bit: bool = False,
        image_size: int = 448,
        max_input_tiles: int = 6,
    ) -> None:
        vendor_src = Path(__file__).resolve().parent / "vendor" / "EarthDial" / "src"
        if not vendor_src.is_dir():
            raise RuntimeError(
                "缺少EarthDial官方模型源码：VLM/vendor/EarthDial/src。请按 "
                "VLM/README.md 的离线部署步骤准备源码目录。"
            )
        if str(vendor_src) not in sys.path:
            sys.path.insert(0, str(vendor_src))
        try:
            import torch
            from earthdial.model.internvl_chat import InternVLChatModel
            from transformers import AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError(
                "缺少EarthDial推理依赖。请按 VLM/README.md 创建独立环境并安装 "
                "requirements-vlm.txt。"
            ) from exc

        if device not in {"auto", "cuda", "cpu"}:
            raise ValueError("device 必须为 auto/cuda/cpu。")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("指定了CUDA，但PyTorch没有检测到可用GPU。")
        if load_4bit and load_8bit:
            raise ValueError("4位和8位加载只能选择一种。")
        self.torch = torch
        # auto在没有CUDA时明确退回CPU/float32，避免部分CPU不支持bfloat16算子。
        effective_device = "cpu" if device == "auto" and not torch.cuda.is_available() else device
        if (load_4bit or load_8bit) and effective_device == "cpu":
            raise ValueError("bitsandbytes量化加载不能与CPU模式一起使用。")
        self.image_size = int(image_size)
        self.max_input_tiles = int(max_input_tiles)
        if self.max_input_tiles < 1:
            raise ValueError("max_input_tiles 必须大于0。")
        model_value = str(model_path)
        model_candidate = Path(model_value).expanduser()
        local_model = model_candidate.is_dir()
        # 项目部署到无外网工作站时，本地目录必须完全离线加载。若用户明确给了
        # Windows路径但目录不存在，应立即报错，不能把它误当成Hub模型ID联网等待。
        windows_path_hint = model_candidate.is_absolute() or "\\" in model_value
        if windows_path_hint and not local_model:
            raise FileNotFoundError(f"本地EarthDial模型目录不存在：{model_candidate}")
        model_ref = str(model_candidate.resolve()) if local_model else model_value
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_ref,
            trust_remote_code=True,
            use_fast=False,
            local_files_only=local_model,
        )
        # RTX 3070 仅有8GB显存，4位NF4用float16计算可显著降低显存占用，
        # 同时比在消费级Windows显卡上强制bfloat16具有更好的兼容性。
        dtype = (
            torch.float32
            if effective_device == "cpu"
            else torch.float16
            if (load_4bit or load_8bit)
            else torch.bfloat16
        )
        kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "torch_dtype": dtype,
            "local_files_only": local_model,
        }
        if effective_device == "auto" or load_4bit or load_8bit:
            kwargs["device_map"] = "auto"
        if load_4bit:
            # NF4面向近似正态分布的模型权重；双重量化进一步节省少量显存。
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        elif load_8bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        # EarthDial权重仓库不包含完整InternVL结构代码，必须用官方源码中的类加载。
        # 量化兼容上下文只包围模型加载，不会永久修改Transformers全局行为。
        with _quantized_dispatch_compat(load_4bit or load_8bit):
            self.model = InternVLChatModel.from_pretrained(model_ref, **kwargs).eval()
        if effective_device == "cuda" and not (load_4bit or load_8bit):
            self.model = self.model.cuda()
        elif effective_device == "cpu":
            self.model = self.model.cpu()
        model_image_size = int(getattr(self.model.config, "force_image_size", self.image_size))
        if model_image_size > 0:
            self.image_size = model_image_size
        self.dtype = dtype
        self.quant_mode = "4bit_nf4" if load_4bit else "8bit" if load_8bit else "none"

    def _pixel_values(self, paths: list[Path]) -> tuple[Any, list[int]]:
        torch = self.torch
        tensors = []
        patch_counts = []
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        for path in paths:
            with Image.open(path) as image:
                tiles = _split_sheet(image, self.image_size)
            patch_counts.append(len(tiles))
            for tile in tiles:
                values = np.asarray(tile, dtype=np.float32) / 255.0
                tensor = torch.from_numpy(values).permute(2, 0, 1)
                tensors.append((tensor - mean) / std)
        pixel_values = torch.stack(tensors)
        if sum(patch_counts) > self.max_input_tiles:
            raise ValueError(
                f"当前输入需要 {sum(patch_counts)} 个视觉块，超过上限 {self.max_input_tiles}。"
            )
        try:
            model_device = self.model.device
        except AttributeError:
            model_device = next(self.model.parameters()).device
        return pixel_values.to(model_device, dtype=self.dtype), patch_counts

    def predict(self, image_paths: list[Path], target_month: int, sar_complete: bool) -> str:
        if len(image_paths) != 3:
            raise ValueError("EarthDial每条记录必须提供RGB、假彩色和HH三幅时序面板。")
        missing = [str(path) for path in image_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"VLM输入图不存在：{missing}")
        pixel_values, patch_counts = self._pixel_values(image_paths)
        generation_config = {
            "num_beams": 1,
            "max_new_tokens": 24,
            "do_sample": False,
            "temperature": 0.0,
            "repetition_penalty": 1.0,
        }
        old_system = getattr(self.model, "system_message", None)
        if hasattr(self.model, "system_message"):
            self.model.system_message = SYSTEM_PROMPT
        try:
            with self.torch.inference_mode():
                response = self.model.chat(
                    tokenizer=self.tokenizer,
                    pixel_values=pixel_values,
                    num_patches_list=patch_counts,
                    question=build_prompt(target_month, sar_complete),
                    history=None,
                    return_history=False,
                    generation_config=generation_config,
                )
        finally:
            if hasattr(self.model, "system_message"):
                self.model.system_message = old_system
        if isinstance(response, tuple):
            response = response[0]
        return str(response).strip()
