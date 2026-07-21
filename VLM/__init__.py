"""非农项目的视觉语言模型辅助判读模块。

本模块只交换月度预测结果，不改变现有47维遥感特征口径，也不会自动写入
Gold_Samples.csv。正式用法见同目录 README.md。
"""

from .schema import LABEL_NAMES, PREDICTION_FIELDS, parse_label_response

__all__ = ["LABEL_NAMES", "PREDICTION_FIELDS", "parse_label_response"]
