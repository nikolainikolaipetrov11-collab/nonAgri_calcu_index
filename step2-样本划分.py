import pandas as pd
import time
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project_config import CONFIG  # noqa: E402

def split_machine_learning_datasets(csv_input_path, train_output_path, val_output_path, conf_threshold=0.8):
    """
    针对【长表格式】的全量数据拆分：
    根据单期置信度 (conf) 将独立的时空切片拆分出：
    1. 训练集 (高置信度，供模型学习纯净的单月物理特征)
    2. 测试集/验证集 (低置信度，供人工复核或困难样本挖掘)
    """
    print(f"[读取] 正在加载全量长表特征台账: {csv_input_path} ...")
    start_time = time.time()

    # 1. 前置安全检查
    if not os.path.exists(csv_input_path):
        print(f"[错误] 找不到文件: {csv_input_path}")
        return

    df = pd.read_csv(csv_input_path, encoding='utf-8-sig')

    # 长表必须同时有 parcel_id、month、label、conf。
    # 其中 month 告诉模型这一行属于 4-10 月的哪一个月，不能再直接使用宽表字段 label_M4。
    required_columns = ['parcel_id', 'month', 'label', 'conf']
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        print(f"[错误] 数据集中缺失必要列 {missing_columns}，请先运行 step1-宽表转长表.py。")
        return

    df['conf'] = pd.to_numeric(df['conf'], errors='coerce')
    df['label'] = pd.to_numeric(df['label'], errors='coerce')
    df['month'] = pd.to_numeric(df['month'], errors='coerce')

    missing_conf_count = int(df['conf'].isna().sum())
    if missing_conf_count:
        print(f"[提示] 已跳过 {missing_conf_count} 条 conf 缺失记录；没有置信度就无法按阈值划分。")
        df = df.dropna(subset=['conf']).copy()

    total_count = len(df)
    if total_count == 0:
        print("[警告] 数据集为空！")
        return

    # =====================================================================
    # 🚀 核心一：切分并导出【训练集】(>= 阈值)
    # 排序：conf 从大到小 (1.0 排最前面)
    # =====================================================================
    df_train = df[df['conf'] >= conf_threshold].copy()
    # 高置信训练集必须有可学习的标签；测试集可以保留低置信标签，方便后续人工复核对比。
    missing_train_label_count = int(df_train['label'].isna().sum())
    if missing_train_label_count:
        print(f"[提示] 训练集中跳过 {missing_train_label_count} 条 label 缺失记录。")
        df_train = df_train.dropna(subset=['label']).copy()
    df_train = df_train.sort_values(by='conf', ascending=False)
    Path(train_output_path).parent.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(train_output_path, index=False, encoding='utf-8-sig')
    train_count = len(df_train)

    # =====================================================================
    # 🚀 核心二：切分并导出【测试集/困难样本】(< 阈值)
    # 排序：conf 从小到大 (最拿不准的排最前面，优先复核)
    # =====================================================================
    df_val = df[df['conf'] < conf_threshold].copy()
    df_val = df_val.sort_values(by='conf', ascending=True)
    Path(val_output_path).parent.mkdir(parents=True, exist_ok=True)
    df_val.to_csv(val_output_path, index=False, encoding='utf-8-sig')
    val_count = len(df_val)

    end_time = time.time()

    # =====================================================================
    # 📊 打印全局数据集健康诊断面板 (重构四分类版)
    # =====================================================================
    label_mapping = {
        0: '0 - 主要成分植被 (安全本底)',
        1: '1 - 主要成分不透水 (疑似硬化)',
        2: '2 - 主要成分水 (疑似坑塘/水淹)',
        3: '3 - 主要成分土壤 (疑似推土/休耕)'
    }

    print(f"\n[完成] 数据集双向拆分完成！总耗时: {end_time - start_time:.2f} 秒")
    print("=================================================================")
    # 核心修改 2：文案中的单位从“块”修改为“条记录 (切片)”
    print(f"[统计] 原始全量总记录数 : {total_count} 条")
    print(f"  训练集 (>= {conf_threshold}) : {train_count} 条 (占比 {train_count / total_count:.1%})")
    print(f"  测试集 (<  {conf_threshold}) : {val_count} 条 (占比 {val_count / total_count:.1%})")
    print("=================================================================")

    # 核心修改 3：因为长表自带 label，重新激活训练集/测试集的类别分布盘点
    if train_count > 0:
        print("\n[训练集类别分布] 纯净样本类别分布，注意类别是否极度不平衡。")
        stats_train = df_train['label'].map(label_mapping).value_counts()
        for name, count in stats_train.items():
            print(f"   - {name.ljust(30)} : {count} 条 ({count / train_count:.1%})")

    if val_count > 0:
        print("\n[测试集类别分布] 低置信样本类别分布，优先用于人工复核或困难样本分析。")
        stats_val = df_val['label'].map(label_mapping).value_counts()
        for name, count in stats_val.items():
            print(f"   - {name.ljust(30)} : {count} 条 ({count / val_count:.1%})")
    print("=================================================================")


# ==========================================
# 启动控制台
# ==========================================
if __name__ == "__main__":
    CONFIG.ensure_runtime_dirs()

    # 输入：指向 step1 从 Export_Output.csv 转换出来的【长表】特征台账。
    INPUT_CSV = CONFIG.raw_export_long_csv

    # 输出 1：训练集-确定非农
    TRAIN_CSV = CONFIG.train_long_csv

    # 输出 2：测试集-疑似非农
    VAL_CSV = CONFIG.test_long_csv

    # 执行拆分任务 (严格分水岭: 0.8)
    split_machine_learning_datasets(INPUT_CSV, TRAIN_CSV, VAL_CSV, conf_threshold=0.8)
