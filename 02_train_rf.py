"""训练逐月地表覆盖随机森林模型，并预测低置信度测试集标签。

输入：
    data/sample/Train_LongFormat_HighConf.csv
    data/sample/Test_LongFormat_LowConf.csv

输出：
    data/out/Test_LongFormat_LowConf_pred.csv

说明：
    每一行代表“一个地块 + 一个月份”。模型只学习该月份的 0/1/2/3 标签，
    训练阶段默认只使用 4-9 月样本，不使用 10 月样本。
    不直接预测 4-10 月完整标签串。输出保留测试集原字段，并追加预测标签、
    置信度和四类概率，方便后续平滑、人工核查和训练回流。
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project_config import CONFIG  # noqa: E402
from index_calcu_nonAgri.feature_schema import QUALITY_NON_FEATURE_FIELDS  # noqa: E402


LABEL_COL = "label"
MONTH_COL = "month"
ID_COL = "parcel_id"
ORIGINAL_CONF_COL = "conf"
LABEL_VALUES = [0, 1, 2, 3]
LABEL_NAMES = {
    0: "vegetation",
    1: "building",
    2: "water",
    3: "soil",
}
# 训练只使用 4-9 月。10 月通常接近收割、裸地或物候末期，容易把模型对生长季中期的判断带偏。
TRAIN_MONTHS = [4, 5, 6, 7, 8, 9]
NON_FEATURE_COLUMNS = {
    "FID",
    "OBJECTID",
    ID_COL,
    LABEL_COL,
    ORIGINAL_CONF_COL,
    "raw_seq",
    "smooth_seq",
    "final_type",
    "confidence",
    "need_check",
    "stability_score",
    *QUALITY_NON_FEATURE_FIELDS,
}
EPS = 1e-12


def read_long_csv(path: Path) -> pd.DataFrame:
    """统一读取 CSV，utf-8-sig 可以兼容 Excel 打开的带 BOM 文件。"""
    return pd.read_csv(path, encoding="utf-8-sig")


def validate_required_columns(df: pd.DataFrame, name: str, require_label: bool) -> None:
    required = [ID_COL, MONTH_COL]
    if require_label:
        required.append(LABEL_COL)

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} 缺少必要字段：{missing}")


def get_feature_columns(train_df: pd.DataFrame, test_df: pd.DataFrame) -> list[str]:
    """选择训练特征列。

    这里有意排除 parcel_id、label、conf：
    - parcel_id/FID/OBJECTID 只是编号，不是遥感特征；
    - label/conf 是原有标注和置信度，放进模型会造成答案泄漏；
    - month 会保留为特征，因为 4-9 月作物物候差异明显，同样的 NDVI 在不同月份含义可能不同；
    其余训练集和测试集共有的数值列，会作为光学指数/纹理特征进入模型。
    """
    common_cols = [col for col in train_df.columns if col in test_df.columns]
    features: list[str] = []
    for col in common_cols:
        if col in NON_FEATURE_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(train_df[col]) and pd.api.types.is_numeric_dtype(test_df[col]):
            features.append(col)

    if not features:
        raise ValueError("没有找到可用于训练的数值特征列，请检查 CSV 表头。")
    return features


def clean_training_rows(train_df: pd.DataFrame) -> pd.DataFrame:
    """只保留标签明确且属于 0/1/2/3 的训练样本。"""
    before = len(train_df)
    cleaned = train_df.dropna(subset=[LABEL_COL]).copy()
    cleaned[LABEL_COL] = cleaned[LABEL_COL].astype(int)
    cleaned = cleaned[cleaned[LABEL_COL].isin(LABEL_VALUES)].copy()
    dropped = before - len(cleaned)
    if dropped:
        print(f"[提示] 已跳过 {dropped} 行缺失或非法标签训练样本。")
    return cleaned


def filter_training_months(train_df: pd.DataFrame) -> pd.DataFrame:
    """只保留指定月份的训练样本，避免 10 月样本参与模型训练。"""
    before = len(train_df)
    # 先转成数值再判断月份，避免 Excel/CSV 把 month 读成文本时误删 4-9 月样本。
    month_numeric = pd.to_numeric(train_df[MONTH_COL], errors="coerce")
    filtered = train_df[month_numeric.isin(TRAIN_MONTHS)].copy()
    filtered[MONTH_COL] = month_numeric.loc[filtered.index].astype(int)
    dropped = before - len(filtered)
    if dropped:
        print(f"[提示] 已跳过 {dropped} 行非 4-9 月训练样本。")
    if filtered.empty:
        raise ValueError("按 4-9 月过滤后训练集为空，请检查训练 CSV 的 month 字段。")
    return filtered


def get_stratify_labels(y: pd.Series) -> pd.Series | None:
    """样本足够时按类别分层抽验证集；极少数类别不足 2 条时退回普通随机切分。"""
    label_counts = y.value_counts()
    if len(label_counts) < 2:
        raise ValueError("训练集只包含 1 个类别，随机森林无法学习四分类边界，请检查 label/conf 阈值。")
    if label_counts.min() < 2:
        print("[提示] 至少有一个类别样本少于 2 条，holdout 验证改用普通随机切分。")
        return None
    return y


def entropy(proba: np.ndarray) -> np.ndarray:
    """计算概率分布熵；值越高，说明模型越犹豫。"""
    p = np.clip(proba, EPS, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def build_model() -> Pipeline:
    """构建随机森林流水线。

    SimpleImputer 用训练集每个特征的中位数填补缺失值。这样做比较稳妥：
    遥感指数偶尔会因为云、阴影或分区统计异常出现空值，但不应让整行样本被直接丢掉。
    """
    rf = RandomForestClassifier(
        n_estimators=CONFIG.get("model", "n_estimators"),
        min_samples_leaf=CONFIG.get("model", "min_samples_leaf"),
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=CONFIG.get("model", "random_state"),
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", rf),
        ]
    )


def evaluate_holdout(model: Pipeline, x_val: pd.DataFrame, y_val: pd.Series) -> dict:
    proba = model.predict_proba(x_val)
    pred = model.predict(x_val)
    labels_present = list(model.named_steps["rf"].classes_)
    report_names = [f"{label}_{LABEL_NAMES.get(int(label), 'unknown')}" for label in labels_present]
    metrics = {
        "accuracy": float(accuracy_score(y_val, pred)),
        "macro_f1": float(f1_score(y_val, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_val, pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            y_val,
            pred,
            labels=labels_present,
            target_names=report_names,
            zero_division=0,
            output_dict=True,
        ),
        "confusion_matrix": confusion_matrix(y_val, pred, labels=LABEL_VALUES).tolist(),
    }
    print("[验证] holdout accuracy =", f"{metrics['accuracy']:.4f}")
    print("[验证] holdout macro_f1 =", f"{metrics['macro_f1']:.4f}")
    return metrics


def append_prediction_columns(test_df: pd.DataFrame, classes: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    out = test_df.copy()
    class_to_index = {int(cls): idx for idx, cls in enumerate(classes)}

    order = np.argsort(proba, axis=1)
    best_idx = order[:, -1]
    second_idx = order[:, -2] if proba.shape[1] > 1 else order[:, -1]

    pred_label = classes[best_idx].astype(int)
    pred_confidence = proba[np.arange(len(proba)), best_idx]
    second_label = classes[second_idx].astype(int)
    second_prob = proba[np.arange(len(proba)), second_idx]
    prob_margin = pred_confidence - second_prob
    pred_entropy = entropy(proba)
    max_entropy = np.log(len(classes)) if len(classes) > 1 else 1.0
    high_conf_threshold = CONFIG.get("model", "high_confidence_threshold")
    high_conf_margin = CONFIG.get("model", "high_confidence_margin")
    is_high_confidence = (pred_confidence >= high_conf_threshold) & (prob_margin >= high_conf_margin)

    # 追加字段放在原表字段之后，尽量保持原 CSV 结构，同时明确区分原 label/conf 与模型预测结果。
    out["pred_label"] = pred_label
    out["pred_label_name"] = [LABEL_NAMES.get(int(label), "unknown") for label in pred_label]
    out["pred_confidence"] = pred_confidence
    out["pred_second_label"] = second_label
    out["pred_second_label_name"] = [LABEL_NAMES.get(int(label), "unknown") for label in second_label]
    out["pred_second_prob"] = second_prob
    # margin 越大，说明第一预测类别比第二候选类别优势越明显，更适合筛选高置信结果。
    out["pred_prob_margin"] = prob_margin
    out["pred_entropy"] = pred_entropy
    out["pred_uncertainty"] = pred_entropy / max_entropy
    out["is_high_confidence"] = is_high_confidence
    out["need_check"] = ~is_high_confidence

    for label in LABEL_VALUES:
        if label in class_to_index:
            out[f"prob_{label}_{LABEL_NAMES[label]}"] = proba[:, class_to_index[label]]
        else:
            # 正常四类训练集都会存在；这里兜底是为了防止某类样本意外缺失时输出字段不丢。
            out[f"prob_{label}_{LABEL_NAMES[label]}"] = 0.0
    return out


def save_artifacts(model: Pipeline, features: list[str], metrics: dict, output_csv: Path) -> None:
    model_path = output_csv.with_name("rf_monthly_label_model.pkl")
    feature_path = output_csv.with_name("rf_monthly_feature_list.txt")
    metric_path = output_csv.with_name("rf_monthly_metrics.json")

    with model_path.open("wb") as f:
        pickle.dump({"model": model, "features": features, "label_names": LABEL_NAMES}, f)
    feature_path.write_text("\n".join(features), encoding="utf-8")
    metric_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[输出] 模型文件：{model_path}")
    print(f"[输出] 特征列表：{feature_path}")
    print(f"[输出] 验证指标：{metric_path}")


def main() -> None:
    errors = CONFIG.validate_for_monthly_model()
    if errors:
        raise FileNotFoundError(CONFIG.format_errors("逐月标签训练预测输入不完整：", errors))

    CONFIG.ensure_runtime_dirs()
    train_path = CONFIG.train_long_csv
    test_path = CONFIG.test_long_csv
    output_path = CONFIG.test_prediction_csv

    print(f"[读取] 训练集：{train_path}")
    train_df = read_long_csv(train_path)
    print(f"[读取] 测试集：{test_path}")
    test_df = read_long_csv(test_path)

    validate_required_columns(train_df, "训练集", require_label=True)
    validate_required_columns(test_df, "测试集", require_label=False)
    if test_df.empty:
        raise ValueError("测试集为空，没有低置信度样本可预测；请检查 step2 的 conf_threshold。")

    train_df = clean_training_rows(train_df)
    train_df = filter_training_months(train_df)
    if train_df.empty:
        raise ValueError("训练集为空，没有可用于训练的高置信度样本；请检查 step2 的 conf_threshold。")

    features = get_feature_columns(train_df, test_df)
    print(f"[特征] 共使用 {len(features)} 个特征：{', '.join(features)}")
    print(f"[月份] 训练只使用这些月份：{TRAIN_MONTHS}")
    print("[月份] 训练集月份分布：")
    print(train_df[MONTH_COL].value_counts().sort_index().to_string())
    print("[标签] 训练集标签分布：")
    print(train_df[LABEL_COL].value_counts().sort_index().to_string())

    x = train_df[features]
    y = train_df[LABEL_COL]
    stratify_labels = get_stratify_labels(y)

    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=CONFIG.get("model", "random_state"),
        stratify=stratify_labels,
    )

    print("[训练] 随机森林 holdout 训练与验证 ...")
    holdout_model = build_model()
    holdout_model.fit(x_train, y_train)
    metrics = evaluate_holdout(holdout_model, x_val, y_val)

    print("[训练] 使用全量高置信度训练集重新训练最终模型 ...")
    final_model = build_model()
    final_model.fit(x, y)

    print("[预测] 预测低置信度测试集逐月标签 ...")
    test_proba = final_model.predict_proba(test_df[features])
    result = append_prediction_columns(
        test_df=test_df,
        classes=final_model.named_steps["rf"].classes_,
        proba=test_proba,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[输出] 统一预测结果：{output_path}")
    print(f"[输出] 预测行数：{len(result)}")
    print("[输出] 预测标签分布：")
    print(result["pred_label"].value_counts().sort_index().to_string())
    print("[输出] 高置信预测标签分布：")
    print(result.loc[result["is_high_confidence"], "pred_label"].value_counts().sort_index().to_string())

    metrics["train_rows"] = int(len(train_df))
    metrics["test_rows"] = int(len(test_df))
    metrics["train_months"] = TRAIN_MONTHS
    metrics["train_month_distribution"] = {
        int(month): int(count)
        for month, count in train_df[MONTH_COL].value_counts().sort_index().items()
    }
    metrics["features"] = features
    metrics["prediction_output"] = str(output_path)
    metrics["test_pred_label_distribution"] = {
        int(label): int(count)
        for label, count in result["pred_label"].value_counts().sort_index().items()
    }
    metrics["high_confidence_rule"] = {
        "pred_confidence_min": CONFIG.get("model", "high_confidence_threshold"),
        "pred_prob_margin_min": CONFIG.get("model", "high_confidence_margin"),
    }
    metrics["high_confidence_rows"] = int(result["is_high_confidence"].sum())
    metrics["high_confidence_rate"] = float(result["is_high_confidence"].mean())
    metrics["high_confidence_label_distribution"] = {
        int(label): int(count)
        for label, count in result.loc[result["is_high_confidence"], "pred_label"]
        .value_counts()
        .sort_index()
        .items()
    }
    metrics["test_pred_confidence_mean"] = float(result["pred_confidence"].mean())
    metrics["test_pred_confidence_median"] = float(result["pred_confidence"].median())
    metrics["test_pred_prob_margin_mean"] = float(result["pred_prob_margin"].mean())
    metrics["test_pred_prob_margin_median"] = float(result["pred_prob_margin"].median())

    save_artifacts(final_model, features, metrics, output_path)


if __name__ == "__main__":
    main()
