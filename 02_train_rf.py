"""Mission 2: 随机森林逐月分类 + 五折交叉验证 + 信息熵不确定性量化。

流程：
1. 读取清洗后的 Train 集，宽表→逐月长表（每条样本 = 一个 parcel-month）。
2. 按 0.8:0.2 分层划分 train_sub / val。
3. 在 train_sub 上做 5 折交叉验证，报告总体与逐类精度。
4. 在 train_sub 上训练最终 RF，在 val 上评估。
5. 用全量 Train 重训 RF，对 Test 集逐月推理，输出分类结果与信息熵不确定性
   H(Xi) = -Σ_k y_ik log y_ik（y_ik 为随机森林类概率，自然对数）。

用法:
    python scripts/02_train_rf.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import to_long_monthly, feature_columns, MONTHS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "outputs" / "01_cleaned"
OUT_DIR = ROOT / "outputs" / "02_model"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CLASS_NAMES = ["0_植被", "1_不透水", "2_水", "3_土壤"]

EPS = 1e-12  # 防 log(0)


def entropy(proba: np.ndarray) -> np.ndarray:
    """信息熵 H = -Σ p_k ln p_k，输入 (n, K) 概率矩阵。"""
    p = np.clip(proba, EPS, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def build_long(csv_name: str) -> pd.DataFrame:
    df = pd.read_csv(CLEAN_DIR / csv_name, encoding="utf-8-sig")
    long = to_long_monthly(df)
    # 长表内仍可能出现极少数 label 缺失（理论上 R3 已保证），兜底剔除
    long = long.dropna(subset=["label"])
    long["label"] = long["label"].astype(int)
    return long


def evaluate(y_true, y_pred, proba, title: str) -> dict:
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    ent = entropy(proba)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                   zero_division=0, output_dict=True)
    lines = [f"===== {title} =====",
             f"总体精度 OA: {acc:.4f}",
             f"Macro-F1:   {f1_macro:.4f}",
             f"Weighted-F1:{f1_weighted:.4f}",
             f"不确定性 熵: mean={ent.mean():.4f} median={np.median(ent):.4f} "
             f"max={ent.max():.4f} (ln(4)={np.log(4):.4f})",
             "",
             classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0),
             "混淆矩阵 (行=真,列=预):",
             str(confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])),
             ""]
    print("\n".join(lines))
    return {"OA": acc, "macro_f1": f1_macro, "weighted_f1": f1_weighted,
            "entropy_mean": float(ent.mean()), "entropy_median": float(np.median(ent)),
            "entropy_max": float(ent.max()), "report": report}


def main():
    print("[*] 构建逐月长表 ...")
    train_long = build_long("Train_clean.csv")
    print(f"    Train 长表: {train_long.shape}, 月份={sorted(train_long['month'].unique())}")
    print(f"    标签分布:\n{train_long['label'].value_counts().sort_index()}")

    feats = feature_columns(train_long)
    X = train_long[feats].values
    y = train_long["label"].values

    # ---- 0.8:0.2 分层划分 ----
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    print(f"[*] 划分 train_sub={X_tr.shape[0]} val={X_val.shape[0]}")

    rf_params = dict(
        n_estimators=300, max_depth=None, min_samples_leaf=2,
        class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE,
    )

    # ---- 5 折交叉验证（在 train_sub 上）----
    print("[*] 5 折交叉验证 ...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_proba = cross_val_predict(RandomForestClassifier(**rf_params), X_tr, y_tr,
                                 cv=skf, method="predict_proba", n_jobs=-1)
    cv_pred = cv_proba.argmax(axis=1)
    cv_metrics = evaluate(y_tr, cv_pred, cv_proba, "5折交叉验证 (train_sub, OOF)")

    # 各折 OA
    fold_oas = []
    for k, (tr_idx, te_idx) in enumerate(skf.split(X_tr, y_tr), 1):
        m = RandomForestClassifier(**rf_params)
        m.fit(X_tr[tr_idx], y_tr[tr_idx])
        oa = accuracy_score(y_tr[te_idx], m.predict(X_tr[te_idx]))
        fold_oas.append(oa)
        print(f"  fold {k}: OA={oa:.4f}")
    print(f"  CV OA: {np.mean(fold_oas):.4f} ± {np.std(fold_oas):.4f}")

    # ---- 在 train_sub 训练，val 评估 ----
    print("[*] 训练最终模型 (train_sub) 并在 val 上评估 ...")
    val_model = RandomForestClassifier(**rf_params)
    val_model.fit(X_tr, y_tr)
    val_proba = val_model.predict_proba(X_val)
    val_pred = val_proba.argmax(axis=1)
    val_metrics = evaluate(y_val, val_pred, val_proba, "验证集 val")

    # ---- 全量 Train 重训，用于 Test 推理 ----
    print("[*] 全量 Train 重训 RF -> 推理 Test ...")
    final_model = RandomForestClassifier(**rf_params)
    final_model.fit(X, y)
    # 保存特征列表与模型
    import pickle
    with open(OUT_DIR / "rf_model.pkl", "wb") as f:
        pickle.dump({"model": final_model, "features": feats,
                     "classes": list(final_model.classes_)}, f)
    (OUT_DIR / "feature_list.txt").write_text(
        "\n".join(feats), encoding="utf-8")

    # ---- Test 推理 ----
    test_long = build_long("Test_clean.csv")
    print(f"    Test 长表: {test_long.shape}")
    X_te = test_long[feats].values
    te_proba = final_model.predict_proba(X_te)
    te_pred = te_proba.argmax(axis=1)
    te_ent = entropy(te_proba)

    out = test_long[["parcel_id", "month"]].copy()
    out["label_pred"] = te_pred
    for k, c in enumerate(final_model.classes_):
        out[f"prob_{c}"] = te_proba[:, k]
    out["entropy"] = te_ent
    out["entropy_normalized"] = te_ent / np.log(len(final_model.classes_))  # 归一化到 [0,1]
    out_path = OUT_DIR / "Test_predictions.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[*] Test 预测 -> {out_path}")
    print(out.head().to_string())

    # ---- 汇总指标 ----
    summary = {
        "n_features": len(feats),
        "train_sub_n": int(X_tr.shape[0]),
        "val_n": int(X_val.shape[0]),
        "cv_fold_oa_mean": float(np.mean(fold_oas)),
        "cv_fold_oa_std": float(np.std(fold_oas)),
        "cv_oof": cv_metrics,
        "val": val_metrics,
        "test_pred_n": int(len(out)),
        "test_entropy_mean": float(te_ent.mean()),
        "test_entropy_median": float(np.median(te_ent)),
        "test_label_pred_dist": {int(k): int(v) for k, v in
                                 pd.Series(te_pred).value_counts().sort_index().items()},
    }
    # report 里含 numpy 类型，转可序列化
    def _clean(o):
        if isinstance(o, dict): return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        return o
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(_clean(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[*] 指标 -> {OUT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
