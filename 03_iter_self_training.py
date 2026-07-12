"""迭代自训练脚本：阈值伪标签 + 人工黄金样本 + 按月按类均衡训练。

输入：
    data/raw/阈值分割结果.csv
    data/sample/Gold_Samples.csv  可选，人工黄金样本库

黄金样本库最简单只需要三列：
    parcel_id,month,label

说明：
    1. 黄金样本来自人工核查，不受阈值分割 conf 和模型预测置信度限制。
    2. 阈值样本采用受控伪标签策略，只有“规则标签和模型预测一致且模型也高置信”才加入训练。
    3. 每轮训练前按 month + label 做均衡采样，避免 0/3 类数量压过 1/2 类。
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project_config import CONFIG  # noqa: E402
from index_calcu_nonAgri.feature_schema import QUALITY_NON_FEATURE_FIELDS  # noqa: E402


ID_COL = "parcel_id"
MONTH_COL = "month"
LABEL_COL = "label"
CONF_COL = "conf"
LABEL_VALUES = [0, 1, 2, 3]
LABEL_NAMES = {
    0: "veg",
    1: "bld",
    2: "wat",
    3: "soil",
}
TRAIN_MONTHS = [4, 5, 6, 7, 8, 9]
KEY_COLS = [ID_COL, MONTH_COL]
GOLD_REQUIRED_COLUMNS = [ID_COL, MONTH_COL, LABEL_COL]
EPS = 1e-12

NON_FEATURE_COLUMNS = {
    "FID",
    "OBJECTID",
    ID_COL,
    LABEL_COL,
    CONF_COL,
    "src_lbl",
    "src_conf",
    "lab_src",
    "smp_wgt",
    "pse_iter",
    "pred_lbl",
    "mdl_conf",
    "snd_lbl",
    "snd_prob",
    "p_margin",
    "need_chk",
    "chk_rsn",
    "is_gold",
    "row_key",
    *QUALITY_NON_FEATURE_FIELDS,
}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def row_key(df: pd.DataFrame) -> pd.Series:
    return df[ID_COL].astype(str) + "|" + df[MONTH_COL].astype(int).astype(str)


def validate_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} 缺少必要字段：{missing}")


def clean_source(df: pd.DataFrame) -> pd.DataFrame:
    validate_columns(df, [ID_COL, MONTH_COL, LABEL_COL, CONF_COL], "阈值分割结果")
    out = df.copy()
    out[MONTH_COL] = pd.to_numeric(out[MONTH_COL], errors="coerce")
    out[LABEL_COL] = pd.to_numeric(out[LABEL_COL], errors="coerce")
    out[CONF_COL] = pd.to_numeric(out[CONF_COL], errors="coerce")
    out = out.dropna(subset=[ID_COL, MONTH_COL, LABEL_COL, CONF_COL]).copy()
    out[MONTH_COL] = out[MONTH_COL].astype(int)
    out[LABEL_COL] = out[LABEL_COL].astype(int)
    out = out[out[LABEL_COL].isin(LABEL_VALUES)].copy()
    out["src_lbl"] = out[LABEL_COL]
    out["src_conf"] = out[CONF_COL]
    out["row_key"] = row_key(out)
    out = out.sort_values(CONF_COL, ascending=False).drop_duplicates("row_key", keep="first")
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    features: list[str] = []
    for col in df.columns:
        if col in NON_FEATURE_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            features.append(col)
    if not features:
        raise ValueError("没有找到可用于训练的数值特征列，请检查输入 CSV 表头。")
    return features


def ensure_gold_template(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("parcel_id,month,label\n", encoding="utf-8-sig")
    print(f"[提示] 未找到黄金样本库，已创建空模板：{path}")


def load_gold_samples(source: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    ensure_gold_template(CONFIG.gold_sample_csv)
    gold_raw = read_csv(CONFIG.gold_sample_csv)
    if gold_raw.empty:
        return pd.DataFrame(columns=source.columns)

    validate_columns(gold_raw, GOLD_REQUIRED_COLUMNS, "黄金样本库")
    gold = gold_raw.copy()
    gold[MONTH_COL] = pd.to_numeric(gold[MONTH_COL], errors="coerce")
    gold[LABEL_COL] = pd.to_numeric(gold[LABEL_COL], errors="coerce")
    gold = gold.dropna(subset=GOLD_REQUIRED_COLUMNS).copy()
    gold[MONTH_COL] = gold[MONTH_COL].astype(int)
    gold[LABEL_COL] = gold[LABEL_COL].astype(int)
    gold = gold[gold[LABEL_COL].isin(LABEL_VALUES)].copy()
    gold = gold.drop_duplicates(KEY_COLS, keep="last")

    # 人工表只填 parcel_id/month/label 时，从阈值分割结果中按地块和月份补齐遥感特征。
    fill_cols = [ID_COL, MONTH_COL, *[col for col in features if col != MONTH_COL]]
    source_fill = source[fill_cols].drop_duplicates(KEY_COLS, keep="first")
    merged = gold.merge(source_fill, on=KEY_COLS, how="left", suffixes=("", "_src"))

    for col in features:
        if col == MONTH_COL:
            continue
        src_col = f"{col}_src"
        if src_col not in merged.columns:
            continue
        if col in merged.columns:
            merged[col] = merged[col].where(~merged[col].isna(), merged[src_col])
        else:
            merged[col] = merged[src_col]
        merged = merged.drop(columns=[src_col])

    missing_feature = merged[[col for col in features if col != MONTH_COL]].isna().all(axis=1)
    if missing_feature.any():
        print(f"[提示] 黄金样本中有 {int(missing_feature.sum())} 条找不到对应特征，已跳过。")
        merged = merged.loc[~missing_feature].copy()

    if merged.empty:
        return pd.DataFrame(columns=source.columns)

    merged[CONF_COL] = 1.0
    merged["src_lbl"] = merged[LABEL_COL]
    merged["src_conf"] = 1.0
    merged["lab_src"] = "gold"
    merged["smp_wgt"] = CONFIG.get("self_training", "gold_weight")
    merged["pse_iter"] = -1
    merged["row_key"] = row_key(merged)
    return merged


def make_rule_pool(source: pd.DataFrame, gold_keys: set[str]) -> pd.DataFrame:
    init_conf = CONFIG.get("self_training", "init_conf")
    rule = source[
        source[MONTH_COL].isin(TRAIN_MONTHS)
        & (source[CONF_COL] >= init_conf)
        & (~source["row_key"].isin(gold_keys))
    ].copy()
    rule["lab_src"] = "rule"
    rule["smp_wgt"] = CONFIG.get("self_training", "rule_weight")
    rule["pse_iter"] = 0
    return rule


def build_model() -> Pipeline:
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


def balance_training_pool(train_df: pd.DataFrame, round_no: int) -> pd.DataFrame:
    cfg = CONFIG._settings["self_training"]
    min_per_class = int(cfg["balance_min_per_class"])
    majority_ratio = int(cfg["balance_majority_ratio"])
    max_per_group = int(cfg["balance_max_per_group"])
    random_state = CONFIG.get("model", "random_state") + round_no
    balanced_parts: list[pd.DataFrame] = []

    for month, month_df in train_df.groupby(MONTH_COL):
        counts = month_df[LABEL_COL].value_counts()
        if counts.empty:
            continue
        month_cap = min(max_per_group, max(min_per_class, int(counts.min() * majority_ratio)))

        for label, group in month_df.groupby(LABEL_COL):
            target = len(group)
            if len(group) < min_per_class:
                target = min_per_class
            elif len(group) > month_cap:
                target = month_cap

            gold = group[group["lab_src"] == "gold"]
            non_gold = group[group["lab_src"] != "gold"]
            if len(group) >= target:
                need_non_gold = max(0, target - len(gold))
                if need_non_gold and not non_gold.empty:
                    sampled_non_gold = non_gold.sample(
                        n=min(need_non_gold, len(non_gold)),
                        random_state=random_state,
                        replace=False,
                    )
                    sampled = pd.concat([gold, sampled_non_gold], ignore_index=True)
                else:
                    sampled = gold.copy()
                if sampled.empty:
                    sampled = group.sample(n=target, random_state=random_state, replace=False)
            else:
                extra = group.sample(
                    n=target - len(group),
                    random_state=random_state,
                    replace=True,
                )
                sampled = pd.concat([group, extra], ignore_index=True)

            # 黄金样本是人工确认的真样本，训练均衡时不主动丢弃；即使超过 cap 也保留。
            if len(gold) > len(sampled):
                sampled = gold.copy()
            balanced_parts.append(sampled)

    if not balanced_parts:
        raise ValueError("均衡采样后训练集为空，请检查标签、月份和阈值配置。")
    return pd.concat(balanced_parts, ignore_index=True)


def fit_model(train_df: pd.DataFrame, features: list[str], round_no: int) -> tuple[Pipeline, pd.DataFrame]:
    labels = sorted(train_df[LABEL_COL].dropna().astype(int).unique().tolist())
    if len(labels) < 2:
        raise ValueError(f"训练集只有 {labels} 类，无法进行四分类自训练。")

    balanced = balance_training_pool(train_df, round_no)
    model = build_model()
    model.fit(
        balanced[features],
        balanced[LABEL_COL].astype(int),
        rf__sample_weight=balanced["smp_wgt"].astype(float).to_numpy(),
    )
    return model, balanced


def predict_with_meta(model: Pipeline, df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = df.copy()
    proba = model.predict_proba(out[features])
    classes = model.named_steps["rf"].classes_.astype(int)
    class_to_index = {int(cls): idx for idx, cls in enumerate(classes)}

    order = np.argsort(proba, axis=1)
    best_idx = order[:, -1]
    second_idx = order[:, -2] if proba.shape[1] > 1 else order[:, -1]
    out["pred_lbl"] = classes[best_idx].astype(int)
    out["mdl_conf"] = proba[np.arange(len(proba)), best_idx]
    out["snd_lbl"] = classes[second_idx].astype(int)
    out["snd_prob"] = proba[np.arange(len(proba)), second_idx]
    out["p_margin"] = out["mdl_conf"] - out["snd_prob"]

    for label in LABEL_VALUES:
        col = f"p{label}_{LABEL_NAMES[label]}"
        if label in class_to_index:
            out[col] = proba[:, class_to_index[label]]
        else:
            out[col] = 0.0
    return out


def append_pseudo_labels(pred_df: pd.DataFrame, round_no: int, pseudo_weight: float) -> pd.DataFrame:
    model_conf = CONFIG.get("self_training", "model_conf")
    model_margin = CONFIG.get("self_training", "model_margin")
    accept_mask = (
        (pred_df["src_lbl"].astype(int) == pred_df["pred_lbl"].astype(int))
        & (pred_df["mdl_conf"] >= model_conf)
        & (pred_df["p_margin"] >= model_margin)
    )
    accepted = pred_df.loc[accept_mask].copy()
    if accepted.empty:
        return accepted

    accepted[LABEL_COL] = accepted["pred_lbl"].astype(int)
    accepted["lab_src"] = "pseudo"
    accepted["smp_wgt"] = pseudo_weight
    accepted["pse_iter"] = round_no
    return accepted


def source_distribution(df: pd.DataFrame) -> dict[str, int]:
    counts = df.groupby([MONTH_COL, LABEL_COL]).size()
    return {f"M{int(month)}_L{int(label)}": int(count) for (month, label), count in counts.items()}


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[输出] {path} ({len(df)} 行)")


def next_run_dir(base_dir: Path) -> tuple[int, Path]:
    """Create a new numbered run directory without touching previous outputs."""
    base_dir.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(r"^run_(\d{3})$")
    existing_ids: list[int] = []
    for child in base_dir.iterdir():
        if not child.is_dir():
            continue
        match = pattern.match(child.name)
        if match:
            existing_ids.append(int(match.group(1)))

    run_id = (max(existing_ids) + 1) if existing_ids else 1
    run_dir = base_dir / f"run_{run_id:03d}"
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_id, run_dir


def save_artifacts(model: Pipeline, features: list[str], metrics: dict, out_dir: Path) -> None:
    with (out_dir / "iter_model.pkl").open("wb") as f:
        pickle.dump({"model": model, "features": features, "label_names": LABEL_NAMES}, f)
    (out_dir / "iter_features.txt").write_text("\n".join(features), encoding="utf-8")
    (out_dir / "iter_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def mark_final_check(pred_df: pd.DataFrame, train_keys: set[str]) -> pd.DataFrame:
    out = pred_df.copy()
    model_conf = CONFIG.get("self_training", "model_conf")
    model_margin = CONFIG.get("self_training", "model_margin")
    conflict = out["src_lbl"].astype(int) != out["pred_lbl"].astype(int)
    low_model = (out["mdl_conf"] < model_conf) | (out["p_margin"] < model_margin)
    not_train = ~out["row_key"].isin(train_keys)
    out["need_chk"] = conflict | low_model | not_train
    out["chk_rsn"] = ""
    out.loc[conflict, "chk_rsn"] = "conflict"
    out.loc[~conflict & low_model, "chk_rsn"] = "lowmdl"
    out.loc[~conflict & ~low_model & not_train, "chk_rsn"] = "unused"
    out.loc[~out["need_chk"], "chk_rsn"] = "ok"
    return out


def main() -> None:
    errors = CONFIG.validate_for_self_training()
    if errors:
        raise FileNotFoundError(CONFIG.format_errors("迭代自训练输入不完整：", errors))

    CONFIG.ensure_runtime_dirs()
    run_id, run_dir = next_run_dir(CONFIG.iter_selftrain_dir)
    cfg = CONFIG._settings["self_training"]
    print(f"[版本] 本次运行编号：run_{run_id:03d}")
    print(f"[输出] 本次结果目录：{run_dir}")
    print(f"[读取] 阈值分割结果：{CONFIG.threshold_result_csv}")
    source = clean_source(read_csv(CONFIG.threshold_result_csv))
    features = feature_columns(source)
    print(f"[特征] 使用 {len(features)} 个数值特征：{', '.join(features)}")

    gold = load_gold_samples(source, features)
    gold_keys = set(gold["row_key"].tolist()) if not gold.empty else set()
    train_pool = make_rule_pool(source, gold_keys)
    if not gold.empty:
        gold_train = gold[gold[MONTH_COL].isin(TRAIN_MONTHS)].copy()
        train_pool = pd.concat([train_pool, gold_train], ignore_index=True)

    if train_pool.empty:
        raise ValueError("初始训练集为空，请降低 init_conf 或加入黄金样本。")

    metrics: dict = {
        "config": cfg,
        "source_rows": int(len(source)),
        "feature_count": int(len(features)),
        "features": features,
        "gold_rows": int(len(gold)),
        "train_months": TRAIN_MONTHS,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "iterations": [],
    }

    prev_conf = float(cfg["init_conf"])
    pseudo_weights = list(cfg["pseudo_weights"])
    final_model: Pipeline | None = None
    final_balanced = pd.DataFrame()

    for round_no, current_conf in enumerate(cfg["iter_confs"], start=1):
        print(f"[迭代 {round_no}] 训练模型，当前候选阈值区间：{current_conf} <= conf < {prev_conf}")
        model, balanced = fit_model(train_pool, features, round_no)
        final_model = model
        final_balanced = balanced

        train_keys = set(train_pool["row_key"].tolist())
        candidate = source[
            source[MONTH_COL].isin(TRAIN_MONTHS)
            & (source[CONF_COL] >= current_conf)
            & (source[CONF_COL] < prev_conf)
            & (~source["row_key"].isin(train_keys))
            & (~source["row_key"].isin(gold_keys))
        ].copy()

        if candidate.empty:
            accepted = candidate
        else:
            pred_candidate = predict_with_meta(model, candidate, features)
            pseudo_weight = pseudo_weights[min(round_no - 1, len(pseudo_weights) - 1)]
            accepted = append_pseudo_labels(pred_candidate, round_no, pseudo_weight)
            if not pred_candidate.empty:
                need_check = pred_candidate.loc[~pred_candidate["row_key"].isin(accepted.get("row_key", []))].copy()
                save_csv(need_check, run_dir / f"iter{round_no}_review.csv")

        if not accepted.empty:
            train_pool = pd.concat([train_pool, accepted], ignore_index=True)
        save_csv(accepted, run_dir / f"iter{round_no}_accepted.csv")
        save_csv(train_pool, run_dir / f"iter{round_no}_train.csv")

        metrics["iterations"].append(
            {
                "round": round_no,
                "threshold": float(current_conf),
                "candidate_rows": int(len(candidate)),
                "accepted_rows": int(len(accepted)),
                "train_rows_after": int(len(train_pool)),
                "train_distribution": source_distribution(train_pool),
                "balanced_rows": int(len(balanced)),
                "balanced_distribution": source_distribution(balanced),
            }
        )
        prev_conf = float(current_conf)

    print("[最终] 使用最终训练池重新训练模型并预测全量阈值分割结果。")
    final_model, final_balanced = fit_model(train_pool, features, len(cfg["iter_confs"]) + 1)
    final_pred = predict_with_meta(final_model, source, features)
    final_pred = mark_final_check(final_pred, set(train_pool["row_key"].tolist()))

    save_csv(train_pool, run_dir / "iter_final_train.csv")
    save_csv(final_balanced, run_dir / "iter_final_balanced.csv")
    save_csv(final_pred, run_dir / "iter_final_pred.csv")
    save_csv(final_pred.loc[final_pred["need_chk"]].copy(), run_dir / "iter_need_check.csv")

    metrics["final_train_rows"] = int(len(train_pool))
    metrics["final_train_distribution"] = source_distribution(train_pool)
    metrics["final_balanced_rows"] = int(len(final_balanced))
    metrics["final_balanced_distribution"] = source_distribution(final_balanced)
    metrics["need_check_rows"] = int(final_pred["need_chk"].sum())
    save_artifacts(final_model, features, metrics, run_dir)
    (CONFIG.iter_selftrain_dir / "latest_run.txt").write_text(run_dir.name, encoding="utf-8")
    print(f"[完成] 迭代自训练结果目录：{run_dir}")


if __name__ == "__main__":
    main()
