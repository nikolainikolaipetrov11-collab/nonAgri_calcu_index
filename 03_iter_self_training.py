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
    4. 最终按主动学习价值分数推送人工指定数量的优先核查样本。
    5. 多源模式输入 47 维遥感特征 + month；光学模式保留 38 维基线用于消融。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, log_loss, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project_config import CONFIG  # noqa: E402
from index_calcu_nonAgri.feature_schema import (  # noqa: E402
    BASE_FEATURE_ORDER,
    FEATURE_ORDER,
    LEGACY_TO_SHORT,
    QUALITY_FIELDS,
    QUALITY_NON_FEATURE_FIELDS,
)


ID_COL = "parcel_id"
MONTH_COL = "month"
LABEL_COL = "label"
CONF_COL = "conf"
MODEL_CONTEXT_FEATURES = [MONTH_COL]
LABEL_VALUES = [0, 1, 2, 3]
LABEL_NAMES = {
    0: "veg",
    1: "bld",
    2: "wat",
    3: "soil",
}
# 训练、黄金样本回流和主动学习统一覆盖项目定义的完整生长季 4-10 月。
TRAIN_MONTHS = [int(month) for month in CONFIG.get("processing", "full_months")]
KEY_COLS = [ID_COL, MONTH_COL]
GOLD_REQUIRED_COLUMNS = [ID_COL, MONTH_COL, LABEL_COL]
EPS = 1e-12
SOURCE_VALID_COL = "src_valid"
ROW_FILLED_COL = "row_fill"
FEATURE_SET = CONFIG.get("model", "feature_set")
BUSINESS_FEATURE_ORDER = (
    FEATURE_ORDER if FEATURE_SET == "fusion" else BASE_FEATURE_ORDER
)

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
    "al_score",
    "al_rank",
    "al_ent",
    "al_munc",
    "al_dis",
    "al_rare",
    "al_qual",
    "al_drift",
    "al_rsn",
    "is_query",
    "human_lbl",
    "prv_lbl",
    "prv_conf",
    "sel_score",
    "sel_order",
    "is_gold",
    "row_key",
    SOURCE_VALID_COL,
    ROW_FILLED_COL,
    *QUALITY_NON_FEATURE_FIELDS,
}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def _normalize_ids(values: pd.Series) -> pd.Series:
    """统一数值型和文本型 parcel_id，防止多源表关联后整列变成缺失。"""
    return values.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()


def attach_multisource_features(source: pd.DataFrame) -> pd.DataFrame:
    """在 fusion 模式下按 parcel_id+month 覆盖为最新版47维多源特征。

    阈值分割表继续提供 label/conf；特征来自指定版本的多源长表。这样人工规则标签
    不需要重新生成，也不会把旧表中同名的38维特征与新 SAR 特征混成两个版本。
    """
    if FEATURE_SET != "fusion":
        return source
    feature_path = Path(CONFIG.feature_long_csv)
    if not feature_path.exists() or feature_path.stat().st_size == 0:
        raise FileNotFoundError(
            "多源模式缺少47维长表："
            f"{feature_path}。请先运行多源指数流程，或临时设置 "
            "NONAGRI_FEATURE_SET=optical 做38维基线。"
        )

    feature_df = read_csv(feature_path)
    validate_columns(feature_df, [*KEY_COLS, *FEATURE_ORDER], "多源特征长表")
    feature_df = feature_df.copy()
    feature_df[ID_COL] = _normalize_ids(feature_df[ID_COL])
    feature_df[MONTH_COL] = pd.to_numeric(feature_df[MONTH_COL], errors="coerce")
    feature_df = feature_df.dropna(subset=KEY_COLS).copy()
    feature_df[MONTH_COL] = feature_df[MONTH_COL].astype(int)
    duplicate_count = int(feature_df.duplicated(KEY_COLS).sum())
    if duplicate_count:
        raise ValueError(f"多源特征长表有 {duplicate_count} 条重复 parcel_id+month。")

    out = source.copy()
    out[ID_COL] = _normalize_ids(out[ID_COL])
    out[MONTH_COL] = pd.to_numeric(out[MONTH_COL], errors="coerce")
    overlay_fields = [
        field for field in [*QUALITY_FIELDS, *FEATURE_ORDER] if field in feature_df.columns
    ]
    overlay = feature_df[[*KEY_COLS, *overlay_fields]].rename(
        columns={field: f"{field}_ms" for field in overlay_fields}
    )
    out = out.merge(
        overlay,
        on=KEY_COLS,
        how="left",
        validate="one_to_one",
        indicator="_ms_match",
    )
    unmatched = int((out["_ms_match"] != "both").sum())
    if unmatched:
        raise ValueError(
            f"多源长表有 {unmatched} 条 parcel_id+month 无法与阈值分割结果对应。"
            "请确认 NONAGRI_FEATURE_LONG_CSV 指向同一套地块和月份的版本结果。"
        )
    out = out.drop(columns="_ms_match")
    for field in overlay_fields:
        incoming = f"{field}_ms"
        # 只要选择 fusion，就以版本长表为唯一特征来源。即使新版值为 NaN，
        # 也必须保留该缺失，不能用旧阈值表数值静默回填造成跨版本混合。
        out[field] = out[incoming]
        out = out.drop(columns=incoming)
    return out


def row_key(df: pd.DataFrame) -> pd.Series:
    return df[ID_COL].astype(str) + "|" + df[MONTH_COL].astype(int).astype(str)


def validate_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} 缺少必要字段：{missing}")


def clean_source(df: pd.DataFrame) -> pd.DataFrame:
    """清洗阈值结果，同时保留每个地块 4-10 月的完整记录。

    ``label/conf`` 是筛选训练样本所需的规则元数据，并不是一条月度记录是否
    应出现在最终预测表中的依据。低覆盖或整月缺失时 ``conf`` 可能为空；旧逻辑
    会直接删除这些行，造成同一地块缺月。这里仅丢弃无法建立主键的记录，并为
    每个地块补齐完整月份网格。规则元数据无效的行仍可由模型中位数补值后预测，
    但会通过 ``src_valid=False`` 强制进入人工核查。
    """
    validate_columns(df, [ID_COL, MONTH_COL, LABEL_COL, CONF_COL], "阈值分割结果")
    out = df.copy()
    # 阈值结果可能来自旧版流程，分位数字段仍写作 NDV_q05、UBI_q95 等。
    # 在读取阶段统一成 <=10 字符的规范名，避免同一特征因表头版本不同而缺失。
    for legacy_name, short_name in LEGACY_TO_SHORT.items():
        if legacy_name not in out.columns or legacy_name == short_name:
            continue
        if short_name in out.columns:
            out[short_name] = out[short_name].where(
                out[short_name].notna(),
                out[legacy_name],
            )
            out = out.drop(columns=legacy_name)
        else:
            out = out.rename(columns={legacy_name: short_name})

    parcel_ids = out.loc[out[ID_COL].notna(), ID_COL].drop_duplicates().tolist()
    if not parcel_ids:
        raise ValueError("阈值分割结果没有有效 parcel_id。")

    out[MONTH_COL] = pd.to_numeric(out[MONTH_COL], errors="coerce")
    out[LABEL_COL] = pd.to_numeric(out[LABEL_COL], errors="coerce")
    out[CONF_COL] = pd.to_numeric(out[CONF_COL], errors="coerce")
    out = out.dropna(subset=[ID_COL, MONTH_COL]).copy()
    out[MONTH_COL] = out[MONTH_COL].astype(int)
    out = out[out[MONTH_COL].isin(TRAIN_MONTHS)].copy()
    # 非法规则标签保留为空值，不能让错误编码进入训练池。
    out.loc[~out[LABEL_COL].isin(LABEL_VALUES), LABEL_COL] = np.nan

    out["row_key"] = row_key(out)
    out = (
        out.sort_values(CONF_COL, ascending=False, na_position="last", kind="stable")
        .drop_duplicates("row_key", keep="first")
        .drop(columns="row_key")
    )

    # 即使上游偶然漏掉整行，也为每个地块建立 4-10 月空记录；qa_flag=16
    # 表示整月/整行缺失，避免补齐动作被误解为真实观测。
    full_grid = pd.MultiIndex.from_product(
        [parcel_ids, TRAIN_MONTHS],
        names=KEY_COLS,
    ).to_frame(index=False)
    out = full_grid.merge(
        out,
        on=KEY_COLS,
        how="left",
        sort=False,
        validate="one_to_one",
        indicator="_src_row",
    )
    out[ROW_FILLED_COL] = out["_src_row"].eq("left_only")
    out = out.drop(columns="_src_row")
    if "qa_flag" in out.columns:
        qa_flag = pd.to_numeric(out["qa_flag"], errors="coerce")
        qa_flag.loc[out[ROW_FILLED_COL]] = 16
        out["qa_flag"] = qa_flag
    if "q_score" in out.columns:
        out.loc[out[ROW_FILLED_COL], "q_score"] = 0.0

    out["src_lbl"] = out[LABEL_COL]
    out["src_conf"] = out[CONF_COL]
    out[SOURCE_VALID_COL] = out[LABEL_COL].isin(LABEL_VALUES) & out[CONF_COL].notna()
    out["row_key"] = row_key(out)
    return out.sort_values(KEY_COLS, kind="stable").reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """显式使用当前特征集，并把 month 作为额外时间上下文特征。

    月份不是遥感指数，因此不会写入遥感特征张量；但月度分类模型需要知道
    当前记录处于生长季的哪个阶段。仍然禁止动态选择其他数值列，避免把规则标签、
    规则置信度或最终汇总标签错误地喂给模型，造成标签信息泄漏。
    """
    model_features = [*MODEL_CONTEXT_FEATURES, *BUSINESS_FEATURE_ORDER]
    missing = [col for col in model_features if col not in df.columns]
    if missing:
        raise ValueError(f"阈值分割结果缺少模型输入字段：{missing}")
    non_numeric = [
        col for col in model_features if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise ValueError(f"下列模型输入字段不是数值列：{non_numeric}")
    return model_features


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
    gold[ID_COL] = _normalize_ids(gold[ID_COL])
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


def split_gold_samples(gold: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按地块稳定划分黄金训练集和冠军验证集。

    同一地块的所有月份必须在同一侧，防止同一地块的光谱特征同时出现在训练集
    和验证集中，导致冠军评估虚高。哈希划分对后续新增样本也是稳定的。
    """
    if gold.empty:
        return gold.copy(), gold.copy()

    ratio = float(CONFIG.get("champion", "validation_ratio"))
    if not 0.0 <= ratio < 1.0:
        raise ValueError("冠军验证集比例必须满足 0 <= ratio < 1。")
    if ratio <= 0.0:
        return gold.copy(), gold.iloc[0:0].copy()

    def hash_fraction(parcel_id: object) -> float:
        digest = hashlib.sha256(str(parcel_id).encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") / float(2**64)

    validation_parcels = {
        parcel_id
        for parcel_id in gold[ID_COL].drop_duplicates().tolist()
        if hash_fraction(parcel_id) < ratio
    }
    is_validation = gold[ID_COL].isin(validation_parcels)
    return gold.loc[~is_validation].copy(), gold.loc[is_validation].copy()


def make_rule_pool(source: pd.DataFrame, gold_keys: set[str]) -> pd.DataFrame:
    init_conf = CONFIG.get("self_training", "init_conf")
    rule = source[
        source[SOURCE_VALID_COL]
        & source[MONTH_COL].isin(TRAIN_MONTHS)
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


def predict_probability_matrix(
    model: Pipeline,
    df: pd.DataFrame,
    features: list[str],
) -> np.ndarray:
    """按固定 0/1/2/3 顺序返回概率，便于跨版本模型公平比较。"""
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"冠军模型所需特征已缺失：{missing}")

    raw_proba = model.predict_proba(df[features])
    classes = model.named_steps["rf"].classes_.astype(int)
    full_proba = np.zeros((len(df), len(LABEL_VALUES)), dtype=float)
    for raw_index, label in enumerate(classes):
        if int(label) in LABEL_VALUES:
            full_proba[:, LABEL_VALUES.index(int(label))] = raw_proba[:, raw_index]
    row_sum = full_proba.sum(axis=1, keepdims=True)
    return np.divide(
        full_proba,
        row_sum,
        out=np.full_like(full_proba, 1.0 / len(LABEL_VALUES)),
        where=row_sum > EPS,
    )


def evaluate_model(
    model: Pipeline,
    features: list[str],
    validation: pd.DataFrame,
) -> dict:
    """只在未参与训练的黄金验证样本上计算冠军晋级指标。"""
    y_true = validation[LABEL_COL].astype(int).to_numpy()
    proba = predict_probability_matrix(model, validation, features)
    y_pred = np.asarray(LABEL_VALUES, dtype=int)[np.argmax(proba, axis=1)]
    recalls = recall_score(
        y_true,
        y_pred,
        labels=LABEL_VALUES,
        average=None,
        zero_division=0,
    )
    return {
        "rows": int(len(validation)),
        "class_counts": {
            str(label): int((y_true == label).sum()) for label in LABEL_VALUES
        },
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABEL_VALUES,
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": float(log_loss(y_true, np.clip(proba, EPS, 1.0), labels=LABEL_VALUES)),
        "recall": {
            str(label): float(recalls[index]) for index, label in enumerate(LABEL_VALUES)
        },
    }


def validation_is_ready(validation: pd.DataFrame) -> tuple[bool, str]:
    """验证样本不足时不做形式化晋级，避免用极少样本误判模型优劣。"""
    min_rows = int(CONFIG.get("champion", "min_validation_rows"))
    min_per_class = int(CONFIG.get("champion", "min_validation_per_class"))
    if len(validation) < min_rows:
        return False, f"validation_rows<{min_rows}"
    counts = validation[LABEL_COL].value_counts()
    sparse = [label for label in LABEL_VALUES if int(counts.get(label, 0)) < min_per_class]
    if sparse:
        return False, f"validation_class_too_small:{','.join(map(str, sparse))}"
    return True, "ready"


def load_champion_bundle() -> tuple[str | None, dict | None]:
    """读取当前正式冠军；latest_run 仍仅表示最近一次候选运行。"""
    pointer = CONFIG.iter_selftrain_dir / "champion_run.txt"
    if not pointer.exists():
        return None, None
    run_name = pointer.read_text(encoding="utf-8").strip()
    model_path = CONFIG.iter_selftrain_dir / run_name / "iter_model.pkl"
    if not run_name or not model_path.exists():
        print(f"[冠军] 指针无效，找不到模型：{model_path}")
        return None, None
    try:
        with model_path.open("rb") as f:
            bundle = pickle.load(f)
    except (
        OSError,
        pickle.PickleError,
        EOFError,
        ModuleNotFoundError,
        AttributeError,
        ValueError,
    ) as exc:
        print(f"[冠军] 模型读取失败，将当前候选作为新的基线：{exc}")
        return None, None
    return run_name, bundle


def decide_champion_promotion(
    candidate_model: Pipeline,
    candidate_features: list[str],
    validation: pd.DataFrame,
    previous_run: str | None,
    previous_bundle: dict | None,
) -> dict:
    """比较候选和冠军；只有主要指标改善且少数类没有明显退化才晋级。"""
    ready, ready_reason = validation_is_ready(validation)
    decision: dict = {
        "config": dict(CONFIG._settings["champion"]),
        "previous_champion": previous_run,
        "validation_ready": ready,
        "validation_reason": ready_reason,
        "promoted": False,
        "reason": "",
        "candidate": None,
        "champion": None,
        "deltas": None,
    }

    if not validation.empty:
        decision["candidate"] = evaluate_model(candidate_model, candidate_features, validation)

    if previous_bundle is None:
        decision["promoted"] = True
        decision["reason"] = "bootstrap_first_champion"
        return decision

    previous_features = list(previous_bundle.get("features", []))
    if previous_features != list(candidate_features):
        # 特征口径发生变化时，旧模型不能再作为正式基线。尤其是旧版曾把规则结果
        # 字段误当作特征，继续保留会让后续候选与一个存在标签泄漏的模型比较。
        decision["promoted"] = True
        decision["reason"] = "previous_champion_incompatible:feature_schema"
        return decision

    if not ready:
        decision["reason"] = "keep_champion_until_validation_ready"
        return decision

    try:
        champion_metrics = evaluate_model(
            previous_bundle["model"],
            list(previous_bundle["features"]),
            validation,
        )
    except (KeyError, ValueError) as exc:
        decision["promoted"] = True
        decision["reason"] = f"previous_champion_incompatible:{exc}"
        return decision

    candidate_metrics = decision["candidate"]
    assert candidate_metrics is not None
    decision["champion"] = champion_metrics
    macro_gain = candidate_metrics["macro_f1"] - champion_metrics["macro_f1"]
    loss_rise = candidate_metrics["log_loss"] - champion_metrics["log_loss"]
    recall_deltas = {
        str(label): candidate_metrics["recall"][str(label)]
        - champion_metrics["recall"][str(label)]
        for label in LABEL_VALUES
    }
    minority_gain = (recall_deltas["1"] + recall_deltas["2"]) / 2.0
    decision["deltas"] = {
        "macro_f1": float(macro_gain),
        "log_loss": float(loss_rise),
        "minority_recall_mean": float(minority_gain),
        "recall": {key: float(value) for key, value in recall_deltas.items()},
    }

    cfg = CONFIG._settings["champion"]
    improved = macro_gain >= float(cfg["min_macro_f1_gain"]) or (
        macro_gain >= -float(cfg["max_macro_f1_drop"])
        and minority_gain >= float(cfg["min_minority_recall_gain"])
    )
    protected = (
        recall_deltas["1"] >= -float(cfg["max_minority_recall_drop"])
        and recall_deltas["2"] >= -float(cfg["max_minority_recall_drop"])
        and loss_rise <= float(cfg["max_log_loss_rise"])
    )
    decision["promoted"] = bool(improved and protected)
    decision["reason"] = "metrics_improved" if decision["promoted"] else "metrics_not_better"
    return decision


def add_champion_drift(
    pred_df: pd.DataFrame,
    previous_bundle: dict | None,
    current_features: list[str],
) -> pd.DataFrame:
    """加入新旧模型分歧；分歧大说明模型边界不稳定，适合优先人工核查。"""
    if previous_bundle is None:
        return pred_df
    out = pred_df.copy()
    previous_features = list(previous_bundle.get("features", []))
    if previous_features != list(current_features):
        print("[主动学习] 冠军与候选特征口径不同，本次不计算模型分歧。")
        return pred_df
    try:
        previous_proba = predict_probability_matrix(
            previous_bundle["model"],
            out,
            previous_features,
        )
    except (KeyError, ValueError) as exc:
        print(f"[主动学习] 无法计算冠军分歧，本次跳过该分项：{exc}")
        return pred_df

    current_cols = [f"p{label}_{LABEL_NAMES[label]}" for label in LABEL_VALUES]
    current_proba = np.clip(out[current_cols].to_numpy(dtype=float), EPS, 1.0)
    current_proba /= current_proba.sum(axis=1, keepdims=True)
    previous_proba = np.clip(previous_proba, EPS, 1.0)
    mixture = 0.5 * (current_proba + previous_proba)
    js_divergence = 0.5 * (
        (current_proba * np.log(current_proba / mixture)).sum(axis=1)
        + (previous_proba * np.log(previous_proba / mixture)).sum(axis=1)
    ) / np.log(2.0)

    previous_index = np.argmax(previous_proba, axis=1)
    out["prv_lbl"] = np.asarray(LABEL_VALUES, dtype=int)[previous_index]
    out["prv_conf"] = previous_proba[np.arange(len(out)), previous_index]
    label_changed = (out["prv_lbl"].astype(int) != out["pred_lbl"].astype(int)).astype(float)
    out["al_drift"] = np.clip(0.5 * label_changed + 0.5 * js_divergence, 0.0, 1.0)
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


def month_coverage_summary(df: pd.DataFrame) -> dict:
    """汇总 4-10 月覆盖率，写入指标文件便于以后快速发现缺月回归。"""
    expected_months = set(TRAIN_MONTHS)
    parcel_months = df.groupby(ID_COL)[MONTH_COL].agg(lambda values: set(map(int, values)))
    incomplete = parcel_months.map(lambda months: months != expected_months)
    return {
        "rows": int(len(df)),
        "parcels": int(len(parcel_months)),
        "expected_rows": int(len(parcel_months) * len(TRAIN_MONTHS)),
        "complete_parcels": int((~incomplete).sum()),
        "incomplete_parcels": int(incomplete.sum()),
        "month_rows": {
            str(month): int((df[MONTH_COL] == month).sum()) for month in TRAIN_MONTHS
        },
    }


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
    src_valid = out[SOURCE_VALID_COL].fillna(False).astype(bool)
    # 规则元数据缺失时不能计算“规则与模型冲突”，但该行必须保留并人工核查。
    conflict = src_valid & out["src_lbl"].ne(out["pred_lbl"])
    source_missing = ~src_valid
    low_model = (out["mdl_conf"] < model_conf) | (out["p_margin"] < model_margin)
    not_train = ~out["row_key"].isin(train_keys)
    out["need_chk"] = source_missing | conflict | low_model | not_train
    out["chk_rsn"] = ""
    out.loc[conflict, "chk_rsn"] = "conflict"
    out.loc[~conflict & low_model, "chk_rsn"] = "lowmdl"
    out.loc[~conflict & ~low_model & not_train, "chk_rsn"] = "unused"
    # srcmiss 优先级最高：无论模型概率多高，都不能掩盖该月没有有效规则置信度。
    out.loc[source_missing, "chk_rsn"] = "srcmiss"
    out.loc[~out["need_chk"], "chk_rsn"] = "ok"
    return out


def _active_learning_weights(include_drift: bool = True) -> dict[str, float]:
    """读取并归一化主动学习权重，避免人工配置时必须精确凑成 1。"""
    cfg = CONFIG._settings["active_learning"]
    weights = {
        "entropy": float(cfg["entropy_weight"]),
        "margin": float(cfg["margin_weight"]),
        "conflict": float(cfg["conflict_weight"]),
        "rarity": float(cfg["rarity_weight"]),
        "quality": float(cfg["quality_weight"]),
    }
    if include_drift:
        weights["drift"] = float(cfg["drift_weight"])
    if any(value < 0 for value in weights.values()):
        raise ValueError("主动学习评分权重不能为负数，请检查 NONAGRI_AL_*_W 配置。")
    total = sum(weights.values())
    if total <= EPS:
        raise ValueError("主动学习评分权重之和必须大于 0。")
    return {name: value / total for name, value in weights.items()}


def score_active_learning_pool(
    pred_df: pd.DataFrame,
    train_df: pd.DataFrame,
    gold_keys: set[str],
) -> pd.DataFrame:
    """计算未人工确认样本的标注价值分数，分数越高越应优先核查。

    主动学习的核心是优先标注模型最拿不准、规则与模型有冲突、且当前训练集
    覆盖较少的月-类别组合。影像质量只作为“是否容易可靠判读”的加分项，
    避免把大量低质量影像推给人工却无法得到可信标签。
    """
    pool = pred_df[
        pred_df[MONTH_COL].isin(TRAIN_MONTHS)
        & (~pred_df["row_key"].isin(gold_keys))
    ].copy()
    if pool.empty:
        return pool

    prob_cols = [f"p{label}_{LABEL_NAMES[label]}" for label in LABEL_VALUES]
    probs = pool[prob_cols].to_numpy(dtype=float)
    probs = np.clip(probs, EPS, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)

    # 归一化熵：四类概率越接近，值越接近 1，说明一次人工标注的信息增益越大。
    pool["al_ent"] = -(probs * np.log(probs)).sum(axis=1) / np.log(len(LABEL_VALUES))
    # 前两类概率差越小，模型越难决策，因此用 1-margin 表示边界不确定性。
    pool["al_munc"] = 1.0 - pool["p_margin"].astype(float).clip(0.0, 1.0)
    valid_label = pool["src_lbl"].isin(LABEL_VALUES)
    pool["al_dis"] = (
        valid_label & pool["src_lbl"].ne(pool["pred_lbl"])
    ).astype(float)

    # 稀缺度按“月份 + 模型预测类别”计算。当前训练池中越少的组合，越值得补标。
    group_counts = train_df.groupby([MONTH_COL, LABEL_COL]).size()
    month_max = group_counts.groupby(level=0).max().to_dict()
    group_keys = pd.MultiIndex.from_arrays(
        [pool[MONTH_COL].astype(int), pool["pred_lbl"].astype(int)]
    )
    counts = group_counts.reindex(group_keys, fill_value=0).to_numpy(dtype=float)
    max_counts = pool[MONTH_COL].map(month_max).fillna(0).to_numpy(dtype=float)
    rarity = np.ones(len(pool), dtype=float)
    has_training_group = max_counts > 0
    rarity[has_training_group] = 1.0 - np.sqrt(
        counts[has_training_group] / max_counts[has_training_group]
    )
    pool["al_rare"] = np.clip(rarity, 0.0, 1.0)

    if "q_score" in pool.columns:
        quality = pd.to_numeric(pool["q_score"], errors="coerce").fillna(0.5)
        pool["al_qual"] = quality.clip(0.0, 1.0)
    else:
        # 旧版输入没有 q_score 时不惩罚样本，保持向后兼容。
        pool["al_qual"] = 1.0

    has_drift = "al_drift" in pool.columns
    weights = _active_learning_weights(include_drift=has_drift)
    pool["al_score"] = (
        weights["entropy"] * pool["al_ent"]
        + weights["margin"] * pool["al_munc"]
        + weights["conflict"] * pool["al_dis"]
        + weights["rarity"] * pool["al_rare"]
        + weights["quality"] * pool["al_qual"]
    ).clip(0.0, 1.0)
    if has_drift:
        pool["al_score"] = (
            pool["al_score"] + weights["drift"] * pool["al_drift"].clip(0.0, 1.0)
        ).clip(0.0, 1.0)

    # 原因字段让人工知道样本为何排在前面；字段名保持不超过 10 个字符。
    reasons = pd.Series("", index=pool.index, dtype="object")
    reason_masks = [
        (~pool[SOURCE_VALID_COL].fillna(False), "srcmiss"),
        (pool["al_dis"] >= 1.0, "conflict"),
        ((pool["al_ent"] >= 0.60) | (pool["al_munc"] >= 0.80), "uncert"),
        (pool["al_rare"] >= 0.50, "rare"),
    ]
    if has_drift:
        reason_masks.append((pool["al_drift"] >= 0.50, "drift"))
    for mask, label in reason_masks:
        current = reasons.loc[mask]
        reasons.loc[mask] = np.where(current.eq(""), label, current + "+" + label)
    pool["al_rsn"] = reasons.mask(reasons.eq(""), "mixed")
    pool = pool.sort_values(
        ["al_score", "al_ent", "p_margin", "row_key"],
        ascending=[False, False, True, True],
        kind="stable",
    ).reset_index(drop=True)
    pool["al_rank"] = np.arange(1, len(pool) + 1, dtype=int)
    pool["is_query"] = False
    pool["human_lbl"] = pd.Series(pd.NA, index=pool.index, dtype="Int64")
    return pool


def select_active_learning_query(
    pool: pd.DataFrame,
    query_size: int,
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """在高价值候选中兼顾特征差异和月-类别覆盖，避免推送大量重复样本。"""
    if query_size < 0:
        raise ValueError("主动学习推送数量不能小于 0。")
    scored_pool = pool.copy()
    actual_size = min(query_size, len(scored_pool))
    scored_pool["sel_score"] = np.nan
    scored_pool["sel_order"] = pd.Series(pd.NA, index=scored_pool.index, dtype="Int64")
    if actual_size == 0:
        return scored_pool, scored_pool.iloc[0:0].copy()

    cfg = CONFIG._settings["active_learning"]
    multiplier = int(cfg["preselect_multiplier"])
    if multiplier < 1:
        raise ValueError("主动学习预选倍数必须大于或等于 1。")
    raw_weights = {
        "value": float(cfg["select_value_weight"]),
        "diversity": float(cfg["select_diversity_weight"]),
        "group": float(cfg["select_group_weight"]),
    }
    if any(value < 0 for value in raw_weights.values()) or sum(raw_weights.values()) <= EPS:
        raise ValueError("主动学习批量选择权重必须非负，且权重之和大于 0。")
    total_weight = sum(raw_weights.values())
    weights = {name: value / total_weight for name, value in raw_weights.items()}

    diverse_size = min(actual_size, int(cfg["diversity_query_cap"]))
    candidate_cap = int(cfg["diversity_candidate_cap"])
    if diverse_size < 1 or candidate_cap < diverse_size:
        raise ValueError("主动学习多样性上限必须大于 0，且候选上限不能小于多样性数量。")
    preselect_size = min(
        len(scored_pool),
        max(diverse_size, min(multiplier * actual_size, candidate_cap)),
    )
    candidates = scored_pool.iloc[:preselect_size].copy()
    matrix = SimpleImputer(strategy="median").fit_transform(candidates[features])
    if matrix.shape[1] > 0:
        matrix = StandardScaler().fit_transform(matrix)

    # 贪心选择同时考虑固有价值、与已选样本的最小特征距离、月-类别重复次数。
    base_value = candidates["al_score"].to_numpy(dtype=float)
    available = np.ones(len(candidates), dtype=bool)
    min_distance = np.ones(len(candidates), dtype=float)
    group_keys = list(zip(candidates[MONTH_COL].astype(int), candidates["pred_lbl"].astype(int)))
    group_selected: dict[tuple[int, int], int] = {}
    selected_local: list[int] = []
    selected_scores: list[float] = []

    for _ in range(diverse_size):
        group_bonus = np.asarray(
            [1.0 / np.sqrt(1.0 + group_selected.get(key, 0)) for key in group_keys],
            dtype=float,
        )
        combined = (
            weights["value"] * base_value
            + weights["diversity"] * min_distance
            + weights["group"] * group_bonus
        )
        combined[~available] = -np.inf
        chosen = int(np.argmax(combined))
        selected_local.append(chosen)
        selected_scores.append(float(combined[chosen]))
        available[chosen] = False
        group_key = group_keys[chosen]
        group_selected[group_key] = group_selected.get(group_key, 0) + 1

        if matrix.shape[1] > 0:
            distance = np.sqrt(np.mean((matrix - matrix[chosen]) ** 2, axis=1))
            normalized_distance = distance / (1.0 + distance)
            min_distance = np.minimum(min_distance, normalized_distance)
        min_distance[~available] = 0.0

    selected_index = candidates.index[np.asarray(selected_local, dtype=int)].tolist()
    # 超大批量先完成有代表性的多样性部分，其余按价值顺序补齐，保证任意数量都可控。
    if actual_size > diverse_size:
        selected_set = set(selected_index)
        fill_index = [index for index in scored_pool.index if index not in selected_set]
        selected_index.extend(fill_index[: actual_size - diverse_size])
        selected_scores.extend(
            scored_pool.loc[selected_index[diverse_size:], "al_score"].astype(float).tolist()
        )
    scored_pool.loc[selected_index, "is_query"] = True
    scored_pool.loc[selected_index, "sel_score"] = selected_scores
    scored_pool.loc[selected_index, "sel_order"] = np.arange(1, actual_size + 1, dtype=int)
    query = scored_pool.loc[selected_index].copy().sort_values("sel_order", kind="stable")
    return scored_pool, query


def make_iteration_summary(pred_df: pd.DataFrame, round_no: int) -> pd.DataFrame:
    """提取每轮对比所需的紧凑字段；完整概率和特征仍保存在 iterN_pred.csv。"""
    prefix = f"i{round_no}"
    summary = pred_df[["row_key"]].copy()
    summary[f"{prefix}_lbl"] = pred_df["pred_lbl"].astype(int)
    summary[f"{prefix}_conf"] = pred_df["mdl_conf"].astype(float)
    summary[f"{prefix}_marg"] = pred_df["p_margin"].astype(float)
    for label in LABEL_VALUES:
        summary[f"{prefix}_p{label}"] = pred_df[f"p{label}_{LABEL_NAMES[label]}"].astype(float)
    return summary


def build_iteration_comparison(
    source: pd.DataFrame,
    summaries: list[tuple[int, pd.DataFrame]],
) -> pd.DataFrame:
    """合并各轮标签和概率，并标记相邻轮次是否发生类别变化。"""
    compare = source[[ID_COL, MONTH_COL, "row_key", "src_lbl", "src_conf"]].copy()
    round_numbers: list[int] = []
    for round_no, summary in summaries:
        compare = compare.merge(summary, on="row_key", how="left", validate="one_to_one")
        round_numbers.append(round_no)

    change_columns: list[str] = []
    for previous, current in zip(round_numbers, round_numbers[1:]):
        column = f"chg_{previous}{current}"
        compare[column] = compare[f"i{previous}_lbl"] != compare[f"i{current}_lbl"]
        change_columns.append(column)
    if change_columns:
        compare["chg_cnt"] = compare[change_columns].sum(axis=1).astype(int)
        compare["chg_any"] = compare["chg_cnt"] > 0
    else:
        compare["chg_cnt"] = 0
        compare["chg_any"] = False
    return compare


def parse_args() -> argparse.Namespace:
    def nonnegative_int(value: str) -> int:
        try:
            parsed = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("推送数量必须是整数。") from exc
        if parsed < 0:
            raise argparse.ArgumentTypeError("推送数量不能小于 0。")
        return parsed

    parser = argparse.ArgumentParser(description="迭代自训练与主动学习样本推送")
    parser.add_argument(
        "--query-size",
        type=nonnegative_int,
        default=None,
        help="本次推送给人工核查的主动学习样本数；不填写时读取项目配置。",
    )
    return parser.parse_args()


def main(query_size: int | None = None) -> None:
    requested_size = (
        int(CONFIG.get("active_learning", "query_size"))
        if query_size is None
        else int(query_size)
    )
    if requested_size < 0:
        raise ValueError("主动学习推送数量不能小于 0。")

    errors = CONFIG.validate_for_self_training()
    if errors:
        raise FileNotFoundError(CONFIG.format_errors("迭代自训练输入不完整：", errors))

    CONFIG.ensure_runtime_dirs()
    run_id, run_dir = next_run_dir(CONFIG.iter_selftrain_dir)
    cfg = CONFIG._settings["self_training"]
    print(f"[版本] 本次运行编号：run_{run_id:03d}")
    print(f"[输出] 本次结果目录：{run_dir}")
    print(f"[读取] 阈值分割结果：{CONFIG.threshold_result_csv}")
    if FEATURE_SET == "fusion":
        print(
            f"[读取] 多源特征版本：{CONFIG.feature_run_id or '手动指定路径'}；"
            f"长表：{CONFIG.feature_long_csv}"
        )
    source = clean_source(read_csv(CONFIG.threshold_result_csv))
    source = attach_multisource_features(source)
    features = feature_columns(source)
    source_coverage = month_coverage_summary(source)
    if source_coverage["incomplete_parcels"]:
        raise RuntimeError(f"月份补齐失败：{source_coverage}")
    print(
        f"[汇总] {source_coverage['parcels']} 个地块 × {len(TRAIN_MONTHS)} 个月 = "
        f"{source_coverage['rows']} 行；规则元数据有效 "
        f"{int(source[SOURCE_VALID_COL].sum())} 行，需保留核查 "
        f"{int((~source[SOURCE_VALID_COL]).sum())} 行。"
    )
    print(
        f"[特征] 使用 {len(features)} 个模型输入字段："
        f"{len(BUSINESS_FEATURE_ORDER)} 维遥感特征 + month；模式={FEATURE_SET}。"
    )
    print(f"[字段] {', '.join(features)}")
    previous_champion_run, previous_champion_bundle = load_champion_bundle()
    if previous_champion_run:
        print(f"[冠军] 当前正式冠军：{previous_champion_run}")
    else:
        print("[冠军] 尚无正式冠军，本次候选完成后将建立首个冠军基线。")

    gold = load_gold_samples(source, features)
    gold_keys = set(gold["row_key"].tolist()) if not gold.empty else set()
    gold_train, gold_validation = split_gold_samples(gold)
    train_pool = make_rule_pool(source, gold_keys)
    if not gold_train.empty:
        gold_train_months = gold_train[gold_train[MONTH_COL].isin(TRAIN_MONTHS)].copy()
        train_pool = pd.concat([train_pool, gold_train_months], ignore_index=True)

    if train_pool.empty:
        raise ValueError("初始训练集为空，请降低 init_conf 或加入黄金样本。")

    metrics: dict = {
        "config": cfg,
        "source_rows": int(len(source)),
        "source_rule_valid_rows": int(source[SOURCE_VALID_COL].sum()),
        "source_rule_missing_rows": int((~source[SOURCE_VALID_COL]).sum()),
        "source_grid_filled_rows": int(source[ROW_FILLED_COL].sum()),
        "source_coverage": source_coverage,
        "feature_count": int(len(features)),
        "feature_set": FEATURE_SET,
        "feature_run_id": CONFIG.feature_run_id,
        "feature_long_csv": str(CONFIG.feature_long_csv) if FEATURE_SET == "fusion" else None,
        "business_feature_count": int(len(BUSINESS_FEATURE_ORDER)),
        "context_features": list(MODEL_CONTEXT_FEATURES),
        "features": features,
        "gold_rows": int(len(gold)),
        "gold_train_rows": int(len(gold_train)),
        "gold_validation_rows": int(len(gold_validation)),
        "train_months": TRAIN_MONTHS,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "iterations": [],
    }

    prev_conf = float(cfg["init_conf"])
    pseudo_weights = list(cfg["pseudo_weights"])
    iteration_summaries: list[tuple[int, pd.DataFrame]] = []
    last_round_pred = pd.DataFrame()

    # 先训练初始模型用于第一轮筛选。每轮接收伪标签后再训练一次结果模型；
    # 该结果模型直接沿用到下一轮筛选，因此总训练次数与原流程相同。
    print("[初始] 使用高置信规则样本和黄金训练样本建立第一轮筛选模型。")
    current_model, current_balanced = fit_model(train_pool, features, 1)

    for round_no, current_conf in enumerate(cfg["iter_confs"], start=1):
        print(f"[迭代 {round_no}] 当前候选阈值区间：{current_conf} <= conf < {prev_conf}")
        train_keys = set(train_pool["row_key"].tolist())
        candidate = source[
            source[SOURCE_VALID_COL]
            & source[MONTH_COL].isin(TRAIN_MONTHS)
            & (source[CONF_COL] >= current_conf)
            & (source[CONF_COL] < prev_conf)
            & (~source["row_key"].isin(train_keys))
            & (~source["row_key"].isin(gold_keys))
        ].copy()

        if candidate.empty:
            accepted = candidate
        else:
            pred_candidate = predict_with_meta(current_model, candidate, features)
            pseudo_weight = pseudo_weights[min(round_no - 1, len(pseudo_weights) - 1)]
            accepted = append_pseudo_labels(pred_candidate, round_no, pseudo_weight)
            if not pred_candidate.empty:
                need_check = pred_candidate.loc[~pred_candidate["row_key"].isin(accepted.get("row_key", []))].copy()
                save_csv(need_check, run_dir / f"iter{round_no}_review.csv")

        if not accepted.empty:
            train_pool = pd.concat([train_pool, accepted], ignore_index=True)
        save_csv(accepted, run_dir / f"iter{round_no}_accepted.csv")
        save_csv(train_pool, run_dir / f"iter{round_no}_train.csv")

        # 本轮结果必须反映“本轮新样本已经加入”后的模型，而不是加入前的筛选模型。
        result_model, result_balanced = fit_model(train_pool, features, round_no + 1)
        round_pred = predict_with_meta(result_model, source, features)
        round_pred = mark_final_check(round_pred, set(train_pool["row_key"].tolist()))
        save_csv(round_pred, run_dir / f"iter{round_no}_pred.csv")
        iteration_summaries.append((round_no, make_iteration_summary(round_pred, round_no)))
        last_round_pred = round_pred

        metrics["iterations"].append(
            {
                "round": round_no,
                "threshold": float(current_conf),
                "candidate_rows": int(len(candidate)),
                "accepted_rows": int(len(accepted)),
                "train_rows_after": int(len(train_pool)),
                "train_distribution": source_distribution(train_pool),
                # selector_* 是本轮接收伪标签所用模型；result_* 是本轮完成后的输出模型。
                "balanced_rows": int(len(current_balanced)),
                "balanced_distribution": source_distribution(current_balanced),
                "selector_balanced_rows": int(len(current_balanced)),
                "selector_balanced_distribution": source_distribution(current_balanced),
                "result_balanced_rows": int(len(result_balanced)),
                "result_balanced_distribution": source_distribution(result_balanced),
                "prediction_file": f"iter{round_no}_pred.csv",
            }
        )
        current_model = result_model
        current_balanced = result_balanced
        prev_conf = float(current_conf)

    if last_round_pred.empty:
        # 兼容人工把迭代阈值配置为空列表的情况。
        last_round_pred = predict_with_meta(current_model, source, features)
        last_round_pred = mark_final_check(
            last_round_pred,
            set(train_pool["row_key"].tolist()),
        )

    print("[最终] 复用最后一轮结果模型，生成最终输出和主动学习清单。")
    final_model = current_model
    final_balanced = current_balanced
    final_pred = last_round_pred.copy()
    final_pred = add_champion_drift(final_pred, previous_champion_bundle, features)
    iter_compare = build_iteration_comparison(source, iteration_summaries)
    al_pool = score_active_learning_pool(final_pred, train_pool, gold_keys)
    al_pool, al_query = select_active_learning_query(al_pool, requested_size, features)
    print(
        f"[主动学习] 候选 {len(al_pool)} 条，请求推送 {requested_size} 条，"
        f"本次实际推送 {len(al_query)} 条。"
    )
    champion_decision = decide_champion_promotion(
        final_model,
        features,
        gold_validation,
        previous_champion_run,
        previous_champion_bundle,
    )
    if champion_decision["promoted"]:
        print(f"[冠军] 本次候选晋级：{champion_decision['reason']}")
    else:
        print(
            f"[冠军] 本次候选未晋级，继续使用 {previous_champion_run}："
            f"{champion_decision['reason']}"
        )

    save_csv(train_pool, run_dir / "iter_final_train.csv")
    save_csv(final_balanced, run_dir / "iter_final_balanced.csv")
    save_csv(final_pred, run_dir / "iter_final_pred.csv")
    save_csv(iter_compare, run_dir / "iter_compare.csv")
    save_csv(final_pred.loc[final_pred["need_chk"]].copy(), run_dir / "iter_need_check.csv")
    save_csv(al_pool, run_dir / "iter_al_pool.csv")
    save_csv(al_query, run_dir / "iter_al_query.csv")

    metrics["final_train_rows"] = int(len(train_pool))
    metrics["final_train_distribution"] = source_distribution(train_pool)
    metrics["final_balanced_rows"] = int(len(final_balanced))
    metrics["final_balanced_distribution"] = source_distribution(final_balanced)
    metrics["need_check_rows"] = int(final_pred["need_chk"].sum())
    metrics["final_coverage"] = month_coverage_summary(final_pred)
    metrics["active_learning"] = {
        "requested_rows": requested_size,
        "available_rows": int(len(al_pool)),
        "query_rows": int(len(al_query)),
        "weights": _active_learning_weights(include_drift="al_drift" in al_pool.columns),
        "selection": {
            "preselect_multiplier": int(
                CONFIG.get("active_learning", "preselect_multiplier")
            ),
            "value_weight": float(
                CONFIG.get("active_learning", "select_value_weight")
            ),
            "diversity_weight": float(
                CONFIG.get("active_learning", "select_diversity_weight")
            ),
            "group_weight": float(
                CONFIG.get("active_learning", "select_group_weight")
            ),
            "diversity_query_cap": int(
                CONFIG.get("active_learning", "diversity_query_cap")
            ),
            "diversity_candidate_cap": int(
                CONFIG.get("active_learning", "diversity_candidate_cap")
            ),
        },
        "train_months_only": TRAIN_MONTHS,
    }
    metrics["champion"] = champion_decision
    save_artifacts(final_model, features, metrics, run_dir)
    (run_dir / "champion_eval.json").write_text(
        json.dumps(champion_decision, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if champion_decision["promoted"]:
        (CONFIG.iter_selftrain_dir / "champion_run.txt").write_text(
            run_dir.name,
            encoding="utf-8",
        )
        active_champion = run_dir.name
    else:
        active_champion = previous_champion_run
    (CONFIG.iter_selftrain_dir / "champion_status.json").write_text(
        json.dumps(
            {
                "active_champion": active_champion,
                "latest_candidate": run_dir.name,
                "promoted": bool(champion_decision["promoted"]),
                "reason": champion_decision["reason"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (CONFIG.iter_selftrain_dir / "latest_run.txt").write_text(run_dir.name, encoding="utf-8")
    print(f"[完成] 迭代自训练结果目录：{run_dir}")


if __name__ == "__main__":
    args = parse_args()
    main(query_size=args.query_size)
