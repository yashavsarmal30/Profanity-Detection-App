"""Train ML pipelines with nested anti-overfitting tuning and Stratified + Template-Grouped CV."""

import json
import os
import sys
import warnings
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import load_dataset
from src.metrics import compute_binary_metrics
from src.ml_models import (
    DEFAULT_COMPLIANCE_MODEL_PATH,
    DEFAULT_PROFANITY_MODEL_PATH,
    build_compliance_pipeline,
    build_profanity_pipeline,
    detect_compliance_ml,
    detect_profanity_ml,
)

warnings.filterwarnings("ignore", category=FutureWarning)


def prepare_utterance_df(utt_csv: str) -> pd.DataFrame:
    """Load utterance annotations and add prev_text and norm_pos engineered features."""
    df = pd.read_csv(utt_csv)
    df = df.sort_values(["call_id", "utterance_index"]).reset_index(drop=True)

    prev_texts = []
    norm_positions = []
    for _cid, grp in df.groupby("call_id", sort=False):
        texts = grp["text"].tolist()
        total = max(1, len(texts) - 1)
        for i in range(len(texts)):
            prev_texts.append(texts[i - 1] if i > 0 else "<START>")
            norm_positions.append(float(i) / float(total))

    df["prev_text"] = prev_texts
    df["norm_pos"] = norm_positions
    return df


def _score_profanity_split(
    probs_by_call: Dict[str, List[Tuple[str, float]]],
    call_subset: pd.DataFrame,
    threshold: float,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    gt_all, pred_all = [], []
    gt_cust, pred_cust = [], []
    for _, row in call_subset.iterrows():
        cid = row["call_id"]
        turns = probs_by_call[cid]
        ag = any(spk == "Agent" and p >= threshold for spk, p in turns)
        cu = any(spk == "Customer" and p >= threshold for spk, p in turns)
        gt_all.append(int(row["profanity_present"]))
        pred_all.append(int(ag or cu))
        gt_cust.append(int(row["customer_profanity"]))
        pred_cust.append(int(cu))
    return compute_binary_metrics(gt_all, pred_all), compute_binary_metrics(gt_cust, pred_cust)


def _predict_profanity_grouped(pipe, utt_subset: pd.DataFrame) -> Dict[str, List[Tuple[str, float]]]:
    probs = pipe.predict_proba(utt_subset[["text"]])[:, 1]
    grouped: Dict[str, List[Tuple[str, float]]] = {}
    for cid, spk, p in zip(utt_subset["call_id"].values, utt_subset["speaker"].values, probs):
        grouped.setdefault(cid, []).append((spk, float(p)))
    return grouped


def _score_compliance_split(
    acts_by_call: Dict[str, List[Tuple[str, str, float, float, float]]],
    call_subset: pd.DataFrame,
    disclosure_threshold: float,
    verif_threshold: float,
) -> Dict[str, float]:
    gt_comp, pred_comp = [], []
    for _, row in call_subset.iterrows():
        cid = row["call_id"]
        vreq = False
        vdone = False
        viol = False
        for spk, pred_act, p_req, p_resp, p_disc in acts_by_call[cid]:
            if spk == "Agent":
                if p_disc >= disclosure_threshold and pred_act == "FINANCIAL_DISCLOSURE" and not vdone:
                    viol = True
                if p_req >= verif_threshold and (pred_act == "VERIFICATION_REQUEST" or p_req >= 0.40):
                    vreq = True
            elif spk == "Customer":
                if vreq and not vdone and p_resp >= verif_threshold:
                    vdone = True
        gt_comp.append(int(row["compliance_violation"]))
        pred_comp.append(int(viol))
    return compute_binary_metrics(gt_comp, pred_comp)


def _predict_compliance_grouped(
    pipe, utt_subset: pd.DataFrame
) -> Dict[str, List[Tuple[str, str, float, float, float]]]:
    probs = pipe.predict_proba(utt_subset[["text", "prev_text", "speaker", "norm_pos"]])
    classes = list(pipe.classes_)
    i_req = classes.index("VERIFICATION_REQUEST")
    i_resp = classes.index("VERIFICATION_RESPONSE")
    i_disc = classes.index("FINANCIAL_DISCLOSURE")
    grouped: Dict[str, List[Tuple[str, str, float, float, float]]] = {}
    for cid, spk, row_p in zip(utt_subset["call_id"].values, utt_subset["speaker"].values, probs):
        pred_act = classes[int(row_p.argmax())]
        grouped.setdefault(cid, []).append(
            (spk, pred_act, float(row_p[i_req]), float(row_p[i_resp]), float(row_p[i_disc]))
        )
    return grouped


def _score_profanity_oof(
    fold_preds: List[Tuple[Dict[str, List[Tuple[str, float]]], Dict[str, List[Tuple[str, float]]], pd.DataFrame, pd.DataFrame]],
    threshold: float,
) -> Tuple[float, float]:
    """Compute inner train and concatenated OOF validation macro-F1 without zero-positive fold distortion."""
    tr_f1s = []
    va_gt_all, va_pr_all = [], []
    va_gt_cust, va_pr_cust = [], []

    for tr_p, te_p, tr_calls, te_calls in fold_preds:
        tr_all, tr_cust = _score_profanity_split(tr_p, tr_calls, threshold)
        tr_f1s.append(0.5 * (tr_all["f1"] + tr_cust["f1"]))
        for _, row in te_calls.iterrows():
            turns = te_p[row["call_id"]]
            ag = any(spk == "Agent" and p >= threshold for spk, p in turns)
            cu = any(spk == "Customer" and p >= threshold for spk, p in turns)
            va_gt_all.append(int(row["profanity_present"]))
            va_pr_all.append(int(ag or cu))
            va_gt_cust.append(int(row["customer_profanity"]))
            va_pr_cust.append(int(cu))

    va_all = compute_binary_metrics(va_gt_all, va_pr_all)
    va_cust = compute_binary_metrics(va_gt_cust, va_pr_cust)
    return float(sum(tr_f1s) / len(tr_f1s)), 0.5 * (va_all["f1"] + va_cust["f1"])


def _score_compliance_oof(
    fold_preds: List[Tuple[Dict[str, List[Tuple[str, str, float, float, float]]], Dict[str, List[Tuple[str, str, float, float, float]]], pd.DataFrame, pd.DataFrame]],
    disclosure_threshold: float,
    verif_threshold: float,
) -> Tuple[float, float]:
    """Compute inner train and concatenated OOF validation F1 for Task 2."""
    tr_f1s = []
    va_gt, va_pr = [], []

    for tr_p, te_p, tr_calls, te_calls in fold_preds:
        tr_m = _score_compliance_split(tr_p, tr_calls, disclosure_threshold, verif_threshold)
        tr_f1s.append(tr_m["f1"])
        for _, row in te_calls.iterrows():
            vreq = False
            vdone = False
            viol = False
            for spk, pred_act, p_req, p_resp, p_disc in te_p[row["call_id"]]:
                if spk == "Agent":
                    if p_disc >= disclosure_threshold and pred_act == "FINANCIAL_DISCLOSURE" and not vdone:
                        viol = True
                    if p_req >= verif_threshold and (pred_act == "VERIFICATION_REQUEST" or p_req >= 0.40):
                        vreq = True
                elif spk == "Customer":
                    if vreq and not vdone and p_resp >= verif_threshold:
                        vdone = True
            va_gt.append(int(row["compliance_violation"]))
            va_pr.append(int(viol))

    va_m = compute_binary_metrics(va_gt, va_pr)
    return float(sum(tr_f1s) / len(tr_f1s)), va_m["f1"]


def tune_profanity_hyperparams(
    sub_call_df: pd.DataFrame,
    sub_utt_df: pd.DataFrame,
    n_splits: int = 4,
) -> Dict[str, Any]:
    """Tune Task 1 regularization and threshold using inner Template-Grouped CV.

    Selects the configuration that maximizes validation F1 while penalizing any
    train-vs-validation generalization gap (tie-breaking toward stronger regularization).
    """
    n_groups = int(sub_call_df["pattern_id"].nunique())
    k = min(n_splits, n_groups)
    joint_y = sub_call_df["profanity_present"].astype(str) + "_" + sub_call_df["compliance_violation"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=k)
    splits = list(splitter.split(sub_call_df["call_id"].values, joint_y, sub_call_df["pattern_id"].values))

    c_grid = [0.25, 0.5, 1.0, 2.0]
    min_df_grid = [2, 1]
    th_grid = [0.50, 0.45]

    best_score = -1.0
    best_cfg: Dict[str, Any] = {"c_reg": 0.5, "min_df": 2, "threshold": 0.50}
    candidates: List[Dict[str, Any]] = []

    for c_reg in c_grid:
        for min_df in min_df_grid:
            fold_preds = []
            for tr_idx, te_idx in splits:
                tr_calls = sub_call_df.iloc[tr_idx]
                te_calls = sub_call_df.iloc[te_idx]
                tr_cids = set(tr_calls["call_id"])
                te_cids = set(te_calls["call_id"])
                tr_utts = sub_utt_df[sub_utt_df["call_id"].isin(tr_cids)]
                te_utts = sub_utt_df[sub_utt_df["call_id"].isin(te_cids)]
                pipe = build_profanity_pipeline(c_reg=c_reg, ngram_range=(1, 2), min_df=min_df)
                pipe.fit(tr_utts[["text"]], tr_utts["is_profane"].values)
                fold_preds.append(
                    (
                        _predict_profanity_grouped(pipe, tr_utts),
                        _predict_profanity_grouped(pipe, te_utts),
                        tr_calls,
                        te_calls,
                    )
                )

            for th in th_grid:
                mean_tr, mean_val = _score_profanity_oof(fold_preds, th)
                gap = max(0.0, mean_tr - mean_val)
                obj = mean_val - 0.15 * gap - 0.001 * c_reg + 0.0005 * min_df
                candidates.append(
                    {
                        "c_reg": c_reg,
                        "min_df": min_df,
                        "threshold": th,
                        "inner_train_f1": round(mean_tr, 4),
                        "inner_val_f1": round(mean_val, 4),
                        "gap": round(gap, 4),
                        "objective": round(obj, 5),
                    }
                )
                if obj > best_score:
                    best_score = obj
                    best_cfg = {
                        "c_reg": c_reg,
                        "min_df": min_df,
                        "threshold": th,
                        "inner_train_f1": round(mean_tr, 4),
                        "inner_val_f1": round(mean_val, 4),
                        "gap": round(gap, 4),
                    }

    return {"best": best_cfg, "num_candidates": len(candidates)}


def tune_compliance_hyperparams(
    sub_call_df: pd.DataFrame,
    sub_utt_df: pd.DataFrame,
    n_splits: int = 4,
) -> Dict[str, Any]:
    """Tune Task 2 regularization and state thresholds using inner Template-Grouped CV."""
    n_groups = int(sub_call_df["pattern_id"].nunique())
    k = min(n_splits, n_groups)
    joint_y = sub_call_df["profanity_present"].astype(str) + "_" + sub_call_df["compliance_violation"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=k)
    splits = list(splitter.split(sub_call_df["call_id"].values, joint_y, sub_call_df["pattern_id"].values))

    c_grid = [0.25, 0.5, 1.0, 2.5]
    th_grid = [(0.40, 0.35), (0.45, 0.35), (0.45, 0.45)]

    best_score = -1.0
    best_cfg: Dict[str, Any] = {
        "c_reg": 0.5,
        "disclosure_threshold": 0.40,
        "verif_threshold": 0.35,
    }
    candidates: List[Dict[str, Any]] = []

    for c_reg in c_grid:
        fold_preds = []
        for tr_idx, te_idx in splits:
            tr_calls = sub_call_df.iloc[tr_idx]
            te_calls = sub_call_df.iloc[te_idx]
            tr_cids = set(tr_calls["call_id"])
            te_cids = set(te_calls["call_id"])
            tr_utts = sub_utt_df[sub_utt_df["call_id"].isin(tr_cids)]
            te_utts = sub_utt_df[sub_utt_df["call_id"].isin(te_cids)]
            pipe = build_compliance_pipeline(c_reg=c_reg, ngram_range=(1, 2), min_df=1)
            pipe.fit(
                tr_utts[["text", "prev_text", "speaker", "norm_pos"]],
                tr_utts["dialogue_act"].values,
            )
            fold_preds.append(
                (
                    _predict_compliance_grouped(pipe, tr_utts),
                    _predict_compliance_grouped(pipe, te_utts),
                    tr_calls,
                    te_calls,
                )
            )

        for disc_th, ver_th in th_grid:
            mean_tr, mean_val = _score_compliance_oof(fold_preds, disc_th, ver_th)
            gap = max(0.0, mean_tr - mean_val)
            obj = mean_val - 0.15 * gap - 0.001 * c_reg
            candidates.append(
                {
                    "c_reg": c_reg,
                    "disclosure_threshold": disc_th,
                    "verif_threshold": ver_th,
                    "inner_train_f1": round(mean_tr, 4),
                    "inner_val_f1": round(mean_val, 4),
                    "gap": round(gap, 4),
                    "objective": round(obj, 5),
                }
            )
            if obj > best_score:
                best_score = obj
                best_cfg = {
                    "c_reg": c_reg,
                    "disclosure_threshold": disc_th,
                    "verif_threshold": ver_th,
                    "inner_train_f1": round(mean_tr, 4),
                    "inner_val_f1": round(mean_val, 4),
                    "gap": round(gap, 4),
                }

    return {"best": best_cfg, "num_candidates": len(candidates)}


def run_cv(
    call_df: pd.DataFrame,
    utt_df: pd.DataFrame,
    conversations: Dict[str, list],
    grouped: bool = False,
) -> Dict[str, Any]:
    """Evaluate Task 1 & Task 2 ML models using nested tuning and out-of-fold CV."""
    joint_y = call_df["profanity_present"].astype(str) + "_" + call_df["compliance_violation"].astype(str)
    call_ids = call_df["call_id"].values
    groups = call_df["pattern_id"].values

    if grouped:
        splitter = StratifiedGroupKFold(n_splits=5)
        splits = list(splitter.split(call_ids, joint_y, groups))
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(splitter.split(call_ids, joint_y))

    oof_rows = []
    train_prof_f1s, train_comp_f1s = [], []
    fold_configs = []

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        train_call_df = call_df.iloc[train_idx].reset_index(drop=True)
        train_cids = set(call_ids[train_idx])
        test_cids = list(call_ids[test_idx])

        train_utts = utt_df[utt_df["call_id"].isin(train_cids)]

        # Nested tuning strictly on the outer training split (zero test leakage)
        p_tune = tune_profanity_hyperparams(train_call_df, train_utts, n_splits=4)["best"]
        c_tune = tune_compliance_hyperparams(train_call_df, train_utts, n_splits=4)["best"]

        prof_pipe = build_profanity_pipeline(
            c_reg=p_tune["c_reg"],
            ngram_range=(1, 2),
            min_df=p_tune["min_df"],
        )
        prof_pipe.fit(train_utts[["text"]], train_utts["is_profane"].values)

        comp_pipe = build_compliance_pipeline(
            c_reg=c_tune["c_reg"],
            ngram_range=(1, 2),
            min_df=1,
        )
        comp_pipe.fit(
            train_utts[["text", "prev_text", "speaker", "norm_pos"]],
            train_utts["dialogue_act"].values,
        )

        # Measure training-split F1 to verify train-vs-val generalization gap
        tr_prof_m, _ = _score_profanity_split(
            _predict_profanity_grouped(prof_pipe, train_utts),
            train_call_df,
            p_tune["threshold"],
        )
        tr_comp_m = _score_compliance_split(
            _predict_compliance_grouped(comp_pipe, train_utts),
            train_call_df,
            c_tune["disclosure_threshold"],
            c_tune["verif_threshold"],
        )
        train_prof_f1s.append(tr_prof_m["f1"])
        train_comp_f1s.append(tr_comp_m["f1"])
        fold_configs.append({"fold": fold_idx, "profanity": p_tune, "compliance": c_tune})

        for cid in test_cids:
            utts = conversations[cid]
            p_res = detect_profanity_ml(
                utts,
                call_id=cid,
                model=prof_pipe,
                threshold=p_tune["threshold"],
            )
            c_res = detect_compliance_ml(
                utts,
                call_id=cid,
                model=comp_pipe,
                disclosure_threshold=c_tune["disclosure_threshold"],
                verif_threshold=c_tune["verif_threshold"],
            )
            gt_row = call_df[call_df["call_id"] == cid].iloc[0]
            oof_rows.append(
                {
                    "call_id": cid,
                    "pattern_id": gt_row["pattern_id"],
                    "fold": fold_idx,
                    "gt_profanity": int(gt_row["profanity_present"]),
                    "pred_profanity": int(p_res.present),
                    "gt_agent_profanity": int(gt_row["agent_profanity"]),
                    "pred_agent_profanity": int(p_res.agent_profanity),
                    "gt_customer_profanity": int(gt_row["customer_profanity"]),
                    "pred_customer_profanity": int(p_res.customer_profanity),
                    "profanity_conf": p_res.confidence,
                    "profanity_latency_ms": p_res.latency_ms,
                    "gt_compliance": int(gt_row["compliance_violation"]),
                    "pred_compliance": int(c_res.violation_present),
                    "compliance_conf": c_res.confidence,
                    "compliance_latency_ms": c_res.latency_ms,
                }
            )

    oof_df = pd.DataFrame(oof_rows).sort_values("call_id").reset_index(drop=True)
    prof_overall_m = compute_binary_metrics(oof_df["gt_profanity"], oof_df["pred_profanity"])
    comp_m = compute_binary_metrics(oof_df["gt_compliance"], oof_df["pred_compliance"])

    mean_tr_prof = float(sum(train_prof_f1s) / len(train_prof_f1s))
    mean_tr_comp = float(sum(train_comp_f1s) / len(train_comp_f1s))

    summary = {
        "profanity_overall": prof_overall_m,
        "profanity_agent": compute_binary_metrics(oof_df["gt_agent_profanity"], oof_df["pred_agent_profanity"]),
        "profanity_customer": compute_binary_metrics(oof_df["gt_customer_profanity"], oof_df["pred_customer_profanity"]),
        "compliance_violation": comp_m,
        "avg_profanity_latency_ms": float(oof_df["profanity_latency_ms"].mean()),
        "avg_compliance_latency_ms": float(oof_df["compliance_latency_ms"].mean()),
        "overfitting_check": {
            "profanity_mean_train_f1": round(mean_tr_prof, 4),
            "profanity_val_f1": round(prof_overall_m["f1"], 4),
            "profanity_train_val_gap": round(mean_tr_prof - prof_overall_m["f1"], 4),
            "compliance_mean_train_f1": round(mean_tr_comp, 4),
            "compliance_val_f1": round(comp_m["f1"], 4),
            "compliance_train_val_gap": round(mean_tr_comp - comp_m["f1"], 4),
        },
        "fold_tuned_configs": fold_configs,
    }
    return {"summary": summary, "oof_df": oof_df}


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    call_df = pd.read_csv("data/annotations.csv")
    utt_df = prepare_utterance_df("data/utterance_annotations.csv")
    conversations = load_dataset("Loan_Collection_Conversations")

    print("Running Nested 5-Fold Stratified Cross-Validation (Call-Level)...")
    strat_cv = run_cv(call_df, utt_df, conversations, grouped=False)
    strat_cv["oof_df"].to_csv("outputs/ml_oof_predictions.csv", index=False)

    print("Running Nested 5-Fold Template-Grouped Cross-Validation (Unseen Templates)...")
    group_cv = run_cv(call_df, utt_df, conversations, grouped=True)
    group_cv["oof_df"].to_csv("outputs/ml_grouped_cv_predictions.csv", index=False)

    # Tune final production hyperparameters on full dataset via 5-Fold StratifiedGroupKFold
    final_p_tune = tune_profanity_hyperparams(call_df, utt_df, n_splits=5)["best"]
    final_c_tune = tune_compliance_hyperparams(call_df, utt_df, n_splits=5)["best"]

    prof_final = build_profanity_pipeline(
        c_reg=final_p_tune["c_reg"],
        ngram_range=(1, 2),
        min_df=final_p_tune["min_df"],
    )
    prof_final.fit(utt_df[["text"]], utt_df["is_profane"].values)
    joblib.dump(prof_final, DEFAULT_PROFANITY_MODEL_PATH, compress=3)

    comp_final = build_compliance_pipeline(
        c_reg=final_c_tune["c_reg"],
        ngram_range=(1, 2),
        min_df=1,
    )
    comp_final.fit(
        utt_df[["text", "prev_text", "speaker", "norm_pos"]],
        utt_df["dialogue_act"].values,
    )
    joblib.dump(comp_final, DEFAULT_COMPLIANCE_MODEL_PATH, compress=3)

    prof_size_kb = os.path.getsize(DEFAULT_PROFANITY_MODEL_PATH) / 1024.0
    comp_size_kb = os.path.getsize(DEFAULT_COMPLIANCE_MODEL_PATH) / 1024.0

    cv_report = {
        "stratified_5fold": strat_cv["summary"],
        "template_grouped_5fold": group_cv["summary"],
        "final_tuned_hyperparameters": {
            "profanity": final_p_tune,
            "compliance": final_c_tune,
        },
        "model_sizes_kb": {
            "profanity_pipeline": round(prof_size_kb, 2),
            "compliance_utterance_pipeline": round(comp_size_kb, 2),
        },
    }
    with open("outputs/ml_cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(cv_report, f, indent=2)

    print("\n=== Fine-Tuned ML Cross-Validation Summary ===")
    print("Final Profanity Hyperparams:", final_p_tune)
    print("Final Compliance Hyperparams:", final_c_tune)
    print("Stratified OOF Overfitting Check:", strat_cv["summary"]["overfitting_check"])
    print("Template-Grouped Overfitting Check:", group_cv["summary"]["overfitting_check"])


if __name__ == "__main__":
    main()
