"""Train ML pipelines and run both Stratified CV and Template-Grouped CV."""

import json
import os
import sys
from typing import Dict, List

import joblib
import numpy as np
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


def prepare_utterance_df(utt_csv: str) -> pd.DataFrame:
    """Load utterance annotations and add prev_text and norm_pos engineered features."""
    df = pd.read_csv(utt_csv)
    df = df.sort_values(["call_id", "utterance_index"]).reset_index(drop=True)

    prev_texts = []
    norm_positions = []
    for cid, grp in df.groupby("call_id", sort=False):
        texts = grp["text"].tolist()
        total = max(1, len(texts) - 1)
        for i in range(len(texts)):
            prev_texts.append(texts[i - 1] if i > 0 else "<START>")
            norm_positions.append(float(i) / float(total))

    df["prev_text"] = prev_texts
    df["norm_pos"] = norm_positions
    return df


def run_cv(
    call_df: pd.DataFrame,
    utt_df: pd.DataFrame,
    conversations: Dict[str, list],
    grouped: bool = False,
) -> Dict[str, dict]:
    """Evaluate Task 1 & Task 2 ML models using out-of-fold call-level cross-validation."""
    # Stratify jointly on (profanity_present, compliance_violation)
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
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        train_cids = set(call_ids[train_idx])
        test_cids = list(call_ids[test_idx])

        train_utts = utt_df[utt_df["call_id"].isin(train_cids)]

        prof_pipe = build_profanity_pipeline()
        prof_pipe.fit(train_utts[["text", "speaker"]], train_utts["is_profane"].values)

        comp_pipe = build_compliance_pipeline()
        comp_pipe.fit(
            train_utts[["text", "prev_text", "speaker", "norm_pos"]],
            train_utts["dialogue_act"].values,
        )

        for cid in test_cids:
            utts = conversations[cid]
            p_res = detect_profanity_ml(utts, call_id=cid, model=prof_pipe)
            c_res = detect_compliance_ml(utts, call_id=cid, model=comp_pipe)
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
    summary = {
        "profanity_overall": compute_binary_metrics(oof_df["gt_profanity"], oof_df["pred_profanity"]),
        "profanity_agent": compute_binary_metrics(oof_df["gt_agent_profanity"], oof_df["pred_agent_profanity"]),
        "profanity_customer": compute_binary_metrics(oof_df["gt_customer_profanity"], oof_df["pred_customer_profanity"]),
        "compliance_violation": compute_binary_metrics(oof_df["gt_compliance"], oof_df["pred_compliance"]),
        "avg_profanity_latency_ms": float(oof_df["profanity_latency_ms"].mean()),
        "avg_compliance_latency_ms": float(oof_df["compliance_latency_ms"].mean()),
    }
    return {"summary": summary, "oof_df": oof_df}


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    call_df = pd.read_csv("data/annotations.csv")
    utt_df = prepare_utterance_df("data/utterance_annotations.csv")
    conversations = load_dataset("Loan_Collection_Conversations")

    print("Running 5-Fold Stratified Cross-Validation (Call-Level)...")
    strat_cv = run_cv(call_df, utt_df, conversations, grouped=False)
    strat_cv["oof_df"].to_csv("outputs/ml_oof_predictions.csv", index=False)

    print("Running 5-Fold Template-Grouped Cross-Validation (Unseen Templates)...")
    group_cv = run_cv(call_df, utt_df, conversations, grouped=True)
    group_cv["oof_df"].to_csv("outputs/ml_grouped_cv_predictions.csv", index=False)

    # Train final production models on full dataset for Streamlit deployment
    prof_final = build_profanity_pipeline()
    prof_final.fit(utt_df[["text", "speaker"]], utt_df["is_profane"].values)
    joblib.dump(prof_final, DEFAULT_PROFANITY_MODEL_PATH, compress=3)

    comp_final = build_compliance_pipeline()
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
        "model_sizes_kb": {
            "profanity_pipeline": round(prof_size_kb, 2),
            "compliance_utterance_pipeline": round(comp_size_kb, 2),
        },
    }
    with open("outputs/ml_cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(cv_report, f, indent=2)

    print("\n=== ML Cross-Validation Summary ===")
    print(json.dumps(cv_report, indent=2))


if __name__ == "__main__":
    main()
