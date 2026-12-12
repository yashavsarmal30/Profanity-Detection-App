"""Run comparative evaluation across Rule-Based, Machine Learning, and LLM approaches."""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import load_dataset
from src.llm_analyzer import (
    DEFAULT_MODELS,
    detect_compliance_llm,
    detect_profanity_llm,
    resolve_provider_and_key,
)
from src.metrics import compute_binary_metrics
from src.rule_based import detect_compliance_rule_based, detect_profanity_rule_based


def evaluate_rule_based(call_df: pd.DataFrame, conversations: Dict[str, list]) -> pd.DataFrame:
    """Evaluate Rule-Based detectors across all 100 conversations."""
    rows = []
    for _, gt in call_df.iterrows():
        cid = gt["call_id"]
        utts = conversations[cid]
        p_res = detect_profanity_rule_based(utts, call_id=cid)
        c_res = detect_compliance_rule_based(utts, call_id=cid)
        rows.append(
            {
                "call_id": cid,
                "pattern_id": gt["pattern_id"],
                "gt_profanity": int(gt["profanity_present"]),
                "pred_profanity": int(p_res.present),
                "gt_agent_profanity": int(gt["agent_profanity"]),
                "pred_agent_profanity": int(p_res.agent_profanity),
                "gt_customer_profanity": int(gt["customer_profanity"]),
                "pred_customer_profanity": int(p_res.customer_profanity),
                "profanity_conf": p_res.confidence,
                "profanity_latency_ms": p_res.latency_ms,
                "gt_compliance": int(gt["compliance_violation"]),
                "pred_compliance": int(c_res.violation_present),
                "compliance_conf": c_res.confidence,
                "compliance_latency_ms": c_res.latency_ms,
            }
        )
    return pd.DataFrame(rows)


def evaluate_llm(
    call_df: pd.DataFrame,
    conversations: Dict[str, list],
    provider: str = "gemini",
    model: str = None,
    local_model_name: str = DEFAULT_MODELS["local_hf"],
    limit: int = None,
) -> pd.DataFrame:
    """Evaluate LLM detectors across the dataset (or a subset if limit is set)."""
    active_prov, _ = resolve_provider_and_key(provider)
    print(f"Evaluating LLM approach -> requested={provider}, resolved={active_prov} "
          f"({local_model_name if active_prov == 'local_hf' else (model or DEFAULT_MODELS.get(active_prov))})")

    subset = call_df.head(limit) if limit else call_df
    rows = []
    total = len(subset)
    for i, (_, gt) in enumerate(subset.iterrows(), 1):
        cid = gt["call_id"]
        utts = conversations[cid]
        try:
            p_res = detect_profanity_llm(
                utts,
                call_id=cid,
                provider=provider,
                model=model,
                local_model_name=local_model_name,
            )
            p_err = ""
        except Exception as exc:
            p_res = None
            p_err = str(exc)

        try:
            c_res = detect_compliance_llm(
                utts,
                call_id=cid,
                provider=provider,
                model=model,
                local_model_name=local_model_name,
            )
            c_err = ""
        except Exception as exc:
            c_res = None
            c_err = str(exc)

        rows.append(
            {
                "call_id": cid,
                "pattern_id": gt["pattern_id"],
                "provider_used": p_res.metadata.get("provider", active_prov) if p_res else active_prov,
                "model_used": p_res.metadata.get("model", "") if p_res else "",
                "gt_profanity": int(gt["profanity_present"]),
                "pred_profanity": int(p_res.present) if p_res else 0,
                "gt_agent_profanity": int(gt["agent_profanity"]),
                "pred_agent_profanity": int(p_res.agent_profanity) if p_res else 0,
                "gt_customer_profanity": int(gt["customer_profanity"]),
                "pred_customer_profanity": int(p_res.customer_profanity) if p_res else 0,
                "profanity_conf": p_res.confidence if p_res else 0.0,
                "profanity_latency_ms": p_res.latency_ms if p_res else 0.0,
                "profanity_cost_usd": p_res.metadata.get("estimated_cost_usd", 0.0) if p_res else 0.0,
                "profanity_error": p_err,
                "gt_compliance": int(gt["compliance_violation"]),
                "pred_compliance": int(c_res.violation_present) if c_res else 0,
                "compliance_conf": c_res.confidence if c_res else 0.0,
                "compliance_latency_ms": c_res.latency_ms if c_res else 0.0,
                "compliance_cost_usd": c_res.metadata.get("estimated_cost_usd", 0.0) if c_res else 0.0,
                "compliance_error": c_err,
            }
        )
        if i % 10 == 0 or i == total:
            print(f"  LLM progress: {i}/{total} calls evaluated.")
    return pd.DataFrame(rows)


def summarize_approach(name: str, df: pd.DataFrame, cost_col_p: str = None, cost_col_c: str = None) -> List[Dict[str, Any]]:
    """Build comparison rows for all subtasks for one approach."""
    tasks = [
        ("Task 1: Profanity (Overall)", "gt_profanity", "pred_profanity", "profanity_latency_ms", cost_col_p),
        ("Task 1a: Profanity (Agent)", "gt_agent_profanity", "pred_agent_profanity", "profanity_latency_ms", cost_col_p),
        ("Task 1b: Profanity (Customer)", "gt_customer_profanity", "pred_customer_profanity", "profanity_latency_ms", cost_col_p),
        ("Task 2: Compliance Violation", "gt_compliance", "pred_compliance", "compliance_latency_ms", cost_col_c),
    ]
    out = []
    for task_label, gt_col, pred_col, lat_col, cost_col in tasks:
        m = compute_binary_metrics(df[gt_col], df[pred_col])
        avg_lat = float(df[lat_col].mean())
        avg_cost = float(df[cost_col].mean()) if cost_col and cost_col in df.columns else 0.0
        out.append(
            {
                "approach": name,
                "task": task_label,
                "n_calls": len(df),
                **m,
                "avg_latency_ms": round(avg_lat, 3),
                "avg_cost_per_call_usd": round(avg_cost, 6),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all 3 NLP approaches.")
    parser.add_argument("--llm-provider", default="gemini", help="gemini, openai, groq, anthropic, or local_hf")
    parser.add_argument("--llm-model", default=None, help="Optional cloud model override")
    parser.add_argument("--local-hf-model", default=DEFAULT_MODELS["local_hf"], help="HuggingFace model ID for local fallback")
    parser.add_argument("--llm-limit", type=int, default=None, help="Optional limit on calls for LLM eval")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM evaluation and only build Rule-Based + ML metrics")
    parser.add_argument(
        "--use-cached-llm",
        action="store_true",
        help="Reuse existing outputs/llm_predictions.csv instead of calling the LLM API again",
    )
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    call_df = pd.read_csv("data/annotations.csv")
    conversations = load_dataset("Loan_Collection_Conversations")

    rb_df = evaluate_rule_based(call_df, conversations)
    rb_df.to_csv("outputs/rule_based_predictions.csv", index=False)

    ml_strat_df = pd.read_csv("outputs/ml_oof_predictions.csv")
    ml_group_df = pd.read_csv("outputs/ml_grouped_cv_predictions.csv")

    metric_rows: List[Dict[str, Any]] = []
    metric_rows.extend(summarize_approach("Rule-Based (Regex)", rb_df))
    metric_rows.extend(summarize_approach("ML (TF-IDF + LogReg, Stratified 5-Fold)", ml_strat_df))
    metric_rows.extend(summarize_approach("ML (TF-IDF + LogReg, Template-Grouped CV)", ml_group_df))

    detected_ids: Dict[str, Any] = {
        "ground_truth": {
            "agent_profanity_calls": call_df[call_df["agent_profanity"] == 1]["call_id"].tolist(),
            "customer_profanity_calls": call_df[call_df["customer_profanity"] == 1]["call_id"].tolist(),
            "compliance_violation_calls": call_df[call_df["compliance_violation"] == 1]["call_id"].tolist(),
        },
        "rule_based": {
            "agent_profanity_calls": rb_df[rb_df["pred_agent_profanity"] == 1]["call_id"].tolist(),
            "customer_profanity_calls": rb_df[rb_df["pred_customer_profanity"] == 1]["call_id"].tolist(),
            "compliance_violation_calls": rb_df[rb_df["pred_compliance"] == 1]["call_id"].tolist(),
        },
        "ml_stratified_oof": {
            "agent_profanity_calls": ml_strat_df[ml_strat_df["pred_agent_profanity"] == 1]["call_id"].tolist(),
            "customer_profanity_calls": ml_strat_df[ml_strat_df["pred_customer_profanity"] == 1]["call_id"].tolist(),
            "compliance_violation_calls": ml_strat_df[ml_strat_df["pred_compliance"] == 1]["call_id"].tolist(),
        },
    }

    if not args.skip_llm:
        cached_llm_path = "outputs/llm_predictions.csv"
        if args.use_cached_llm and os.path.exists(cached_llm_path):
            llm_df = pd.read_csv(cached_llm_path)
        else:
            llm_df = evaluate_llm(
                call_df,
                conversations,
                provider=args.llm_provider,
                model=args.llm_model,
                local_model_name=args.local_hf_model,
                limit=args.llm_limit,
            )
            llm_df.to_csv(cached_llm_path, index=False)
        prov_label = str(llm_df["provider_used"].iloc[0])
        model_label = str(llm_df["model_used"].iloc[0])
        metric_rows.extend(
            summarize_approach(
                f"LLM ({prov_label}: {model_label})",
                llm_df,
                cost_col_p="profanity_cost_usd",
                cost_col_c="compliance_cost_usd",
            )
        )
        detected_ids["llm"] = {
            "agent_profanity_calls": llm_df[llm_df["pred_agent_profanity"] == 1]["call_id"].tolist(),
            "customer_profanity_calls": llm_df[llm_df["pred_customer_profanity"] == 1]["call_id"].tolist(),
            "compliance_violation_calls": llm_df[llm_df["pred_compliance"] == 1]["call_id"].tolist(),
        }

    comp_df = pd.DataFrame(metric_rows)
    comp_df.to_csv("outputs/comparison_metrics.csv", index=False)
    with open("outputs/detected_call_ids.json", "w", encoding="utf-8") as f:
        json.dump(detected_ids, f, indent=2)

    print("\n=== Comparative Metrics ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
