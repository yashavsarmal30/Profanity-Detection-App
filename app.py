"""Streamlit application for Loan Collection Conversation Analysis."""

import json
import os
from typing import List, Optional, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import parse_conversation
from src.llm_analyzer import (
    DEFAULT_MODELS,
    detect_compliance_llm,
    detect_profanity_llm,
    resolve_provider_and_key,
)
from src.ml_models import detect_compliance_ml, detect_profanity_ml
from src.rule_based import detect_compliance_rule_based, detect_profanity_rule_based
from src.schemas import ComplianceResult, EvidenceSnippet, ProfanityResult, Utterance


st.set_page_config(
    page_title="Loan Collection Conversation Analyzer",
    layout="wide",
    initial_sidebar_state="expanded",
)

TASK_DESCRIPTIONS = {
    "Profanity Detection": (
        "Flags profane or abusive language and attributes it to the Agent or Customer."
    ),
    "Privacy & Compliance Violation": (
        "Checks whether the Agent shared sensitive financial details (EMI, balance, dues, default status) "
        "before verifying the customer's identity."
    ),
}

APPROACH_DESCRIPTIONS = {
    "Rule-Based (Regex)": "Word-boundary regexes and stateful turn checks (~0.1 ms, offline).",
    "Machine Learning": "TF-IDF + Logistic Regression classifiers (~10 ms, offline).",
    "LLM": "Few-shot JSON prompting via Google Gemini (default) or local HuggingFace fallback.",
}

QUICK_PRESETS = {
    "CALL_0001.json": "Agent Profanity (CALL_0001)",
    "CALL_0002.json": "Customer Profanity (CALL_0002)",
    "CALL_0007.json": "Compliance Violation (CALL_0007)",
    "CALL_0010.json": "Compliant Call (CALL_0010)",
}


def _get_secret_or_env(key_name: str) -> str:
    try:
        if key_name in st.secrets:
            return str(st.secrets[key_name])
    except Exception:
        pass
    return os.getenv(key_name, "")


def _load_sample_call(filename: str) -> Tuple[str, List[Utterance]]:
    fp = os.path.join("Loan_Collection_Conversations", filename)
    with open(fp, "r", encoding="utf-8") as f:
        raw = json.load(f)
    call_id = os.path.splitext(filename)[0]
    return call_id, parse_conversation(raw, call_id=call_id)


def _run_profanity(
    utterances: List[Utterance], call_id: str, approach: str, llm_cfg: dict
) -> ProfanityResult:
    if approach == "Rule-Based (Regex)":
        return detect_profanity_rule_based(utterances, call_id=call_id)
    if approach == "Machine Learning":
        return detect_profanity_ml(utterances, call_id=call_id)
    return detect_profanity_llm(
        utterances,
        call_id=call_id,
        provider=llm_cfg["provider"],
        api_key=llm_cfg["api_key"],
        model=llm_cfg["model"],
        base_url=llm_cfg.get("base_url"),
        local_model_name=llm_cfg["local_hf_model"],
    )


def _run_compliance(
    utterances: List[Utterance], call_id: str, approach: str, llm_cfg: dict
) -> ComplianceResult:
    if approach == "Rule-Based (Regex)":
        return detect_compliance_rule_based(utterances, call_id=call_id)
    if approach == "Machine Learning":
        return detect_compliance_ml(utterances, call_id=call_id)
    return detect_compliance_llm(
        utterances,
        call_id=call_id,
        provider=llm_cfg["provider"],
        api_key=llm_cfg["api_key"],
        model=llm_cfg["model"],
        base_url=llm_cfg.get("base_url"),
        local_model_name=llm_cfg["local_hf_model"],
    )


def _render_snippets(snippets: List[EvidenceSnippet]) -> None:
    if not snippets:
        st.success("No offending or violating utterances detected.")
        return
    for s in snippets:
        score_txt = f" | Confidence: {s.score:.0%}" if s.score is not None else ""
        with st.container(border=True):
            st.markdown(
                f"**Turn #{s.utterance_index} - {s.speaker}** "
                f"`{s.stime:.1f}s - {s.etime:.1f}s`{score_txt}"
            )
            st.markdown(f"> \"{s.text}\"")
            st.caption(f"Reason: {s.reason}")


def _render_transcript(utterances: List[Utterance], flagged_indices: set) -> None:
    for u in utterances:
        is_flagged = u.index in flagged_indices
        with st.container(border=is_flagged):
            top_col, time_col = st.columns([4, 1])
            with top_col:
                badge = " :red[[FLAGGED]]" if is_flagged else ""
                st.markdown(f"**{u.speaker}** (Turn #{u.index}){badge}")
            with time_col:
                st.caption(f"{u.stime:.1f}s - {u.etime:.1f}s")
            if is_flagged:
                st.error(u.text)
            else:
                st.write(u.text)


def _display_single_result(res, task: str) -> None:
    if task == "Profanity Detection":
        assert isinstance(res, ProfanityResult)
        if res.present:
            st.error(f"Profanity Detected ({res.status_label}) - Speaker: {res.speaker_summary}")
        else:
            st.success("No Profanity Detected (Not Present)")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Detection Result", res.status_label)
        c2.metric("Identified Speaker(s)", res.speaker_summary)
        c3.metric("Confidence", f"{res.confidence:.0%}" if res.confidence is not None else "N/A")
        c4.metric("Latency", f"{res.latency_ms:.1f} ms")

        b1, b2 = st.columns(2)
        b1.info(f"Agent profanity: {'Yes' if res.agent_profanity else 'No'}")
        b2.info(f"Customer profanity: {'Yes' if res.customer_profanity else 'No'}")
    else:
        assert isinstance(res, ComplianceResult)
        if res.violation_present:
            st.error("Privacy & Compliance Violation (Present) - Financial info shared before verification")
        else:
            st.success("Compliant Call (Not Present) - Identity verified before financial disclosure")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Detection Result", res.status_label)
        c2.metric("Identified Speaker", res.identified_speaker or "None")
        c3.metric("Confidence", f"{res.confidence:.0%}" if res.confidence is not None else "N/A")
        c4.metric("Latency", f"{res.latency_ms:.1f} ms")

        st.markdown("**Verification Timeline**")
        t1, t2, t3 = st.columns(3)
        req_done = bool(res.metadata.get("verification_requested")) or res.verification_completed
        t1.info(f"1. Verification Requested: {'Yes' if req_done else 'No'}")
        t2.info(
            f"2. Identity Confirmed: "
            f"{f'Turn #{res.verification_turn}' if res.verification_completed else 'Not Verified'}"
        )
        if res.first_disclosure_turn is None:
            t3.info("3. Financial Disclosure: None")
        elif res.violation_present:
            t3.error(f"3. Financial Disclosure: Turn #{res.first_disclosure_turn} (Before Verification)")
        else:
            t3.success(f"3. Financial Disclosure: Turn #{res.first_disclosure_turn} (After Verification)")

    if res.metadata.get("reasoning"):
        st.info(f"LLM Reasoning: {res.metadata['reasoning']}")
    if res.metadata.get("provider"):
        cost = res.metadata.get("estimated_cost_usd", 0.0)
        st.caption(
            f"Backend: `{res.metadata['provider']}` | Model: `{res.metadata.get('model')}` | "
            f"Estimated Cost: `${cost:.6f}`"
        )

    st.subheader("Supporting Snippets")
    _render_snippets(res.snippets)


def _render_sidebar() -> dict:
    with st.sidebar:
        st.header("LLM Configuration")
        st.caption(
            "Note: Do not add API key it is already added via envs. Its optional, The app still works with all 3 implementations "
        )

        provider_choice = st.selectbox(
            "Provider",
            options=[
                ("gemini", "Google Gemini (Default)"),
                ("openai", "OpenAI"),
                ("groq", "Groq"),
                ("anthropic", "Anthropic"),
                ("custom", "Custom OpenAI-Compatible"),
                ("local_hf", "Local Open-Source (HuggingFace)"),
            ],
            format_func=lambda x: x[1],
        )[0]

        env_key_lookup = {
            "gemini": _get_secret_or_env("GEMINI_API_KEY") or _get_secret_or_env("GOOGLE_API_KEY"),
            "openai": _get_secret_or_env("OPENAI_API_KEY"),
            "groq": _get_secret_or_env("GROQ_API_KEY"),
            "anthropic": _get_secret_or_env("ANTHROPIC_API_KEY"),
            "custom": _get_secret_or_env("CUSTOM_LLM_API_KEY"),
            "local_hf": "",
        }

        api_key = ""
        server_key = env_key_lookup.get(provider_choice, "").strip()
        base_url = None
        if provider_choice != "local_hf":
            user_api_key = st.text_input(
                f"{provider_choice.upper()} API Key",
                value="",
                type="password",
                placeholder="Optional: override with your own API key" if server_key else "Paste API key (optional)",
                help="Server-side secrets are never exposed in the browser. Leave blank to use the server key (if configured) or local HuggingFace fallback.",
            )
            # Keep server secrets strictly on the Python backend; never pre-fill into browser inputs.
            api_key = user_api_key.strip() or server_key
            if server_key and not user_api_key.strip():
                st.caption("Server API key is configured securely on the backend (hidden from browser).")
            model_name = st.text_input("Model Name", value=DEFAULT_MODELS[provider_choice])
            if provider_choice == "custom":
                base_url = st.text_input("Base URL", value="http://localhost:11434/v1")
        else:
            model_name = DEFAULT_MODELS["local_hf"]

        with st.expander("Local Fallback Settings", expanded=False):
            local_hf_model = st.text_input(
                "HuggingFace Model ID",
                value=DEFAULT_MODELS["local_hf"],
                help="Downloaded on first run when no cloud API key is configured.",
            )

        active_prov, _ = resolve_provider_and_key(provider_choice, api_key)
        if provider_choice != "local_hf" and active_prov == "local_hf":
            st.warning(
                f"No {provider_choice.upper()} key found. LLM mode will use {local_hf_model} locally."
            )
        else:
            st.success(f"Active LLM backend: {active_prov}")

        st.divider()
        st.markdown("**Usage**")
        st.markdown(
            "1. Select a sample call or upload a JSON file.\n"
            "2. Choose the task and approach.\n"
            "3. Click Analyze Conversation."
        )

    return {
        "provider": provider_choice,
        "api_key": api_key,
        "model": model_name,
        "base_url": base_url,
        "local_hf_model": local_hf_model,
    }


def main() -> None:
    st.title("Loan Collection Conversation Analyzer")
    st.caption(
        "Compare Rule-Based (Regex), Machine Learning, and LLM approaches for Profanity Detection "
        "and Privacy & Compliance Violation Detection."
    )

    llm_cfg = _render_sidebar()

    tab_analyze, tab_benchmark = st.tabs(["Analyze Conversation", "Dataset Benchmark & Call IDs"])

    with tab_analyze:
        st.subheader("1. Select or Upload Transcript")
        sample_dir = "Loan_Collection_Conversations"
        sample_files = sorted(os.listdir(sample_dir)) if os.path.isdir(sample_dir) else []

        input_mode = st.radio(
            "Conversation Source",
            options=["Sample call from dataset", "Upload JSON file"],
            horizontal=True,
            label_visibility="collapsed",
        )

        utterances: Optional[List[Utterance]] = None
        call_id = "CALL"

        if input_mode == "Sample call from dataset":
            if sample_files:
                if "selected_sample_file" not in st.session_state:
                    st.session_state["selected_sample_file"] = sample_files[0]

                def _sync_preset() -> None:
                    picked = st.session_state["preset_picker"]
                    if picked in sample_files:
                        st.session_state["selected_sample_file"] = picked

                col_preset, col_pick = st.columns([1.2, 1.8])
                with col_preset:
                    st.selectbox(
                        "Quick Examples",
                        options=list(QUICK_PRESETS.keys()),
                        format_func=lambda k: QUICK_PRESETS.get(k, k),
                        key="preset_picker",
                        on_change=_sync_preset,
                    )
                with col_pick:
                    chosen_file = st.selectbox(
                        "All Dataset Calls (CALL_0001 - CALL_0100)",
                        options=sample_files,
                        key="selected_sample_file",
                    )
                try:
                    call_id, utterances = _load_sample_call(chosen_file)
                except Exception as exc:
                    st.error(f"Could not load sample file: {exc}")
            else:
                st.warning("Sample folder `Loan_Collection_Conversations/` not found.")
        else:
            up_col, schema_col = st.columns([1.5, 1])
            with up_col:
                uploaded_file = st.file_uploader(
                    "Upload Conversation JSON",
                    type=["json"],
                    help="JSON array of utterances with speaker, text, stime, and etime.",
                )
                if uploaded_file is not None:
                    try:
                        raw = json.load(uploaded_file)
                        call_id = os.path.splitext(uploaded_file.name)[0]
                        utterances = parse_conversation(raw, call_id=call_id)
                    except Exception as exc:
                        st.error(f"Invalid JSON format: {exc}")
            with schema_col:
                with st.expander("Expected JSON Schema", expanded=True):
                    st.code(
                        '[\n  {"speaker": "Agent", "text": "Hello...", "stime": 0.0, "etime": 2.5},\n'
                        '  {"speaker": "Customer", "text": "Hi...", "stime": 3.0, "etime": 4.1}\n]',
                        language="json",
                    )

        st.subheader("2. Detection Task & Approach")
        c_task, c_mode, c_app = st.columns([1.2, 1, 1.2])
        with c_task:
            task = st.selectbox(
                "Detection Task",
                options=["Profanity Detection", "Privacy & Compliance Violation"],
            )
            st.caption(TASK_DESCRIPTIONS[task])
        with c_mode:
            run_mode = st.radio(
                "Analysis Mode",
                options=["Single Approach", "Compare All 3 Side-by-Side"],
            )
        with c_app:
            approach = st.selectbox(
                "Detection Approach",
                options=["Rule-Based (Regex)", "Machine Learning", "LLM"],
                disabled=(run_mode == "Compare All 3 Side-by-Side"),
            )
            if run_mode == "Single Approach":
                st.caption(APPROACH_DESCRIPTIONS[approach])
            else:
                st.caption("Evaluates Rule-Based, Machine Learning, and LLM side-by-side.")

        if utterances is not None:
            with st.expander(f"Preview Transcript: {call_id} ({len(utterances)} turns)", expanded=False):
                _render_transcript(utterances, set())

            if st.button("Analyze Conversation", type="primary"):
                st.divider()
                if run_mode == "Single Approach":
                    with st.spinner(f"Running {approach} for {task}..."):
                        try:
                            res = (
                                _run_profanity(utterances, call_id, approach, llm_cfg)
                                if task == "Profanity Detection"
                                else _run_compliance(utterances, call_id, approach, llm_cfg)
                            )
                            st.subheader(f"Results for {call_id} ({res.approach})")
                            _display_single_result(res, task)
                            flagged = {s.utterance_index for s in res.snippets}
                            with st.expander("Annotated Transcript", expanded=True):
                                _render_transcript(utterances, flagged)
                        except Exception as exc:
                            st.error(f"Analysis failed: {exc}")
                else:
                    st.subheader(f"Side-by-Side Comparison for {call_id} - {task}")
                    approaches = ["Rule-Based (Regex)", "Machine Learning", "LLM"]
                    cols = st.columns(3)
                    all_flagged = set()
                    for col, app_name in zip(cols, approaches):
                        with col:
                            with st.container(border=True):
                                st.markdown(f"#### {app_name}")
                                with st.spinner(f"Running {app_name}..."):
                                    try:
                                        res = (
                                            _run_profanity(utterances, call_id, app_name, llm_cfg)
                                            if task == "Profanity Detection"
                                            else _run_compliance(utterances, call_id, app_name, llm_cfg)
                                        )
                                        if res.status_label == "Present":
                                            st.error(f"Result: {res.status_label}")
                                        else:
                                            st.success(f"Result: {res.status_label}")

                                        spk = (
                                            res.speaker_summary
                                            if task == "Profanity Detection"
                                            else (res.identified_speaker or "None")
                                        )
                                        st.write(f"**Speaker:** {spk}")
                                        conf_str = f"{res.confidence:.0%}" if res.confidence is not None else "N/A"
                                        st.write(f"**Confidence:** {conf_str} | **Latency:** {res.latency_ms:.1f} ms")
                                        _render_snippets(res.snippets)
                                        all_flagged.update(s.utterance_index for s in res.snippets)
                                    except Exception as exc:
                                        st.error(f"Error: {exc}")
                    with st.expander("Annotated Transcript", expanded=True):
                        _render_transcript(utterances, all_flagged)

    with tab_benchmark:
        st.subheader("Dataset Overview (100 Calls)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Calls", "100")
        k2.metric("Profanity Calls", "30", "15 Agent / 15 Customer")
        k3.metric("Privacy Violations", "20", "80 Compliant")
        k4.metric("Templates", "16", "790 Utterances")

        metrics_path = os.path.join("outputs", "comparison_metrics.csv")
        ids_path = os.path.join("outputs", "detected_call_ids.json")
        if os.path.exists(metrics_path):
            df_metrics = pd.read_csv(metrics_path)
            display_df = df_metrics.copy()
            for col in ["accuracy", "precision", "recall", "f1"]:
                display_df[col] = (display_df[col] * 100).round(1).astype(str) + "%"
            display_df = display_df.rename(
                columns={
                    "approach": "Approach",
                    "task": "Task",
                    "n_calls": "Calls",
                    "accuracy": "Accuracy",
                    "precision": "Precision",
                    "recall": "Recall",
                    "f1": "F1 Score",
                    "tp": "TP",
                    "fp": "FP",
                    "fn": "FN",
                    "tn": "TN",
                    "avg_latency_ms": "Avg Latency (ms)",
                    "avg_cost_per_call_usd": "Cost / Call ($)",
                }
            )
            st.subheader("Benchmark Comparison")
            st.dataframe(display_df, hide_index=True)

            c_chart1, c_chart2 = st.columns(2)
            with c_chart1:
                fig_f1 = px.bar(
                    df_metrics,
                    x="task",
                    y="f1",
                    color="approach",
                    barmode="group",
                    title="F1 Score by Approach & Task",
                    range_y=[0, 1.08],
                )
                fig_f1.update_layout(legend=dict(orientation="h", y=-0.35))
                st.plotly_chart(fig_f1)
            with c_chart2:
                fig_lat = px.bar(
                    df_metrics,
                    x="task",
                    y="avg_latency_ms",
                    color="approach",
                    barmode="group",
                    log_y=True,
                    title="Avg Latency per Call (ms, Log Scale)",
                )
                fig_lat.update_layout(legend=dict(orientation="h", y=-0.35))
                st.plotly_chart(fig_lat)
        else:
            st.warning("Run `python scripts/run_evaluation.py` to generate benchmark metrics.")

        if os.path.exists(ids_path):
            with open(ids_path, "r", encoding="utf-8") as f:
                detected_ids = json.load(f)
            st.subheader("Flagged Call IDs by Approach")
            sel_app = st.selectbox(
                "View Flagged Call IDs for:",
                options=list(detected_ids.keys()),
            )
            app_ids = detected_ids[sel_app]
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.markdown(f"**Agent Profanity ({len(app_ids['agent_profanity_calls'])})**")
                st.code(", ".join(app_ids["agent_profanity_calls"]) or "None")
            with col_b:
                st.markdown(f"**Customer Profanity ({len(app_ids['customer_profanity_calls'])})**")
                st.code(", ".join(app_ids["customer_profanity_calls"]) or "None")
            with col_c:
                st.markdown(f"**Compliance Violations ({len(app_ids['compliance_violation_calls'])})**")
                st.code(", ".join(app_ids["compliance_violation_calls"]) or "None")

            st.download_button(
                "Download Detected Call IDs (JSON)",
                data=json.dumps(detected_ids, indent=2),
                file_name="detected_call_ids.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()
