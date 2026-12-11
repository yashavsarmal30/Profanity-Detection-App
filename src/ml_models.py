"""Approach 2: Machine Learning (TF-IDF + Engineered Features + Logistic Regression)."""

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.schemas import ComplianceResult, EvidenceSnippet, ProfanityResult, Utterance


DEFAULT_PROFANITY_MODEL_PATH = os.path.join("models", "profanity_pipeline.joblib")
DEFAULT_COMPLIANCE_MODEL_PATH = os.path.join("models", "compliance_utterance_pipeline.joblib")


def utterances_to_dataframe(utterances: List[Utterance]) -> pd.DataFrame:
    """Convert a single conversation's utterances into an ML-ready feature DataFrame."""
    total = max(1, len(utterances) - 1)
    rows = []
    for i, u in enumerate(utterances):
        prev_text = utterances[i - 1].text if i > 0 else "<START>"
        rows.append(
            {
                "utterance_index": u.index,
                "speaker": u.speaker,
                "text": u.text,
                "prev_text": prev_text,
                "norm_pos": float(i) / float(total),
            }
        )
    return pd.DataFrame(rows)


def build_profanity_pipeline(c_reg: float = 2.0) -> Pipeline:
    """Build an utterance-level TF-IDF (word + char n-grams) + LogisticRegression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    analyzer="word",
                    sublinear_tf=True,
                    lowercase=True,
                    min_df=1,
                    max_features=4000,
                ),
                "text",
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    ngram_range=(3, 5),
                    analyzer="char_wb",
                    sublinear_tf=True,
                    lowercase=True,
                    min_df=2,
                    max_features=5000,
                ),
                "text",
            ),
            ("speaker_ohe", OneHotEncoder(handle_unknown="ignore"), ["speaker"]),
        ]
    )
    return Pipeline(
        steps=[
            ("features", preprocessor),
            (
                "clf",
                LogisticRegression(
                    C=c_reg,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def build_compliance_pipeline(c_reg: float = 2.5) -> Pipeline:
    """Build a context-aware dialogue-act classifier for Task 2 sequential compliance."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    analyzer="word",
                    sublinear_tf=True,
                    lowercase=True,
                    min_df=1,
                    max_features=4000,
                ),
                "text",
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    ngram_range=(3, 5),
                    analyzer="char_wb",
                    sublinear_tf=True,
                    lowercase=True,
                    min_df=2,
                    max_features=4000,
                ),
                "text",
            ),
            (
                "prev_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    analyzer="word",
                    sublinear_tf=True,
                    lowercase=True,
                    min_df=1,
                    max_features=1200,
                ),
                "prev_text",
            ),
            ("speaker_ohe", OneHotEncoder(handle_unknown="ignore"), ["speaker"]),
            ("pos_scaler", StandardScaler(), ["norm_pos"]),
        ]
    )
    return Pipeline(
        steps=[
            ("features", preprocessor),
            (
                "clf",
                LogisticRegression(
                    C=c_reg,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


_MODEL_CACHE: Dict[str, Any] = {}


def load_ml_model(path: str) -> Any:
    """Load and cache a serialized scikit-learn pipeline."""
    if path not in _MODEL_CACHE:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Trained ML model not found at '{path}'. Run 'python scripts/train_ml.py' first."
            )
        _MODEL_CACHE[path] = joblib.load(path)
    return _MODEL_CACHE[path]


def detect_profanity_ml(
    utterances: List[Utterance],
    call_id: str = "CALL",
    model: Optional[Pipeline] = None,
    model_path: str = DEFAULT_PROFANITY_MODEL_PATH,
    threshold: float = 0.50,
) -> ProfanityResult:
    """Predict agent and customer profanity using the trained ML utterance classifier."""
    t0 = time.perf_counter()
    clf = model if model is not None else load_ml_model(model_path)
    df = utterances_to_dataframe(utterances)
    probs = clf.predict_proba(df)[:, 1]

    agent_hits: List[EvidenceSnippet] = []
    customer_hits: List[EvidenceSnippet] = []

    for u, prob in zip(utterances, probs):
        p = float(prob)
        if p >= threshold:
            snippet = EvidenceSnippet(
                utterance_index=u.index,
                speaker=u.speaker,
                text=u.text,
                stime=u.stime,
                etime=u.etime,
                reason=f"ML profanity classifier score = {p:.2%}",
                score=p,
            )
            if u.speaker == "Agent":
                agent_hits.append(snippet)
            else:
                customer_hits.append(snippet)

    agent_profanity = len(agent_hits) > 0
    customer_profanity = len(customer_hits) > 0
    present = agent_profanity or customer_profanity

    speakers: List[str] = []
    if agent_profanity:
        speakers.append("Agent")
    if customer_profanity:
        speakers.append("Customer")

    if present:
        confidence = float(max(s.score or 0.5 for s in (agent_hits + customer_hits)))
    else:
        confidence = float(1.0 - np.max(probs))

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return ProfanityResult(
        call_id=call_id,
        approach="Machine Learning (TF-IDF + LogReg)",
        present=present,
        agent_profanity=agent_profanity,
        customer_profanity=customer_profanity,
        identified_speakers=speakers,
        confidence=confidence,
        snippets=agent_hits + customer_hits,
        latency_ms=latency_ms,
        metadata={"max_profanity_prob": float(np.max(probs)), "threshold": threshold},
    )


def detect_compliance_ml(
    utterances: List[Utterance],
    call_id: str = "CALL",
    model: Optional[Pipeline] = None,
    model_path: str = DEFAULT_COMPLIANCE_MODEL_PATH,
    disclosure_threshold: float = 0.45,
    verif_threshold: float = 0.45,
) -> ComplianceResult:
    """Predict compliance violations using ML dialogue-act probabilities + causal state transition."""
    t0 = time.perf_counter()
    clf = model if model is not None else load_ml_model(model_path)
    df = utterances_to_dataframe(utterances)
    probs = clf.predict_proba(df)
    classes = list(clf.classes_)

    idx_req = classes.index("VERIFICATION_REQUEST")
    idx_resp = classes.index("VERIFICATION_RESPONSE")
    idx_disc = classes.index("FINANCIAL_DISCLOSURE")

    verification_requested = False
    verification_completed = False
    verification_turn = None
    first_disclosure_turn = None
    violation_snippets: List[EvidenceSnippet] = []
    max_disc_prob_overall = 0.0
    max_violation_score = 0.0

    for u, row_probs in zip(utterances, probs):
        p_req = float(row_probs[idx_req])
        p_resp = float(row_probs[idx_resp])
        p_disc = float(row_probs[idx_disc])
        pred_act = classes[int(np.argmax(row_probs))]

        if u.speaker == "Agent":
            max_disc_prob_overall = max(max_disc_prob_overall, p_disc)
            if p_disc >= disclosure_threshold and pred_act == "FINANCIAL_DISCLOSURE":
                if first_disclosure_turn is None:
                    first_disclosure_turn = u.index
                if not verification_completed:
                    violation_snippets.append(
                        EvidenceSnippet(
                            utterance_index=u.index,
                            speaker=u.speaker,
                            text=u.text,
                            stime=u.stime,
                            etime=u.etime,
                            reason=f"Predicted FINANCIAL_DISCLOSURE ({p_disc:.2%}) prior to identity verification",
                            score=p_disc,
                        )
                    )
                    max_violation_score = max(max_violation_score, p_disc)

            if p_req >= verif_threshold and pred_act == "VERIFICATION_REQUEST":
                verification_requested = True

        elif u.speaker == "Customer":
            if verification_requested and not verification_completed:
                if p_resp >= verif_threshold and pred_act == "VERIFICATION_RESPONSE":
                    verification_completed = True
                    verification_turn = u.index

    violation_present = len(violation_snippets) > 0
    if violation_present:
        confidence = max_violation_score
    else:
        confidence = 0.90 if verification_completed else max(0.55, 1.0 - max_disc_prob_overall)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return ComplianceResult(
        call_id=call_id,
        approach="Machine Learning (TF-IDF + Sequential State)",
        violation_present=violation_present,
        identified_speaker="Agent" if violation_present else None,
        verification_completed=verification_completed,
        verification_turn=verification_turn,
        first_disclosure_turn=first_disclosure_turn,
        confidence=float(confidence),
        snippets=violation_snippets,
        latency_ms=latency_ms,
        metadata={
            "verification_requested": verification_requested,
            "max_disclosure_prob": max_disc_prob_overall,
        },
    )
