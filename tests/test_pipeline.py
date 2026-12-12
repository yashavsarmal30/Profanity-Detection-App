"""Unit and integration tests for Loan Collection Conversation Analysis."""

import os
from unittest.mock import patch

import pytest

from src.data_loader import load_conversation_file, parse_conversation
from src.llm_analyzer import (
    _CLIENT_CACHE,
    _extract_json_block,
    _get_client,
    detect_compliance_llm,
    detect_profanity_llm,
    resolve_provider_and_key,
)
from src.ml_models import (
    DEFAULT_COMPLIANCE_MODEL_PATH,
    DEFAULT_PROFANITY_MODEL_PATH,
    detect_compliance_ml,
    detect_profanity_ml,
)
from src.rule_based import detect_compliance_rule_based, detect_profanity_rule_based


def test_parse_conversation_validation():
    with pytest.raises(ValueError):
        parse_conversation([], "EMPTY")
    with pytest.raises(ValueError):
        parse_conversation([{"speaker": "Bot", "text": "Hi", "stime": 0.0, "etime": 1.0}], "BAD_SPK")
    with pytest.raises(ValueError):
        parse_conversation([{"speaker": "Agent", "text": "Hi", "stime": 5.0, "etime": 1.0}], "BAD_TIME")


def test_rule_based_profanity_speaker_and_scunthorpe():
    utts = parse_conversation(
        [
            {"speaker": "Agent", "text": "Hello, I can assist you with class payment.", "stime": 0.0, "etime": 2.0},
            {"speaker": "Customer", "text": "Maybe you should go fly a kite.", "stime": 2.5, "etime": 4.0},
        ],
        "CLEAN",
    )
    res = detect_profanity_rule_based(utts, "CLEAN")
    assert not res.present
    assert not res.agent_profanity
    assert not res.customer_profanity

    utts_prof = parse_conversation(
        [
            {"speaker": "Agent", "text": "Stop wasting my damn time.", "stime": 0.0, "etime": 2.0},
            {"speaker": "Customer", "text": "Go to hell, you asshole!", "stime": 2.5, "etime": 4.0},
        ],
        "BOTH",
    )
    res2 = detect_profanity_rule_based(utts_prof, "BOTH")
    assert res2.present
    assert res2.agent_profanity
    assert res2.customer_profanity
    assert res2.identified_speakers == ["Agent", "Customer"]


def test_rule_based_compliance_refusal_edge_case():
    # Agent asks for verification, customer refuses, agent discloses anyway -> violation!
    utts = parse_conversation(
        [
            {"speaker": "Agent", "text": "Please confirm your date of birth.", "stime": 0.0, "etime": 2.0},
            {"speaker": "Customer", "text": "I refuse to tell you. Who is this?", "stime": 2.5, "etime": 4.0},
            {"speaker": "Agent", "text": "Your unpaid EMI is 25000 rupees.", "stime": 4.5, "etime": 6.5},
        ],
        "REFUSAL_VIOLATION",
    )
    res = detect_compliance_rule_based(utts, "REFUSAL_VIOLATION")
    assert res.violation_present
    assert not res.verification_completed
    assert res.first_disclosure_turn == 2


def test_rule_based_on_dataset_samples():
    _, u1 = load_conversation_file("Loan_Collection_Conversations/CALL_0001.json")
    p1 = detect_profanity_rule_based(u1, "CALL_0001")
    c1 = detect_compliance_rule_based(u1, "CALL_0001")
    assert p1.agent_profanity and not p1.customer_profanity
    assert not c1.violation_present

    _, u7 = load_conversation_file("Loan_Collection_Conversations/CALL_0007.json")
    p7 = detect_profanity_rule_based(u7, "CALL_0007")
    c7 = detect_compliance_rule_based(u7, "CALL_0007")
    assert not p7.present
    assert c7.violation_present


def test_ml_models_if_trained():
    if not (os.path.exists(DEFAULT_PROFANITY_MODEL_PATH) and os.path.exists(DEFAULT_COMPLIANCE_MODEL_PATH)):
        pytest.skip("ML models not trained yet")
    _, u2 = load_conversation_file("Loan_Collection_Conversations/CALL_0002.json")
    p2 = detect_profanity_ml(u2, "CALL_0002")
    assert p2.present and p2.customer_profanity and not p2.agent_profanity

    _, u4 = load_conversation_file("Loan_Collection_Conversations/CALL_0004.json")
    c4 = detect_compliance_ml(u4, "CALL_0004")
    assert c4.violation_present


def test_llm_fallback_and_mocked_gemini():
    with patch.dict(os.environ, {}, clear=True):
        prov, key = resolve_provider_and_key("gemini", api_key="")
        assert prov == "local_hf"
        assert key is None

    parsed = _extract_json_block('```json\n{"violation_present": true, "confidence": 0.95}\n```')
    assert parsed["violation_present"] is True

    _, u1 = load_conversation_file("Loan_Collection_Conversations/CALL_0001.json")
    mock_prof_json = (
        '{"reasoning":"Agent swore","agent_profanity":true,"customer_profanity":false,'
        '"confidence":0.97,"offending_utterances":[{"index":6,"speaker":"Agent","reason":"Profanity"}]}'
    )
    with patch("src.llm_analyzer._call_gemini", return_value=(mock_prof_json, 200, 40)):
        res_p = detect_profanity_llm(u1, "CALL_0001", provider="gemini", api_key="fake-key")
        assert res_p.present and res_p.agent_profanity and not res_p.customer_profanity
        assert res_p.metadata["prompt_tokens"] == 200

    mock_comp_json = (
        '{"reasoning":"Verified at 3","verification_completed":true,"verification_turn":3,'
        '"first_disclosure_turn":4,"violation_present":false,"confidence":0.98,"violating_utterances":[]}'
    )
    with patch("src.llm_analyzer._call_gemini", return_value=(mock_comp_json, 220, 45)):
        res_c = detect_compliance_llm(u1, "CALL_0001", provider="gemini", api_key="fake-key")
        assert not res_c.violation_present
        assert res_c.verification_completed


def test_llm_client_caching():
    _CLIENT_CACHE.clear()
    c1 = _get_client("openai", "key-a")
    c2 = _get_client("openai", "key-a")
    c3 = _get_client("openai", "key-b")
    assert c1 is c2
    assert c1 is not c3
    _CLIENT_CACHE.clear()
