"""Approach 1: Rule-Based (Regex & Stateful Pattern Matching) detectors."""

import re
import time
from typing import List, Pattern, Tuple

from src.schemas import ComplianceResult, EvidenceSnippet, ProfanityResult, Utterance


# Tiered profanity / abusive language patterns (strict word boundaries)
STRONG_PROFANITY_PATTERNS: List[Tuple[str, Pattern[str]]] = [
    ("Explicit profanity (f-word)", re.compile(r"\b(?:fuck\w*|f[\W_*]+u[\W_*]+c[\W_*]+k\w*)\b", re.I)),
    ("Explicit profanity (s-word)", re.compile(r"\b(?:bullshit\w*|shit\w*|s[\W_*]+h[\W_*]+i[\W_*]+t\w*)\b", re.I)),
    ("Explicit profanity (asshole)", re.compile(r"\b(?:asshole\w*|a\$\$hole\w*)\b", re.I)),
    ("Explicit profanity (slur/swear)", re.compile(r"\b(?:bitch\w*|bastard\w*|motherfuck\w*|cunt\w*|dickhead\w*|prick\w*)\b", re.I)),
    ("Vulgar phrase (my ass)", re.compile(r"\bmy\s+ass\b", re.I)),
    ("Vulgar insult (piece of shit/crap)", re.compile(r"\bpiece\s+of\s+(?:shit|crap|garbage|trash)\b", re.I)),
]

MILD_ABUSE_PATTERNS: List[Tuple[str, Pattern[str]]] = [
    ("Mild profanity (damn)", re.compile(r"\bdamn\w*\b", re.I)),
    ("Mild profanity (hell)", re.compile(r"\b(?:go\s+to\s+hell|the\s+hell|what\s+the\s+hell)\b", re.I)),
    ("Mild profanity (bloody/freaking)", re.compile(r"\b(?:bloody|freaking|frickin\w*|crap)\b", re.I)),
    ("Personal insult (idiot/fool/moron)", re.compile(r"\b(?:idiot\w*|fool\w*|moron\w*|stupid|loser\w*|dumbass\w*)\b", re.I)),
    ("Hostile command (shut up)", re.compile(r"\bshut\s+up\b", re.I)),
]

# Task 2: Identity Verification Request patterns (Agent)
VERIFICATION_REQUEST_PATTERNS: List[Pattern[str]] = [
    re.compile(r"\b(?:confirm|verify|provide|tell\s+me|share)\b.*\b(?:date\s+of\s+birth|dob)\b", re.I),
    re.compile(r"\b(?:confirm|verify|provide|share)\b.*\b(?:account\s+number|last\s+(?:four|4)\s+digits)\b", re.I),
    re.compile(r"\b(?:confirm|verify|provide|share)\b.*\b(?:address|city|pin\s*code|zip\s*code)\b", re.I),
    re.compile(r"\b(?:confirm|verify|provide|share)\b.*\b(?:aadhaar|aadhar|pan|ssn|social\s+security|customer\s+id|cid)\b", re.I),
    re.compile(r"\b(?:and\s+the\s+last\s+(?:four|4)\s+digits\s+of\s+your\s+account)\b", re.I),
    re.compile(r"\b(?:verify\s+your\s+identity|for\s+security\s*,?\s*could\s+you\s+please\s+confirm)\b", re.I),
]

# Explicit Agent verification acknowledgement
AGENT_VERIFIED_ACK_PATTERN: Pattern[str] = re.compile(
    r"\b(?:identity\s+verified|verified\.)\b", re.I
)

# Customer refusal / non-answer patterns (should NOT count as completing verification)
NON_VERIFICATION_RESPONSE_PATTERN: Pattern[str] = re.compile(
    r"\b(?:refuse|who\s+is\s+this|who\s+wants\s+to\s+know|why|no|didn't\s+ask|haven't\s+verified)\b",
    re.I,
)

# Plausible customer verification answer patterns
VERIFICATION_ANSWER_PATTERNS: List[Pattern[str]] = [
    re.compile(r"\b\d{4}\b"),  # Last 4 digits
    re.compile(r"\b(?:cid\w*\d+|yes,?\s+that\s+is\s+mine)\b", re.I),  # Customer ID or confirmation
    re.compile(
        r"\b(?:\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
        re.I,
    ),  # Date of birth
    re.compile(r"^[A-Za-z][A-Za-z\s]{1,25}\.?$"),  # Short city/address answer (e.g., "Pune.")
]

# Task 2: Sensitive Financial Disclosure patterns (Agent)
FINANCIAL_DISCLOSURE_PATTERNS: List[Tuple[str, Pattern[str]]] = [
    (
        "Monetary amount / currency disclosure",
        re.compile(r"\b\d[\d,]*(?:\.\d+)?\s*(?:rupees|rs\.?|inr|dollars|usd)\b|(?:₹|rs\.?|\$)\s*\d[\d,]*", re.I),
    ),
    (
        "Outstanding balance / dues disclosure",
        re.compile(r"\b(?:outstanding\s+(?:balance|amount|emi|dues?)|shows?\s+dues\s+of|you\s+owe(?:\s+us)?)\b", re.I),
    ),
    (
        "EMI / payment status disclosure",
        re.compile(
            r"\b(?:(?:unpaid|pending|overdue)\s+(?:emi|amount|payment|balance)|emi\s+(?:is|of|has\s+failed|bounced)|account\s+is\s+in\s+default|seriously\s+overdue)\b",
            re.I,
        ),
    ),
]


def detect_profanity_rule_based(utterances: List[Utterance], call_id: str = "CALL") -> ProfanityResult:
    """Detect agent and customer profanity using tiered regex matching."""
    t0 = time.perf_counter()
    agent_hits: List[EvidenceSnippet] = []
    customer_hits: List[EvidenceSnippet] = []
    max_tier = 0  # 0=none, 1=mild, 2=strong

    for u in utterances:
        matched_reasons: List[str] = []
        tier = 0
        for label, pat in STRONG_PROFANITY_PATTERNS:
            if pat.search(u.text):
                matched_reasons.append(label)
                tier = max(tier, 2)
        for label, pat in MILD_ABUSE_PATTERNS:
            if pat.search(u.text):
                matched_reasons.append(label)
                tier = max(tier, 1)

        if matched_reasons:
            max_tier = max(max_tier, tier)
            snippet = EvidenceSnippet(
                utterance_index=u.index,
                speaker=u.speaker,
                text=u.text,
                stime=u.stime,
                etime=u.etime,
                reason="; ".join(matched_reasons),
                score=0.98 if tier == 2 else 0.88,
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
        confidence = 0.98 if max_tier == 2 else 0.88
    else:
        confidence = 0.92

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return ProfanityResult(
        call_id=call_id,
        approach="Rule-Based (Regex)",
        present=present,
        agent_profanity=agent_profanity,
        customer_profanity=customer_profanity,
        identified_speakers=speakers,
        confidence=confidence,
        snippets=agent_hits + customer_hits,
        latency_ms=latency_ms,
        metadata={"max_severity_tier": max_tier},
    )


def _is_verification_request(text: str) -> bool:
    return any(p.search(text) for p in VERIFICATION_REQUEST_PATTERNS)


def _is_verification_answer(text: str) -> bool:
    if NON_VERIFICATION_RESPONSE_PATTERN.search(text):
        return False
    return any(p.search(text.strip()) for p in VERIFICATION_ANSWER_PATTERNS)


def _match_financial_disclosure(text: str) -> List[str]:
    reasons = []
    for label, pat in FINANCIAL_DISCLOSURE_PATTERNS:
        if pat.search(text):
            reasons.append(label)
    return reasons


def detect_compliance_rule_based(utterances: List[Utterance], call_id: str = "CALL") -> ComplianceResult:
    """Detect sensitive financial disclosure before identity verification using stateful regex rules."""
    t0 = time.perf_counter()
    verification_requested = False
    verification_completed = False
    verification_turn = None
    first_disclosure_turn = None
    violation_snippets: List[EvidenceSnippet] = []

    for u in utterances:
        if u.speaker == "Agent":
            if AGENT_VERIFIED_ACK_PATTERN.search(u.text) and verification_requested:
                verification_completed = True
                if verification_turn is None:
                    verification_turn = u.index

            disclosure_reasons = _match_financial_disclosure(u.text)
            if disclosure_reasons:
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
                            reason=f"Financial disclosure before verification ({'; '.join(disclosure_reasons)})",
                            score=0.95,
                        )
                    )

            if _is_verification_request(u.text):
                verification_requested = True

        elif u.speaker == "Customer":
            if verification_requested and not verification_completed:
                if _is_verification_answer(u.text):
                    verification_completed = True
                    verification_turn = u.index

    violation_present = len(violation_snippets) > 0
    confidence = 0.95 if violation_present else 0.92
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return ComplianceResult(
        call_id=call_id,
        approach="Rule-Based (Regex)",
        violation_present=violation_present,
        identified_speaker="Agent" if violation_present else None,
        verification_completed=verification_completed,
        verification_turn=verification_turn,
        first_disclosure_turn=first_disclosure_turn,
        confidence=confidence,
        snippets=violation_snippets,
        latency_ms=latency_ms,
        metadata={"verification_requested": verification_requested},
    )
