"""Shared data schemas and result structures across NLP approaches."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


SpeakerType = Literal["Agent", "Customer"]
TaskType = Literal["profanity", "compliance"]
ApproachType = Literal["rule_based", "ml", "llm"]


@dataclass
class Utterance:
    """Single spoken turn in a loan collection call."""

    index: int
    speaker: SpeakerType
    text: str
    stime: float
    etime: float


@dataclass
class EvidenceSnippet:
    """Supporting utterance evidence for a detection."""

    utterance_index: int
    speaker: str
    text: str
    stime: float
    etime: float
    reason: str
    score: Optional[float] = None


@dataclass
class ProfanityResult:
    """Output schema for Task 1: Profanity Detection."""

    call_id: str
    approach: str
    present: bool
    agent_profanity: bool
    customer_profanity: bool
    identified_speakers: List[str]
    confidence: Optional[float]
    snippets: List[EvidenceSnippet] = field(default_factory=list)
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def status_label(self) -> str:
        return "Present" if self.present else "Not Present"

    @property
    def speaker_summary(self) -> str:
        if not self.identified_speakers:
            return "None"
        return ", ".join(self.identified_speakers)


@dataclass
class ComplianceResult:
    """Output schema for Task 2: Privacy & Compliance Violation Detection."""

    call_id: str
    approach: str
    violation_present: bool
    identified_speaker: Optional[str]  # "Agent" when violation occurs
    verification_completed: bool
    verification_turn: Optional[int]
    first_disclosure_turn: Optional[int]
    confidence: Optional[float]
    snippets: List[EvidenceSnippet] = field(default_factory=list)
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def status_label(self) -> str:
        return "Present" if self.violation_present else "Not Present"
