"""Utilities for loading and validating loan collection conversation JSON files."""

import glob
import json
import os
from typing import Any, Dict, List, Tuple

from src.schemas import Utterance


REQUIRED_KEYS = {"speaker", "text", "stime", "etime"}
VALID_SPEAKERS = {"Agent", "Customer"}


def parse_conversation(raw_data: Any, call_id: str = "UPLOADED_CALL") -> List[Utterance]:
    """Validate raw JSON data and convert it into a list of Utterance objects."""
    if not isinstance(raw_data, list) or len(raw_data) == 0:
        raise ValueError(f"{call_id}: Conversation JSON must be a non-empty list of utterances.")

    utterances: List[Utterance] = []
    for idx, item in enumerate(raw_data):
        if not isinstance(item, dict):
            raise ValueError(f"{call_id}: Utterance at index {idx} must be a JSON object.")
        missing = REQUIRED_KEYS - set(item.keys())
        if missing:
            raise ValueError(f"{call_id}: Utterance {idx} missing keys: {sorted(missing)}")

        speaker = str(item["speaker"]).strip()
        if speaker not in VALID_SPEAKERS:
            raise ValueError(
                f"{call_id}: Utterance {idx} has invalid speaker '{speaker}'. "
                f"Expected one of {sorted(VALID_SPEAKERS)}."
            )

        text = str(item["text"]).strip()
        stime = float(item["stime"])
        etime = float(item["etime"])
        if stime > etime:
            raise ValueError(
                f"{call_id}: Utterance {idx} has invalid timestamps (stime {stime} > etime {etime})."
            )
        utterances.append(
            Utterance(index=idx, speaker=speaker, text=text, stime=stime, etime=etime)  # type: ignore[arg-type]
        )
    return utterances


def load_conversation_file(filepath: str) -> Tuple[str, List[Utterance]]:
    """Load and validate a single conversation JSON file."""
    call_id = os.path.splitext(os.path.basename(filepath))[0]
    with open(filepath, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    return call_id, parse_conversation(raw_data, call_id=call_id)


def load_dataset(folder: str = "Loan_Collection_Conversations") -> Dict[str, List[Utterance]]:
    """Load all conversation JSON files from a directory, keyed by Call ID."""
    pattern = os.path.join(folder, "*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No JSON files found matching pattern: {pattern}")

    conversations: Dict[str, List[Utterance]] = {}
    for fp in files:
        call_id, utts = load_conversation_file(fp)
        conversations[call_id] = utts
    return conversations


def format_transcript(utterances: List[Utterance], include_index: bool = True) -> str:
    """Format a conversation into a readable turn-by-turn transcript string."""
    lines = []
    for u in utterances:
        prefix = f"[{u.index}] " if include_index else ""
        lines.append(f"{prefix}[{u.stime:.1f}s - {u.etime:.1f}s] {u.speaker}: {u.text}")
    return "\n".join(lines)
