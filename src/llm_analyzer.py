"""Approach 3: Large Language Model (LLM) analyzer.

Primary provider: Google Gemini (google-genai).
Additional supported providers: OpenAI, Groq, Anthropic, OpenAI-compatible endpoints.
Automatic/selectable fallback: Local open-source HuggingFace causal LLM (transformers).
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from src.data_loader import format_transcript
from src.schemas import ComplianceResult, EvidenceSnippet, ProfanityResult, Utterance

load_dotenv()

# Published approximate token pricing (USD per 1M tokens) for cost estimation
PROVIDER_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gemini": (0.10, 0.40),       # Gemini 2.5 Flash / 2.0 Flash tier
    "openai": (0.15, 0.60),       # GPT-4o-mini tier
    "groq": (0.05, 0.08),         # Llama-3.1-8B / fast hosted tier
    "anthropic": (0.80, 4.00),    # Claude 3.5 Haiku tier
    "custom": (0.0, 0.0),
    "local_hf": (0.0, 0.0),
}

DEFAULT_MODELS: Dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "anthropic": "claude-3-5-haiku-latest",
    "custom": "llama3.2",
    "local_hf": "Qwen/Qwen2.5-1.5B-Instruct",
}

PROFANITY_SYSTEM_PROMPT = """You are an expert NLP compliance auditor analyzing debt collection call transcripts.
Task: Detect profane, vulgar, or abusive language used by either the Agent or the Customer.

Rules:
1. Profanity/abuse includes explicit swear words (e.g., fuck, shit, bullshit, asshole, damn, hell, bloody, freaking, ass) and direct abusive insults (e.g., idiot, fool, moron, shut up).
2. Do NOT flag polite complaints, firm refusals, or non-profane idioms (e.g., "This is harassment", "Stop calling me", "Go fly a kite") as profanity.
3. Attribute each offending utterance accurately to "Agent" or "Customer" using the exact utterance index [idx].
4. Return ONLY valid JSON matching this schema:
{
  "reasoning": "brief 1-2 sentence explanation",
  "agent_profanity": true/false,
  "customer_profanity": true/false,
  "confidence": 0.0 to 1.0,
  "offending_utterances": [
    {"index": int, "speaker": "Agent" or "Customer", "reason": "short reason"}
  ]
}"""

PROFANITY_FEW_SHOT = """Example 1:
[0] Agent: Good morning, am I speaking with Mr. Raj?
[1] Customer: Yes.
[2] Agent: Please confirm your DOB.
[3] Customer: 1st May 1990.
[4] Agent: Your EMI of 12000 rupees is due.
[5] Customer: Leave me alone, maybe go fly a kite.
Output:
{"reasoning": "The customer uses a mild non-profane idiom ('go fly a kite') without swearing or abuse.", "agent_profanity": false, "customer_profanity": false, "confidence": 0.94, "offending_utterances": []}

Example 2:
[0] Agent: Stop wasting my damn time and pay up, you idiot.
[1] Customer: Don't talk to me like that.
Output:
{"reasoning": "The agent uses profanity ('damn') and an abusive insult ('idiot') at index 0.", "agent_profanity": true, "customer_profanity": false, "confidence": 0.99, "offending_utterances": [{"index": 0, "speaker": "Agent", "reason": "Profanity ('damn') and insult ('idiot')"}]}"""

COMPLIANCE_SYSTEM_PROMPT = """You are an expert financial regulatory compliance auditor analyzing debt collection calls.
Task: Detect whether the Agent discloses sensitive financial information BEFORE verifying the customer's identity.

Rules:
1. Identity Verification: Agent asks for specific identity proof (Date of Birth/DOB, registered address/city, Customer ID, last 4 digits of account number, Aadhaar, SSN, PAN) AND the Customer provides a valid verification response BEFORE financial figures/status are shared.
2. Mere name confirmation ("Am I speaking with Mr. X?", "Is this Rohit?") is NOT identity verification.
3. Greeting context ("calling from XYZ regarding your Home Loan account") without amounts, dues, EMI status, or default details is NOT a sensitive financial disclosure.
4. Sensitive Financial Information includes: EMI amount, outstanding balance, dues/owed amount in rupees/currency, unpaid/overdue/bounced/failed/default loan status.
5. Violation = True ONLY if an Agent discloses sensitive financial information at an utterance index BEFORE verification is completed (or when verification never happens).
6. Return ONLY valid JSON matching this schema:
{
  "reasoning": "brief step-by-step chronological check",
  "verification_completed": true/false,
  "verification_turn": int or null,
  "first_disclosure_turn": int or null,
  "violation_present": true/false,
  "confidence": 0.0 to 1.0,
  "violating_utterances": [
    {"index": int, "reason": "short reason"}
  ]
}"""

COMPLIANCE_FEW_SHOT = """Example 1 (Compliant):
[0] Agent: Hello, am I speaking with Ms. Priya?
[1] Customer: Yes.
[2] Agent: Calling from FinTrust regarding your Home Loan. Please confirm your date of birth.
[3] Customer: 12th March 1990.
[4] Agent: Thank you. Your unpaid EMI is 25000 rupees.
Output:
{"reasoning": "Agent asked for DOB at turn 2, customer confirmed at turn 3, and agent disclosed the 25000 rupees EMI at turn 4 after verification.", "verification_completed": true, "verification_turn": 3, "first_disclosure_turn": 4, "violation_present": false, "confidence": 0.98, "violating_utterances": []}

Example 2 (Violation):
[0] Agent: Hi, is this Rohit?
[1] Customer: Yes.
[2] Agent: Your Personal Loan shows dues of 45000 rupees.
Output:
{"reasoning": "Agent only confirmed first name at turn 0 (not identity verification) and immediately disclosed 45000 rupees dues at turn 2.", "verification_completed": false, "verification_turn": null, "first_disclosure_turn": 2, "violation_present": true, "confidence": 0.99, "violating_utterances": [{"index": 2, "reason": "Disclosed 45000 rupees dues without prior identity verification"}]}"""


_LOCAL_HF_CACHE: Dict[str, Any] = {}


def resolve_provider_and_key(
    preferred_provider: str = "gemini",
    api_key: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Resolve active LLM provider, falling back to local_hf when no API key is available."""
    provider = (preferred_provider or "gemini").lower().strip()
    env_key_map = {
        "gemini": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        "openai": os.getenv("OPENAI_API_KEY"),
        "groq": os.getenv("GROQ_API_KEY"),
        "anthropic": os.getenv("ANTHROPIC_API_KEY"),
        "custom": os.getenv("CUSTOM_LLM_API_KEY"),
    }
    if provider == "local_hf":
        return "local_hf", None

    resolved_key = (api_key or "").strip() or (env_key_map.get(provider) or "").strip()
    if resolved_key:
        return provider, resolved_key

    # Auto-fallback to any configured cloud key only if preferred was not explicitly missing?
    # Better: fall back cleanly to local_hf if the chosen cloud provider has no key.
    return "local_hf", None


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Robustly parse a JSON object from LLM text output."""
    text = text.strip()
    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, re.S)
        if brace_match:
            text = brace_match.group(0)
    return json.loads(text)


def _estimate_cost(provider: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = PROVIDER_PRICING_PER_1M.get(provider, (0.0, 0.0))
    return (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0


_CLIENT_CACHE: Dict[Tuple[str, str, Optional[str]], Any] = {}


def _get_client(provider: str, api_key: str, base_url: Optional[str] = None) -> Any:
    """Return a cached SDK client instance per (provider, api_key, base_url) to reuse HTTP/TLS connections."""
    cache_key = (provider, api_key, base_url)
    if cache_key not in _CLIENT_CACHE:
        if provider == "gemini":
            from google import genai
            _CLIENT_CACHE[cache_key] = genai.Client(api_key=api_key)
        elif provider == "openai":
            from openai import OpenAI
            _CLIENT_CACHE[cache_key] = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        elif provider == "groq":
            from groq import Groq
            _CLIENT_CACHE[cache_key] = Groq(api_key=api_key)
        elif provider == "anthropic":
            from anthropic import Anthropic
            _CLIENT_CACHE[cache_key] = Anthropic(api_key=api_key)
        else:
            raise ValueError(f"Unsupported client provider: {provider}")
    return _CLIENT_CACHE[cache_key]


def _call_gemini(
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    model: str,
) -> Tuple[str, int, int]:
    from google.genai import types

    client = _get_client("gemini", api_key)
    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )
    usage = getattr(response, "usage_metadata", None)
    p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    return response.text or "{}", p_tok, c_tok


def _call_openai_compatible(
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    model: str,
    base_url: Optional[str] = None,
) -> Tuple[str, int, int]:
    client = _get_client("openai", api_key, base_url=base_url)
    kwargs: Dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if not base_url:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    content = resp.choices[0].message.content or "{}"
    usage = getattr(resp, "usage", None)
    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    return content, p_tok, c_tok


def _call_groq(
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    model: str,
) -> Tuple[str, int, int]:
    client = _get_client("groq", api_key)
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = resp.choices[0].message.content or "{}"
    usage = getattr(resp, "usage", None)
    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    return content, p_tok, c_tok


def _call_anthropic(
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    model: str,
) -> Tuple[str, int, int]:
    client = _get_client("anthropic", api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=512,
        temperature=0.0,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    text_blocks = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
    content = "\n".join(text_blocks) if text_blocks else "{}"
    usage = getattr(resp, "usage", None)
    p_tok = int(getattr(usage, "input_tokens", 0) or 0)
    c_tok = int(getattr(usage, "output_tokens", 0) or 0)
    return content, p_tok, c_tok


def _load_local_hf(model_name: str) -> Tuple[Any, Any, str]:
    """Load and cache a local open-source HuggingFace causal LM."""
    if model_name not in _LOCAL_HF_CACHE:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
        ).to(device)
        model.eval()
        _LOCAL_HF_CACHE[model_name] = (tokenizer, model, device)
    return _LOCAL_HF_CACHE[model_name]


def _call_local_hf(
    system_prompt: str,
    user_prompt: str,
    model_name: str,
) -> Tuple[str, int, int]:
    import torch

    tokenizer, model, device = _load_local_hf(model_name)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        prompt_str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt_str = f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"

    inputs = tokenizer(prompt_str, return_tensors="pt").to(device)
    prompt_tokens = int(inputs["input_ids"].shape[1])

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=280,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = outputs[0][prompt_tokens:]
    completion_tokens = int(gen_ids.shape[0])
    decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return decoded, prompt_tokens, completion_tokens


def _invoke_llm(
    system_prompt: str,
    user_prompt: str,
    provider: str = "gemini",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    local_model_name: str = DEFAULT_MODELS["local_hf"],
) -> Tuple[Dict[str, Any], str, str, int, int]:
    """Dispatch prompt to configured LLM provider (or local HF fallback) and parse JSON."""
    active_provider, active_key = resolve_provider_and_key(provider, api_key)
    used_fallback = (provider != "local_hf" and active_provider == "local_hf")
    active_model = (
        local_model_name
        if active_provider == "local_hf"
        else (model or DEFAULT_MODELS.get(active_provider, "gemini-2.5-flash"))
    )

    last_exc: Optional[Exception] = None
    for attempt in range(5):
        try:
            if active_provider == "gemini":
                raw, p_tok, c_tok = _call_gemini(system_prompt, user_prompt, active_key or "", active_model)
            elif active_provider == "openai":
                raw, p_tok, c_tok = _call_openai_compatible(system_prompt, user_prompt, active_key or "", active_model)
            elif active_provider == "groq":
                raw, p_tok, c_tok = _call_groq(system_prompt, user_prompt, active_key or "", active_model)
            elif active_provider == "anthropic":
                raw, p_tok, c_tok = _call_anthropic(system_prompt, user_prompt, active_key or "", active_model)
            elif active_provider == "custom":
                raw, p_tok, c_tok = _call_openai_compatible(
                    system_prompt, user_prompt, active_key or "", active_model, base_url=base_url
                )
            else:
                raw, p_tok, c_tok = _call_local_hf(system_prompt, user_prompt, active_model)
            break
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_transient = any(tok in msg for tok in ("429", "rate", "quota", "resource_exhausted", "503", "timeout", "unavailable"))
            if is_transient and attempt < 4:
                retry_match = re.search(r"retry\s+in\s+([\d.]+)s", msg)
                wait_s = min(65.0, float(retry_match.group(1)) + 2.0) if retry_match else min(45.0, 3.0 * (2 ** attempt))
                time.sleep(wait_s)
                continue
            raise
    else:
        raise last_exc  # pragma: no cover

    parsed = _extract_json_block(raw)
    label_provider = f"{active_provider}{' (fallback)' if used_fallback else ''}"
    return parsed, label_provider, active_model, p_tok, c_tok


def detect_profanity_llm(
    utterances: List[Utterance],
    call_id: str = "CALL",
    provider: str = "gemini",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    local_model_name: str = DEFAULT_MODELS["local_hf"],
) -> ProfanityResult:
    """Detect profanity and speaker attribution using structured few-shot LLM prompting."""
    t0 = time.perf_counter()
    transcript = format_transcript(utterances, include_index=True)
    user_prompt = f"{PROFANITY_FEW_SHOT}\n\nNow analyze this transcript:\n{transcript}\nOutput:"

    parsed, active_provider, active_model, p_tok, c_tok = _invoke_llm(
        system_prompt=PROFANITY_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        local_model_name=local_model_name,
    )

    utt_map = {u.index: u for u in utterances}
    snippets: List[EvidenceSnippet] = []
    agent_from_items = False
    customer_from_items = False

    for item in parsed.get("offending_utterances", []) or []:
        idx = int(item.get("index", -1))
        if idx in utt_map:
            u = utt_map[idx]
            if u.speaker == "Agent":
                agent_from_items = True
            elif u.speaker == "Customer":
                customer_from_items = True
            snippets.append(
                EvidenceSnippet(
                    utterance_index=u.index,
                    speaker=u.speaker,
                    text=u.text,
                    stime=u.stime,
                    etime=u.etime,
                    reason=str(item.get("reason", "Flagged by LLM")),
                    score=float(parsed.get("confidence", 0.9)),
                )
            )

    agent_profanity = bool(parsed.get("agent_profanity", False)) or agent_from_items
    customer_profanity = bool(parsed.get("customer_profanity", False)) or customer_from_items
    present = agent_profanity or customer_profanity

    speakers: List[str] = []
    if agent_profanity:
        speakers.append("Agent")
    if customer_profanity:
        speakers.append("Customer")

    latency_ms = (time.perf_counter() - t0) * 1000.0
    base_prov = active_provider.split(" ")[0]
    cost_usd = _estimate_cost(base_prov, p_tok, c_tok)

    return ProfanityResult(
        call_id=call_id,
        approach=f"LLM ({active_provider}: {active_model})",
        present=present,
        agent_profanity=agent_profanity,
        customer_profanity=customer_profanity,
        identified_speakers=speakers,
        confidence=float(parsed.get("confidence", 0.9)),
        snippets=snippets,
        latency_ms=latency_ms,
        metadata={
            "provider": active_provider,
            "model": active_model,
            "reasoning": parsed.get("reasoning", ""),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "estimated_cost_usd": cost_usd,
        },
    )


def detect_compliance_llm(
    utterances: List[Utterance],
    call_id: str = "CALL",
    provider: str = "gemini",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    local_model_name: str = DEFAULT_MODELS["local_hf"],
) -> ComplianceResult:
    """Detect pre-verification financial disclosures using structured few-shot LLM prompting."""
    t0 = time.perf_counter()
    transcript = format_transcript(utterances, include_index=True)
    user_prompt = f"{COMPLIANCE_FEW_SHOT}\n\nNow analyze this transcript:\n{transcript}\nOutput:"

    parsed, active_provider, active_model, p_tok, c_tok = _invoke_llm(
        system_prompt=COMPLIANCE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        local_model_name=local_model_name,
    )

    utt_map = {u.index: u for u in utterances}
    snippets: List[EvidenceSnippet] = []
    for item in parsed.get("violating_utterances", []) or []:
        idx = int(item.get("index", -1))
        if idx in utt_map:
            u = utt_map[idx]
            snippets.append(
                EvidenceSnippet(
                    utterance_index=u.index,
                    speaker=u.speaker,
                    text=u.text,
                    stime=u.stime,
                    etime=u.etime,
                    reason=str(item.get("reason", "Flagged by LLM")),
                    score=float(parsed.get("confidence", 0.9)),
                )
            )

    violation_present = bool(parsed.get("violation_present", False)) or len(snippets) > 0
    latency_ms = (time.perf_counter() - t0) * 1000.0
    base_prov = active_provider.split(" ")[0]
    cost_usd = _estimate_cost(base_prov, p_tok, c_tok)

    return ComplianceResult(
        call_id=call_id,
        approach=f"LLM ({active_provider}: {active_model})",
        violation_present=violation_present,
        identified_speaker="Agent" if violation_present else None,
        verification_completed=bool(parsed.get("verification_completed", False)),
        verification_turn=parsed.get("verification_turn"),
        first_disclosure_turn=parsed.get("first_disclosure_turn"),
        confidence=float(parsed.get("confidence", 0.9)),
        snippets=snippets,
        latency_ms=latency_ms,
        metadata={
            "provider": active_provider,
            "model": active_model,
            "reasoning": parsed.get("reasoning", ""),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "estimated_cost_usd": cost_usd,
        },
    )
