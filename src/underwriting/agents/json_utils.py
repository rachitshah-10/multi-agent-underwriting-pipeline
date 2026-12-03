import json
from typing import Any


def parse_llm_json(raw_text: str) -> dict[str, Any]:
    """Strip optional markdown code fences and parse a JSON object from LLM text."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        # Drop opening ``` or ```json fence and closing ``` fence if present
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("LLM JSON response must be a JSON object")
    return parsed
