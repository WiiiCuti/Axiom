import json
import re

_JSON_FENCE_PATTERN = re.compile(r"^\s*```(?:json)?\s*(?P<body>\{.*\}|\[.*\])\s*```\s*$", re.DOTALL)


def parse_prompted_json(content: str, schema_cls):
    text = content.strip()
    fenced = _JSON_FENCE_PATTERN.fullmatch(text)
    if fenced:
        text = fenced.group("body").strip()
    elif text.startswith("```") or text.endswith("```"):
        # try to extract whatever is inside the first ```json ... ```
        match = re.search(r"```(?:json)?(.*?)```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model returned invalid JSON: {exc.msg}") from exc
    return schema_cls.model_validate(payload, strict=False)
