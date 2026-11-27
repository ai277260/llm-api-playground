import re


def strip_fence(value: str) -> str:
    match = re.fullmatch(r"\s*```(?:json)?\s*\n?(.*?)\n?```\s*", value, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else value
