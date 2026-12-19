%%writefile contract.py

import json


CONTRACT = {
    "reasoning": {
        "type": "string",
        "description": "One sentence"
    },
    "customer_name": {
        "type": ["string", "null"]
    },
    "product": {
        "type": ["string", "null"]
    },
    "issue_type": {
        "type": "string",
        "allowed": [
            "billing",
            "technical",
            "cancellation",
            "other"
        ]
    },
    "urgency": {
        "type": "string",
        "allowed": [
            "urgent",
            "normal",
            "low"
        ]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": ["number", "null"]
    }
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):

    contract_text = json.dumps(
        CONTRACT,
        indent=2
    )

    prompt = (
        "You are a telecom customer support ticket extractor.\n"
        "Write only valid JSON following this contract:\n"
        f"{contract_text}\n"
    )

    if feedback:
        prompt += (
            "\nYour previous response was invalid: "
            + feedback
            + "\n"
        )

    prompt += "\nMESSAGE: " + text

    return prompt


def parse(raw):

    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("parse") from exc

    if not isinstance(result, dict):
        raise ValueError("parse: response must be a JSON object")

    return result


def check(result):

    problems = []

    if not isinstance(result, dict):
        return ["response must be a dictionary"]

    for key, rules in CONTRACT.items():

        if key not in result:
            problems.append(f"missing key: {key}")
            continue

        value = result[key]
        expected = rules["type"]

        valid = False

        if expected == "string":
            valid = isinstance(value, str)

        elif expected == "boolean":
            valid = isinstance(value, bool)

        elif expected == ["string", "null"]:
            valid = value is None or isinstance(value, str)

        elif expected == ["number", "null"]:
            valid = (
                value is None
                or (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                )
            )

        if not valid:
            problems.append(f"wrong type: {key}")
            continue

        if "allowed" in rules:
            if value not in rules["allowed"]:
                problems.append(
                    f"invalid value for {key}: {value}"
                )

    extra_keys = set(result) - set(CONTRACT)

    for key in sorted(extra_keys):
        problems.append(f"unexpected key: {key}")

    # Reasoning must be one sentence.
    reasoning = result.get("reasoning")

    if isinstance(reasoning, str):
        if reasoning.count(".") > 1:
            problems.append("reasoning must be one sentence")

    return problems
