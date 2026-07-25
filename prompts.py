"""

Builds the actual prompt text sent to the LLM, for each of the 8
prompting strategies tested in this study:

Core strategies:
    - zero_shot
    - few_shot
    - cot                (chain-of-thought)
    - role_based
    - structured         (JSON-cue style, per Zambrano 2024)

Legal-reasoning-acronym strategies:
    - irac      (Issue, Rule, Application, Conclusion)
    - treacc    (Topic, Rule, Explanation, Analysis, Counterarguments, Conclusion)
    - cleo      (Claim, Law, Evaluation, Outcome)

All strategies are deliberately single-call (not two-stage like Yu et al.'s
ZS-CoT), asking the model to end its response with a clearly parseable
final-answer line. This keeps total model calls tractable while still
testing each reasoning structure.
"""

from __future__ import annotations
from typing import Sequence


STRATEGIES = [
    "zero_shot",
    "few_shot",
    "cot",
    "role_based",
    "structured",
    "irac",
    "treacc",
    "cleo",
]


def format_input_fields(fields: dict) -> str:
    """
    Turn a dict of {column_name: value} into readable "Field: value" lines.
    Column names are lightly prettified (underscores -> spaces, title case).
    """
    lines = []
    for key, value in fields.items():
        pretty_key = key.replace("_", " ").strip().title()
        lines.append(f"{pretty_key}: {value}")
    return "\n".join(lines)


def format_label_list(valid_labels: Sequence[str]) -> str:
    return ", ".join(f'"{label}"' for label in valid_labels)


def format_few_shot_block(examples: list[dict], label_col: str) -> str:
    """
    examples: list of dicts, each containing the input fields AND the label
              column (label_col) with the correct answer.
    """
    blocks = []
    for ex in examples:
        ex = dict(ex)  # copy, so we don't mutate caller's data
        label = ex.pop(label_col)
        blocks.append(format_input_fields(ex) + f"\nAnswer: {label}")
    return "\n\n".join(blocks)


FINAL_ANSWER_INSTRUCTION = (
    'On the final line of your response, write exactly: Final Answer: <label>\n'
    "where <label> is exactly one of the allowed labels listed above, "
    "with no extra words or punctuation."
)


# ---------------------------------------------------------------------------
# Core strategies
# ---------------------------------------------------------------------------

def build_zero_shot(fields: dict, valid_labels: Sequence[str], **_) -> str:
    return (
        f"Classify the following into exactly one of these categories: "
        f"{format_label_list(valid_labels)}.\n\n"
        f"{format_input_fields(fields)}\n\n"
        f"{FINAL_ANSWER_INSTRUCTION}"
    )


def build_few_shot(
    fields: dict,
    valid_labels: Sequence[str],
    few_shot_examples: list[dict],
    label_col: str,
    **_,
) -> str:
    examples_block = format_few_shot_block(few_shot_examples, label_col)
    return (
        f"Classify the following into exactly one of these categories: "
        f"{format_label_list(valid_labels)}.\n\n"
        f"Here are some examples:\n\n{examples_block}\n\n"
        f"Now classify this new case:\n\n{format_input_fields(fields)}\n\n"
        f"{FINAL_ANSWER_INSTRUCTION}"
    )


def build_cot(fields: dict, valid_labels: Sequence[str], **_) -> str:
    return (
        f"Classify the following into exactly one of these categories: "
        f"{format_label_list(valid_labels)}.\n\n"
        f"{format_input_fields(fields)}\n\n"
        f"Let's think step by step before answering.\n\n"
        f"{FINAL_ANSWER_INSTRUCTION}"
    )


def build_role_based(fields: dict, valid_labels: Sequence[str], **_) -> str:
    return (
        f"You are an expert lawyer with deep knowledge of legal reasoning "
        f"and classification.\n\n"
        f"Classify the following into exactly one of these categories: "
        f"{format_label_list(valid_labels)}.\n\n"
        f"{format_input_fields(fields)}\n\n"
        f"{FINAL_ANSWER_INSTRUCTION}"
    )


def build_structured(fields: dict, valid_labels: Sequence[str], **_) -> str:
    return (
        f"Analyze the input below and return a JSON object with a single "
        f'key "classification" whose value is exactly one of: '
        f"{format_label_list(valid_labels)}.\n\n"
        f"Input:\n{format_input_fields(fields)}\n\n"
        f'Respond with ONLY a JSON object, e.g. {{"classification": "<label>"}}. '
        f"No other text."
    )


# ---------------------------------------------------------------------------
# Legal-reasoning-acronym strategies
# ---------------------------------------------------------------------------

def build_irac(fields: dict, valid_labels: Sequence[str], **_) -> str:
    return (
        f"Analyze the following using the IRAC framework "
        f"(Issue, Rule, Application, Conclusion). "
        f"Your conclusion must classify the case into exactly one of these "
        f"categories: {format_label_list(valid_labels)}.\n\n"
        f"{format_input_fields(fields)}\n\n"
        f"Issue: identify the legal issue.\n"
        f"Rule: state the governing rule.\n"
        f"Application: apply the rule to the facts.\n"
        f"Conclusion: state your final classification.\n\n"
        f"{FINAL_ANSWER_INSTRUCTION}"
    )


def build_treacc(fields: dict, valid_labels: Sequence[str], **_) -> str:
    return (
        f"Analyze the following using the TREACC framework "
        f"(Topic, Rule, Explanation, Analysis, Counterarguments, Conclusion). "
        f"Your conclusion must classify the case into exactly one of these "
        f"categories: {format_label_list(valid_labels)}.\n\n"
        f"{format_input_fields(fields)}\n\n"
        f"Topic: identify the legal topic.\n"
        f"Rule: state the governing rule.\n"
        f"Explanation: explain how the rule works.\n"
        f"Analysis: analyze the facts against the rule.\n"
        f"Counterarguments: consider the strongest opposing view.\n"
        f"Conclusion: state your final classification.\n\n"
        f"{FINAL_ANSWER_INSTRUCTION}"
    )


def build_cleo(fields: dict, valid_labels: Sequence[str], **_) -> str:
    return (
        f"Analyze the following using the CLEO framework "
        f"(Claim, Law, Evaluation, Outcome). "
        f"Your outcome must classify the case into exactly one of these "
        f"categories: {format_label_list(valid_labels)}.\n\n"
        f"{format_input_fields(fields)}\n\n"
        f"Claim: identify what is being claimed or asserted.\n"
        f"Law: state the relevant law.\n"
        f"Evaluation: evaluate the claim against the law.\n"
        f"Outcome: state your final classification.\n\n"
        f"{FINAL_ANSWER_INSTRUCTION}"
    )


BUILDERS = {
    "zero_shot": build_zero_shot,
    "few_shot": build_few_shot,
    "cot": build_cot,
    "role_based": build_role_based,
    "structured": build_structured,
    "irac": build_irac,
    "treacc": build_treacc,
    "cleo": build_cleo,
}


def build_prompt(strategy: str, **kwargs) -> str:
    if strategy not in BUILDERS:
        raise ValueError(f"Unknown strategy: {strategy}")
    return BUILDERS[strategy](**kwargs)