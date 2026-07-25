"""

Builds the actual prompt text sent to the LLM, for each of the 13
prompting strategies tested in this study, each with N_REPHRASINGS
semantically-distinct phrasings (to test sensitivity to wording, not
just to reasoning structure).

Standard strategies:
    - zero_shot
    - one_shot
    - few_shot_2      (k=2 examples)
    - few_shot_3      (k=3 examples)
    - cot             (chain-of-thought)

Other strategies:
    - role_based
    - structured      (JSON-cue style, per Zambrano 2024)

Legal-reasoning-framework strategies:
    - irac      (Issue, Rule, Application, Conclusion)
    - treacc    (Topic, Rule, Explanation, Analysis, Counterarguments, Conclusion)
    - cleo      (Claim, Law, Evaluation, Outcome)
    - creac     (Conclusion, Rule, Explanation, Application, Conclusion)
    - crac      (Conclusion, Rule, Application, Conclusion)
    - ireac     (Issue, Rule, Explanation, Application, Conclusion)

REPHRASING DESIGN
------------------
For every strategy we hold the *structure* fixed and vary exactly one
thing across REPHRASING_ID in {0, 1, 2}:
    - zero_shot / one_shot / few_shot_2 / few_shot_3 / role_based:
          the core classification-instruction sentence
    - structured:
          the instruction sentence asking for JSON output
    - cot:
          the "think step by step" -> "think carefully" -> ... reasoning cue
    - the 6 legal frameworks:
          the intro sentence naming/describing the framework

We deliberately do NOT compound multiple wording changes per strategy
per rephrasing -- that would confound "sensitivity to wording X" with
"sensitivity to wording Y" and make results uninterpretable.

Each (strategy, rephrasing_id) combination is run REPEATS_PER_REPHRASING
times (see run_experiment.py) with sampling enabled in llm_client.py, so
that we can measure the model's genuine run-to-run variance in addition
to its sensitivity to phrasing.

All strategies are single-call (not two-stage), asking the model to end
its response with a clearly parseable final-answer line (except
`structured`, which asks for a bare JSON object instead).
"""

from __future__ import annotations
from typing import Sequence

N_REPHRASINGS = 3
REPEATS_PER_REPHRASING = 5

STANDARD_STRATEGIES = ["zero_shot", "one_shot", "few_shot_2", "few_shot_3", "cot"]
OTHER_STRATEGIES = ["role_based", "structured"]
FRAMEWORK_STRATEGIES = ["irac", "treacc", "cleo", "creac", "crac", "ireac"]

STRATEGIES = STANDARD_STRATEGIES + OTHER_STRATEGIES + FRAMEWORK_STRATEGIES

# Number of few-shot examples to sample for strategies that use them.
FEW_SHOT_K = {
    "one_shot": 1,
    "few_shot_2": 2,
    "few_shot_3": 3,
}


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
# Rephrasing banks
# ---------------------------------------------------------------------------

CLASSIFY_INSTRUCTION_VARIANTS = [
    "Classify the following into exactly one of these categories:",
    "Categorize the input below using exactly one of the following labels:",
    "Determine which single category from the list below best applies to the following:",
]

STRUCTURED_INSTRUCTION_VARIANTS = [
    'Analyze the input below and return a JSON object with a single '
    'key "classification" whose value is exactly one of:',
    'Review the following and return a JSON object with a single '
    'key "classification" whose value is exactly one of:',
    'Examine the input below and produce a JSON object containing a single '
    '"classification" key whose value is exactly one of:',
]

COT_CUE_VARIANTS = [
    "Let's think step by step before answering.",
    "Take a moment to think carefully and methodically before answering.",
    "Reason through this thoroughly, considering the relevant details, before giving your answer.",
]

# Templates used to auto-generate the three intro-sentence rephrasings for
# every legal-reasoning framework, so that all 6 frameworks get comparably
# structured (not hand-varied, therefore inconsistent) rephrasings.
FRAMEWORK_INTRO_TEMPLATES = [
    "Analyze the following using the {name} framework ({expansion}).",
    "Apply the {name} method ({expansion}) to work through the following.",
    "Using {name}-style legal reasoning ({expansion}), analyze the following.",
]


def _framework_intro_variants(name: str, expansion: str) -> list[str]:
    return [t.format(name=name, expansion=expansion) for t in FRAMEWORK_INTRO_TEMPLATES]


# ---------------------------------------------------------------------------
# Legal reasoning framework definitions
# ---------------------------------------------------------------------------
# Each framework: display name, expansion string (used in the intro
# sentence), and an ordered list of (header, instruction) sections. Where a
# framework's canonical structure repeats a header (CREAC/CRAC both open
# and close on "Conclusion"), we disambiguate the *printed* header with
# "(Initial)"/"(Final)" for clarity -- this does not change the framework,
# it only avoids two identically-labeled sections in the same prompt.

FRAMEWORKS = {
    "irac": {
        "name": "IRAC",
        "expansion": "Issue, Rule, Application, Conclusion",
        "final_section_label": "conclusion",
        "sections": [
            ("Issue", "identify the legal issue."),
            ("Rule", "state the governing rule."),
            ("Application", "apply the rule to the facts."),
            ("Conclusion", "state your final classification."),
        ],
    },
    "treacc": {
        "name": "TREACC",
        "expansion": "Topic, Rule, Explanation, Analysis, Counterarguments, Conclusion",
        "final_section_label": "conclusion",
        "sections": [
            ("Topic", "identify the legal topic."),
            ("Rule", "state the governing rule."),
            ("Explanation", "explain how the rule works."),
            ("Analysis", "analyze the facts against the rule."),
            ("Counterarguments", "consider the strongest opposing view."),
            ("Conclusion", "state your final classification."),
        ],
    },
    "cleo": {
        "name": "CLEO",
        "expansion": "Claim, Law, Evaluation, Outcome",
        "final_section_label": "outcome",
        "sections": [
            ("Claim", "identify what is being claimed or asserted."),
            ("Law", "state the relevant law."),
            ("Evaluation", "evaluate the claim against the law."),
            ("Outcome", "state your final classification."),
        ],
    },
    "creac": {
        "name": "CREAC",
        "expansion": "Conclusion, Rule, Explanation, Application, Conclusion",
        "final_section_label": "final conclusion",
        "sections": [
            ("Conclusion (Initial)", "state your initial conclusion/classification."),
            ("Rule", "state the governing rule."),
            ("Explanation", "explain how the rule works or has been applied in similar contexts."),
            ("Application", "apply the rule to the specific facts."),
            ("Conclusion (Final)", "restate your final classification."),
        ],
    },
    "crac": {
        "name": "CRAC",
        "expansion": "Conclusion, Rule, Application, Conclusion",
        "final_section_label": "final conclusion",
        "sections": [
            ("Conclusion (Initial)", "state your initial conclusion/classification."),
            ("Rule", "state the governing rule."),
            ("Application", "apply the rule to the facts."),
            ("Conclusion (Final)", "restate your final classification."),
        ],
    },
    "ireac": {
        "name": "IREAC",
        "expansion": "Issue, Rule, Explanation, Application, Conclusion",
        "final_section_label": "conclusion",
        "sections": [
            ("Issue", "identify the legal issue."),
            ("Rule", "state the governing rule."),
            ("Explanation", "explain how the rule works."),
            ("Application", "apply the rule to the facts."),
            ("Conclusion", "state your final classification."),
        ],
    },
}


# ---------------------------------------------------------------------------
# Standard strategies
# ---------------------------------------------------------------------------

def build_zero_shot(fields: dict, valid_labels: Sequence[str], rephrasing_id: int = 0, **_) -> str:
    instruction = CLASSIFY_INSTRUCTION_VARIANTS[rephrasing_id]
    return (
        f"{instruction} {format_label_list(valid_labels)}.\n\n"
        f"{format_input_fields(fields)}\n\n"
        f"{FINAL_ANSWER_INSTRUCTION}"
    )


def _build_k_shot(
    fields: dict,
    valid_labels: Sequence[str],
    few_shot_examples: list[dict],
    label_col: str,
    rephrasing_id: int = 0,
    **_,
) -> str:
    instruction = CLASSIFY_INSTRUCTION_VARIANTS[rephrasing_id]
    examples_block = format_few_shot_block(few_shot_examples, label_col)
    return (
        f"{instruction} {format_label_list(valid_labels)}.\n\n"
        f"Here are some examples:\n\n{examples_block}\n\n"
        f"Now classify this new case:\n\n{format_input_fields(fields)}\n\n"
        f"{FINAL_ANSWER_INSTRUCTION}"
    )


# one_shot, few_shot_2, few_shot_3 all share the same builder; the number
# of examples passed in (via FEW_SHOT_K) is what differs between them.
build_one_shot = _build_k_shot
build_few_shot_2 = _build_k_shot
build_few_shot_3 = _build_k_shot


def build_cot(fields: dict, valid_labels: Sequence[str], rephrasing_id: int = 0, **_) -> str:
    # Classification instruction is held fixed here (variant 0) so that the
    # rephrasing dimension for CoT isolates the reasoning cue specifically,
    # rather than compounding two independent wording changes at once.
    instruction = CLASSIFY_INSTRUCTION_VARIANTS[0]
    cue = COT_CUE_VARIANTS[rephrasing_id]
    return (
        f"{instruction} {format_label_list(valid_labels)}.\n\n"
        f"{format_input_fields(fields)}\n\n"
        f"{cue}\n\n"
        f"{FINAL_ANSWER_INSTRUCTION}"
    )


# ---------------------------------------------------------------------------
# Other strategies
# ---------------------------------------------------------------------------

def build_role_based(fields: dict, valid_labels: Sequence[str], rephrasing_id: int = 0, **_) -> str:
    instruction = CLASSIFY_INSTRUCTION_VARIANTS[rephrasing_id]
    return (
        f"You are an expert lawyer with deep knowledge of legal reasoning "
        f"and classification.\n\n"
        f"{instruction} {format_label_list(valid_labels)}.\n\n"
        f"{format_input_fields(fields)}\n\n"
        f"{FINAL_ANSWER_INSTRUCTION}"
    )


def build_structured(fields: dict, valid_labels: Sequence[str], rephrasing_id: int = 0, **_) -> str:
    instruction = STRUCTURED_INSTRUCTION_VARIANTS[rephrasing_id]
    return (
        f"{instruction} {format_label_list(valid_labels)}.\n\n"
        f"Input:\n{format_input_fields(fields)}\n\n"
        f'Respond with ONLY a JSON object, e.g. {{"classification": "<label>"}}. '
        f"No other text."
    )


# ---------------------------------------------------------------------------
# Legal reasoning framework strategies (auto-generated from FRAMEWORKS)
# ---------------------------------------------------------------------------

def _build_framework_prompt(
    framework_key: str,
    fields: dict,
    valid_labels: Sequence[str],
    rephrasing_id: int = 0,
    **_,
) -> str:
    fw = FRAMEWORKS[framework_key]
    intro = _framework_intro_variants(fw["name"], fw["expansion"])[rephrasing_id]

    section_lines = "\n".join(
        f"{header}: {desc}" for header, desc in fw["sections"]
    )

    return (
        f"{intro} "
        f"Your {fw['final_section_label']} must classify the case into exactly "
        f"one of these categories: {format_label_list(valid_labels)}.\n\n"
        f"{format_input_fields(fields)}\n\n"
        f"{section_lines}\n\n"
        f"{FINAL_ANSWER_INSTRUCTION}"
    )


def _make_framework_builder(framework_key: str):
    def _builder(fields, valid_labels, rephrasing_id: int = 0, **kwargs):
        return _build_framework_prompt(
            framework_key, fields, valid_labels, rephrasing_id=rephrasing_id, **kwargs
        )
    return _builder


build_irac = _make_framework_builder("irac")
build_treacc = _make_framework_builder("treacc")
build_cleo = _make_framework_builder("cleo")
build_creac = _make_framework_builder("creac")
build_crac = _make_framework_builder("crac")
build_ireac = _make_framework_builder("ireac")


BUILDERS = {
    "zero_shot": build_zero_shot,
    "one_shot": build_one_shot,
    "few_shot_2": build_few_shot_2,
    "few_shot_3": build_few_shot_3,
    "cot": build_cot,
    "role_based": build_role_based,
    "structured": build_structured,
    "irac": build_irac,
    "treacc": build_treacc,
    "cleo": build_cleo,
    "creac": build_creac,
    "crac": build_crac,
    "ireac": build_ireac,
}


def build_prompt(strategy: str, rephrasing_id: int = 0, **kwargs) -> str:
    if strategy not in BUILDERS:
        raise ValueError(f"Unknown strategy: {strategy}")
    if not (0 <= rephrasing_id < N_REPHRASINGS):
        raise ValueError(
            f"rephrasing_id must be in [0, {N_REPHRASINGS}), got {rephrasing_id}"
        )
    return BUILDERS[strategy](rephrasing_id=rephrasing_id, **kwargs)
