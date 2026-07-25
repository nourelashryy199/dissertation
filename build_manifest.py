"""
build_manifest.py

Creates manifest.csv listing the tasks selected for the dissertation study,
with each task's group (task family), reasoning category, and sample size.

This is a fixed, hand-picked selection (23 tasks across 5 category groupings,
with rule-application and rule-conclusion sharing the same 5 underlying tasks),
chosen to:
  - stay above a 100-sample floor per task
  - maximize group diversity within each category where possible
  - avoid over/under-representing any single category

Run:
    python build_manifest.py

Output:
    manifest.csv (in the same directory as this script)
"""

from pathlib import Path
import csv

OUTPUT_FILE = Path("manifest.csv")

# Each row: (task, group, category, sample_size)
# Note: tasks used for both rule-application and rule-conclusion appear
# TWICE (once per category), since they are scored differently in each.
MANIFEST_ROWS = [
    # --- Issue-spotting ---
    ("corporate_lobbying", "Corporate Lobbying", "issue-spotting", 500),
    ("learned_hands_housing", "Learned Hands Tasks", "issue-spotting", 4500),
    ("learned_hands_immigration", "Learned Hands Tasks", "issue-spotting", 140),
    ("learned_hands_torts", "Learned Hands Tasks", "issue-spotting", 438),
    ("learned_hands_business", "Learned Hands Tasks", "issue-spotting", 180),

    # --- Rule-recall ---
    ("citation_prediction_classification", "Citation Prediction Tasks", "rule-recall", 110),
    ("international_citizenship_questions", "International Citizenship Questions", "rule-recall", 9310),
    ("nys_judicial_ethics", "New York State Judicial Ethics", "rule-recall", 300),

    # --- Rule-application ---
    ("abercrombie", "Abercrombie", "rule-application", 100),
    ("hearsay", "Hearsay", "rule-application", 100),
    ("ucc_v_common_law", "UCC v. Common Law", "rule-application", 100),
    ("diversity_1", "Diversity Tasks", "rule-application", 306),
    ("diversity_4", "Diversity Tasks", "rule-application", 306),

    # --- Rule-conclusion (same underlying tasks as rule-application) ---
    ("abercrombie", "Abercrombie", "rule-conclusion", 100),
    ("hearsay", "Hearsay", "rule-conclusion", 100),
    ("ucc_v_common_law", "UCC v. Common Law", "rule-conclusion", 100),
    ("diversity_1", "Diversity Tasks", "rule-conclusion", 306),
    ("diversity_4", "Diversity Tasks", "rule-conclusion", 306),

    # --- Interpretation ---
    ("cuad_audit_rights", "CUAD Tasks", "interpretation", 1222),
    ("contract_nli_limited_use", "Contract NLI Tasks", "interpretation", 216),
    ("maud_specific_performance", "MAUD Tasks", "interpretation", 179),
    ("opp115_policy_change", "OPP-115 Tasks", "interpretation", 439),
    ("consumer_contracts_qa", "Consumer Contracts QA", "interpretation", 400),

    # --- Rhetorical-understanding ---
    ("canada_tax_court_outcomes", "Canada Tax Court Outcomes", "rhetorical-understanding", 250),
    ("definition_classification", "Definition Tasks", "rhetorical-understanding", 1345),
    ("function_of_decision_section", "Function of Decision Section", "rhetorical-understanding", 374),
    ("overruling", "Overruling", "rhetorical-understanding", 2400),
    ("scalr", "SCALR", "rhetorical-understanding", 571),
]


def build_manifest() -> None:
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "group", "category", "sample_size"])
        writer.writerows(MANIFEST_ROWS)

    unique_tasks = len({row[0] for row in MANIFEST_ROWS})
    unique_categories = len({row[2] for row in MANIFEST_ROWS})

    print(f"Wrote {len(MANIFEST_ROWS)} rows to {OUTPUT_FILE.resolve()}")
    print(f"  ({unique_tasks} unique tasks across {unique_categories} categories;")
    print(f"   note rule-application/rule-conclusion share the same 5 tasks,")
    print(f"   so row count ({len(MANIFEST_ROWS)}) > unique task count ({unique_tasks}).")


if __name__ == "__main__":
    build_manifest()
