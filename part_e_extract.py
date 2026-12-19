import os
import json
import pandas as pd

from contract import (
    clean_for_prompt,
    build_prompt,
    parse,
    check
)

# Use the mock_extract function already available in the global namespace
# from mock_llm import mock_extract

OUTPUT_DIR = "outputs"
TICKET_FILE = "data/clean/tickets.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def extract(ticket_id, text, max_attempts):

    feedback = ""
    prompt_chars = 0
    last_failure = ""

    for attempt in range(1, max_attempts + 1):

        prompt = build_prompt(
            text,
            feedback
        )

        prompt_chars += len(prompt)

        raw = mock_extract(
            prompt,
            ticket_id,
            attempt
        )

        try:
            result = parse(raw)

        except ValueError:
            last_failure = "parse"
            feedback = "The response was not valid JSON."
            continue

        problems = check(result)

        if problems:
            last_failure = "validation"
            feedback = "; ".join(problems)
            continue

        return {
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": result["issue_type"],
            "urgency": result["urgency"],
            "prompt_chars": prompt_chars,
            "result": result
        }

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": prompt_chars,
        "result": None
    }


def expected_issue(category):

    category = str(category).lower()

    mapping = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other"
    }

    return mapping.get(category, "other")


def main():

    tickets = pd.read_csv(
        TICKET_FILE,
        keep_default_na=False
    )

    tickets = tickets.sort_values(
        "ticket_id"
    ).head(300).copy()

    tickets["clean_text"] = tickets["text"].apply(
        clean_for_prompt
    )

    # Prompt cleaning measurement
    chars_before = int(
        tickets["text"].str.len().sum()
    )

    chars_after = int(
        tickets["clean_text"].str.len().sum()
    )

    reduction = (
        (chars_before - chars_after)
        / chars_before * 100
    )

    with open(
        f"{OUTPUT_DIR}/prompt_cleaning.json",
        "w"
    ) as file:

        json.dump({
            "chars_before": chars_before,
            "chars_after": chars_after,
            "reduction_pct": round(reduction, 2)
        }, file, indent=4)

    # Compare retry strategies
    tradeoff = []

    for max_attempts in [1, 2, 3]:

        accepted = 0
        rejected = 0
        total_calls = 0
        total_prompt_chars = 0

        for _, row in tickets.iterrows():

            result = extract(
                row["ticket_id"],
                row["clean_text"],
                max_attempts
            )

            total_calls += result["attempts"]
            total_prompt_chars += result["prompt_chars"]

            if result["status"] == "accepted":
                accepted += 1
            else:
                rejected += 1

        tradeoff.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": total_calls / len(tickets),
            "prompt_chars": total_prompt_chars
        })

    pd.DataFrame(tradeoff).to_csv(
        f"{OUTPUT_DIR}/extraction_tradeoff.csv",
        index=False
    )

    # Final results with max_attempts = 2
    results = []
    accepted_types = []

    for _, row in tickets.iterrows():

         result = extract(
             row["ticket_id"],
             row["clean_text"],
             2
         )

         results.append({
             "ticket_id": row["ticket_id"],
             "status": result["status"],
             "attempts": result["attempts"],
             "failure_reason": result["failure_reason"],
             "issue_type": result["issue_type"],
             "urgency": result["urgency"]
         })

         if result["status"] == "accepted":

             accepted_types.append(
                 result["issue_type"]
                 == expected_issue(row["category"])
             )

    result_df = pd.DataFrame(results)

    result_df.to_csv(
         f"{OUTPUT_DIR}/extraction_results.csv",
         index=False
    )

    agreement = (
         sum(accepted_types) / len(accepted_types)
         if accepted_types else 0
    )

    with open(
         f"{OUTPUT_DIR}/extraction_quality.json",
         "w"
    ) as file:

         json.dump({
             "accepted": len(accepted_types),
             "issue_type_agreement": round(agreement, 4)
         }, file, indent=4)

    print("Ticket extraction completed.")
    print(pd.DataFrame(tradeoff).to_string(index=False))
    print("Issue type agreement:", agreement)


if __name__ == "__main__":
    main()
