
import os
import json
import pandas as pd


OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


URGENCY_ORDER = {
    "urgent": 0,
    "normal": 1,
    "low": 2
}

RISK_ORDER = {
    "High": 0,
    "Medium": 1,
    "Low": 2
}


def load_data():

    extraction = pd.read_csv(
        "outputs/extraction_results.csv",
        keep_default_na=False
    )

    tickets = pd.read_csv(
        "data/clean/tickets.csv",
        keep_default_na=False
    )

    churn_scores = pd.read_csv(
        "outputs/churn_scores.csv"
    )

    features = pd.read_csv(
        "outputs/subscriber_features.csv"
    )

    return extraction, tickets, churn_scores, features


def build_queues(
    extraction,
    tickets,
    churn_scores
):

    # Keep accepted extractions only
    accepted = extraction[
        extraction["status"] == "accepted"
    ].copy()

    # Attach ticket details
    merged = accepted.merge(
        tickets[
            [
                "ticket_id",
                "subscriber_id",
                "created_at"
            ]
        ],
        on="ticket_id",
        how="inner"
    )

    # Attach churn scores
    merged = merged.merge(
        churn_scores[
            [
                "subscriber_id",
                "risk_band",
                "churn_probability"
            ]
        ],
        on="subscriber_id",
        how="inner"
    )

    # Create numeric urgency order
    merged["urgency_order"] = (
        merged["urgency"]
        .map(URGENCY_ORDER)
    )

    merged["risk_order"] = (
        merged["risk_band"]
        .map(RISK_ORDER)
    )

    merged["created_at"] = pd.to_datetime(
        merged["created_at"],
        errors="coerce"
    )

    # ------------------------------------
    # Urgency-only queue
    # ------------------------------------

    urgency_queue = merged.sort_values(
        [
            "urgency_order",
            "created_at",
            "ticket_id"
        ],
        ascending=True
    ).head(25).copy()

    # ------------------------------------
    # Risk-aware queue
    # ------------------------------------

    risk_queue = merged.sort_values(
        [
            "urgency_order",
            "risk_order",
            "created_at",
            "ticket_id"
        ],
        ascending=True
    ).head(25).copy()

    return urgency_queue, risk_queue


def evaluate_queue(
    urgency_queue,
    risk_queue,
    features
):

    # Base churn rate
    base_churn_rate = features["churned"].mean()

    churn_lookup = features.set_index(
        "subscriber_id"
    )["churned"]

    # Distinct subscribers in urgency-only queue
    urgency_ids = (
        urgency_queue["subscriber_id"]
        .drop_duplicates()
    )

    urgency_churn_rate = (
        urgency_ids.map(churn_lookup).mean()
    )

    # Distinct subscribers in risk-aware queue
    risk_ids = (
        risk_queue["subscriber_id"]
        .drop_duplicates()
    )

    risk_churn_rate = (
        risk_ids.map(churn_lookup).mean()
    )

    # Lift over base churn rate
    lift = (
        risk_churn_rate / base_churn_rate
        if base_churn_rate > 0
        else 0
    )

    # Number of low-band tickets in urgency-only queue
    low_band_tickets = int(
        (urgency_queue["risk_band"] == "Low").sum()
    )

    return {
        "base_churn_rate": round(
            float(base_churn_rate),
            4
        ),
        "urgency_only_distinct_subscribers": int(
            urgency_ids.nunique()
        ),
        "urgency_only_churn_rate": round(
            float(urgency_churn_rate),
            4
        ),
        "risk_aware_distinct_subscribers": int(
            risk_ids.nunique()
        ),
        "risk_aware_churn_rate": round(
            float(risk_churn_rate),
            4
        ),
        "risk_aware_lift": round(
            float(lift),
            2
        ),
        "urgency_only_low_band_tickets": low_band_tickets
    }


def main():

    print("Loading Part E data...")

    extraction, tickets, churn_scores, features = load_data()

    urgency_queue, risk_queue = build_queues(
        extraction,
        tickets,
        churn_scores
    )

    # Required risk-aware queue output
    output_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability"
    ]

    risk_queue[output_columns].to_csv(
        f"{OUTPUT_DIR}/priority_queue.csv",
        index=False
    )

    evaluation = evaluate_queue(
        urgency_queue,
        risk_queue,
        features
    )

    with open(
        f"{OUTPUT_DIR}/queue_evaluation.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            evaluation,
            file,
            indent=4
        )

    print("\nRisk-aware priority queue:")
    print(
        risk_queue[output_columns].to_string(index=False)
    )

    print("\nQueue evaluation:")
    print(
        json.dumps(
            evaluation,
            indent=4
        )
    )


if __name__ == "__main__":
    main()
