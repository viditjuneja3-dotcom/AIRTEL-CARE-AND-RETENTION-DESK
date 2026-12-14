import csv
import json
import hashlib
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

# MockTicketAPI and fetch_all are already available globally from earlier cells.

# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------

def is_missing(value):
    """Identify empty strings and missing-value placeholders."""

    if pd.isna(value):
        return True

    return str(value).strip().lower() in ("", "na", "null", "none")


def clean_spaces(df):
    """Trim spaces and collapse repeated spaces in every column."""

    df = df.copy()

    for column in df.columns:
        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    return df


def convert_placeholders(df):
    """Convert missing-value placeholders into empty strings."""

    df = df.copy()

    for column in df.columns:
        if column == "cancellation_reason":
            continue

        df[column] = df[column].apply(
            lambda value: "" if is_missing(value) else value
        )

    return df


def file_sha256(path):
    """Calculate the SHA-256 hash of a file."""

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


# ---------------------------------------------------------
# 3. READ RAW FILES
# ---------------------------------------------------------

def read_raw_files():

    subscribers = pd.read_csv(
        DATA_DIR / "raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        DATA_DIR / "plans.csv",
        dtype=str,
        keep_default_na=False
    )

    usage = pd.read_csv(
        DATA_DIR / "monthly_usage.csv",
        dtype=str,
        keep_default_na=False
    )

    return subscribers, plans, usage


# ---------------------------------------------------------
# 4. AUDIT RAW SUBSCRIBER DATA
# ---------------------------------------------------------

def create_audit_report(raw, plans):

    df = raw.copy()

    def missing_count(column):
        return df[column].apply(is_missing).sum()

    tenure = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )

    charges = pd.to_numeric(
        df["monthly_charges_inr"], errors="coerce"
    )

    total = pd.to_numeric(
        df["total_billed_inr"], errors="coerce"
    )

    valid_for_billing = (
        tenure.between(1, 72)
        & (charges > 0)
    )

    billing_mismatch = (
        valid_for_billing
        & ((total - tenure * charges).abs() > 0.000001)
    )

    parsed_dates = pd.to_datetime(
        df["signup_date"], errors="coerce"
    )

    valid_plan_ids = set(plans["plan_id"])

    unknown_plan = (
        df["plan_id"].ne("")
        & ~df["plan_id"].isin(valid_plan_ids)
    )

    exact_duplicates = df.duplicated(keep="first")

    without_exact = df.loc[~exact_duplicates]

    key_duplicates = without_exact.duplicated(
        subset=["subscriber_id"],
        keep="first"
    )

    checks = [
        ("rows", len(df)),
        ("exact_duplicate_rows", int(exact_duplicates.sum())),
        ("key_duplicate_rows_after_exact", int(key_duplicates.sum())),
        ("missing_tenure_months", int(missing_count("tenure_months"))),
        ("missing_monthly_charges_inr", int(missing_count("monthly_charges_inr"))),
        ("missing_support_calls_30d", int(missing_count("support_calls_30d"))),
        ("missing_plan_id", int(missing_count("plan_id"))),
        ("contract_distinct_raw", int(df["contract"].nunique())),
        ("city_distinct_raw", int(df["city"].nunique())),
        ("tenure_out_of_range", int((~tenure.between(1, 72) & tenure.notna()).sum())),
        ("monthly_charges_not_positive", int(((charges <= 0) & charges.notna()).sum())),
        ("billing_total_mismatch", int(billing_mismatch.sum())),
        ("unparseable_signup_date", int(parsed_dates.isna().sum())),
        ("unknown_plan_id", int(unknown_plan.sum()))
    ]

    audit = pd.DataFrame(checks, columns=["check", "value"])

    audit.to_csv(
        OUTPUT_DIR / "audit_report.csv",
        index=False
    )

    return audit


# ---------------------------------------------------------
# 5. CLEAN SUBSCRIBER DATA
# ---------------------------------------------------------

def clean_subscribers(raw, plans):

    df = raw.copy()

    # Keep the original order for tie-breaking
    df["_original_order"] = range(len(df))

    # Clean spaces
    df = clean_spaces(df)

    # Convert placeholders to missing values
    df = convert_placeholders(df)

    # Normalize text columns
    df["name"] = df["name"].str.title()

    df["phone"] = (
        df["phone"]
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )

    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
    )

    df["contract"] = df["contract"].replace({
        "mnth-to-month": "month-to-month"
    })

    df["city"] = df["city"].str.title()

    # Remove exact duplicate rows
    before_exact = len(df)

    df = df.drop(
        columns=["_original_order"]
    ).drop_duplicates(
        keep="first"
    )

    exact_duplicates_dropped = before_exact - len(df)

    # Add a new order column for duplicate tie-breaking
    df["_original_order"] = range(len(df))

    # Keep the most recently updated subscriber record.
    # On equal dates, keep the later row.
    df["_last_updated_sort"] = pd.to_datetime(
        df["last_updated"], errors="coerce"
    )

    before_key = len(df)

    df = (
        df.sort_values(
            ["_last_updated_sort", "_original_order"],
            kind="stable"
        )
        .drop_duplicates(
            subset=["subscriber_id"],
            keep="last"
        )
    )

    stale_key_duplicates_dropped = before_key - len(df)

    df = df.drop(
        columns=["_last_updated_sort", "_original_order"]
    )

    # Reject missing or unknown plan IDs
    valid_plan_ids = set(plans["plan_id"])

    missing_plan = df["plan_id"].apply(is_missing)

    unknown_plan = (
        ~missing_plan
        & ~df["plan_id"].isin(valid_plan_ids)
    )

    rejected_subscribers = []

    for _, row in df[missing_plan].iterrows():
        rejected_subscribers.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "missing_plan_id"
        })

    for _, row in df[unknown_plan].iterrows():
        rejected_subscribers.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "unknown_plan_id"
        })

    df = df.loc[~(missing_plan | unknown_plan)].copy()

    # Convert numeric columns
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    # Invalid tenure becomes missing
    invalid_tenure = ~df["tenure_months"].between(1, 72)

    df.loc[invalid_tenure, "tenure_months"] = np.nan

    # Zero or negative charges become missing
    invalid_charges = df["monthly_charges_inr"] <= 0

    df.loc[invalid_charges, "monthly_charges_inr"] = np.nan

    # Remember which values need imputation
    df["tenure_months_imputed"] = df["tenure_months"].isna()

    df["monthly_charges_inr_imputed"] = (
        df["monthly_charges_inr"].isna()
    )

    df["support_calls_30d_imputed"] = (
        df["support_calls_30d"].isna()
    )

    # Median imputation for tenure
    tenure_median = df["tenure_months"].median()

    df["tenure_months"] = df["tenure_months"].fillna(
        tenure_median
    )

    # Median imputation for support calls
    support_median = df["support_calls_30d"].median()

    df["support_calls_30d"] = (
        df["support_calls_30d"].fillna(support_median)
    )

    # Median imputation within each plan
    plan_medians = df.groupby(
        "plan_id"
    )["monthly_charges_inr"].transform("median")

    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].fillna(plan_medians)
    )

    # Signup date cleaning
    parsed_dates = pd.to_datetime(
        df["signup_date"], errors="coerce"
    )

    df["signup_date_invalid"] = parsed_dates.isna()

    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    df["signup_date"] = df["signup_date"].fillna("")

    # Billing mismatch is calculated only when neither
    # tenure nor charges needed imputation.
    mismatch = (
        (df["tenure_months_imputed"] == False)
        & (df["monthly_charges_inr_imputed"] == False)
        & (
            (
                df["total_billed_inr"].astype(float)
                - df["tenure_months"]
                * df["monthly_charges_inr"]
            ).abs() > 0.000001
        )
    )

    df["billing_mismatch"] = mismatch

    # Make required integer columns actual integers
    integer_columns = [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for column in integer_columns:
        df[column] = df[column].astype(int)

    # Boolean columns
    boolean_columns = [
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]

    for column in boolean_columns:
        df[column] = df[column].astype(bool)

    # Sort and select the exact required output columns
    output_columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]

    df = (
        df.sort_values("subscriber_id")
        .reset_index(drop=True)
    )

    return (
        df[output_columns],
        rejected_subscribers,
        {
            "exact_duplicates_dropped": exact_duplicates_dropped,
            "stale_key_duplicates_dropped": stale_key_duplicates_dropped,
            "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
            "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
            "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
            "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
            "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum())
        }
    )


# ---------------------------------------------------------
# 6. RUN TICKET INGESTION
# ---------------------------------------------------------

def clean_tickets(clean_subscriber_ids):

    api = MockTicketAPI()

    tickets, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None
    )

    tickets_df = pd.DataFrame(tickets)

    rejected = []

    valid_ids = set(clean_subscriber_ids)

    orphan_mask = ~tickets_df["subscriber_id"].isin(valid_ids)

    for _, row in tickets_df[orphan_mask].iterrows():
        rejected.append({
            "entity": "ticket",
            "record_id": row["ticket_id"],
            "reason": "orphan_subscriber"
        })

    tickets_df = tickets_df.loc[~orphan_mask].copy()

    # Parse ticket creation time
    tickets_df["created_at"] = pd.to_datetime(
        tickets_df["created_at"], errors="coerce"
    ).dt.strftime("%Y-%m-%dT%H:%M:%S")

    # Keep open-ticket resolution hours empty
    tickets_df["resolution_hours" ] = pd.to_numeric(
        tickets_df["resolution_hours"], errors="coerce"
    )

    tickets_df["resolution_hours"] = (
        tickets_df["resolution_hours"].map(
            lambda x: "" if pd.isna(x) else x
        )
    )

    tickets_df = tickets_df.sort_values(
        "ticket_id"
    ).reset_index(drop=True)

    # Keep the columns supplied by the ticket API
    return tickets_df, rejected, stats


# ---------------------------------------------------------
# 7. CLEAN MONTHLY USAGE
# ---------------------------------------------------------

def clean_usage(usage, clean_subscriber_ids):

    df = usage.copy()

    df = clean_spaces(df)
    df = convert_placeholders(df)

    valid_ids = set(clean_subscriber_ids)

    orphan_mask = ~df["subscriber_id"].isin(valid_ids)

    rejected = []

    for _, row in df[orphan_mask].iterrows():
        rejected.append({
            "entity": "monthly_usage",
            "record_id": (
                str(row["subscriber_id"]) + "|" + str(row["month"])
            ),
            "reason": "orphan_subscriber"
        })

    df = df.loc[~orphan_mask].copy()

    df["data_gb"] = pd.to_numeric(
        df["data_gb"], errors="coerce"
    )

    df = df.sort_values(
        ["subscriber_id", "month"]
    ).reset_index(drop=True)

    return df, rejected


# ---------------------------------------------------------
# 8. IMPUTATION EXPERIMENT
# ---------------------------------------------------------

def run_imputation_experiment(raw, plans):

    df = clean_spaces(raw.copy())
    df = convert_placeholders(df)

    df["phone"] = (
        df["phone"]
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )

    # Repeat subscriber deduplication rules
    df["_order"] = range(len(df))

    df = df.drop_duplicates(keep="first")

    df["_date"] = pd.to_datetime(
        df["last_updated"], errors="coerce"
    )

    df = (
        df.sort_values(["_date", "_order"], kind="stable")
        .drop_duplicates("subscriber_id", keep="last")
    )

    valid_plan_ids = set(plans["plan_id"])

    df = df[
        df["plan_id"].isin(valid_plan_ids)
    ].copy()

    charges = pd.to_numeric(
        df["monthly_charges_inr"], errors="coerce"
    )

    # Exclude missing and invalid raw charges
    valid = charges.notna() & (charges > 0)

    df = df.loc[valid].copy()
    df["actual_charge"] = charges.loc[valid]

    df = df.sort_values("subscriber_id").reset_index(drop=True)

    rng = random.Random(7)

    selected_indices = rng.sample(
        range(len(df)), 200
    )

    hidden = df.loc[selected_indices].copy()

    training = df.drop(index=selected_indices).copy()

    global_mean = training["actual_charge"].mean()
    global_median = training["actual_charge"].median()

    plan_medians = training.groupby(
        "plan_id"
    )["actual_charge"].median()

    predictions = {
        "global_mean": [
            global_mean
        ] * len(hidden),

        "global_median": [
            global_median
        ] * len(hidden),

        "plan_median": [
            plan_medians.loc[plan]
            for plan in hidden["plan_id"]
        ]
    }

    results = []

    for strategy, values in predictions.items():

        mae = np.mean(
            np.abs(
                hidden["actual_charge"].to_numpy()
                - np.asarray(values)
            )
        )

        results.append({
            "strategy": strategy,
            "mae_inr": round(float(mae), 2)
        })

    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "imputation_experiment.csv",
        index=False
    )


# ---------------------------------------------------------
# 9. SAVE REJECTED ROWS
# ---------------------------------------------------------

def save_rejected_rows(rows):

    columns = [
        "entity",
        "record_id",
        "reason"
    ]

    pd.DataFrame(
        rows,
        columns=columns
    ).to_csv(
        OUTPUT_DIR / "rejected_rows.csv",
        index=False
    )


# ---------------------------------------------------------
# 10. COMPLETE CLEANING RUN
# ---------------------------------------------------------

def run_cleaning():

    raw_subscribers, plans, raw_usage = read_raw_files()

    # Audit raw subscribers
    create_audit_report(raw_subscribers, plans)

    # Clean subscribers
    subscribers, rejected_subscribers, clean_stats = (
        clean_subscribers(raw_subscribers, plans)
    )

    # Save subscribers
    subscribers.to_csv(
        CLEAN_DIR / "subscribers.csv",
        index=False
    )

    subscriber_ids = subscribers["subscriber_id"].tolist()

    # Clean tickets
    tickets, rejected_tickets, ingest_stats = clean_tickets(
        subscriber_ids
    )

    tickets.to_csv(
        CLEAN_DIR / "tickets.csv",
        index=False
    )

    # Clean monthly usage
    usage, rejected_usage = clean_usage(
        raw_usage, subscriber_ids
    )

    usage.to_csv(
        CLEAN_DIR / "monthly_usage.csv",
        index=False
    )

    # Combine rejected records
    rejected = (
        rejected_subscribers
        + rejected_tickets
        + rejected_usage
    )

    save_rejected_rows(rejected)

    # Measure imputation alternatives
    run_imputation_experiment(
        raw_subscribers, plans
    )

    # Return statistics for the cleaning log
    return {
        **clean_stats,
        "rejected_subscribers": len(rejected_subscribers),
        "subscribers_out": len(subscribers),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage)
    }


# ---------------------------------------------------------
# 11. MAIN PROGRAM
# ---------------------------------------------------------

def main():

    print("Starting Part A data cleaning...")

    # First complete run
    stats = run_cleaning()

    first_hash = file_sha256(
        CLEAN_DIR / "subscribers.csv"
    )

    # Second complete run to test repeatability
    run_cleaning()

    second_hash = file_sha256(
        CLEAN_DIR / "subscribers.csv"
    )

    stats["sha256_run1"] = first_hash
    stats["sha256_run2"] = second_hash

    # Save final cleaning log
    with open(
        OUTPUT_DIR / "clean_log.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            stats,
            file,
            indent=4
        )

    print("\nCleaning completed!")
    print("Subscribers:", stats["subscribers_out"])
    print("Tickets:", stats["tickets_out"])
    print("Monthly usage rows:", stats["usage_rows_out"])
    print("Rejected subscribers:", stats["rejected_subscribers"])
    print("Rejected tickets:", stats["rejected_tickets"])
    print("Rejected usage rows:", stats["rejected_usage_rows"])

    print(
        "Repeatability:",
        "PASS" if first_hash == second_hash else "FAIL"
    )

    print("\nOutput files saved successfully.")


if __name__ == "__main__":
    main()
