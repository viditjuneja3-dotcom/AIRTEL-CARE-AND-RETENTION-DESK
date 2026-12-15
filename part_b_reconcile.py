
"""
Part B - Reconcile SQLite, pandas and DuckDB.

SQLite rounds half values away from zero, while pandas uses
round-half-to-even. Therefore, values can differ by exactly 0.01.
The comparison uses a tolerance of 0.01 + 1e-9 to allow for
floating-point representation differences.
"""

import os
import re
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


# ==========================================
# FILE PATHS
# ==========================================

DB_PATH = "data/care.db"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    plans = pd.read_csv(
        "data/plans.csv"
    )

    usage = pd.read_csv(
        "data/clean/monthly_usage.csv"
    )

    subscribers["monthly_charges_inr"] = pd.to_numeric(
        subscribers["monthly_charges_inr"]
    )

    subscribers["churned"] = pd.to_numeric(
        subscribers["churned"]
    )

    usage["data_gb"] = pd.to_numeric(
        usage["data_gb"]
    )

    return subscribers, plans, usage


# ==========================================
# PANDAS QUERY 02: PLAN SUMMARY
# ==========================================

def pandas_q02(subscribers, plans):

    merged = subscribers.merge(
        plans[["plan_id"]],
        on="plan_id",
        how="inner"
    )

    result = (
        merged.groupby("plan_id")
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", "mean")
        )
        .reset_index()
    )

    result["churn_rate_pct"] *= 100

    return result.sort_values(
        "plan_id"
    ).reset_index(drop=True)


# ==========================================
# PANDAS QUERY 03: PLAN LEFT JOIN
# ==========================================

def pandas_q03(subscribers, plans):

    counts = (
        subscribers.groupby("plan_id")
        .agg(
            subscribers=("subscriber_id", "count")
        )
        .reset_index()
    )

    result = plans[
        ["plan_id", "plan_name"]
    ].merge(
        counts,
        on="plan_id",
        how="left"
    )

    result["subscribers"] = (
        result["subscribers"]
        .fillna(0)
        .astype(int)
    )

    return result.sort_values(
        "plan_id"
    ).reset_index(drop=True)


# ==========================================
# PANDAS QUERY 05: SET OPERATIONS
# ==========================================

def pandas_q05(tickets):

    billing = set(
        tickets.loc[
            tickets["category"] == "Billing",
            "subscriber_id"
        ].dropna().unique()
    )

    router = set(
        tickets.loc[
            tickets["category"] == "Router",
            "subscriber_id"
        ].dropna().unique()
    )

    result = pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router)
    }])

    return result


# ==========================================
# PANDAS QUERY 07: TOP PER CITY
# ==========================================

def pandas_q07(subscribers):

    df = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()

    # Sort for deterministic row numbering
    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    )

    grouped = df.groupby("city")

    # ROW_NUMBER
    df["row_num"] = grouped.cumcount() + 1

    # RANK
    df["rnk"] = grouped[
        "monthly_charges_inr"
    ].rank(
        method="min",
        ascending=False
    ).astype(int)

    # DENSE_RANK
    df["dense_rnk"] = grouped[
        "monthly_charges_inr"
    ].rank(
        method="dense",
        ascending=False
    ).astype(int)

    # City average
    df["city_avg_charges_inr"] = grouped[
        "monthly_charges_inr"
    ].transform("mean")

    # Keep top three rows in each city
    df = df[df["row_num"] <= 3]

    columns = [
        "city",
        "subscriber_id",
        "monthly_charges_inr",
        "row_num",
        "rnk",
        "dense_rnk",
        "city_avg_charges_inr"
    ]

    return df[columns].reset_index(drop=True)


# ==========================================
# PANDAS QUERY 08: USAGE TREND
# ==========================================

def pandas_q08(usage):

    df = usage.copy()

    df["month"] = df["month"].astype(str)

    df = df.sort_values(
        ["subscriber_id", "month"]
    )

    grouped = df.groupby("subscriber_id")

    # Previous month's usage
    df["previous_data_gb"] = grouped[
        "data_gb"
    ].shift(1)

    # Three-month moving average
    df["moving_average"] = grouped[
        "data_gb"
    ].transform(
        lambda x: x.rolling(
            window=3,
            min_periods=1
        ).mean()
    )

    # October records
    october = df[
        df["month"] == "2026-10"
    ].copy()

    october["usage_change_pct"] = (
        (
            october["data_gb"]
            - october["previous_data_gb"]
        )
        * 100
        / october["previous_data_gb"]
    )

    october.loc[
        october["previous_data_gb"] == 0,
        "usage_change_pct"
    ] = np.nan

    october["usage_change_pct"] = (
        october["usage_change_pct"].round(2)
    )

    october["usage_3m_avg_gb"] = (
        october["moving_average"].round(2)
    )

    result = october[[
        "subscriber_id",
        "data_gb",
        "previous_data_gb",
        "usage_change_pct",
        "usage_3m_avg_gb"
    ]].copy()

    result.columns = [
        "subscriber_id",
        "usage_oct_gb",
        "usage_sep_gb",
        "usage_change_pct",
        "usage_3m_avg_gb"
    ]

    return result.sort_values(
        "subscriber_id"
    ).reset_index(drop=True)


# ==========================================
# DUCKDB QUERY 07
# ==========================================

def duckdb_q07(subscribers):

    con = duckdb.connect()

    con.register(
        "subscribers_df",
        subscribers
    )

    query = """
        WITH ranked_subscribers AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,

                ROW_NUMBER() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC,
                             subscriber_id ASC
                ) AS row_num,

                RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS rnk,

                DENSE_RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS dense_rnk,

                AVG(monthly_charges_inr) OVER (
                    PARTITION BY city
                ) AS city_avg_charges_inr

            FROM subscribers_df
        )

        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            row_num,
            rnk,
            dense_rnk,
            city_avg_charges_inr

        FROM ranked_subscribers

        WHERE row_num <= 3

        ORDER BY city, row_num
    """

    result = con.execute(query).df()

    con.close()

    return result


# ==========================================
# DUCKDB QUERY 08
# ==========================================

def duckdb_q08(usage):

    con = duckdb.connect()

    con.register(
        "usage_df",
        usage
    )

    query = """
        WITH usage_windows AS (
            SELECT
                subscriber_id,
                month,
                data_gb,

                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                ) AS previous_data_gb,

                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS moving_average

            FROM usage_df
        )

        SELECT
            subscriber_id,
            data_gb AS usage_oct_gb,
            previous_data_gb AS usage_sep_gb,

            CASE
                WHEN previous_data_gb IS NULL
                  OR previous_data_gb = 0
                THEN NULL
                ELSE ROUND(
                    (data_gb - previous_data_gb)
                    * 100.0 / previous_data_gb,
                    2
                )
            END AS usage_change_pct,

            ROUND(moving_average, 2) AS usage_3m_avg_gb

        FROM usage_windows

        WHERE month = '2026-10'

        ORDER BY subscriber_id
    """

    result = con.execute(query).df()

    con.close()

    return result


# ==========================================
# COMPARE TWO DATAFRAMES
# ==========================================

def compare_results(sql_df, other_df):

    if list(sql_df.columns) != list(other_df.columns):
        return False

    if len(sql_df) != len(other_df):
        return False

    sql_df = sql_df.reset_index(drop=True)
    other_df = other_df.reset_index(drop=True)

    tolerance = 0.01 + 1e-9

    for column in sql_df.columns:

        left = sql_df[column]
        right = other_df[column]

        # Compare numeric columns
        if (
            pd.api.types.is_numeric_dtype(left)
            and pd.api.types.is_numeric_dtype(right)
        ):

            a = pd.to_numeric(
                left,
                errors="coerce"
            ).to_numpy(dtype=float)

            b = pd.to_numeric(
                right,
                errors="coerce"
            ).to_numpy(dtype=float)

            if not np.all(
                np.isclose(
                    a,
                    b,
                    atol=tolerance,
                    rtol=0,
                    equal_nan=True
                )
            ):
                return False

        else:

            a = left.fillna("").astype(str)
            b = right.fillna("").astype(str)

            if not a.equals(b):
                return False

    return True


# ==========================================
# READ SQLITE RESULTS
# ==========================================

def read_sql_result(query_name):

    path = f"outputs/sql_{query_name}.csv"

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run python run_queries.py first."
        )

    return pd.read_csv(path)


# ==========================================
# RUN Q01 WITHOUT LIMIT AND OFFSET
# ==========================================

def q01_unpaged_count(con):

    query = """
        SELECT COUNT(*)
        FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
    """

    count = con.execute(query).fetchone()[0]

    with open(
        "outputs/q01_unpaged_rows.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(str(count) + "\n")

    return count


# ==========================================
# LOAD SQL QUERY FROM queries.sql
# ==========================================

def get_named_query(name):

    with open(
        "queries.sql",
        "r",
        encoding="utf-8"
    ) as file:
        content = file.read()

    pattern = (
        r"^-- name: "
        + re.escape(name)
        + r"\s*\n(.*?)(?=^-- name:|\Z)"
    )

    match = re.search(
        pattern,
        content,
        flags=re.M | re.S
    )

    if not match:
        raise ValueError(
            f"Query {name} not found in queries.sql"
        )

    return match.group(1).strip().rstrip(";")


# ==========================================
# MEASURE EXECUTION TIME
# ==========================================

def measure_time(function):

    start = time.perf_counter()

    result = function()

    elapsed = time.perf_counter() - start

    return result, elapsed


# ==========================================
# ENGINE COMPARISON
# ==========================================

def create_engine_comparison(
    con,
    subscribers,
    plans,
    usage
):

    timings = []

    # SQLite q07 and q08
    for query_name in ["q07_top_per_city", "q08_usage_trend"]:

        sql = get_named_query(query_name)

        _, seconds = measure_time(
            lambda: pd.read_sql_query(sql, con)
        )

        timings.append({
            "engine": "SQLite",
            "query": query_name,
            "seconds": seconds
        })

    # Pandas q07
    _, seconds = measure_time(
        lambda: pandas_q07(subscribers)
    )

    timings.append({
        "engine": "pandas",
        "query": "q07_top_per_city",
        "seconds": seconds
    })

    # Pandas q08
    _, seconds = measure_time(
        lambda: pandas_q08(usage)
    )

    timings.append({
        "engine": "pandas",
        "query": "q08_usage_trend",
        "seconds": seconds
    })

    # DuckDB q07
    _, seconds = measure_time(
        lambda: duckdb_q07(subscribers)
    )

    timings.append({
        "engine": "DuckDB",
        "query": "q07_top_per_city",
        "seconds": seconds
    })

    # DuckDB q08
    _, seconds = measure_time(
        lambda: duckdb_q08(usage)
    )

    timings.append({
        "engine": "DuckDB",
        "query": "q08_usage_trend",
        "seconds": seconds
    })

    pd.DataFrame(timings).to_csv(
        "outputs/engine_comparison.csv",
        index=False
    )


# ==========================================
# MAIN RECONCILIATION
# ==========================================

def main():

    print("Loading data...")

    subscribers, plans, usage = load_data()

    tickets = pd.read_csv(
        "data/clean/tickets.csv",
        dtype=str,
        keep_default_na=False
    )

    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")

    results = []

    # --------------------------------------
    # q02: pandas comparison
    # --------------------------------------

    print("Reconciling q02...")

    sql = read_sql_result("q02_plan_summary")
    other = pandas_q02(subscribers, plans)

    results.append({
        "query": "q02_plan_summary",
        "engine": "pandas",
        "rows_sql": len(sql),
        "rows_other": len(other),
        "match": compare_results(sql, other)
    })

    # --------------------------------------
    # q03: pandas comparison
    # --------------------------------------

    print("Reconciling q03...")

    sql = read_sql_result("q03_plan_leftjoin")
    other = pandas_q03(subscribers, plans)

    results.append({
        "query": "q03_plan_leftjoin",
        "engine": "pandas",
        "rows_sql": len(sql),
        "rows_other": len(other),
        "match": compare_results(sql, other)
    })

    # --------------------------------------
    # q05: pandas comparison
    # --------------------------------------

    print("Reconciling q05...")

    sql = read_sql_result("q05_set_operations")
    other = pandas_q05(tickets)

    results.append({
        "query": "q05_set_operations",
        "engine": "pandas",
        "rows_sql": len(sql),
        "rows_other": len(other),
        "match": compare_results(sql, other)
    })

    # --------------------------------------
    # q07: pandas comparison
    # --------------------------------------

    print("Reconciling q07 with pandas...")

    sql = read_sql_result("q07_top_per_city")
    other = pandas_q07(subscribers)

    results.append({
        "query": "q07_top_per_city",
        "engine": "pandas",
        "rows_sql": len(sql),
        "rows_other": len(other),
        "match": compare_results(sql, other)
    })

    # --------------------------------------
    # q07: DuckDB comparison
    # --------------------------------------

    print("Reconciling q07 with DuckDB...")

    duck_result = duckdb_q07(subscribers)

    results.append({
        "query": "q07_top_per_city",
        "engine": "duckdb",
        "rows_sql": len(sql),
        "rows_other": len(duck_result),
        "match": compare_results(sql, duck_result)
    })

    # --------------------------------------
    # q08: pandas comparison
    # --------------------------------------

    print("Reconciling q08...")

    sql = read_sql_result("q08_usage_trend")
    other = pandas_q08(usage)

    results.append({
        "query": "q08_usage_trend",
        "engine": "pandas",
        "rows_sql": len(sql),
        "rows_other": len(other),
        "match": compare_results(sql, other)
    })

    # --------------------------------------
    # q01 without LIMIT/OFFSET
    # --------------------------------------

    print("Checking q01 unpaged count...")

    unpaged_count = q01_unpaged_count(con)

    # --------------------------------------
    # Save reconciliation report
    # --------------------------------------

    report = pd.DataFrame(
        results,
        columns=[
            "query",
            "engine",
            "rows_sql",
            "rows_other",
            "match"
        ]
    )

    report.to_csv(
        "outputs/sql_pandas_reconciliation.csv",
        index=False
    )

    # --------------------------------------
    # Save execution time comparison
    # --------------------------------------

    print("Measuring engine execution times...")

    create_engine_comparison(
        con,
        subscribers,
        plans,
        usage
    )

    con.close()

    # --------------------------------------
    # Final status
    # --------------------------------------

    print("\nReconciliation results:")
    print(report.to_string(index=False))

    print("\nQ01 unpaged rows:", unpaged_count)

    print("\nAll output files saved.")

    if report["match"].all():
        print("SUCCESS: All six comparisons match.")
    else:
        print("WARNING: Some comparisons do not match.")
        print("Check the relevant query and source data.")


if __name__ == "__main__":
    main()
