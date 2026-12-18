
import os
import json

import numpy as np
import pandas as pd
from scipy import stats


# ==========================================
# SETTINGS
# ==========================================

OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

ALPHA = 0.05

METRO_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    tickets = pd.read_csv(
        "data/clean/tickets.csv",
        keep_default_na=False
    )

    agents = pd.read_csv(
        "data/agents.csv"
    )

    # Keep only closed tickets
    tickets["resolution_hours"] = pd.to_numeric(
        tickets["resolution_hours"],
        errors="coerce"
    )

    closed = tickets[
        tickets["resolution_hours"].notna()
    ].copy()

    closed["created_at"] = pd.to_datetime(
        closed["created_at"],
        errors="coerce"
    )

    return closed, agents


# ==========================================
# 1. DESCRIPTIVE STATISTICS
# ==========================================

def create_descriptives(df):

    values = df["resolution_hours"]

    results = {
        "n": values.count(),
        "mean": values.mean(),
        "median": values.median(),
        "std_sample": values.std(ddof=1),
        "std_population": values.std(ddof=0),
        "skew": values.skew(),
        "q1": values.quantile(0.25),
        "q3": values.quantile(0.75)
    }

    output = pd.DataFrame(
        results.items(),
        columns=["metric", "value"]
    )

    output.to_csv(
        f"{OUTPUT_DIR}/descriptives.csv",
        index=False
    )

    return results


# ==========================================
# 2. OUTLIER DETECTION
# ==========================================

def create_outliers(df):

    values = df["resolution_hours"]

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    results = []

    # IQR rules
    for multiplier in [1.0, 1.5, 3.0]:

        upper_limit = q3 + multiplier * iqr

        count = int(
            (values > upper_limit).sum()
        )

        results.append({
            "method": "IQR",
            "parameter": multiplier,
            "count": count
        })

    # Z-score rule using population standard deviation
    mean = values.mean()
    std_population = values.std(ddof=0)

    z_scores = (
        values - mean
    ) / std_population

    z_count = int(
        (z_scores.abs() > 3).sum()
    )

    results.append({
        "method": "z_score",
        "parameter": 3,
        "count": z_count
    })

    pd.DataFrame(results).to_csv(
        f"{OUTPUT_DIR}/outliers.csv",
        index=False
    )


# ==========================================
# 3. SAMPLING AND CENTRAL LIMIT THEOREM
# ==========================================

def city_tvd(sample, population):

    sample_shares = (
        sample["city"].value_counts(normalize=True)
    )

    population_shares = (
        population["city"].value_counts(normalize=True)
    )

    all_cities = sample_shares.index.union(
        population_shares.index
    )

    sample_shares = sample_shares.reindex(
        all_cities,
        fill_value=0
    )

    population_shares = population_shares.reindex(
        all_cities,
        fill_value=0
    )

    return 0.5 * (
        sample_shares - population_shares
    ).abs().sum()


def create_sampling(df):

    population_mean = df["resolution_hours"].mean()

    # Simple random sample
    srs = df.sample(
        400,
        random_state=7
    )

    # Stratified sample
    stratified = (
        df.groupby(
            "city",
            group_keys=False
        )
        .sample(
            frac=400 / len(df),
            random_state=7
        )
    )

    # Convenience sample
    convenience = (
        df.sort_values(
            ["city", "ticket_id"]
        )
        .head(400)
    )

    samples = {
        "srs": srs,
        "stratified": stratified,
        "convenience": convenience
    }

    results = []

    for method, sample in samples.items():

        sample_mean = sample[
            "resolution_hours"
        ].mean()

        mean_error = abs(
            sample_mean - population_mean
        )

        tvd = city_tvd(
            sample,
            df
        )

        results.append({
            "method": method,
            "n": len(sample),
            "mean_error": mean_error,
            "city_tvd": tvd
        })

    pd.DataFrame(results).to_csv(
        f"{OUTPUT_DIR}/sampling.csv",
        index=False
    )


def create_clt(df):

    # Keep original ticket row order
    values = df[
        "resolution_hours"
    ].to_numpy()

    rng = np.random.default_rng(42)

    sample_means = []

    # 500 samples, each containing 50 values
    for _ in range(500):

        sample = rng.choice(
            values,
            size=50,
            replace=True
        )

        sample_means.append(
            sample.mean()
        )

    sample_means = np.array(sample_means)

    empirical_sd = sample_means.std(ddof=1)

    theoretical_se = (
        values.std(ddof=0) / np.sqrt(50)
    )

    ratio = empirical_sd / theoretical_se

    skew_means = pd.Series(
        sample_means
    ).skew()

    skew_population = pd.Series(
        values
    ).skew()

    result = {
        "empirical_sd_of_means": float(empirical_sd),
        "theoretical_se": float(theoretical_se),
        "ratio": float(ratio),
        "skew_of_means": float(skew_means),
        "skew_of_population": float(skew_population)
    }

    with open(
        f"{OUTPUT_DIR}/clt.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )


# ==========================================
# 4. FIVE HYPOTHESIS TESTS
# ==========================================

def create_hypothesis_tests(df, agents):

    results = []

    # --------------------------------------
    # T1: One-sample t-test
    # H0: Mean resolution time = 24 hours
    # --------------------------------------

    values = df["resolution_hours"].to_numpy()

    n = len(values)

    mean = np.mean(values)

    std = np.std(
        values,
        ddof=1
    )

    t1_stat = (
        mean - 24
    ) / (
        std / np.sqrt(n)
    )

    t1_df = n - 1

    t1_p = 2 * stats.t.sf(
        abs(t1_stat),
        df=t1_df
    )

    results.append({
        "test_id": "T1",
        "description": "One-sample t-test: mean resolution time = 24 hours",
        "statistic": t1_stat,
        "df": t1_df,
        "p_value": t1_p
    })

    # --------------------------------------
    # T2: Weekday vs weekend t-test
    # --------------------------------------

    weekday = df.loc[
        df["created_at"].dt.dayofweek < 5,
        "resolution_hours"
    ].to_numpy()

    weekend = df.loc[
        df["created_at"].dt.dayofweek >= 5,
        "resolution_hours"
    ].to_numpy()

    n1 = len(weekday)
    n2 = len(weekend)

    mean1 = np.mean(weekday)
    mean2 = np.mean(weekend)

    s1 = np.std(
        weekday,
        ddof=1
    )

    s2 = np.std(
        weekend,
        ddof=1
    )

    t2_stat = (
        mean1 - mean2
    ) / np.sqrt(
        (s1 ** 2 / n1) +
        (s2 ** 2 / n2)
    )

    t2_df = n1 + n2 - 2

    t2_p = 2 * stats.t.sf(
        abs(t2_stat),
        df=t2_df
    )

    results.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend resolution time",
        "statistic": t2_stat,
        "df": t2_df,
        "p_value": t2_p
    })

    # --------------------------------------
    # T3: Paired t-test for agents
    # --------------------------------------

    before = agents[
        "hours_before"
    ].to_numpy(dtype=float)

    after = agents[
        "hours_after"
    ].to_numpy(dtype=float)

    differences = before - after

    n3 = len(differences)

    difference_mean = np.mean(differences)

    difference_std = np.std(
        differences,
        ddof=1
    )

    t3_stat = (
        difference_mean
        / (difference_std / np.sqrt(n3))
    )

    t3_df = n3 - 1

    t3_p = 2 * stats.t.sf(
        abs(t3_stat),
        df=t3_df
    )

    results.append({
        "test_id": "T3",
        "description": "Paired t-test: agent hours before vs after training",
        "statistic": t3_stat,
        "df": t3_df,
        "p_value": t3_p
    })

    # --------------------------------------
    # T4: One-way ANOVA
    # --------------------------------------

    metro_groups = []

    for city in METRO_CITIES:

        group = df.loc[
            df["city"] == city,
            "resolution_hours"
        ].to_numpy()

        metro_groups.append(group)

    f_stat, t4_p = stats.f_oneway(
        *metro_groups
    )

    t4_df = len(metro_groups) - 1

    results.append({
        "test_id": "T4",
        "description": "One-way ANOVA: resolution time across four metro cities",
        "statistic": f_stat,
        "df": t4_df,
        "p_value": t4_p
    })

    # --------------------------------------
    # T5: Chi-square test of independence
    # --------------------------------------

    metro_tickets = df[
        df["city"].isin(METRO_CITIES)
    ]

    contingency_table = pd.crosstab(
        metro_tickets["city"],
        metro_tickets["channel"]
    )

    chi_stat, t5_p, t5_df, expected = (
        stats.chi2_contingency(
            contingency_table
        )
    )

    results.append({
        "test_id": "T5",
        "description": "Chi-square test: city vs ticket channel",
        "statistic": chi_stat,
        "df": t5_df,
        "p_value": t5_p
    })

    # --------------------------------------
    # Add decisions
    # --------------------------------------

    for result in results:

        if result["p_value"] < ALPHA:
            result["decision"] = "reject_H0"
        else:
            result["decision"] = "fail_to_reject_H0"

    pd.DataFrame(results).to_csv(
        f"{OUTPUT_DIR}/hypothesis_tests.csv",
        index=False
    )


# ==========================================
# 5. CONFIDENCE INTERVALS
# ==========================================

def create_confidence_intervals(df):

    results = []

    for city in METRO_CITIES:

        values = df.loc[
            df["city"] == city,
            "resolution_hours"
        ].to_numpy()

        n = len(values)

        mean = np.mean(values)

        std = np.std(
            values,
            ddof=1
        )

        standard_error = (
            std / np.sqrt(n)
        )

        critical_value = stats.t.ppf(
            0.975,
            df=n - 1
        )

        margin = (
            critical_value * standard_error
        )

        results.append({
            "city": city,
            "n": n,
            "mean": mean,
            "ci_low": mean - margin,
            "ci_high": mean + margin
        })

    pd.DataFrame(results).to_csv(
        f"{OUTPUT_DIR}/confidence_intervals.csv",
        index=False
    )


# ==========================================
# 6. TYPE I ERROR AND POWER SIMULATION
# ==========================================

def create_error_rates(df):

    values = df[
        "resolution_hours"
    ].to_numpy()

    population_mean = values.mean()

    scenarios = [
        (24, 40),
        (28, 40),
        (24, 160),
        (28, 160)
    ]

    results = []

    for true_mean, sample_size in scenarios:

        # Shift population to the required true mean
        shifted_values = (
            values - population_mean + true_mean
        )

        # Fresh generator for every scenario
        rng = np.random.default_rng(11)

        critical_value = stats.t.ppf(
            0.975,
            df=sample_size - 1
        )

        rejected = 0

        # Run 2000 simulated studies
        for _ in range(2000):

            sample = rng.choice(
                shifted_values,
                size=sample_size,
                replace=True
            )

            sample_mean = sample.mean()

            sample_std = sample.std(
                ddof=1
            )

            t_stat = (
                sample_mean - 24
            ) / (
                sample_std / np.sqrt(sample_size)
            )

            if abs(t_stat) > critical_value:
                rejected += 1

        rejection_rate = rejected / 2000

        results.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": rejection_rate
        })

    pd.DataFrame(results).to_csv(
        f"{OUTPUT_DIR}/error_rates.csv",
        index=False
    )


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("Loading Part C data...")

    tickets, agents = load_data()

    print("Closed tickets:", len(tickets))

    print("\n1. Creating descriptive statistics...")
    create_descriptives(tickets)

    print("2. Detecting outliers...")
    create_outliers(tickets)

    print("3. Creating sampling results...")
    create_sampling(tickets)

    print("4. Running Central Limit Theorem simulation...")
    create_clt(tickets)

    print("5. Running hypothesis tests...")
    create_hypothesis_tests(
        tickets,
        agents
    )

    print("6. Calculating confidence intervals...")
    create_confidence_intervals(tickets)

    print("7. Simulating Type I error and power...")
    create_error_rates(tickets)

    print("\nPart C statistics completed successfully.")

    print("\nGenerated files:")

    files = [
        "descriptives.csv",
        "outliers.csv",
        "sampling.csv",
        "clt.json",
        "hypothesis_tests.csv",
        "confidence_intervals.csv",
        "error_rates.csv"
    ]

    for file in files:
        print("outputs/" + file)


if __name__ == "__main__":
    main()
