%%writefile /content/charts.py

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

METRO_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]


def prepare_tickets(tickets):
    df = tickets.copy()

    df["resolution_hours"] = pd.to_numeric(
        df["resolution_hours"],
        errors="coerce"
    )

    return df[df["resolution_hours"].notna()].copy()


def chart_city_bar(tickets):
    df = prepare_tickets(tickets)

    city_means = (
        df[df["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(city_means.index, city_means.values)

    for bar, value in zip(bars, city_means.values):
        if pd.notna(value):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.2f}",
                ha="center",
                va="bottom"
            )

    highest_city = city_means.idxmax()
    highest_value = city_means.max()

    ax.set_title(
        f"Highest mean resolution: {highest_city} ({highest_value:.2f} hours)"
    )
    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    df = prepare_tickets(tickets)

    values = df["resolution_hours"]

    mean_value = values.mean()
    median_value = values.median()

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(values, bins=20, edgecolor="black")

    ax.axvline(
        mean_value,
        linestyle="--",
        label=f"Mean = {mean_value:.2f}"
    )

    ax.axvline(
        median_value,
        linestyle=":",
        label=f"Median = {median_value:.2f}"
    )

    ax.set_title(
        f"Resolution time distribution: mean {mean_value:.2f} hours"
    )
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    df = features.copy()

    numeric_df = df.select_dtypes(include=[np.number])

    numeric_df = numeric_df.loc[
        :, numeric_df.nunique(dropna=True) > 1
    ]

    correlation = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(12, 9))

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    fig.colorbar(image, ax=ax, label="Correlation coefficient")

    ax.set_xticks(np.arange(len(correlation.columns)))
    ax.set_yticks(np.arange(len(correlation.columns)))

    ax.set_xticklabels(correlation.columns, rotation=45, ha="right")
    ax.set_yticklabels(correlation.columns)

    for i in range(len(correlation.columns)):
        for j in range(len(correlation.columns)):
            value = correlation.iloc[i, j]

            if pd.notna(value):
                ax.text(
                    j, i, f"{value:.2f}",
                    ha="center", va="center", fontsize=7
                )

    ax.set_title(
        f"Feature correlation heatmap: {len(correlation.columns)} features"
    )

    fig.tight_layout()
    return fig
