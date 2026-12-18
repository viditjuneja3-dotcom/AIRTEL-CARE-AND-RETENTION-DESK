%%writefile charts.py


import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


# ==========================================
# SETTINGS
# ==========================================

METRO_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]


# ==========================================
# HELPER FUNCTION
# ==========================================

def prepare_tickets(tickets):

    df = tickets.copy()

    df["resolution_hours"] = pd.to_numeric(
        df["resolution_hours"],
        errors="coerce"
    )

    # Only closed tickets
    df = df[
        df["resolution_hours"].notna()
    ].copy()

    return df


# ==========================================
# CHART 1: CITY-WISE BAR CHART
# ==========================================

def chart_city_bar(tickets):

    df = prepare_tickets(tickets)

    # Calculate mean resolution time for each metro city
    city_means = (
        df[df["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        city_means.index,
        city_means.values
    )

    # Add value labels above bars
    for bar, value in zip(bars, city_means.values):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom"
        )

    # Find the city with the highest average
    highest_city = city_means.idxmax()
    highest_value = city_means.max()

    ax.set_title(
        f"Highest mean resolution: {highest_city} ({highest_value:.2f} hours)"
    )

    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution time (hours)")

    # Y-axis must start at zero
    ax.set_ylim(bottom=0)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    fig.tight_layout()

    return fig


# ==========================================
# CHART 2: RESOLUTION TIME HISTOGRAM
# ==========================================

def chart_resolution_hist(tickets):

    df = prepare_tickets(tickets)

    values = df["resolution_hours"]

    mean_value = values.mean()
    median_value = values.median()

    fig, ax = plt.subplots(figsize=(9, 5))

    # Histogram with more than 5 bins
    ax.hist(
        values,
        bins=20,
        edgecolor="black",
        alpha=0.8
    )

    # Mean line
    ax.axvline(
        mean_value,
        linestyle="--",
        linewidth=2,
        label=f"Mean = {mean_value:.2f}"
    )

    # Median line
    ax.axvline(
        median_value,
        linestyle=":",
        linewidth=2,
        label=f"Median = {median_value:.2f}"
    )

    ax.set_title(
        f"Resolution time distribution: mean {mean_value:.2f} hours"
    )

    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")

    ax.legend()

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    fig.tight_layout()

    return fig


# ==========================================
# CHART 3: CORRELATION HEATMAP
# ==========================================

def chart_corr_heatmap(features):

    df = features.copy()

    # Keep numeric columns only
    numeric_df = df.select_dtypes(
        include=[np.number]
    )

    # Remove columns with no variation
    numeric_df = numeric_df.loc[
        :,
        numeric_df.nunique(dropna=True) > 1
    ]

    # Calculate correlation matrix
    correlation = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(12, 9))

    # Draw heatmap using Matplotlib
    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    # Add color bar
    fig.colorbar(
        image,
        ax=ax,
        label="Correlation coefficient"
    )

    # Add column names
    ax.set_xticks(
        np.arange(len(correlation.columns))
    )

    ax.set_yticks(
        np.arange(len(correlation.columns))
    )

    ax.set_xticklabels(
        correlation.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(
        correlation.columns
    )

    # Write correlation values inside cells
    for i in range(len(correlation.columns)):

        for j in range(len(correlation.columns)):

            value = correlation.iloc[i, j]

            if pd.notna(value):

                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7
                )

    # Find the strongest absolute correlation
    corr_values = correlation.abs().copy()

    np.fill_diagonal(
        corr_values.values,
        np.nan
    )

    if corr_values.notna().any().any():

        strongest = corr_values.stack().idxmax()

        strongest_value = correlation.loc[
            strongest[0],
            strongest[1]
        ]

        title = (
            f"Feature correlations: strongest pair "
            f"{strongest_value:.2f}"
        )

    else:

        title = (
            f"Feature correlation heatmap: "
            f"{len(correlation.columns)} features"
        )

    ax.set_title(title)

    fig.tight_layout()

    return fig
