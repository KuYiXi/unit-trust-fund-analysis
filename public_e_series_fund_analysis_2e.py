from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if sys.version_info[:2] == (3, 12):
    sys.path.insert(0, str(ROOT / "_pydeps"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_ANALYSIS_DIR = ROOT / "jupyter" / "(2e) Analysis of Public Mutual Fund"
sys.path.insert(0, str(BASE_ANALYSIS_DIR))

import public_mutual_fund_analysis_2e as base


NOTEBOOK_FILENAME = "(2e) Analysis of Public e-series fund.ipynb"
CLEAN_FILENAME = "public_e_series_fund_clean_2e.csv"
METRICS_FILENAME = "public_e_series_fund_metrics_2e.csv"
CATEGORY_SUMMARY_FILENAME = "public_e_series_fund_category_summary_2e.csv"
CATEGORY_RANKINGS_FILENAME = "public_e_series_fund_category_rankings_2e.csv"
AWARD_SUMMARY_FILENAME = "public_e_series_fund_award_summary_2e.csv"
TOP_CANDIDATES_FILENAME = "public_e_series_fund_top_candidates_2e.csv"
RISK_RETURN_CHART_FILENAME = "public_e_series_fund_risk_return_2e.png"
TOP_CANDIDATES_CHART_FILENAME = "public_e_series_fund_top_candidates_2e.png"
AWARD_COMPARISON_CHART_FILENAME = "public_e_series_fund_award_comparison_2e.png"

EXPERIMENT_DATE = "2026-07-23"
NAME_PATTERN = r"^PUBLIC e-"
MIN_VALID_YEARS = 3


def load_source_data(output_dir: str | Path) -> pd.DataFrame:
    source = base.load_source_data(output_dir)
    mask = source["Fund Name"].astype(str).str.match(NAME_PATTERN, na=False)
    e_series = source.loc[mask].reset_index(drop=True)
    if e_series.empty:
        raise ValueError("No Public e-series funds matched the expected naming pattern.")
    return e_series


def apply_screening_threshold(metrics: pd.DataFrame) -> pd.DataFrame:
    refreshed = metrics.copy()
    refreshed["eligible_for_screening"] = refreshed["valid_years_count"] >= MIN_VALID_YEARS
    refreshed["screening_rank_in_category"] = np.nan

    for category, category_frame in refreshed.groupby("Category", dropna=False):
        eligible_index = category_frame.index[category_frame["eligible_for_screening"].fillna(False)]
        if len(eligible_index) == 0:
            continue
        refreshed.loc[eligible_index, "screening_rank_in_category"] = (
            refreshed.loc[eligible_index, "composite_score"].rank(method="dense", ascending=False)
        )

    return refreshed


def build_category_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    category_summary = (
        metrics.groupby("Category", dropna=False)
        .agg(
            fund_count=("Fund Name", "count"),
            eligible_fund_count=("eligible_for_screening", "sum"),
            award_winner_count=("Award winner", lambda values: int((values == "Yes").sum())),
            average_geometric_return=("geometric_avg_return", "mean"),
            median_geometric_return=("geometric_avg_return", "median"),
            average_annual_volatility=("annual_volatility", "mean"),
            average_downside_deviation=("downside_deviation", "mean"),
            average_max_drawdown_proxy=("max_drawdown_proxy", "mean"),
            average_positive_year_share=("positive_year_share", "mean"),
            average_top_half_share=("top_half_share", "mean"),
        )
        .reset_index()
    )
    eligible_composite = (
        metrics.loc[metrics["eligible_for_screening"]]
        .groupby("Category", dropna=False)["composite_score"]
        .mean()
    )
    category_summary["average_composite_score"] = category_summary["Category"].map(eligible_composite)
    return category_summary.sort_values(
        ["eligible_fund_count", "average_composite_score", "Category"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def plot_risk_return(metrics: pd.DataFrame, output_path: str | Path) -> None:
    categories = [category for category in sorted(metrics["Category"].dropna().unique()) if category != "Unclassified"]
    if "Unclassified" in metrics["Category"].values:
        categories.append("Unclassified")

    plot_metrics = metrics.loc[
        metrics["eligible_for_screening"] & metrics["geometric_avg_return"].notna() & metrics["annual_volatility"].notna()
    ].copy()

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    flat_axes = axes.flatten()

    for axis in flat_axes:
        axis.set_visible(False)

    for index, category in enumerate(categories[: len(flat_axes)]):
        axis = flat_axes[index]
        axis.set_visible(True)
        category_frame = plot_metrics.loc[plot_metrics["Category"] == category].copy()
        if category_frame.empty:
            axis.set_title(category)
            axis.text(0.5, 0.5, "No eligible funds", ha="center", va="center", transform=axis.transAxes)
            continue

        scatter = axis.scatter(
            category_frame["annual_volatility"] * 100.0,
            category_frame["geometric_avg_return"] * 100.0,
            c=category_frame["composite_score"],
            cmap="viridis",
            s=70,
            edgecolors="white",
            linewidths=0.6,
            alpha=0.9,
        )
        for _, row in category_frame.nlargest(3, "composite_score").iterrows():
            axis.annotate(
                row["Fund Name"],
                (row["annual_volatility"] * 100.0, row["geometric_avg_return"] * 100.0),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=7,
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "#d1d5db", "alpha": 0.85},
            )

        axis.set_title(category)
        axis.set_xlabel("Annual volatility (%)")
        axis.set_ylabel("Geometric average return (%)")
        axis.grid(alpha=0.25)
        fig.colorbar(scatter, ax=axis, shrink=0.82, pad=0.02, label="Composite score")

    fig.suptitle("Public e-series Funds: Risk vs Return by Category", fontsize=16, weight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_top_candidates(top_candidates: pd.DataFrame, output_path: str | Path) -> None:
    categories = list(top_candidates["Category"].dropna().unique())
    fig, axes = plt.subplots(len(categories), 1, figsize=(14, max(4, len(categories) * 3.2)))
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    for axis, category in zip(axes, categories):
        frame = top_candidates.loc[top_candidates["Category"] == category].sort_values("composite_score", ascending=True)
        colors = ["#16a34a" if award == "Yes" else "#2563eb" for award in frame["Award winner"]]
        axis.barh(frame["Fund Name"], frame["composite_score"], color=colors, alpha=0.9)
        axis.set_title(f"Top {len(frame)} {category} e-series funds by composite score")
        axis.set_xlabel("Composite score")
        axis.grid(axis="x", alpha=0.25)
        for position, (_, row) in enumerate(frame.reset_index(drop=True).iterrows()):
            axis.text(
                row["composite_score"] + 1.0,
                position,
                f"{row['composite_score']:.1f}",
                va="center",
                fontsize=8,
            )

    fig.suptitle("Public e-series Fund Top Candidates by Category", fontsize=16, weight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_award_comparison(award_summary: pd.DataFrame, output_path: str | Path) -> None:
    labels = award_summary["Award winner"].tolist()
    x_positions = np.arange(len(labels))
    width = 0.24

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(
        x_positions - width,
        award_summary["average_geometric_return"] * 100.0,
        width=width,
        label="Avg geometric return (%)",
        color="#2563eb",
    )
    ax.bar(
        x_positions,
        award_summary["average_positive_year_share"] * 100.0,
        width=width,
        label="Avg positive-year share (%)",
        color="#16a34a",
    )
    ax.bar(
        x_positions + width,
        award_summary["average_composite_score"],
        width=width,
        label="Avg composite score",
        color="#f59e0b",
    )

    ax.set_xticks(x_positions, labels)
    ax.set_title("Public e-series: Award Winner vs Non-Award Funds")
    ax.set_ylabel("Score / percentage")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_notebook(
    output_dir: str | Path,
    category_summary: pd.DataFrame,
    award_summary: pd.DataFrame,
    top_candidates: pd.DataFrame,
    metrics: pd.DataFrame,
) -> None:
    output_path = Path(output_dir)

    category_display = category_summary.copy()
    for column in [
        "average_geometric_return",
        "median_geometric_return",
        "average_annual_volatility",
        "average_downside_deviation",
        "average_max_drawdown_proxy",
        "average_positive_year_share",
        "average_top_half_share",
    ]:
        category_display[column] = category_display[column].map(base._format_percentage)
    category_display["average_composite_score"] = category_display["average_composite_score"].map(base._format_number)

    award_display = award_summary.copy()
    for column in [
        "average_geometric_return",
        "average_annual_volatility",
        "average_max_drawdown_proxy",
        "average_positive_year_share",
    ]:
        award_display[column] = award_display[column].map(base._format_percentage)
    award_display["average_composite_score"] = award_display["average_composite_score"].map(base._format_number)

    top_display = top_candidates[
        [
            "Category",
            "screening_rank_in_category",
            "Fund Name",
            "Award winner",
            "valid_years_count",
            "geometric_avg_return",
            "annual_volatility",
            "worst_year_return",
            "positive_year_share",
            "top_half_share",
            "max_drawdown_proxy",
            "composite_score",
        ]
    ].copy()
    for column in [
        "geometric_avg_return",
        "annual_volatility",
        "worst_year_return",
        "positive_year_share",
        "top_half_share",
        "max_drawdown_proxy",
    ]:
        top_display[column] = top_display[column].map(base._format_percentage)
    top_display["screening_rank_in_category"] = top_display["screening_rank_in_category"].map(base._format_number)
    top_display["composite_score"] = top_display["composite_score"].map(base._format_number)

    top_overall = (
        metrics.loc[metrics["eligible_for_screening"]]
        .sort_values(["composite_score", "geometric_avg_return"], ascending=[False, False])
        .head(12)[
            [
                "Category",
                "Fund Name",
                "Award winner",
                "valid_years_count",
                "geometric_avg_return",
                "annual_volatility",
                "downside_deviation",
                "positive_year_share",
                "top_half_share",
                "max_drawdown_proxy",
                "composite_score",
            ]
        ]
        .copy()
    )
    for column in [
        "geometric_avg_return",
        "annual_volatility",
        "downside_deviation",
        "positive_year_share",
        "top_half_share",
        "max_drawdown_proxy",
    ]:
        top_overall[column] = top_overall[column].map(base._format_percentage)
    top_overall["composite_score"] = top_overall["composite_score"].map(base._format_number)

    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# 2e Analysis of Public e-series fund\n",
                    "\n",
                    f"Experiment date: `{EXPERIMENT_DATE}`.\n",
                    "\n",
                    "This notebook applies the same professional fund-screening framework as the full Public Mutual analysis, but only to funds whose names match the `PUBLIC e-...` series.\n",
                    "\n",
                    "Included analysis:\n",
                    "- Category-relative ranking\n",
                    "- Geometric average return\n",
                    "- Volatility of annual returns\n",
                    "- Downside analysis\n",
                    "- Consistency analysis\n",
                    "- Risk-adjusted return\n",
                    "- Data completeness filter\n",
                    "- Drawdown proxy from annual returns\n",
                    "- Award-winner comparison\n",
                    "- Composite ranking model\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Screening rules\n",
                    "\n",
                    "The subset includes only funds whose `Fund Name` begins with `PUBLIC e-`.\n",
                    "\n",
                    "The composite score is still built inside each category only, with the same weights as the full Public Mutual analysis.\n",
                    "\n",
                    f"Funds with fewer than `{MIN_VALID_YEARS}` valid annual observations remain in the dataset but are excluded from the main shortlist.\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Category Summary\n", base._render_html_table(category_display)],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Award Winner Comparison\n", base._render_html_table(award_display)],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Top Candidates by Category\n", base._render_html_table(top_display)],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Top Eligible Funds Overall\n", base._render_html_table(top_overall)],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Risk vs Return by Category\n",
                    f"![Risk vs Return]({RISK_RETURN_CHART_FILENAME})\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Top Candidates Chart\n",
                    f"![Top Candidates]({TOP_CANDIDATES_CHART_FILENAME})\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Award Winner Comparison Chart\n",
                    f"![Award Comparison]({AWARD_COMPARISON_CHART_FILENAME})\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import importlib\n",
                    "from pathlib import Path\n",
                    "from IPython.display import Image, Markdown, display\n",
                    "\n",
                    "import public_e_series_fund_analysis_2e as pipeline\n",
                    "pipeline = importlib.reload(pipeline)\n",
                    "\n",
                    "output_dir = Path.cwd()\n",
                    "clean, metrics, category_summary, award_summary, top_candidates = pipeline.load_saved_outputs(output_dir)\n",
                    "display(Markdown('### Saved files loaded'))\n",
                    "display(category_summary.head())\n",
                    "display(top_candidates.head())\n",
                    "display(Image(filename=str(output_dir / pipeline.RISK_RETURN_CHART_FILENAME)))\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    with (output_path / NOTEBOOK_FILENAME).open("w", encoding="utf-8") as handle:
        json.dump(notebook, handle, ensure_ascii=False, indent=2)


def save_outputs(output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output_path = Path(output_dir)
    source = load_source_data(output_path)
    clean = base.prepare_clean_data(source)
    metrics, _category_summary_unused = base.build_metrics(clean)
    metrics = apply_screening_threshold(metrics)
    category_summary = build_category_summary(metrics)
    award_summary = base.build_award_summary(metrics)
    top_candidates = base.build_top_candidates(metrics)

    clean.to_csv(output_path / CLEAN_FILENAME, index=False)
    metrics.sort_values(["Category", "screening_rank_in_category", "Fund Name"]).to_csv(
        output_path / METRICS_FILENAME, index=False
    )
    category_summary.to_csv(output_path / CATEGORY_SUMMARY_FILENAME, index=False)
    metrics.sort_values(["Category", "screening_rank_in_category", "composite_score"], ascending=[True, True, False]).to_csv(
        output_path / CATEGORY_RANKINGS_FILENAME, index=False
    )
    award_summary.to_csv(output_path / AWARD_SUMMARY_FILENAME, index=False)
    top_candidates.to_csv(output_path / TOP_CANDIDATES_FILENAME, index=False)

    plot_risk_return(metrics, output_path / RISK_RETURN_CHART_FILENAME)
    plot_top_candidates(top_candidates, output_path / TOP_CANDIDATES_CHART_FILENAME)
    plot_award_comparison(award_summary, output_path / AWARD_COMPARISON_CHART_FILENAME)
    build_notebook(output_path, category_summary, award_summary, top_candidates, metrics)

    return clean, metrics, category_summary, award_summary, top_candidates


def load_saved_outputs(
    output_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output_path = Path(output_dir)
    clean = pd.read_csv(output_path / CLEAN_FILENAME)
    metrics = pd.read_csv(output_path / METRICS_FILENAME)
    category_summary = pd.read_csv(output_path / CATEGORY_SUMMARY_FILENAME)
    award_summary = pd.read_csv(output_path / AWARD_SUMMARY_FILENAME)
    top_candidates = pd.read_csv(output_path / TOP_CANDIDATES_FILENAME)
    return clean, metrics, category_summary, award_summary, top_candidates


def main() -> None:
    output_dir = Path(__file__).resolve().parent
    clean, metrics, category_summary, award_summary, top_candidates = save_outputs(output_dir)

    print(f"Saved clean table to {output_dir / CLEAN_FILENAME}")
    print(f"Saved metrics table to {output_dir / METRICS_FILENAME}")
    print(f"Saved category summary to {output_dir / CATEGORY_SUMMARY_FILENAME}")
    print(f"Saved category rankings to {output_dir / CATEGORY_RANKINGS_FILENAME}")
    print(f"Saved award summary to {output_dir / AWARD_SUMMARY_FILENAME}")
    print(f"Saved top candidates to {output_dir / TOP_CANDIDATES_FILENAME}")
    print(f"Saved chart to {output_dir / RISK_RETURN_CHART_FILENAME}")
    print(f"Saved chart to {output_dir / TOP_CANDIDATES_CHART_FILENAME}")
    print(f"Saved chart to {output_dir / AWARD_COMPARISON_CHART_FILENAME}")
    print(f"Saved notebook to {output_dir / NOTEBOOK_FILENAME}")
    print()
    print(category_summary.to_string(index=False))
    print()
    print(top_candidates.to_string(index=False))


if __name__ == "__main__":
    main()
