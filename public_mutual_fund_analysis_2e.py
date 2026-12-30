from __future__ import annotations

import html
import json
import math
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


ONE_E_DIRNAME = "(1e) Public Mutual Fund data"
SOURCE_FILENAME = "public_mutual_fund_sheet1_1e.csv"

NOTEBOOK_FILENAME = "(2e) Analysis of Public Mutual Fund.ipynb"
CLEAN_FILENAME = "public_mutual_fund_clean_2e.csv"
METRICS_FILENAME = "public_mutual_fund_metrics_2e.csv"
CATEGORY_SUMMARY_FILENAME = "public_mutual_fund_category_summary_2e.csv"
CATEGORY_RANKINGS_FILENAME = "public_mutual_fund_category_rankings_2e.csv"
AWARD_SUMMARY_FILENAME = "public_mutual_fund_award_summary_2e.csv"
TOP_CANDIDATES_FILENAME = "public_mutual_fund_top_candidates_2e.csv"
RISK_RETURN_CHART_FILENAME = "public_mutual_fund_risk_return_2e.png"
TOP_CANDIDATES_CHART_FILENAME = "public_mutual_fund_top_candidates_2e.png"
AWARD_COMPARISON_CHART_FILENAME = "public_mutual_fund_award_comparison_2e.png"

YEAR_COLUMNS = [str(year) for year in range(2016, 2026)]
MIN_VALID_YEARS = 7
EXPERIMENT_DATE = "2026-07-23"
CATEGORY_TOP_LIMITS = {
    "Equity": 10,
    "Mixed Asset": 10,
    "Bond": 5,
    "Money Market": 5,
}


def load_source_data(output_dir: str | Path) -> pd.DataFrame:
    data_path = Path(output_dir).parent / ONE_E_DIRNAME / SOURCE_FILENAME
    source = pd.read_csv(data_path, dtype=str).fillna("")
    source.columns = [str(column).strip() for column in source.columns]
    return source


def prepare_clean_data(source: pd.DataFrame) -> pd.DataFrame:
    clean = source.copy()

    for column_name in ("Rank by Name", "Fund Name", "Category", "Award winner"):
        if column_name not in clean.columns:
            clean[column_name] = ""

    clean["Fund Name"] = clean["Fund Name"].astype(str).str.strip()
    clean["Category"] = clean["Category"].astype(str).str.strip().replace("", "Unclassified")
    clean["Award winner"] = clean["Award winner"].astype(str).str.strip().replace("", "No")
    clean["Award winner"] = clean["Award winner"].where(clean["Award winner"].str.lower().eq("yes"), "No")

    for year in YEAR_COLUMNS:
        clean[year] = pd.to_numeric(
            clean[year].astype(str).str.strip().replace({"": np.nan, "N.D": np.nan, "-": np.nan}),
            errors="coerce",
        )

    return clean


def _geometric_return(values: pd.Series) -> float:
    valid = values.dropna().astype(float)
    if valid.empty:
        return float("nan")
    if (valid <= -1.0).any():
        return float("nan")
    return float(np.exp(np.log1p(valid).mean()) - 1.0)


def _annual_volatility(values: pd.Series) -> float:
    valid = values.dropna().astype(float)
    if len(valid) <= 1:
        return float("nan")
    return float(valid.std(ddof=0))


def _downside_deviation(values: pd.Series) -> float:
    valid = values.dropna().astype(float)
    if valid.empty:
        return float("nan")
    downside = np.minimum(valid.to_numpy(), 0.0)
    return float(np.sqrt(np.mean(np.square(downside))))


def _max_drawdown_proxy(values: pd.Series) -> float:
    valid = values.dropna().astype(float)
    if valid.empty:
        return float("nan")
    wealth = np.cumprod(1.0 + valid.to_numpy())
    peaks = np.maximum.accumulate(wealth)
    drawdowns = wealth / peaks - 1.0
    return float(np.min(drawdowns))


def _first_valid_year(values: pd.Series) -> str:
    for year in YEAR_COLUMNS:
        if pd.notna(values[year]):
            return year
    return ""


def _last_valid_year(values: pd.Series) -> str:
    for year in reversed(YEAR_COLUMNS):
        if pd.notna(values[year]):
            return year
    return ""


def _rank_score(series: pd.Series, higher_is_better: bool) -> pd.Series:
    valid = series.dropna()
    scores = pd.Series(np.nan, index=series.index, dtype=float)
    if valid.empty:
        return scores
    if higher_is_better:
        scores.loc[valid.index] = valid.rank(method="average", pct=True, ascending=True) * 100.0
    else:
        scores.loc[valid.index] = valid.rank(method="average", pct=True, ascending=False) * 100.0
    return scores


def build_metrics(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = clean[["Rank by Name", "Fund Name", "Category", "Award winner"]].copy()
    returns = clean[YEAR_COLUMNS].copy()

    category_year_medians = clean.groupby("Category")[YEAR_COLUMNS].median(numeric_only=True)
    beat_median_flags = pd.DataFrame(index=clean.index, columns=YEAR_COLUMNS, dtype=float)
    top_half_flags = pd.DataFrame(index=clean.index, columns=YEAR_COLUMNS, dtype=float)

    for year in YEAR_COLUMNS:
        median_map = clean["Category"].map(category_year_medians[year])
        year_values = clean[year]
        beat_median_flags[year] = np.where(year_values.notna(), (year_values > median_map).astype(float), np.nan)
        top_half_flags[year] = np.where(year_values.notna(), (year_values >= median_map).astype(float), np.nan)

    metrics["valid_years_count"] = returns.notna().sum(axis=1)
    metrics["valid_years_ratio"] = metrics["valid_years_count"] / float(len(YEAR_COLUMNS))
    metrics["first_valid_year"] = clean.apply(_first_valid_year, axis=1)
    metrics["last_valid_year"] = clean.apply(_last_valid_year, axis=1)
    metrics["cumulative_return"] = returns.apply(lambda row: (1.0 + row.dropna().astype(float)).prod() - 1.0, axis=1)
    metrics["geometric_avg_return"] = returns.apply(_geometric_return, axis=1)
    metrics["arithmetic_avg_return"] = returns.mean(axis=1, skipna=True)
    metrics["annual_volatility"] = returns.apply(_annual_volatility, axis=1)
    metrics["downside_deviation"] = returns.apply(_downside_deviation, axis=1)
    metrics["worst_year_return"] = returns.min(axis=1, skipna=True)
    metrics["best_year_return"] = returns.max(axis=1, skipna=True)
    metrics["negative_year_count"] = (returns.lt(0)).sum(axis=1)
    metrics["negative_year_share"] = metrics["negative_year_count"] / metrics["valid_years_count"].replace(0, np.nan)
    metrics["positive_year_count"] = (returns.gt(0)).sum(axis=1)
    metrics["positive_year_share"] = metrics["positive_year_count"] / metrics["valid_years_count"].replace(0, np.nan)
    metrics["average_negative_year_return"] = returns.where(returns.lt(0)).mean(axis=1, skipna=True)
    metrics["beat_category_median_share"] = beat_median_flags.mean(axis=1, skipna=True)
    metrics["top_half_share"] = top_half_flags.mean(axis=1, skipna=True)
    metrics["max_drawdown_proxy"] = returns.apply(_max_drawdown_proxy, axis=1)
    metrics["return_vol_ratio"] = metrics["geometric_avg_return"] / metrics["annual_volatility"].replace(0, np.nan)
    metrics["sortino_like_ratio"] = metrics["geometric_avg_return"] / metrics["downside_deviation"].replace(0, np.nan)
    metrics["eligible_for_screening"] = metrics["valid_years_count"] >= MIN_VALID_YEARS

    score_groups: list[pd.DataFrame] = []
    for _category, category_frame in metrics.groupby("Category", dropna=False):
        scored = category_frame.copy()
        scored["return_score"] = _rank_score(scored["geometric_avg_return"], higher_is_better=True)
        scored["volatility_score"] = _rank_score(scored["annual_volatility"], higher_is_better=False)
        scored["worst_year_score"] = _rank_score(scored["worst_year_return"], higher_is_better=True)
        scored["drawdown_score"] = _rank_score(scored["max_drawdown_proxy"], higher_is_better=True)
        scored["downside_deviation_score"] = _rank_score(scored["downside_deviation"], higher_is_better=False)
        scored["consistency_positive_score"] = _rank_score(scored["positive_year_share"], higher_is_better=True)
        scored["consistency_relative_score"] = _rank_score(scored["top_half_share"], higher_is_better=True)
        scored["return_vol_ratio_score"] = _rank_score(scored["return_vol_ratio"], higher_is_better=True)
        scored["sortino_like_ratio_score"] = _rank_score(scored["sortino_like_ratio"], higher_is_better=True)
        scored["completeness_score"] = _rank_score(scored["valid_years_count"], higher_is_better=True)

        scored["risk_adjusted_score"] = scored[["return_vol_ratio_score", "sortino_like_ratio_score"]].mean(axis=1, skipna=True)
        scored["downside_protection_score"] = scored[
            ["drawdown_score", "downside_deviation_score", "worst_year_score"]
        ].mean(axis=1, skipna=True)
        scored["consistency_score"] = scored[
            ["consistency_positive_score", "consistency_relative_score"]
        ].mean(axis=1, skipna=True)

        scored["composite_score"] = (
            scored["return_score"] * 0.30
            + scored["risk_adjusted_score"] * 0.20
            + scored["downside_protection_score"] * 0.20
            + scored["consistency_score"] * 0.15
            + scored["volatility_score"] * 0.10
            + scored["completeness_score"] * 0.05
        )

        scored["screening_rank_in_category"] = np.nan
        eligible = scored["eligible_for_screening"].fillna(False)
        if eligible.any():
            scored.loc[eligible, "screening_rank_in_category"] = (
                scored.loc[eligible, "composite_score"].rank(method="dense", ascending=False)
            )

        score_groups.append(scored)

    metrics_scored = pd.concat(score_groups, ignore_index=True)

    category_summary = (
        metrics_scored.groupby("Category", dropna=False)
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
        metrics_scored.loc[metrics_scored["eligible_for_screening"]]
        .groupby("Category", dropna=False)["composite_score"]
        .mean()
    )
    category_summary["average_composite_score"] = category_summary["Category"].map(eligible_composite)
    category_summary = category_summary.sort_values(
        ["eligible_fund_count", "average_composite_score", "Category"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    return metrics_scored, category_summary


def build_award_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    summary = (
        metrics.groupby("Award winner", dropna=False)
        .agg(
            fund_count=("Fund Name", "count"),
            eligible_fund_count=("eligible_for_screening", "sum"),
            average_geometric_return=("geometric_avg_return", "mean"),
            average_annual_volatility=("annual_volatility", "mean"),
            average_max_drawdown_proxy=("max_drawdown_proxy", "mean"),
            average_positive_year_share=("positive_year_share", "mean"),
            average_composite_score=("composite_score", "mean"),
        )
        .reset_index()
        .sort_values("Award winner")
        .reset_index(drop=True)
    )
    return summary


def build_top_candidates(metrics: pd.DataFrame, default_top_n: int = 5) -> pd.DataFrame:
    eligible = metrics.loc[metrics["eligible_for_screening"]].copy()
    eligible = eligible.sort_values(
        ["Category", "composite_score", "geometric_avg_return", "positive_year_share"],
        ascending=[True, False, False, False],
    )
    top_frames: list[pd.DataFrame] = []
    for category, category_frame in eligible.groupby("Category", group_keys=False):
        top_n = CATEGORY_TOP_LIMITS.get(str(category), default_top_n)
        top_frames.append(category_frame.head(top_n))
    top_candidates = pd.concat(top_frames, ignore_index=True) if top_frames else eligible.head(0).copy()
    return top_candidates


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

    fig.suptitle("Public Mutual Funds: Risk vs Return by Category", fontsize=16, weight="bold")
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
        axis.set_title(f"Top {len(frame)} {category} funds by composite score")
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

    fig.suptitle("Public Mutual Fund Top Candidates by Category", fontsize=16, weight="bold")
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
    ax.set_title("Award Winner vs Non-Award Funds")
    ax.set_ylabel("Score / percentage")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _format_percentage(value: float) -> str:
    if pd.isna(value):
        return ""
    return f"{value * 100.0:.2f}%"


def _format_number(value: float) -> str:
    if pd.isna(value):
        return ""
    return f"{value:.2f}"


def _render_html_table(frame: pd.DataFrame) -> str:
    display_frame = frame.copy()
    return display_frame.to_html(index=False, border=0, justify="left", escape=False)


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
        category_display[column] = category_display[column].map(_format_percentage)
    category_display["average_composite_score"] = category_display["average_composite_score"].map(_format_number)

    award_display = award_summary.copy()
    for column in [
        "average_geometric_return",
        "average_annual_volatility",
        "average_max_drawdown_proxy",
        "average_positive_year_share",
    ]:
        award_display[column] = award_display[column].map(_format_percentage)
    award_display["average_composite_score"] = award_display["average_composite_score"].map(_format_number)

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
        top_display[column] = top_display[column].map(_format_percentage)
    top_display["screening_rank_in_category"] = top_display["screening_rank_in_category"].map(_format_number)
    top_display["composite_score"] = top_display["composite_score"].map(_format_number)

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
        top_overall[column] = top_overall[column].map(_format_percentage)
    top_overall["composite_score"] = top_overall["composite_score"].map(_format_number)

    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# 2e Analysis of Public Mutual Fund\n",
                    "\n",
                    f"Experiment date: `{EXPERIMENT_DATE}`.\n",
                    "\n",
                    "This notebook organizes the Public Mutual fund screening analysis using the extracted `1e` annual return table. It includes every professional screening block requested except the regime / subperiod split.\n",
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
                    "## How the scoring works\n",
                    "\n",
                    "The composite score is built inside each category only. Higher is better.\n",
                    "\n",
                    "- `30%` geometric average return\n",
                    "- `20%` risk-adjusted return\n",
                    "- `20%` downside protection\n",
                    "- `15%` consistency\n",
                    "- `10%` volatility control\n",
                    "- `5%` data completeness\n",
                    "\n",
                    f"Funds with fewer than `{MIN_VALID_YEARS}` valid annual observations are kept in the dataset but excluded from the main shortlist.\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Category Summary\n", _render_html_table(category_display)],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Award Winner Comparison\n", _render_html_table(award_display)],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Top Candidates by Category\n", _render_html_table(top_display)],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Top Eligible Funds Overall\n", _render_html_table(top_overall)],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Risk vs Return by Category\n",
                    f"![Risk vs Return]({html.escape(RISK_RETURN_CHART_FILENAME)})\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Top Candidates Chart\n",
                    f"![Top Candidates]({html.escape(TOP_CANDIDATES_CHART_FILENAME)})\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Award Winner Comparison Chart\n",
                    f"![Award Comparison]({html.escape(AWARD_COMPARISON_CHART_FILENAME)})\n",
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
                    "import public_mutual_fund_analysis_2e as pipeline\n",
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
    clean = prepare_clean_data(source)
    metrics, category_summary = build_metrics(clean)
    award_summary = build_award_summary(metrics)
    top_candidates = build_top_candidates(metrics)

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
    print(top_candidates.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
