"""Publication-oriented plot generation."""

from __future__ import annotations

import os
from pathlib import Path

_mpl_config = Path("figures/.mplconfig").resolve()
_mpl_config.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_config))

import matplotlib.pyplot as plt
import pandas as pd


METRIC_LABELS = {
    "accuracy": "Accuracy",
    "demographic_parity_difference": "Demographic parity difference",
    "equalized_odds_difference": "Equalized odds difference",
}


def _style_axes(ax, ylabel: str) -> None:
    ax.set_xlabel("Protected-attribute noise rate")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_metric_vs_noise(summary: pd.DataFrame, metric: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
    data = summary[
        (summary["fairness_method"] == "threshold_optimizer")
        & (summary["noise_setting"] == "calibration_and_deployment_noise")
        & (summary["missing_rate"] == 0.0)
    ].copy()
    for (model, constraint), part in data.groupby(["model_name", "constraint"]):
        part = part.sort_values("noise_rate")
        label = f"{model.replace('_', ' ')} / {constraint.replace('_', ' ')}"
        ax.plot(part["noise_rate"], part[f"{metric}_mean"], marker="o", linewidth=1.7, label=label)

    baselines = summary[(summary["fairness_method"] == "none") & (summary["noise_setting"] == "none")]
    for _, row in baselines.iterrows():
        ax.axhline(
            row[f"{metric}_mean"],
            linestyle="--",
            linewidth=1.1,
            alpha=0.55,
            label=f"{row['model_name'].replace('_', ' ')} baseline",
        )

    _style_axes(ax, METRIC_LABELS[metric])
    ax.legend(fontsize=7.5, ncols=1, frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_tradeoff(summary: pd.DataFrame, output_path: Path) -> None:
    data = summary[
        (summary["fairness_method"] == "threshold_optimizer")
        & (summary["noise_setting"] == "calibration_and_deployment_noise")
        & (summary["missing_rate"] == 0.0)
    ].copy()
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=160)
    markers = {
        ("logistic_regression", "demographic_parity"): "o",
        ("logistic_regression", "equalized_odds"): "^",
        ("random_forest", "demographic_parity"): "s",
        ("random_forest", "equalized_odds"): "D",
    }
    scatter = None
    for (model, constraint), part in data.groupby(["model_name", "constraint"]):
        scatter = ax.scatter(
            part["demographic_parity_difference_mean"],
            part["accuracy_mean"],
            c=part["noise_rate"],
            cmap="viridis",
            marker=markers.get((model, constraint), "o"),
            s=58,
            edgecolor="black",
            linewidth=0.35,
            label=f"{model.replace('_', ' ')} / {constraint.replace('_', ' ')}",
        )
    ax.set_xlabel("Demographic parity difference")
    ax.set_ylabel("Accuracy")
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if scatter is not None:
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Noise rate")
    ax.legend(
        fontsize=7.3,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncols=2,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_subgroup_performance(subgroup_path: Path, output_path: Path) -> None:
    subgroup = pd.read_csv(subgroup_path)
    data = subgroup[
        (subgroup["fairness_method"] == "threshold_optimizer")
        & (subgroup["constraint"] == "demographic_parity")
        & (subgroup["noise_setting"] == "calibration_and_deployment_noise")
        & (subgroup["noise_rate"].isin([0.0, 0.5]))
        & (subgroup["missing_rate"] == 0.0)
        & (subgroup["status"] == "completed")
    ].copy()
    if data.empty:
        return
    grouped = (
        data.groupby(["model_name", "noise_rate", "group"], dropna=False)["accuracy"]
        .mean()
        .reset_index()
        .sort_values(["model_name", "noise_rate", "group"])
    )
    grouped["label"] = grouped["model_name"].str.replace("_", " ") + " / noise " + grouped["noise_rate"].map("{:.2f}".format)
    pivot = grouped.pivot_table(index="label", columns="group", values="accuracy")

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=160)
    pivot.plot(kind="bar", ax=ax, width=0.72)
    ax.set_xlabel("")
    ax.set_ylabel("Subgroup accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title="Clean sex group", frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_plots(
    metrics_summary_path: Path = Path("results/metrics_summary.csv"),
    subgroup_metrics_path: Path = Path("results/subgroup_metrics.csv"),
    figures_dir: Path = Path("figures"),
) -> None:
    """Generate the requested figures from summary outputs."""

    figures_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(metrics_summary_path)
    _plot_metric_vs_noise(summary, "accuracy", figures_dir / "accuracy_vs_noise.png")
    _plot_metric_vs_noise(summary, "demographic_parity_difference", figures_dir / "demographic_parity_vs_noise.png")
    _plot_metric_vs_noise(summary, "equalized_odds_difference", figures_dir / "equalized_odds_vs_noise.png")
    _plot_tradeoff(summary, figures_dir / "fairness_accuracy_tradeoff.png")
    if subgroup_metrics_path.exists():
        _plot_subgroup_performance(subgroup_metrics_path, figures_dir / "subgroup_performance.png")
