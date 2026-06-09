from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results_dissertation/storydiffusion_ipadapter")
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = RESULTS_DIR / "storydiffusion_run_summary.csv"


METHOD_ORDER = [
    "baseline",
    "best_of_k",
    "identity_memory",
    "full",
]

METHOD_LABELS = {
    "baseline": "Baseline",
    "best_of_k": "Best-of-K",
    "identity_memory": "Identity Memory",
    "full": "Full",
}

DIFFICULTY_ORDER = ["easy", "medium", "difficult"]


def method_sort_key(method):
    return METHOD_ORDER.index(method) if method in METHOD_ORDER else 99


def prepare_method_df(df, metric):
    grouped = (
        df.groupby("method", as_index=False)[metric]
        .mean()
    )
    grouped["order"] = grouped["method"].apply(method_sort_key)
    grouped = grouped.sort_values("order")
    grouped["label"] = grouped["method"].map(METHOD_LABELS).fillna(grouped["method"])
    return grouped


def bar_by_method(df, metric, title, ylabel, filename):
    grouped = prepare_method_df(df, metric)

    plt.figure(figsize=(8, 5))
    plt.bar(grouped["label"], grouped[metric])
    plt.title(title)
    plt.xlabel("Method")
    plt.ylabel(ylabel)
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=200)
    plt.close()


def line_by_difficulty(df, metric, title, ylabel, filename):
    grouped = (
        df.groupby(["difficulty", "method"], as_index=False)[metric]
        .mean()
    )

    plt.figure(figsize=(9, 5))

    for method in METHOD_ORDER:
        sub = grouped[grouped["method"] == method].copy()
        sub["difficulty_order"] = sub["difficulty"].apply(
            lambda x: DIFFICULTY_ORDER.index(x) if x in DIFFICULTY_ORDER else 99
        )
        sub = sub.sort_values("difficulty_order")

        if len(sub) == 0:
            continue

        plt.plot(
            sub["difficulty"],
            sub[metric],
            marker="o",
            label=METHOD_LABELS.get(method, method),
        )

    plt.title(title)
    plt.xlabel("Difficulty")
    plt.ylabel(ylabel)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=200)
    plt.close()


def grouped_bar_by_difficulty(df, metric, title, ylabel, filename):
    grouped = (
        df.groupby(["difficulty", "method"], as_index=False)[metric]
        .mean()
    )

    pivot = grouped.pivot(index="difficulty", columns="method", values=metric)
    pivot = pivot.reindex(DIFFICULTY_ORDER)
    pivot = pivot[[m for m in METHOD_ORDER if m in pivot.columns]]

    pivot = pivot.rename(columns=METHOD_LABELS)

    ax = pivot.plot(kind="bar", figsize=(10, 6))
    ax.set_title(title)
    ax.set_xlabel("Difficulty")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=200)
    plt.close()


def grouped_bar_by_character(df, metric, title, ylabel, filename):
    grouped = (
        df.groupby(["character", "method"], as_index=False)[metric]
        .mean()
    )

    pivot = grouped.pivot(index="character", columns="method", values=metric)
    pivot = pivot[[m for m in METHOD_ORDER if m in pivot.columns]]
    pivot = pivot.rename(columns=METHOD_LABELS)

    ax = pivot.plot(kind="bar", figsize=(12, 6))
    ax.set_title(title)
    ax.set_xlabel("Character")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=200)
    plt.close()


def metric_breakdown(df):
    metrics = ["identity_mean", "prompt_mean", "attribute_mean", "final_mean"]

    grouped = (
        df.groupby("method", as_index=False)[metrics]
        .mean()
    )

    grouped["order"] = grouped["method"].apply(method_sort_key)
    grouped = grouped.sort_values("order")
    grouped["method"] = grouped["method"].map(METHOD_LABELS).fillna(grouped["method"])

    plot_df = grouped.set_index("method")[metrics]
    plot_df = plot_df.rename(columns={
        "identity_mean": "Identity",
        "prompt_mean": "Prompt",
        "attribute_mean": "Attribute",
        "final_mean": "Final",
    })

    ax = plot_df.plot(kind="bar", figsize=(10, 6))
    ax.set_title("Metric Breakdown by Method")
    ax.set_xlabel("Method")
    ax.set_ylabel("Mean score")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "06_metric_breakdown_by_method.png", dpi=200)
    plt.close()


def heatmap_method_difficulty(df, metric, title, filename):
    grouped = (
        df.groupby(["difficulty", "method"], as_index=False)[metric]
        .mean()
    )

    pivot = grouped.pivot(index="difficulty", columns="method", values=metric)
    pivot = pivot.reindex(DIFFICULTY_ORDER)
    pivot = pivot[[m for m in METHOD_ORDER if m in pivot.columns]]
    pivot = pivot.rename(columns=METHOD_LABELS)

    plt.figure(figsize=(8, 5))
    plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(label=metric)

    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=30, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            plt.text(j, i, f"{value:.3f}", ha="center", va="center")

    plt.title(title)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=200)
    plt.close()


def boxplot_by_method(df, metric, title, ylabel, filename):
    data = []
    labels = []

    for method in METHOD_ORDER:
        values = df[df["method"] == method][metric].dropna().values

        if len(values) > 0:
            data.append(values)
            labels.append(METHOD_LABELS.get(method, method))

    plt.figure(figsize=(8, 5))
    plt.boxplot(data, labels=labels)
    plt.title(title)
    plt.xlabel("Method")
    plt.ylabel(ylabel)
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=200)
    plt.close()


def main():
    df = pd.read_csv(SUMMARY_CSV)

    bar_by_method(
        df,
        "final_mean",
        "Overall Final Score by Method",
        "Final score",
        "01_overall_final_score_by_method.png",
    )

    bar_by_method(
        df,
        "identity_mean",
        "Identity Consistency by Method",
        "Identity score",
        "02_identity_score_by_method.png",
    )

    bar_by_method(
        df,
        "prompt_mean",
        "Prompt Alignment by Method",
        "Prompt score",
        "03_prompt_score_by_method.png",
    )

    bar_by_method(
        df,
        "attribute_mean",
        "Attribute Consistency by Method",
        "Attribute score",
        "04_attribute_score_by_method.png",
    )

    grouped_bar_by_difficulty(
        df,
        "final_mean",
        "Final Score by Difficulty and Method",
        "Final score",
        "05_final_score_by_difficulty_method.png",
    )

    metric_breakdown(df)

    grouped_bar_by_character(
        df,
        "final_mean",
        "Final Score by Character and Method",
        "Final score",
        "07_final_score_by_character_method.png",
    )

    line_by_difficulty(
        df,
        "final_mean",
        "Final Score Degradation by Difficulty",
        "Final score",
        "08_final_score_degradation_by_difficulty.png",
    )

    heatmap_method_difficulty(
        df,
        "final_mean",
        "Heatmap: Final Score by Difficulty and Method",
        "09_heatmap_final_score_difficulty_method.png",
    )

    boxplot_by_method(
        df,
        "final_mean",
        "Distribution of Final Scores by Method",
        "Final score",
        "10_boxplot_final_score_by_method.png",
    )

    print(f"[OK] Plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
