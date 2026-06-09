from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


TABLES_DIR = Path("results_clean_ablation/tables")
PLOTS_DIR = Path("results_clean_ablation/plots")

METHOD_ORDER = [
    "sdxl_pure",
    "sdxl_best_of_k",
    "sdxl_best_of_k_ip_control",
    "full_lora_ip_control",
]

METHOD_LABELS = {
    "sdxl_pure": "SDXL pure",
    "sdxl_best_of_k": "SDXL + Best-of-K",
    "sdxl_best_of_k_ip_control": "SDXL + BoK + IP + ControlNet",
    "full_lora_ip_control": "Full: LoRA + IP + ControlNet",
}

DIFFICULTY_ORDER = ["easy", "medium", "difficult"]


def ordered_methods(df):
    return [m for m in METHOD_ORDER if m in df["method"].unique()]


def label(method):
    return METHOD_LABELS.get(method, method)


def plot_overall_method_comparison():
    df = pd.read_csv(TABLES_DIR / "summary_by_method.csv")
    df = df.set_index("method").reindex(METHOD_ORDER).dropna().reset_index()

    plt.figure(figsize=(10, 5))
    values = df["avg_final"].tolist()
    labels = [label(m) for m in df["method"]]

    plt.bar(labels, values)
    plt.ylim(0, 1)
    plt.ylabel("Average Final Score")
    plt.xlabel("Method")
    plt.title("Overall Comparison Between Ablation Methods")

    for i, v in enumerate(values):
        plt.text(i, v + 0.015, f"{v:.3f}", ha="center")

    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_overall_method_comparison.png", dpi=220)
    plt.close()


def plot_metric_breakdown():
    df = pd.read_csv(TABLES_DIR / "summary_by_method.csv")
    df = df.set_index("method").reindex(METHOD_ORDER).dropna().reset_index()

    x = range(len(df))
    width = 0.22

    plt.figure(figsize=(11, 5))

    plt.bar([i - width for i in x], df["avg_identity"], width=width, label="Identity")
    plt.bar(x, df["avg_attribute"], width=width, label="Attribute")
    plt.bar([i + width for i in x], df["avg_prompt"], width=width, label="Prompt")

    plt.ylim(0, 1)
    plt.ylabel("Average Score")
    plt.xlabel("Method")
    plt.title("Metric Breakdown by Method")
    plt.xticks(list(x), [label(m) for m in df["method"]], rotation=20, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_metric_breakdown_by_method.png", dpi=220)
    plt.close()


def plot_method_by_difficulty():
    df = pd.read_csv(TABLES_DIR / "summary_by_method_difficulty.csv")

    pivot = df.pivot(index="difficulty", columns="method", values="avg_final")
    pivot = pivot.reindex(DIFFICULTY_ORDER)
    pivot = pivot[[m for m in METHOD_ORDER if m in pivot.columns]]

    x = range(len(pivot.index))
    methods = list(pivot.columns)
    width = 0.18

    plt.figure(figsize=(11, 5))

    for idx, method in enumerate(methods):
        positions = [i + (idx - (len(methods) - 1) / 2) * width for i in x]
        plt.bar(positions, pivot[method], width=width, label=label(method))

    plt.ylim(0, 1)
    plt.ylabel("Average Final Score")
    plt.xlabel("Difficulty")
    plt.title("Method Comparison by Story Difficulty")
    plt.xticks(list(x), pivot.index)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_method_comparison_by_difficulty.png", dpi=220)
    plt.close()


def plot_score_degradation_zoomed():
    df = pd.read_csv(TABLES_DIR / "summary_by_method_difficulty.csv")

    plt.figure(figsize=(10, 5))

    all_values = []

    for method in METHOD_ORDER:
        data = (
            df[df["method"] == method]
            .set_index("difficulty")
            .reindex(DIFFICULTY_ORDER)
            .dropna()
            .reset_index()
        )

        if data.empty:
            continue

        all_values.extend(data["avg_final"].tolist())

        plt.plot(
            data["difficulty"],
            data["avg_final"],
            marker="o",
            linewidth=2,
            label=label(method),
        )

        for _, row in data.iterrows():
            plt.text(
                row["difficulty"],
                row["avg_final"] + 0.006,
                f"{row['avg_final']:.3f}",
                ha="center",
                fontsize=8,
            )

    y_min = max(0, min(all_values) - 0.03)
    y_max = min(1, max(all_values) + 0.03)

    plt.ylim(y_min, y_max)
    plt.grid(alpha=0.25)
    plt.ylabel("Average Final Score")
    plt.xlabel("Story Difficulty")
    plt.title("Score Evolution Across Difficulty Levels")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_score_evolution_by_difficulty_zoomed.png", dpi=220)
    plt.close()


def plot_boxplot_with_points():
    df = pd.read_csv(TABLES_DIR / "all_frame_metrics.csv")
    methods = [m for m in METHOD_ORDER if m in df["method"].unique()]
    data = [df[df["method"] == m]["final"].values for m in methods]

    plt.figure(figsize=(10, 5))

    plt.boxplot(
        data,
        labels=[label(m) for m in methods],
        showfliers=False,
    )

    for i, method in enumerate(methods, start=1):
        values = df[df["method"] == method]["final"].values
        x_positions = [i + ((j % 9) - 4) * 0.012 for j in range(len(values))]
        plt.scatter(x_positions, values, alpha=0.45, s=18)

    plt.ylim(0, 1)
    plt.ylabel("Frame Final Score")
    plt.xlabel("Method")
    plt.title("Distribution of Frame Scores by Method")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_boxplot_scores_by_method_with_points.png", dpi=220)
    plt.close()


def plot_temporal_identity():
    df = pd.read_csv(TABLES_DIR / "summary_by_frame_method.csv")

    plt.figure(figsize=(10, 5))

    for method in METHOD_ORDER:
        data = df[df["method"] == method].sort_values("frame_id")
        if data.empty:
            continue

        plt.plot(
            data["frame_id"],
            data["avg_identity"],
            marker="o",
            linewidth=2,
            label=label(method),
        )

    plt.ylim(0, 1)
    plt.grid(alpha=0.25)
    plt.ylabel("Average Identity Score")
    plt.xlabel("Frame Index")
    plt.title("Identity Consistency Across Story Frames")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "06_temporal_identity_consistency.png", dpi=220)
    plt.close()


def plot_heatmap_character_method():
    df = pd.read_csv(TABLES_DIR / "summary_by_character_method.csv")

    pivot = df.pivot(index="character_id", columns="method", values="avg_final")
    pivot = pivot.reindex(columns=[m for m in METHOD_ORDER if m in pivot.columns])

    plt.figure(figsize=(10, 5))
    im = plt.imshow(pivot.values, aspect="auto", vmin=0, vmax=1)

    plt.xticks(
        range(len(pivot.columns)),
        [label(m) for m in pivot.columns],
        rotation=20,
        ha="right",
    )
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xlabel("Method")
    plt.ylabel("Character")
    plt.title("Average Final Score: Character × Method")

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            value = pivot.values[i, j]
            if pd.notna(value):
                plt.text(j, i, f"{value:.2f}", ha="center", va="center")

    plt.colorbar(im, label="Average Final Score")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "07_heatmap_character_by_method.png", dpi=220)
    plt.close()


def plot_pass_rate():
    df = pd.read_csv(TABLES_DIR / "summary_by_method.csv")
    df = df.set_index("method").reindex(METHOD_ORDER).dropna().reset_index()

    plt.figure(figsize=(10, 5))
    values = df["pass_rate"].tolist()
    labels = [label(m) for m in df["method"]]

    plt.bar(labels, values)
    plt.ylim(0, 1)
    plt.ylabel("Verification Pass Rate")
    plt.xlabel("Method")
    plt.title("Post-Generation Verification Pass Rate")

    for i, v in enumerate(values):
        plt.text(i, v + 0.015, f"{v:.2f}", ha="center")

    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "08_pass_rate_by_method.png", dpi=220)
    plt.close()


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    plot_overall_method_comparison()
    plot_metric_breakdown()
    plot_method_by_difficulty()
    plot_score_degradation_zoomed()
    plot_boxplot_with_points()
    plot_temporal_identity()
    plot_heatmap_character_method()
    plot_pass_rate()

    print("[OK] Saved plots to:", PLOTS_DIR)


if __name__ == "__main__":
    main()
