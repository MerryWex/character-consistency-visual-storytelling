from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


TABLES_DIR = Path("results_master_comparison/tables")
PLOTS_DIR = Path("results_master_comparison/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


METHOD_ORDER = [
    "Proposed: SDXL pure",
    "Proposed: Best-of-K",
    "Proposed: IP + ControlNet",
    "Proposed: Full pipeline",
    "StoryDiffusion original",
    "StoryDiffusion ext.: baseline",
    "StoryDiffusion ext.: Best-of-K",
    "StoryDiffusion ext.: Identity Memory",
    "StoryDiffusion ext.: Full",
]


def ordered(df):
    methods = [m for m in METHOD_ORDER if m in df["method"].unique()]
    return df.set_index("method").reindex(methods).dropna(subset=["external_mean"]).reset_index()


def plot_overall_external():
    df = pd.read_csv(TABLES_DIR / "master_external_summary_by_method.csv")
    df = ordered(df)

    plt.figure(figsize=(14, 6))
    plt.bar(df["method"], df["external_mean"])
    plt.ylim(0, 1)
    plt.ylabel("Mean external score")
    plt.xlabel("Method")
    plt.title("Overall External Evaluation by Method")

    for i, v in enumerate(df["external_mean"]):
        plt.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)

    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_overall_external_score_by_method.png", dpi=300)
    plt.close()


def plot_metric_breakdown():
    df = pd.read_csv(TABLES_DIR / "master_external_summary_by_method.csv")
    df = ordered(df)

    metrics = [
        ("clip_identity", "CLIP-I"),
        ("dino_identity", "DINO-I"),
        ("clip_text", "CLIP-T"),
    ]

    x = range(len(df))
    width = 0.25

    plt.figure(figsize=(14, 6))

    for offset, (col, label) in zip([-width, 0, width], metrics):
        plt.bar([i + offset for i in x], df[col], width=width, label=label)

    plt.ylim(0, 1)
    plt.ylabel("Mean score")
    plt.xlabel("Method")
    plt.title("External Metric Breakdown by Method")
    plt.xticks(list(x), df["method"], rotation=25, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_external_metric_breakdown_by_method.png", dpi=300)
    plt.close()


def plot_family_comparison():
    df = pd.read_csv(TABLES_DIR / "master_external_metrics.csv")

    fam = (
        df.groupby("family")
        .agg(
            external_mean=("external_mean_score", "mean"),
            clip_identity=("external_clip_identity", "mean"),
            dino_identity=("external_dino_identity", "mean"),
            clip_text=("external_clip_text", "mean"),
        )
        .reset_index()
    )

    order = ["Proposed pipeline", "StoryDiffusion original", "StoryDiffusion extended"]
    fam = fam.set_index("family").reindex([x for x in order if x in fam["family"].values]).reset_index()

    plt.figure(figsize=(9, 5))
    plt.bar(fam["family"], fam["external_mean"])
    plt.ylim(0, 1)
    plt.ylabel("Mean external score")
    plt.xlabel("Family")
    plt.title("Comparison Between Experimental Families")

    for i, v in enumerate(fam["external_mean"]):
        plt.text(i, v + 0.01, f"{v:.3f}", ha="center")

    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_family_level_comparison.png", dpi=300)
    plt.close()


def plot_difficulty():
    df = pd.read_csv(TABLES_DIR / "master_external_metrics.csv")

    selected_methods = [
        "StoryDiffusion original",
        "StoryDiffusion ext.: Full",
        "Proposed: Full pipeline",
    ]

    grouped = (
        df[df["method"].isin(selected_methods)]
        .groupby(["method", "difficulty"])
        .agg(external_mean=("external_mean_score", "mean"))
        .reset_index()
    )

    difficulties = ["easy", "medium", "difficult"]

    plt.figure(figsize=(9, 5))

    for method in selected_methods:
        data = (
            grouped[grouped["method"] == method]
            .set_index("difficulty")
            .reindex(difficulties)
        )

        plt.plot(
            difficulties,
            data["external_mean"],
            marker="o",
            linewidth=2.5,
            label=method,
        )

        for x, y in zip(difficulties, data["external_mean"]):
            if pd.notna(y):
                plt.text(x, y + 0.006, f"{y:.3f}", ha="center", fontsize=9)

    plt.ylim(0.45, 0.63)
    plt.grid(alpha=0.25)
    plt.ylabel("Mean external score")
    plt.xlabel("Difficulty")
    plt.title("External Score Evolution for the Main Compared Methods")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_external_score_by_difficulty.png", dpi=300)
    plt.close()

def plot_heatmap_character_method():
    df = pd.read_csv(TABLES_DIR / "master_external_metrics.csv")

    grouped = (
        df.groupby(["character", "method"])
        .agg(external_mean=("external_mean_score", "mean"))
        .reset_index()
    )

    pivot = grouped.pivot(index="character", columns="method", values="external_mean")
    methods = [m for m in METHOD_ORDER if m in pivot.columns]
    pivot = pivot[methods]

    plt.figure(figsize=(14, 6))
    im = plt.imshow(pivot.values, aspect="auto", vmin=0, vmax=1)

    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=25, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xlabel("Method")
    plt.ylabel("Character")
    plt.title("External Mean Score: Character × Method")

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if pd.notna(val):
                plt.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)

    plt.colorbar(im, label="Mean external score")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_heatmap_character_by_method_external.png", dpi=300)
    plt.close()


def main():
    plot_overall_external()
    plot_metric_breakdown()
    plot_family_comparison()
    plot_difficulty()
    plot_heatmap_character_method()
    print("[OK] Saved plots to:", PLOTS_DIR)


if __name__ == "__main__":
    main()