from pathlib import Path
import json
import pandas as pd


OUT_DIR = Path("results_master_comparison/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)


PIPELINE_TABLE = Path("../results_clean_ablation/tables/all_frame_metrics.csv")
STORYDIFF_IP_TABLE = Path("../storydiffusion_ipadapter/storydiffusion_frame_metrics.csv")
STORYDIFF_ORIGINAL_ROOT = Path("../storydiffusion_clean/StoryDiffusion/outputs/storydiffusion_original_text_only")


METHOD_LABELS = {
    # pipeline propriu
    "sdxl_pure": "Proposed: SDXL pure",
    "sdxl_best_of_k": "Proposed: Best-of-K",
    "sdxl_best_of_k_ip_control": "Proposed: IP + ControlNet",
    "full_lora_ip_control": "Proposed: Full pipeline",

    # storydiffusion extins
    "baseline": "StoryDiffusion ext.: baseline",
    "best_of_k": "StoryDiffusion ext.: Best-of-K",
    "identity_memory": "StoryDiffusion ext.: Identity Memory",
    "full": "StoryDiffusion ext.: Full",

    # storydiffusion original
    "storydiffusion_original_text_only": "StoryDiffusion original",
}


FAMILY_ORDER = [
    "Proposed pipeline",
    "StoryDiffusion original",
    "StoryDiffusion extended",
]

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


def infer_difficulty_from_name(name: str) -> str:
    name = name.lower()
    if "easy" in name:
        return "easy"
    if "medium" in name:
        return "medium"
    if "difficult" in name or "hard" in name:
        return "difficult"
    return "unknown"


def load_pipeline_rows() -> pd.DataFrame:
    df = pd.read_csv(PIPELINE_TABLE)

    out = pd.DataFrame({
        "family": "Proposed pipeline",
        "method_raw": df["method"],
        "method": df["method"].map(METHOD_LABELS).fillna(df["method"]),
        "character": df["character_id"],
        "difficulty": df["difficulty"],
        "frame_id": df["frame_id"],
        "identity": df["identity"],
        "prompt": df["prompt"],
        "attribute": df["attribute"],
        "final_internal": df["final"],
        "image_path": df["output_path"],
    })

    return out


def find_storydiff_frame_path(run_dir, frame_index, selected_seed=None):
    run_dir = Path(str(run_dir))

    if not run_dir.is_absolute():
        run_dir = Path("/media/ssd/maria.grigore/disertatie/storydiffusion_clean/StoryDiffusion") / run_dir

    if not run_dir.exists():
        return ""

    patterns = [
        f"frame_{int(frame_index):03d}_*.png",
        f"frame_{int(frame_index):03d}.png",
    ]

    for pattern in patterns:
        hits = sorted(run_dir.glob(pattern))
        if hits:
            if selected_seed is not None:
                seed_hits = [p for p in hits if f"seed_{int(selected_seed)}" in p.name]
                if seed_hits:
                    return str(seed_hits[0])
            return str(hits[0])

    return ""


def load_storydiff_ip_rows() -> pd.DataFrame:
    df = pd.read_csv(STORYDIFF_IP_TABLE)

    char_col = "character" if "character" in df.columns else "character_id"
    frame_col = "frame_index" if "frame_index" in df.columns else "frame_id"

    image_paths = []
    for _, row in df.iterrows():
        image_paths.append(
            find_storydiff_frame_path(
                run_dir=row["run_dir"],
                frame_index=row[frame_col],
                selected_seed=row.get("selected_seed", None),
            )
        )

    out = pd.DataFrame({
        "family": "StoryDiffusion extended",
        "method_raw": df["method"],
        "method": df["method"].map(METHOD_LABELS).fillna(df["method"]),
        "character": df[char_col],
        "difficulty": df["difficulty"],
        "frame_id": df[frame_col],
        "identity": df["identity"],
        "prompt": df["prompt"],
        "attribute": df["attribute"] if "attribute" in df.columns else 0.0,
        "final_internal": df["final"] if "final" in df.columns else df["selection_score"],
        "image_path": image_paths,
    })

    return out

KNOWN_CHARACTERS = [
    "ana",
    "bart",
    "fox_tomi",
    "helena",
    "mabel",
    "robot_riki",
    "robo_riki",
]

def extract_character(run_name):
    name = run_name.lower()
    if "robo_riki" in name:
        return "robot_riki"
    for c in KNOWN_CHARACTERS:
        if c in name:
            return c
    return "unknown"

def normalize_character_name(x):
    x = str(x).lower()

    if x in ["robo_riki", "robo", "robot"]:
        return "robot_riki"

    if x == "fox":
        return "fox_tomi"

    return x

def load_storydiff_original_rows() -> pd.DataFrame:
    rows = []

    for run_dir in sorted(STORYDIFF_ORIGINAL_ROOT.iterdir()):
        if not run_dir.is_dir():
            continue

        run_name = run_dir.name
        character = extract_character(run_name)
        difficulty = infer_difficulty_from_name(run_name)

        frames = sorted(run_dir.glob("frame_*.png"))

        for idx, frame_path in enumerate(frames):
            rows.append({
                "family": "StoryDiffusion original",
                "method_raw": "storydiffusion_original_text_only",
                "method": METHOD_LABELS["storydiffusion_original_text_only"],
                "character": character,
                "difficulty": difficulty,
                "frame_id": idx,
                "identity": None,
                "prompt": None,
                "attribute": None,
                "final_internal": None,
                "image_path": str(frame_path),
            })

    return pd.DataFrame(rows)


def normalize_score_columns(df: pd.DataFrame) -> pd.DataFrame:
    df["score_mean_internal"] = df[["identity", "prompt", "attribute"]].mean(axis=1, skipna=True)
    return df


def save_summaries(df: pd.DataFrame):
    df.to_csv(OUT_DIR / "master_all_frame_metrics_raw.csv", index=False)

    summary_by_method = (
        df.groupby(["family", "method"], dropna=False)
        .agg(
            frames=("frame_id", "count"),
            identity_mean=("identity", "mean"),
            prompt_mean=("prompt", "mean"),
            attribute_mean=("attribute", "mean"),
            internal_final_mean=("final_internal", "mean"),
            internal_mean_score=("score_mean_internal", "mean"),
        )
        .reset_index()
    )

    summary_by_difficulty = (
        df.groupby(["family", "method", "difficulty"], dropna=False)
        .agg(
            frames=("frame_id", "count"),
            identity_mean=("identity", "mean"),
            prompt_mean=("prompt", "mean"),
            attribute_mean=("attribute", "mean"),
            internal_final_mean=("final_internal", "mean"),
            internal_mean_score=("score_mean_internal", "mean"),
        )
        .reset_index()
    )

    summary_by_character = (
        df.groupby(["family", "method", "character"], dropna=False)
        .agg(
            frames=("frame_id", "count"),
            identity_mean=("identity", "mean"),
            prompt_mean=("prompt", "mean"),
            attribute_mean=("attribute", "mean"),
            internal_final_mean=("final_internal", "mean"),
            internal_mean_score=("score_mean_internal", "mean"),
        )
        .reset_index()
    )

    summary_by_method.to_csv(OUT_DIR / "master_summary_by_method.csv", index=False)
    summary_by_difficulty.to_csv(OUT_DIR / "master_summary_by_method_difficulty.csv", index=False)
    summary_by_character.to_csv(OUT_DIR / "master_summary_by_character_method.csv", index=False)

    print("[OK] Saved master tables to:", OUT_DIR)
    print(summary_by_method)


def main():
    dfs = []

    if PIPELINE_TABLE.exists():
        dfs.append(load_pipeline_rows())
    else:
        print(f"[WARN] Missing {PIPELINE_TABLE}")

    if STORYDIFF_IP_TABLE.exists():
        dfs.append(load_storydiff_ip_rows())
    else:
        print(f"[WARN] Missing {STORYDIFF_IP_TABLE}")

    if STORYDIFF_ORIGINAL_ROOT.exists():
        dfs.append(load_storydiff_original_rows())
    else:
        print(f"[WARN] Missing {STORYDIFF_ORIGINAL_ROOT}")

    if not dfs:
        raise RuntimeError("No input data found.")

    df = pd.concat(dfs, ignore_index=True)
    df["character"] = df["character"].apply(normalize_character_name)
    df = normalize_score_columns(df)
    save_summaries(df)


if __name__ == "__main__":
    main()