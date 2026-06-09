import json
import re
from pathlib import Path
import pandas as pd


RUN_ROOT = Path("outputs/storydiffusion_benchmark")
OUT_DIR = Path("results_storydiffusion")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_run_name(run_dir: Path):
    # format: 2026-05-13_08-02-44_ana_medium_full
    name = run_dir.name
    clean = re.sub(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", "", name)

    methods = ["identity_memory", "best_of_k", "baseline", "full"]
    method = None

    for m in methods:
        if clean.endswith("_" + m):
            method = m
            base = clean[: -(len(m) + 1)]
            break

    if method is None:
        method = "unknown"
        base = clean

    difficulties = ["easy", "medium", "difficult"]
    difficulty = "unknown"
    character = base

    for d in difficulties:
        suffix = "_" + d
        if base.endswith(suffix):
            difficulty = d
            character = base[: -len(suffix)]
            break

    return character, difficulty, method


def evaluate_run(run_dir: Path):
    metadata_path = run_dir / "run_metadata.json"

    if not metadata_path.exists():
        print(f"[WARN] Missing run_metadata.json: {run_dir}")
        return [], None

    metadata = load_json(metadata_path)
    selected_frames = metadata.get("selected_frames", [])

    character, difficulty, method = parse_run_name(run_dir)

    frame_rows = []

    for frame in selected_frames:
        scores = frame.get("scores", {})

        row = {
            "run_dir": str(run_dir),
            "run_name": run_dir.name,
            "character": character,
            "difficulty": difficulty,
            "method": method,
            "frame_index": frame.get("frame_index"),
            "selected_seed": frame.get("selected_seed"),
            "selected_score": frame.get("selected_score"),

            "identity": scores.get("identity"),
            "prompt": scores.get("prompt"),
            "temporal": scores.get("temporal"),
            "selection_score": scores.get("selection_score"),
            "final": scores.get("final"),
            "has_temporal": scores.get("has_temporal"),
        }

        frame_rows.append(row)

    if not frame_rows:
        print(f"[WARN] No frame rows: {run_dir}")
        return [], None

    df = pd.DataFrame(frame_rows)

    summary = {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "character": character,
        "difficulty": difficulty,
        "method": method,
        "num_frames": len(df),

        "identity_mean": df["identity"].mean(),
        "identity_std": df["identity"].std(),

        "prompt_mean": df["prompt"].mean(),
        "prompt_std": df["prompt"].std(),

        "temporal_mean": df["temporal"].mean(),
        "temporal_std": df["temporal"].std(),

        "final_mean": df["final"].mean(),
        "final_std": df["final"].std(),

        "selection_score_mean": df["selection_score"].mean(),
        "selection_score_std": df["selection_score"].std(),
    }

    return frame_rows, summary


def main():
    all_frame_rows = []
    all_summaries = []

    run_dirs = sorted([p for p in RUN_ROOT.iterdir() if p.is_dir()])

    print(f"[INFO] Found {len(run_dirs)} run folders.")

    for run_dir in run_dirs:
        frame_rows, summary = evaluate_run(run_dir)

        if frame_rows:
            all_frame_rows.extend(frame_rows)

        if summary:
            all_summaries.append(summary)

    frame_df = pd.DataFrame(all_frame_rows)
    summary_df = pd.DataFrame(all_summaries)

    frame_csv = OUT_DIR / "storydiffusion_frame_metrics.csv"
    summary_csv = OUT_DIR / "storydiffusion_run_summary.csv"

    frame_df.to_csv(frame_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    grouped = (
        summary_df
        .groupby(["method"], as_index=False)
        .agg({
            "identity_mean": "mean",
            "prompt_mean": "mean",
            "temporal_mean": "mean",
            "final_mean": "mean",
        })
    )

    grouped_csv = OUT_DIR / "storydiffusion_grouped_by_method.csv"
    grouped.to_csv(grouped_csv, index=False)

    grouped_diff = (
        summary_df
        .groupby(["difficulty", "method"], as_index=False)
        .agg({
            "identity_mean": "mean",
            "prompt_mean": "mean",
            "temporal_mean": "mean",
            "final_mean": "mean",
        })
    )

    grouped_diff_csv = OUT_DIR / "storydiffusion_grouped_by_difficulty_method.csv"
    grouped_diff.to_csv(grouped_diff_csv, index=False)

    print(f"[OK] Frame metrics: {frame_csv}")
    print(f"[OK] Run summary: {summary_csv}")
    print(f"[OK] Grouped by method: {grouped_csv}")
    print(f"[OK] Grouped by difficulty/method: {grouped_diff_csv}")

    print("\n[OVERALL METHOD COMPARISON]")
    print(grouped.sort_values("final_mean", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
