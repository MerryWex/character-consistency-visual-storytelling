import json
from pathlib import Path
from statistics import mean
import pandas as pd


RUNS_DIR = Path("outputs/runs_clean_ablation")
OUT_DIR = Path("results_clean_ablation/tables")


METHOD_ORDER = [
    "sdxl_pure",
    "sdxl_best_of_k",
    "sdxl_best_of_k_ip_control",
    "full_lora_ip_control",
]

DIFFICULTY_ORDER = ["easy", "medium", "difficult"]


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_difficulty(story_path: str) -> str:
    p = story_path.lower()
    if "/easy/" in p or "_easy" in p:
        return "easy"
    if "/medium/" in p or "_medium" in p:
        return "medium"
    if "/difficult/" in p or "_difficult" in p or "_hard" in p:
        return "difficult"
    return "unknown"


def safe_get(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def load_all_rows():
    rows = []

    for run_dir in sorted(RUNS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue

        metrics_path = run_dir / "metrics.json"
        config_path = run_dir / "run_config.json"
        story_path_file = run_dir / "story_used.json"

        if not metrics_path.exists() or not config_path.exists():
            print(f"[WARN] Missing metrics/config: {run_dir}")
            continue

        metrics = load_json(metrics_path)
        config = load_json(config_path)
        story = load_json(story_path_file) if story_path_file.exists() else {}

        method = config.get("method", "unknown")
        story_path = config.get("story_path", "")
        difficulty = infer_difficulty(story_path)
        story_name = Path(story_path).stem
        num_candidates_config = config.get("num_candidates")
        seed = config.get("seed")

        for item in metrics:
            scores = item.get("scores", {})
            effective = item.get("effective_parameters", item.get("parameters", {}))

            rows.append({
                "run_id": run_dir.name,
                "method": method,
                "difficulty": difficulty,
                "story_name": story_name,
                "story_path": story_path,
                "character_id": item.get("character_id", "unknown"),
                "frame_id": int(item.get("frame_id", 0)),
                "seed": seed,

                "final": scores.get("final", 0.0),
                "identity": scores.get("identity", 0.0),
                "prompt": scores.get("prompt", 0.0),
                "attribute": scores.get("attribute", 0.0),
                "temporal": scores.get("temporal", 0.0),

                "passed_verification": bool(item.get("passed_verification", False)),
                "attempts_used": item.get("attempts_used", 1),

                "generation_mode": effective.get("generation_mode", ""),
                "lora_enabled": effective.get("lora_enabled", effective.get("lora_scale", 0.0) > 0),
                "ip_adapter_enabled": effective.get("ip_adapter_enabled", effective.get("ip_adapter_scale", 0.0) > 0),
                "controlnet_enabled": effective.get("controlnet_enabled", effective.get("controlnet_scale", 0.0) > 0),
                "lora_scale": effective.get("lora_scale", 0.0),
                "ip_adapter_scale": effective.get("ip_adapter_scale", 0.0),
                "controlnet_scale": effective.get("controlnet_scale", 0.0),
                "guidance_scale": effective.get("guidance_scale", 0.0),
                "num_candidates": effective.get("num_candidates", num_candidates_config),

                "output_path": item.get("output_path", ""),
                "collage_path": str(run_dir / "story_collage.png"),
            })

    return pd.DataFrame(rows)


def save_tables(df: pd.DataFrame):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUT_DIR / "all_frame_metrics.csv", index=False)

    by_method = (
        df.groupby("method")
        .agg(
            avg_final=("final", "mean"),
            avg_identity=("identity", "mean"),
            avg_prompt=("prompt", "mean"),
            avg_attribute=("attribute", "mean"),
            avg_temporal=("temporal", "mean"),
            pass_rate=("passed_verification", "mean"),
            avg_attempts=("attempts_used", "mean"),
            frames=("frame_id", "count"),
        )
        .reset_index()
    )

    by_method_difficulty = (
        df.groupby(["method", "difficulty"])
        .agg(
            avg_final=("final", "mean"),
            avg_identity=("identity", "mean"),
            avg_prompt=("prompt", "mean"),
            avg_attribute=("attribute", "mean"),
            avg_temporal=("temporal", "mean"),
            pass_rate=("passed_verification", "mean"),
            avg_attempts=("attempts_used", "mean"),
            frames=("frame_id", "count"),
        )
        .reset_index()
    )

    by_character_method = (
        df.groupby(["character_id", "method"])
        .agg(
            avg_final=("final", "mean"),
            avg_identity=("identity", "mean"),
            avg_prompt=("prompt", "mean"),
            avg_attribute=("attribute", "mean"),
            avg_temporal=("temporal", "mean"),
            pass_rate=("passed_verification", "mean"),
            frames=("frame_id", "count"),
        )
        .reset_index()
    )

    by_frame_method = (
        df.groupby(["method", "frame_id"])
        .agg(
            avg_final=("final", "mean"),
            avg_identity=("identity", "mean"),
            avg_attribute=("attribute", "mean"),
            avg_prompt=("prompt", "mean"),
            frames=("frame_id", "count"),
        )
        .reset_index()
    )

    by_run = (
        df.groupby(["run_id", "method", "difficulty", "character_id", "story_name"])
        .agg(
            avg_final=("final", "mean"),
            min_final=("final", "min"),
            max_final=("final", "max"),
            avg_identity=("identity", "mean"),
            avg_prompt=("prompt", "mean"),
            avg_attribute=("attribute", "mean"),
            avg_temporal=("temporal", "mean"),
            pass_rate=("passed_verification", "mean"),
            frames=("frame_id", "count"),
            collage_path=("collage_path", "first"),
        )
        .reset_index()
    )

    by_method.to_csv(OUT_DIR / "summary_by_method.csv", index=False)
    by_method_difficulty.to_csv(OUT_DIR / "summary_by_method_difficulty.csv", index=False)
    by_character_method.to_csv(OUT_DIR / "summary_by_character_method.csv", index=False)
    by_frame_method.to_csv(OUT_DIR / "summary_by_frame_method.csv", index=False)
    by_run.to_csv(OUT_DIR / "summary_by_run.csv", index=False)

    print("[OK] Saved tables to:", OUT_DIR)
    print("\n[SUMMARY BY METHOD]")
    print(by_method.sort_values("avg_final", ascending=False))


def main():
    df = load_all_rows()

    if df.empty:
        print("[ERROR] No metrics found.")
        return

    save_tables(df)


if __name__ == "__main__":
    main()
