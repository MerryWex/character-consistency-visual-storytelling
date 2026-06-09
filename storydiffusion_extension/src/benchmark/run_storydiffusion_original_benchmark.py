import subprocess
from pathlib import Path
import yaml
import tempfile
import shutil


CONFIG_DIR = Path("configs/benchmark_storydiffusion")
OUTPUT_DIR = "outputs/storydiffusion_original_ipadapter"


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(path: Path, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def main():
    configs = sorted(CONFIG_DIR.glob("*_full.yaml"))

    if not configs:
        raise FileNotFoundError(f"No *_full.yaml configs found in {CONFIG_DIR}")

    print(f"[INFO] Found {len(configs)} configs.")
    print("[INFO] This should be 18 configs: 6 characters x 3 difficulties.")

    tmp_dir = Path(tempfile.mkdtemp(prefix="storydiff_original_configs_"))
    print(f"[INFO] Temporary configs: {tmp_dir}")

    try:
        for cfg_path in configs:
            cfg = load_yaml(cfg_path)

            benchmark = cfg.get("benchmark", {})
            character_id = benchmark.get("character_id", "unknown")
            difficulty = benchmark.get("difficulty", "unknown")

            cfg["project_name"] = f"{character_id}_{difficulty}_original_ipadapter"
            cfg["output_dir"] = OUTPUT_DIR

            cfg.setdefault("model", {})
            cfg["model"]["method"] = "storydiffusion_original_ipadapter"
            cfg["model"]["num_candidates"] = 1

            tmp_cfg = tmp_dir / cfg_path.name.replace("_full.yaml", "_original_ipadapter.yaml")
            save_yaml(tmp_cfg, cfg)

            print("=" * 100)
            print(f"[INFO] Running original StoryDiffusion: {character_id} / {difficulty}")
            print(f"[INFO] Config: {tmp_cfg}")

            subprocess.run(
                [
                    "python",
                    "-m",
                    "src.run_storydiffusion_original_cli",
                    "--config",
                    str(tmp_cfg),
                ],
                check=True,
            )

        print("[INFO] Original StoryDiffusion benchmark completed.")

    finally:
        print(f"[INFO] Temporary configs kept at: {tmp_dir}")


if __name__ == "__main__":
    main()
