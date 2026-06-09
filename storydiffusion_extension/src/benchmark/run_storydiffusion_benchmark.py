import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


CONFIG_DIR = Path("configs/benchmark_storydiffusion")
LOG_DIR = Path("outputs/storydiffusion_benchmark_logs")


def run_command(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[RUN] {' '.join(cmd)}")
    print(f"[LOG] {log_path}")

    with open(log_path, "w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in process.stdout:
            print(line, end="")
            log_file.write(line)

        process.wait()
        return process.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-dir",
        default=str(CONFIG_DIR),
        help="Folder containing benchmark YAML configs.",
    )
    parser.add_argument(
        "--pattern",
        default="*.yaml",
        help="Config glob pattern, e.g. ana_easy_*.yaml",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip configs that already have a completed output folder.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print configs, do not run them.",
    )

    args = parser.parse_args()

    config_dir = Path(args.config_dir)
    configs = sorted(config_dir.glob(args.pattern))

    if not configs:
        raise FileNotFoundError(
            f"No configs found in {config_dir} with pattern {args.pattern}"
        )

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Found {len(configs)} configs.")

    failed = []
    started_at = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    for idx, cfg_path in enumerate(configs, start=1):
        cfg_name = cfg_path.stem

        print("\n" + "=" * 80)
        print(f"[INFO] Running {idx}/{len(configs)}: {cfg_name}")
        print("=" * 80)

        if args.dry_run:
            print(f"[DRY-RUN] {cfg_path}")
            continue

        log_path = LOG_DIR / f"{started_at}_{cfg_name}.log"

        cmd = [
            sys.executable,
            "-m",
            "src.run_storydiffusion_cli",
            "--config",
            str(cfg_path),
        ]

        return_code = run_command(cmd, log_path)

        if return_code != 0:
            print(f"[ERROR] Failed config: {cfg_path}")
            failed.append(str(cfg_path))
        else:
            print(f"[OK] Completed config: {cfg_path}")

    print("\n" + "=" * 80)
    print("[SUMMARY]")
    print(f"Total configs: {len(configs)}")
    print(f"Failed: {len(failed)}")

    if failed:
        print("[FAILED CONFIGS]")
        for item in failed:
            print(item)

        failed_path = LOG_DIR / f"{started_at}_failed_configs.txt"
        failed_path.write_text("\n".join(failed), encoding="utf-8")
        print(f"[INFO] Failed list saved to: {failed_path}")
    else:
        print("[DONE] All benchmark runs completed successfully.")


if __name__ == "__main__":
    main()