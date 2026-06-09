import json
from pathlib import Path
import yaml


CHARACTER_DIR = Path("data/storydiffusion_characters")
STORY_ROOT = Path("data/storydiffusion_stories")
OUTPUT_DIR = Path("configs/benchmark_storydiffusion")

METHODS = {
    "baseline": {
        "method": "storydiffusion_baseline",
        "num_candidates_override": 1,
    },
    "best_of_k": {
        "method": "storydiffusion_best_of_k",
        "num_candidates_override": None,
    },
    "identity_memory": {
        "method": "storydiffusion_identity_memory",
        "num_candidates_override": None,
    },
    "full": {
        "method": "storydiffusion_full",
        "num_candidates_override": None,
    },
}

DIFFICULTIES = ["easy", "medium", "difficult"]


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def character_id_from_path(path: Path) -> str:
    return path.stem


def build_character_description(profile: dict) -> str:
    parts = [
        profile.get("identity_prompt", ""),
        profile.get("outfit_prompt", ""),
    ]
    return ", ".join([p for p in parts if p])


def build_frame_prompt(frame: dict) -> str:
    parts = [
        frame.get("text", ""),
        frame.get("expression", ""),
        frame.get("scene_objects", ""),
    ]
    return ", ".join([p for p in parts if p])


def build_id_prompts(profile: dict, story: dict) -> list[str]:
    """
    Identity prompts pentru WRITE pass.
    Le facem simple și stabile, ca să creeze memoria inițială.
    """

    style = profile.get("style_prompt", story.get("global_style", ""))

    return [
        f"standing front view, neutral pose, {style}",
        f"standing three quarter view, soft smile, {style}",
        f"standing in simple background, full body, {style}",
    ]


def build_config(
    char_id: str,
    profile: dict,
    story: dict,
    difficulty: str,
    method_label: str,
    method_cfg: dict,
):
    base_num_candidates = int(story.get("meta", {}).get("num_candidates", 4))
    num_candidates = method_cfg["num_candidates_override"]

    if num_candidates is None:
        num_candidates = base_num_candidates

    seed = int(story.get("meta", {}).get("seed", 1234))

    character_description = build_character_description(profile)
    style = profile.get("style_prompt", story.get("global_style", ""))

    negative_parts = [
        story.get("global_negative", ""),
        profile.get("negative_prompt", ""),
    ]

    negative_prompt = ", ".join([p for p in negative_parts if p])

    frames = [
        build_frame_prompt(frame)
        for frame in story["frames"]
    ]

    cfg = {
        "project_name": f"{char_id}_{difficulty}_{method_label}",
        "output_dir": "outputs/storydiffusion_benchmark",

        "model": {
            "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
            "width": 768,
            "height": 768,
            "steps": 30,
            "guidance_scale": 7.5,
            "seed": seed,
            "device": "cuda:0",
            "num_candidates": num_candidates,
            "method": method_cfg["method"],
            "reference_image": f"data/storydiffusion_references/{char_id}/canonical.png",
            "ip_adapter_scale": 0.20,
        },

        "benchmark": {
            "character_id": char_id,
            "difficulty": difficulty,
            "method_label": method_label,
            "method": method_cfg["method"],
            "source_story_seed": seed,
        },

        "story": {
            "character_name": profile.get("name", char_id),
            "character_description": character_description,
            "style": style,
            "negative_prompt": negative_prompt,
            "id_prompts": build_id_prompts(profile, story),
            "frames": frames,
        },
    }

    return cfg


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    character_paths = sorted(CHARACTER_DIR.glob("*.json"))

    if not character_paths:
        raise FileNotFoundError(f"No character profiles found in {CHARACTER_DIR}")

    total = 0

    for char_path in character_paths:
        char_id = character_id_from_path(char_path)
        profile = load_json(char_path)

        for difficulty in DIFFICULTIES:
            story_path = STORY_ROOT / difficulty / f"story_{difficulty}.json"

            if not story_path.exists():
                raise FileNotFoundError(f"Missing story file: {story_path}")

            story = load_json(story_path)

            for method_label, method_cfg in METHODS.items():
                cfg = build_config(
                    char_id=char_id,
                    profile=profile,
                    story=story,
                    difficulty=difficulty,
                    method_label=method_label,
                    method_cfg=method_cfg,
                )

                out_path = OUTPUT_DIR / f"{char_id}_{difficulty}_{method_label}.yaml"

                with open(out_path, "w", encoding="utf-8") as f:
                    yaml.safe_dump(
                        cfg,
                        f,
                        sort_keys=False,
                        allow_unicode=True,
                    )

                print(f"[OK] {out_path}")
                total += 1

    print(f"[DONE] Generated {total} StoryDiffusion benchmark configs.")


if __name__ == "__main__":
    main()