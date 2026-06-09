import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import os
from PIL import Image
import yaml

from gradio_app_sdxl_original_noui import process_generation
from src.core.collage import create_story_collage

CONFIG_DIR = "configs/benchmark_storydiffusion"
OUTPUT_ROOT = "outputs/storydiffusion_original_text_only"


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_prompt_array(story):
    char = story["character_description"]
    style = story.get(
        "style",
        "clean 2D cartoon style, storybook illustration, soft colors"
    )

    id_prompts = [
        f"{char}, {p}, {style}"
        for p in story["id_prompts"]
    ]

    frame_prompts = [
        f"{char}, {frame}, {style}"
        for frame in story["frames"]
    ]

    return "\n".join(id_prompts + frame_prompts), frame_prompts

def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    configs = sorted(Path(CONFIG_DIR).glob("*_full.yaml"))

    print(f"[INFO] Found {len(configs)} configs.")

    for cfg_path in configs:
        cfg = load_yaml(cfg_path)

        benchmark = cfg["benchmark"]
        model = cfg["model"]
        story = cfg["story"]

        character_id = benchmark["character_id"]
        difficulty = benchmark["difficulty"]

        print("=" * 100)
        print("[INFO] Running ORIGINAL StoryDiffusion TEXT-ONLY")
        print(f"[INFO] Character: {character_id}")
        print(f"[INFO] Difficulty: {difficulty}")

        output_dir = Path(OUTPUT_ROOT) / f"{character_id}_{difficulty}"
        output_dir.mkdir(parents=True, exist_ok=True)

        upload_images = []

        prompt_array, story_frame_prompts = build_prompt_array(story)
        id_length = len(story["id_prompts"])
        general_prompt = story["character_description"]
        negative_prompt = story["negative_prompt"]

        images_gen = process_generation(
            "Unstable",
            "Only Using Textual Description",
            upload_images,
            model["steps"],
            "Pixar/Disney Character",
            0.0,
            20,
            model["guidance_scale"],
            model["seed"],
            0.5,
            0.5,
            id_length,
            general_prompt + ", clean 2D cartoon style, disney-inspired storybook illustration, expressive cartoon character, soft colors",
            negative_prompt,
            prompt_array,
            model["height"],
            model["width"],
            "No typesetting",
            "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Regular.ttf",
            "",
            )
        
        images = list(images_gen)

        # ultimul batch real de imagini produs de process_generation()
        last_batch = None

        for item in images:
            if isinstance(item, list):
                flat = []
                for subitem in item:
                    if isinstance(subitem, Image.Image):
                        flat.append(subitem)
                    elif isinstance(subitem, list):
                        flat.extend([x for x in subitem if isinstance(x, Image.Image)])

                if flat:
                    last_batch = flat

        if last_batch is None:
            raise RuntimeError("No final image batch found in process_generation output.")

        num_story_frames = len(story["frames"])

        # salvam toate imaginile generate, inclusiv ID images, pentru debug
        all_dir = output_dir / "all_generated"
        all_dir.mkdir(exist_ok=True)

        for idx, img in enumerate(last_batch):
            img.save(all_dir / f"generated_{idx:03d}.png")

        # pt colaj luam DOAR ultimele cadre, adica story frames
        story_images = last_batch[-num_story_frames:]

        frame_paths = []
        for idx, img in enumerate(story_images, start=1):
            save_path = output_dir / f"frame_{idx:03d}.png"
            img.save(save_path)
            frame_paths.append(save_path)

        # prompturile folosite pentru cadrele povestii
        story_frame_prompts = [
            f"{story['character_description']}, {frame}, {story.get('style', '')}".strip().strip(",")
            for frame in story["frames"]
        ]

        collage_path = output_dir / "collage.png"

        create_story_collage(
            frame_paths=frame_paths,
            prompts=story_frame_prompts,
            output_path=collage_path,
        )

        print(f"[INFO] Saved all generated images to: {all_dir}")
        print(f"[INFO] Collage saved to: {collage_path}")


if __name__ == "__main__":
    main()