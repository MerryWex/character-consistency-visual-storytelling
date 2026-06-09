import json
from pathlib import Path
from datetime import datetime
import os
from PIL import Image

from src.story_loader import load_story
from src.prompt_builder import build_prompt
from src.appearance_encoder import AppearanceEncoder
from src.character_memory import build_character_memory
from src.generator import ImageGenerator
from src.reranker import Reranker
from src.collage import create_story_collage


STORY_PATH = os.environ.get(
    "STORY_PATH",
    ""
)

METHOD = os.environ.get("METHOD", "full")

LORA_SCALE = 0.75
IP_ADAPTER_SCALE = 0.20
CONTROLNET_SCALE = 0.25
GUIDANCE_SCALE = 8.0
NUM_INFERENCE_STEPS = 35
MODEL_NAME = "stabilityai/stable-diffusion-xl-base-1.0"
BATCH_SIZE = 2


def get_character_config(story: dict, character_id: str) -> dict:
    for character in story["characters"]:
        if character["id"] == character_id:
            return character
    raise ValueError(f"Character not found in story config: {character_id}")


def get_canonical_reference(memory, char_id: str) -> Path:
    canonical_name = memory.profile.get("canonical_reference", "canonical.png")
    canonical_path = Path("data/characters") / char_id / canonical_name

    if not canonical_path.exists():
        raise FileNotFoundError(f"Canonical reference not found: {canonical_path}")

    return canonical_path


def prepare_run_dirs():
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_root = Path("outputs/runs_clean_ablation") / run_id

    dirs = {
        "root": run_root,
        "frames": run_root / "frames",
        "candidates": run_root / "candidates",
        "logs": run_root / "logs",
    }

    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    return run_id, dirs


def build_run_config(story: dict) -> dict:
    return {
        "story_path": STORY_PATH,
        "method": METHOD,
        "default_lora_scale": LORA_SCALE,
        "default_ip_adapter_scale": IP_ADAPTER_SCALE,
        "default_controlnet_scale": CONTROLNET_SCALE,
        "default_guidance_scale": GUIDANCE_SCALE,
        "num_inference_steps": NUM_INFERENCE_STEPS,
        "num_candidates": story["meta"].get("num_candidates", 6),
        "seed": story["meta"].get("seed", 1234),
        "model_name": MODEL_NAME,
        "batch_size": BATCH_SIZE,
        "characters": [c["id"] for c in story["characters"]],
    }


def save_json(path: Path, data: dict | list):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_memories(story: dict, encoder: AppearanceEncoder, generator: ImageGenerator, run_root: Path):
    memories = {}

    for character in story["characters"]:
        char_id = character["id"]
        char_dir = Path("data/characters") / char_id

        memory = build_character_memory(char_dir, encoder)
        memories[char_id] = memory

        lora_path = character.get("lora_path")
        generator.load_character_lora(char_id, lora_path)

        save_json(run_root / f"profile_{char_id}.json", memory.profile)

        print(f"[INFO] Character memory loaded: {char_id}")

    return memories


def generate_and_select_frame(
    frame: dict,
    story: dict,
    run_config: dict,
    memory,
    character_config: dict,
    generator: ImageGenerator,
    reranker: Reranker,
    previous_frame_image,
):
    frame_id = frame["frame_id"]
    char_id = frame["character_id"]

    prompt, negative_prompt = build_prompt(
        memory.profile,
        frame,
        global_style=story.get("global_style", ""),
        global_negative=story.get("global_negative", ""),
    )

    ref_path = get_canonical_reference(memory, char_id)
    reference_image = Image.open(ref_path).convert("RGB")

    pose_path = Path(frame["pose_image"])
    if not pose_path.exists():
        raise FileNotFoundError(f"Pose image not found for frame {frame_id}: {pose_path}")

    control_image = Image.open(pose_path).convert("RGB")

    params = {
        "lora_scale": character_config.get("lora_scale", LORA_SCALE),
        "ip_adapter_scale": character_config.get("ip_adapter_scale", IP_ADAPTER_SCALE),
        "controlnet_scale": character_config.get("controlnet_scale", CONTROLNET_SCALE),
        "guidance_scale": character_config.get("guidance_scale", GUIDANCE_SCALE),
    }

    method = run_config.get("method", "full")

    if method == "sdxl_pure":
        params["lora_scale"] = 0.0
        params["ip_adapter_scale"] = 0.0
        params["controlnet_scale"] = 0.0
        effective_num_candidates = 1
        effective_max_attempts = 0
        generation_mode = "text_only"

    elif method == "sdxl_best_of_k":
        params["lora_scale"] = 0.0
        params["ip_adapter_scale"] = 0.0
        params["controlnet_scale"] = 0.0
        effective_num_candidates = run_config["num_candidates"]
        effective_max_attempts = 0
        generation_mode = "text_only"

    elif method == "sdxl_best_of_k_ip_control":
        params["lora_scale"] = 0.0
        params["ip_adapter_scale"] = character_config.get("ip_adapter_scale", IP_ADAPTER_SCALE)
        params["controlnet_scale"] = character_config.get("controlnet_scale", CONTROLNET_SCALE)
        effective_num_candidates = run_config["num_candidates"]
        effective_max_attempts = 0
        generation_mode = "reference_control"

    elif method == "full_lora_ip_control":
        params["lora_scale"] = character_config.get("lora_scale", LORA_SCALE)
        params["ip_adapter_scale"] = character_config.get("ip_adapter_scale", IP_ADAPTER_SCALE)
        params["controlnet_scale"] = character_config.get("controlnet_scale", CONTROLNET_SCALE)
        effective_num_candidates = run_config["num_candidates"]
        effective_max_attempts = 0
        generation_mode = "reference_control"

    else:
        raise ValueError(f"Unknown METHOD: {method}")
    
    if params["lora_scale"] > 0:
        generator.set_character_lora(
            character_id=char_id,
            scale=params["lora_scale"],
        )
    else:
        generator.disable_lora()
    
    print(f"\n[FRAME {frame_id}]")
    print("Character:", char_id)
    print("Prompt:", prompt)
    print("Negative:", negative_prompt)
    print(f"[INFO] Canonical reference: {ref_path}")
    print(f"[INFO] Pose image: {pose_path}")
    print("[DEBUG PARAMS]", params)

    max_attempts = effective_max_attempts
    min_final_score = float(memory.profile.get("min_final_score", 0.0))

    best = None
    best_scores = None
    all_scored = []
    attempts_used = 0
    passed_verification = False

    for attempt in range(max_attempts + 1):
        attempts_used = attempt + 1
        attempt_seed = run_config["seed"] + int(frame_id) + attempt * 1000

        print(
            f"[INFO] Generation attempt {attempt + 1}/{max_attempts + 1}, "
            f"seed={attempt_seed}"
        )

        if generation_mode == "text_only":
            images = generator.generate_text_only_candidates(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_candidates=effective_num_candidates,
                seed=attempt_seed,
                guidance_scale=params["guidance_scale"],
                num_inference_steps=run_config["num_inference_steps"],
                batch_size=run_config["batch_size"],
            )
        elif generation_mode == "reference_control":
            images = generator.generate_candidates(
                prompt=prompt,
                negative_prompt=negative_prompt,
                reference_image=reference_image,
                control_image=control_image,
                num_candidates=effective_num_candidates,
                seed=attempt_seed,
                ip_adapter_scale=params["ip_adapter_scale"],
                controlnet_conditioning_scale=params["controlnet_scale"],
                guidance_scale=params["guidance_scale"],
                num_inference_steps=run_config["num_inference_steps"],
                batch_size=run_config["batch_size"],
            )

        if effective_num_candidates == 1:
            selected_image = images[0]
            selected_scores = reranker.score_image(
                selected_image,
                memory,
                prompt,
                previous_frame_image,
            )
            candidate_best = (selected_image, selected_scores)
            candidate_scored = [(selected_image, selected_scores)]
        else:
            candidate_best, candidate_scored = reranker.pick_best(
                images,
                memory,
                prompt,
                previous_frame_image,
            )

        candidate_image, candidate_scores = candidate_best
        all_scored.extend(candidate_scored)

        if best is None or candidate_scores["final"] > best_scores["final"]:
            best = (candidate_image, candidate_scores)
            best_scores = candidate_scores

        passed_verification = (
            candidate_scores["final"] >= min_final_score
            and candidate_scores.get("passes_required", False)
        )

        if passed_verification:
            print("[INFO] Candidate passed post-generation verification.")
            break

        print("[WARN] Candidate did not pass post-generation verification. Regenerating...")

    best_image, best_scores = best

    frame_metrics = {
        "frame_id": frame_id,
        "character_id": char_id,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "pose_image": str(pose_path),
        "canonical_reference": str(ref_path),
        "effective_parameters": {
            "method": method,
            "generation_mode": generation_mode,
            "lora_enabled": params["lora_scale"] > 0,
            "ip_adapter_enabled": params["ip_adapter_scale"] > 0,
            "controlnet_enabled": params["controlnet_scale"] > 0,
            "lora_scale": params["lora_scale"],
            "ip_adapter_scale": params["ip_adapter_scale"],
            "controlnet_scale": params["controlnet_scale"],
            "guidance_scale": params["guidance_scale"],
            "num_candidates": effective_num_candidates,
            "max_attempts": effective_max_attempts,
        },
        "attempts_used": attempts_used,
        "passed_verification": passed_verification,
        "scores": best_scores,
    }

    return best_image, best_scores, all_scored, frame_metrics


def save_candidates(candidates_dir: Path, frame_id: str, char_id: str, all_scored):
    cand_dir = candidates_dir / f"{frame_id}_{char_id}"
    cand_dir.mkdir(parents=True, exist_ok=True)

    for cand_idx, (img, scores) in enumerate(all_scored):
        img.save(
            cand_dir / (
                f"candidate_{cand_idx:02d}"
                f"_final_{scores.get('final', 0):.4f}"
                f"_id_{scores.get('identity', 0):.4f}"
                f"_prompt_{scores.get('prompt', 0):.4f}"
                f"_attr_{scores.get('attribute', 0):.4f}"
                f"_temp_{scores.get('temporal', 0):.4f}"
                f"_pass_{int(scores.get('passes_required', False))}.png"
            )
        )


def main():
    story = load_story(STORY_PATH)
    run_id, dirs = prepare_run_dirs()
    run_config = build_run_config(story)

    save_json(dirs["root"] / "run_config.json", run_config)
    save_json(dirs["root"] / "story_used.json", story)

    print(f"[INFO] Run ID: {run_id}")
    print(f"[INFO] Output folder: {dirs['root']}")

    encoder = AppearanceEncoder(device="cuda")

    generator = ImageGenerator(
        model_name=MODEL_NAME,
        device="cuda",
    )

    reranker = Reranker(encoder)

    memories = load_memories(
        story=story,
        encoder=encoder,
        generator=generator,
        run_root=dirs["root"],
    )

    previous_frame_image = None
    final_frame_paths = []
    metrics = []

    for frame in story["frames"]:
        frame_id = frame["frame_id"]
        char_id = frame["character_id"]

        memory = memories[char_id]
        character_config = get_character_config(story, char_id)

        best_image, best_scores, all_scored, frame_metrics = generate_and_select_frame(
            frame=frame,
            story=story,
            run_config=run_config,
            memory=memory,
            character_config=character_config,
            generator=generator,
            reranker=reranker,
            previous_frame_image=previous_frame_image,
        )

        best_score = best_scores["final"]

        frame_out = dirs["frames"] / f"{frame_id}_{char_id}_best_score_{best_score:.4f}.png"
        best_image.save(frame_out)
        final_frame_paths.append(frame_out)

        save_candidates(
            candidates_dir=dirs["candidates"],
            frame_id=frame_id,
            char_id=char_id,
            all_scored=all_scored,
        )

        frame_metrics["output_path"] = str(frame_out)
        metrics.append(frame_metrics)

        print(f"[INFO] Saved best frame to {frame_out}")
        print(f"[INFO] Best score: {best_score:.4f}")
        print("[INFO] Best scores:", best_scores)

        if METHOD in ["full_lora_ip_control"]:
            memory.update(best_image, encoder)
            print(f"[INFO] Character memory updated for: {char_id}")
            
        previous_frame_image = best_image.copy()

    collage_path = dirs["root"] / "story_collage.png"

    create_story_collage(
        frames=story["frames"],
        frame_paths=final_frame_paths,
        output_path=collage_path,
    )

    save_json(dirs["root"] / "metrics.json", metrics)

    print(f"[INFO] Story collage saved to {collage_path}")
    print(f"[INFO] Metrics saved to {dirs['root'] / 'metrics.json'}")


if __name__ == "__main__":
    main()