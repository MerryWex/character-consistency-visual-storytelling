import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusionXLPipeline, DDIMScheduler

from src.core.storydiff_attention import set_attention_processor
import src.core.storydiff_attention as sda

from src.methods.appearance_encoder import AppearanceEncoder
from src.methods.storydiffusion_memory import StoryIdentityMemory
from src.methods.storydiffusion_reranker import StoryDiffusionReranker


def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_prompts(cfg):
    character = cfg.character_prompt
    style = cfg.style

    id_prompts = []
    for p in cfg.id_prompts:
        parts = [character, p, style]
        id_prompts.append(", ".join([x for x in parts if x]))

    frame_prompts = []
    for frame in cfg.frames:
        parts = [character, frame, style]
        frame_prompts.append(", ".join([x for x in parts if x]))

    if len(id_prompts) < 2:
        raise ValueError("Ai nevoie de minimum 2 id_prompts pentru StoryDiffusion.")

    return id_prompts, frame_prompts


def init_storydiff_globals(id_length, height, width, device):
    sda.attn_count = 0
    sda.cur_step = 0
    sda.write = True

    sda.sa32 = 0.5
    sda.sa64 = 0.5

    sda.height = height
    sda.width = width
    sda.total_count = 0

    sda.mask1024, sda.mask4096 = sda.cal_attn_mask_xl(
        total_length=id_length + 1,
        id_length=id_length,
        sa32=sda.sa32,
        sa64=sda.sa64,
        height=height,
        width=width,
        device=device,
        dtype=torch.float16,
    )


def reset_step(write_mode: bool):
    sda.attn_count = 0
    sda.cur_step = 0
    sda.write = write_mode


def load_reference_image(model_cfg: dict):
    reference_image_path = model_cfg.get("reference_image")

    if not reference_image_path:
        print("[INFO] No reference image configured. Running text-only StoryDiffusion.")
        return None

    reference_image_path = Path(reference_image_path)

    if not reference_image_path.exists():
        raise FileNotFoundError(f"Reference image not found: {reference_image_path}")

    print(f"[INFO] Using reference image: {reference_image_path}")
    return Image.open(reference_image_path).convert("RGB")


def load_ip_adapter_if_needed(pipe, model_cfg: dict, reference_image):
    if reference_image is None:
        return False

    ip_adapter_scale = float(model_cfg.get("ip_adapter_scale", 0.20))

    ip_adapter_root = model_cfg.get("ip_adapter_root", "data/models/ip_adapter")
    ip_adapter_subfolder = model_cfg.get("ip_adapter_subfolder", "sdxl_models")
    ip_adapter_weight = model_cfg.get("ip_adapter_weight", "ip-adapter_sdxl_vit-h.bin")

    print("[INFO] Loading IP-Adapter...")
    print(f"[INFO] IP-Adapter root: {ip_adapter_root}")
    print(f"[INFO] IP-Adapter subfolder: {ip_adapter_subfolder}")
    print(f"[INFO] IP-Adapter weight: {ip_adapter_weight}")

    pipe.load_ip_adapter(
        ip_adapter_root,
        subfolder=ip_adapter_subfolder,
        weight_name=ip_adapter_weight,
    )

    pipe.set_ip_adapter_scale(ip_adapter_scale)

    print(f"[INFO] IP-Adapter loaded. scale={ip_adapter_scale}")
    return True


def generate_storydiffusion(cfg):
    model_cfg = cfg.model

    base_model = model_cfg.get("base_model", "stabilityai/stable-diffusion-xl-base-1.0")
    width = int(model_cfg.get("width", 768))
    height = int(model_cfg.get("height", 768))
    steps = int(model_cfg.get("steps", 30))
    guidance_scale = float(model_cfg.get("guidance_scale", 7.5))
    seed = int(model_cfg.get("seed", 1234))
    device = model_cfg.get("device", "cuda:0")

    num_candidates = int(model_cfg.get("num_candidates", 1))
    method = model_cfg.get("method", "storydiffusion_full")

    if method == "storydiffusion_baseline":
        num_candidates = 1

    setup_seed(seed)

    id_prompts, frame_prompts = build_prompts(cfg)
    id_length = len(id_prompts)

    reference_image = load_reference_image(model_cfg)

    print("[INFO] ID prompts:")
    for i, p in enumerate(id_prompts):
        print(f"{i:02d} [ID] {p}")

    print("[INFO] Story frame prompts:")
    for i, p in enumerate(frame_prompts):
        print(f"{i:02d} [FRAME] {p}")

    pipe = StableDiffusionXLPipeline.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        use_safetensors=True,
        variant="fp16",
    ).to(device)

    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("[INFO] xFormers enabled.")
    except Exception as e:
        print(f"[WARN] xFormers disabled: {e}")

    init_storydiff_globals(
        id_length=id_length,
        height=height,
        width=width,
        device=device,
    )

    set_attention_processor(
        pipe.unet,
        id_length=id_length,
        is_ipadapter=False,
    )

    print(f"[INFO] StoryDiffusion paired self-attention enabled. id_length={id_length}")

    use_ip_adapter = load_ip_adapter_if_needed(
        pipe=pipe,
        model_cfg=model_cfg,
        reference_image=reference_image,
    )

    reset_step(write_mode=True)

    id_generator = torch.Generator(device=device).manual_seed(seed)

    print("[INFO] Running WRITE pass for identity prompts...")

    write_kwargs = {}

    if use_ip_adapter:
        write_kwargs["ip_adapter_image"] = [reference_image] * len(id_prompts)

    id_images = pipe(
        prompt=id_prompts,
        negative_prompt=[cfg.negative_prompt] * len(id_prompts),
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=id_generator,
        **write_kwargs,
    ).images

    print("[INFO] Initializing CLIP identity memory...")

    encoder = AppearanceEncoder(device=device)

    memory = StoryIdentityMemory(
        encoder=encoder,
        momentum=0.85,
        profile=cfg.character_profile,
    )

    memory.initialize_from_images(id_images)

    reranker = StoryDiffusionReranker(
        encoder=encoder,
        method=method,
    )

    story_images = []
    selected_frames = []

    print("[INFO] Running READ pass for story frames...")

    for idx, prompt in enumerate(frame_prompts):
        candidate_images = []
        candidate_infos = []

        for k in range(num_candidates):
            reset_step(write_mode=False)

            candidate_seed = seed + 1000 + idx * 100 + k
            generator = torch.Generator(device=device).manual_seed(candidate_seed)

            print(
                f"[INFO] Generating frame {idx:03d}, "
                f"candidate {k:02d}, seed={candidate_seed}"
            )

            read_kwargs = {}

            if use_ip_adapter:
                read_kwargs["ip_adapter_image"] = [reference_image]

            image = pipe(
                prompt=[prompt],
                negative_prompt=[cfg.negative_prompt],
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
                **read_kwargs,
            ).images[0]

            candidate_images.append(image)
            candidate_infos.append({
                "candidate_index": k,
                "seed": candidate_seed,
            })

        best, all_results = reranker.pick_best(
            images=candidate_images,
            memory=memory,
            prompt=prompt,
        )

        best_image, best_scores = best

        info_by_image_id = {
            id(img): info
            for img, info in zip(candidate_images, candidate_infos)
        }

        best_info = info_by_image_id[id(best_image)]
        best_seed = best_info["seed"]

        print(
            f"[INFO] Selected frame {idx:03d}: "
            f"seed={best_seed}, "
            f"final={best_scores['final']:.4f}, "
            f"identity={best_scores['identity']:.4f}, "
            f"prompt={best_scores['prompt']:.4f}, "
            f"attribute={best_scores.get('attribute', 0.0):.4f}, "
            f"passes_required={int(best_scores.get('passes_required', False))}"
        )

        story_images.append(best_image)

        selected_frames.append({
            "frame_index": idx,
            "selected_seed": best_seed,
            "selected_score": best_scores["final"],
            "scores": best_scores,
            "method": method,
            "use_reference_image": use_ip_adapter,
            "all_candidates": [
                {
                    "rank": rank,
                    "seed": info_by_image_id[id(img)]["seed"],
                    "candidate_index": info_by_image_id[id(img)]["candidate_index"],
                    "scores": scores,
                }
                for rank, (img, scores) in enumerate(all_results)
            ],
        })

        memory.update(best_image)

    all_prompts = id_prompts + frame_prompts

    return story_images, all_prompts, id_length, selected_frames