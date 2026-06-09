import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusionXLPipeline, DDIMScheduler

from src.core.storydiff_attention import set_attention_processor
import src.core.storydiff_attention as sda


def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_prompts(cfg):
    character = cfg.character_prompt
    style = cfg.style

    id_prompts = [
        ", ".join([x for x in [character, p, style] if x])
        for p in cfg.id_prompts
    ]

    frame_prompts = [
        ", ".join([x for x in [character, frame, style] if x])
        for frame in cfg.frames
    ]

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


def load_reference_image(model_cfg):
    reference_image_path = model_cfg.get("reference_image")
    if not reference_image_path:
        raise ValueError("Pentru benchmark original cu imagine de referință trebuie setat model.reference_image.")

    reference_image_path = Path(reference_image_path)
    if not reference_image_path.exists():
        raise FileNotFoundError(f"Reference image not found: {reference_image_path}")

    print(f"[INFO] Using reference image: {reference_image_path}")
    return Image.open(reference_image_path).convert("RGB")


def load_ip_adapter(pipe, model_cfg):
    ip_adapter_scale = float(model_cfg.get("ip_adapter_scale", 0.20))
    ip_adapter_root = model_cfg.get("ip_adapter_root", "data/models/ip_adapter")
    ip_adapter_subfolder = model_cfg.get("ip_adapter_subfolder", "sdxl_models")
    ip_adapter_weight = model_cfg.get("ip_adapter_weight", "ip-adapter_sdxl_vit-h.bin")

    print("[INFO] Loading IP-Adapter for ORIGINAL StoryDiffusion...")
    pipe.load_ip_adapter(
        ip_adapter_root,
        subfolder=ip_adapter_subfolder,
        weight_name=ip_adapter_weight,
    )
    pipe.set_ip_adapter_scale(ip_adapter_scale)
    print(f"[INFO] IP-Adapter loaded. scale={ip_adapter_scale}")


def generate_storydiffusion_original(cfg):
    model_cfg = cfg.model

    base_model = model_cfg.get("base_model", "stabilityai/stable-diffusion-xl-base-1.0")
    width = int(model_cfg.get("width", 768))
    height = int(model_cfg.get("height", 768))
    steps = int(model_cfg.get("steps", 30))
    guidance_scale = float(model_cfg.get("guidance_scale", 7.5))
    seed = int(model_cfg.get("seed", 1234))
    device = model_cfg.get("device", "cuda:0")

    setup_seed(seed)

    id_prompts, frame_prompts = build_prompts(cfg)
    id_length = len(id_prompts)
    reference_image = load_reference_image(model_cfg)

    print("[INFO] ORIGINAL StoryDiffusion run: no reranking, no identity memory, no attributes.")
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

    load_ip_adapter(pipe, model_cfg)

    # WRITE PASS: StoryDiffusion original identity/self-attention bank
    reset_step(write_mode=True)
    id_generator = torch.Generator(device=device).manual_seed(seed)

    print("[INFO] WRITE pass...")
    id_images = pipe(
        prompt=id_prompts,
        negative_prompt=[cfg.negative_prompt] * len(id_prompts),
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=id_generator,
        ip_adapter_image=[reference_image] * len(id_prompts),
    ).images

    # READ PASS: one generated image per story frame, no Best-of-K
    story_images = []
    selected_frames = []

    print("[INFO] READ pass...")

    for idx, prompt in enumerate(frame_prompts):
        reset_step(write_mode=False)

        frame_seed = seed + 1000 + idx
        generator = torch.Generator(device=device).manual_seed(frame_seed)

        print(f"[INFO] Generating ORIGINAL frame {idx:03d}, seed={frame_seed}")

        image = pipe(
            prompt=[prompt],
            negative_prompt=[cfg.negative_prompt],
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
            ip_adapter_image=[reference_image],
        ).images[0]

        story_images.append(image)

        selected_frames.append({
            "frame_index": idx,
            "selected_seed": frame_seed,
            "selected_score": 0.0,
            "scores": {
                "final": 0.0,
                "identity": 0.0,
                "prompt": 0.0,
                "attribute": 0.0,
                "selection_score": 0.0,
                "passes_required": False,
            },
            "method": "storydiffusion_original_ipadapter",
            "use_reference_image": True,
            "all_candidates": [
                {
                    "rank": 0,
                    "seed": frame_seed,
                    "candidate_index": 0,
                    "scores": {
                        "final": 0.0,
                        "identity": 0.0,
                        "prompt": 0.0,
                        "attribute": 0.0,
                        "selection_score": 0.0,
                        "passes_required": False,
                    },
                }
            ],
        })

    all_prompts = id_prompts + frame_prompts
    return story_images, all_prompts, id_length, selected_frames
