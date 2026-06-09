import json
from pathlib import Path

import torch
from PIL import Image

from src.appearance_encoder import AppearanceEncoder


IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".webp"]


class CharacterMemory:
    def __init__(
        self,
        character_id,
        appearance_embedding,
        reference_paths,
        profile,
        identity_prompt,
        momentum=0.85,
    ):
        self.character_id = character_id
        self.appearance_embedding = appearance_embedding
        self.reference_paths = reference_paths
        self.profile = profile
        self.identity_prompt = identity_prompt
        self.momentum = momentum

    def update(self, selected_image: Image.Image, encoder: AppearanceEncoder):
        new_emb = encoder.encode_image(selected_image)

        updated = (
            self.momentum * self.appearance_embedding
            + (1.0 - self.momentum) * new_emb
        )

        self.appearance_embedding = updated / updated.norm(p=2)


def average_embeddings(embeddings):
    x = torch.stack(embeddings, dim=0).mean(dim=0)
    return x / x.norm(p=2)


def build_identity_prompt(profile: dict) -> str:
    parts = [
        profile.get("trigger_token", ""),
        profile.get("identity_prompt", ""),
        profile.get("outfit_prompt", ""),
        profile.get("style_prompt", ""),
    ]

    return ", ".join([p for p in parts if p])


def build_character_memory(
    character_dir: str | Path,
    encoder: AppearanceEncoder,
) -> CharacterMemory:
    character_dir = Path(character_dir)

    profile_path = character_dir / "profile.json"
    if not profile_path.exists():
        raise FileNotFoundError(f"Missing profile.json: {profile_path}")

    with open(profile_path, "r", encoding="utf-8") as f:
        profile = json.load(f)

    image_paths = [
        p for p in sorted(character_dir.iterdir())
        if p.suffix.lower() in IMAGE_EXTS
    ]

    if len(image_paths) == 0:
        raise ValueError(f"No reference images found in {character_dir}")

    embeddings = []

    for path in image_paths:
        image = Image.open(path).convert("RGB")
        emb = encoder.encode_image(image)
        embeddings.append(emb)

    appearance_embedding = average_embeddings(embeddings)
    identity_prompt = build_identity_prompt(profile)

    return CharacterMemory(
        character_id=character_dir.name,
        appearance_embedding=appearance_embedding,
        reference_paths=image_paths,
        profile=profile,
        identity_prompt=identity_prompt,
    )