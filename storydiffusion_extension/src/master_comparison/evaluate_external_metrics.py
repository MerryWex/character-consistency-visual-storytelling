from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, AutoImageProcessor, AutoModel
import yaml

PIPELINE_ROOT = Path("./")
STORYDIFF_ROOT = Path("./storydiffusion_clean/StoryDiffusion")

CHARACTER_ALIASES = {
    "fox": "fox_tomi",
    "robo": "robot_riki",
    "robot": "robot_riki",
}

IN_CSV = Path("results_master_comparison/tables/master_all_frame_metrics_raw.csv")
OUT_CSV = Path("results_master_comparison/tables/master_external_metrics.csv")


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

REFERENCE_ROOTS = [
    Path("data/characters"),
    Path("data/storydiffusion_references"),
    Path("data/references"),
]

def resolve_image_path(path_value: str):
    if pd.isna(path_value):
        return None

    p = Path(str(path_value))

    if p.is_absolute() and p.exists():
        return p

    candidates = [
        STORYDIFF_ROOT / p,
        PIPELINE_ROOT / p,
    ]

    for c in candidates:
        if c.exists():
            return c

    return p

def find_reference_image(character: str):
    character = CHARACTER_ALIASES.get(character, character)
    candidates = [
        STORYDIFF_ROOT / f"data/storydiffusion_references/{character}/canonical.png",
        PIPELINE_ROOT / f"data/characters/{character}/canonical.png",
        PIPELINE_ROOT / f"data/references/{character}/canonical.png",
        PIPELINE_ROOT / f"data/character_profiles/{character}/canonical.png",
    ]

    for c in candidates:
        if c.exists():
            return c

    for root in REFERENCE_ROOTS:
        if root.exists():
            hits = list(root.glob(f"**/{character}/canonical.png"))
            if hits:
                return hits[0]

    return None


def build_prompt(row):
    character = str(row.get("character", ""))
    return f"{character} cartoon character story frame"


class ExternalEvaluator:
    def __init__(self):
        print("[INFO] Loading CLIP...")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
        self.clip_model.eval()

        print("[INFO] Loading DINO...")
        self.dino_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        self.dino_model = AutoModel.from_pretrained("facebook/dinov2-base").to(DEVICE)
        self.dino_model.eval()

    @torch.no_grad()
    def clip_image_emb(self, image):
        inputs = self.clip_processor(images=image, return_tensors="pt").to(DEVICE)
        outputs = self.clip_model.get_image_features(**inputs)
        outputs = outputs / outputs.norm(dim=-1, keepdim=True)
        return outputs[0].detach().cpu()

    @torch.no_grad()
    def clip_text_emb(self, text):
        inputs = self.clip_processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(DEVICE)
        outputs = self.clip_model.get_text_features(**inputs)
        outputs = outputs / outputs.norm(dim=-1, keepdim=True)
        return outputs[0].detach().cpu()

    @torch.no_grad()
    def dino_image_emb(self, image):
        inputs = self.dino_processor(images=image, return_tensors="pt").to(DEVICE)
        outputs = self.dino_model(**inputs)
        emb = outputs.last_hidden_state[:, 0, :]
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb[0].detach().cpu()

    @staticmethod
    def cosine(a, b):
        return float((a.flatten() * b.flatten()).sum())


def main():
    df = pd.read_csv(IN_CSV)
    evaluator = ExternalEvaluator()

    ref_cache = {}
    image_cache_clip = {}
    image_cache_dino = {}
    text_cache = {}

    rows = []

    for idx, row in df.iterrows():
        image_path = resolve_image_path(row["image_path"])

        if image_path is None or not image_path.exists():
            print(f"[WARN] Missing image: {row['image_path']}")
            continue

        if not image_path.exists():
            print(f"[WARN] Missing image: {image_path}")
            continue

        character = str(row["character"])
        ref_path = find_reference_image(character)

        if ref_path is None:
            print(f"[WARN] Missing reference for character={character}")
            continue

        img = Image.open(image_path).convert("RGB")
        ref = Image.open(ref_path).convert("RGB")

        if str(image_path) not in image_cache_clip:
            image_cache_clip[str(image_path)] = evaluator.clip_image_emb(img)
            image_cache_dino[str(image_path)] = evaluator.dino_image_emb(img)

        if str(ref_path) not in ref_cache:
            ref_cache[str(ref_path)] = {
                "clip": evaluator.clip_image_emb(ref),
                "dino": evaluator.dino_image_emb(ref),
            }

        prompt = build_prompt(row)
        if prompt not in text_cache:
            text_cache[prompt] = evaluator.clip_text_emb(prompt)

        clip_identity = evaluator.cosine(
            image_cache_clip[str(image_path)],
            ref_cache[str(ref_path)]["clip"],
        )

        dino_identity = evaluator.cosine(
            image_cache_dino[str(image_path)],
            ref_cache[str(ref_path)]["dino"],
        )

        clip_text = evaluator.cosine(
            image_cache_clip[str(image_path)],
            text_cache[prompt],
        )

        new_row = row.to_dict()
        new_row.update({
            "reference_path": str(ref_path),
            "external_clip_identity": clip_identity,
            "external_dino_identity": dino_identity,
            "external_clip_text": clip_text,
            "external_mean_score": (clip_identity + dino_identity + clip_text) / 3.0,
        })

        rows.append(new_row)

        if (idx + 1) % 50 == 0:
            print(f"[INFO] Processed {idx + 1}/{len(df)}")

    out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    summary = (
        out.groupby(["family", "method"])
        .agg(
            frames=("frame_id", "count"),
            clip_identity=("external_clip_identity", "mean"),
            dino_identity=("external_dino_identity", "mean"),
            clip_text=("external_clip_text", "mean"),
            external_mean=("external_mean_score", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(
        OUT_CSV.parent / "master_external_summary_by_method.csv",
        index=False,
    )

    print("[OK] Saved:", OUT_CSV)
    print("[OK] Saved summary:", OUT_CSV.parent / "master_external_summary_by_method.csv")
    print(summary)


if __name__ == "__main__":
    main()