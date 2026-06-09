import torch
from PIL import Image

from src.methods.attribute_checker import AttributeChecker


class StoryDiffusionReranker:
    def __init__(self, encoder, method: str = "storydiffusion_full"):
        self.encoder = encoder
        self.method = method
        self.attribute_checker = AttributeChecker()

        valid_methods = [
            "storydiffusion_baseline",
            "storydiffusion_best_of_k",
            "storydiffusion_identity_memory",
            "storydiffusion_full",
        ]

        if method not in valid_methods:
            raise ValueError(f"Unknown StoryDiffusion method: {method}")

    def cosine_similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        a = a.flatten()
        b = b.flatten()

        if a.shape != b.shape:
            raise ValueError(f"Embedding dimensions do not match: {a.shape} vs {b.shape}")

        a = a / a.norm(p=2)
        b = b / b.norm(p=2)

        return float((a * b).sum())

    def identity_similarity(self, image: Image.Image, memory) -> float:
        image_emb = self.encoder.encode_image(image)
        return self.cosine_similarity(image_emb, memory.appearance_embedding)

    def prompt_similarity(self, image: Image.Image, prompt: str) -> float:
        image_emb = self.encoder.encode_image(image)
        text_emb = self.encoder.encode_text(prompt)
        return self.cosine_similarity(image_emb, text_emb)

    def score_image(self, image: Image.Image, memory, prompt: str) -> dict:
        identity_score = self.identity_similarity(image, memory)
        prompt_score = self.prompt_similarity(image, prompt)

        attribute_scores = self.attribute_checker.score(image, memory.profile)
        attribute_score = attribute_scores["attribute_final"]

        required_attrs = memory.profile.get("required_attributes", [])
        min_required_score = float(memory.profile.get("min_required_attribute_score", 0.25))
        min_identity_score = float(memory.profile.get("min_identity_score", 0.0))

        passes_required = True

        if identity_score < min_identity_score:
            passes_required = False

        for attr in required_attrs:
            if attribute_scores.get(attr, 0.0) < min_required_score:
                passes_required = False
                break

        final_score = (
            0.50 * identity_score +
            0.10 * prompt_score +
            0.40 * attribute_score
        )

        if self.method == "storydiffusion_baseline":
            selection_score = 0.0

        elif self.method == "storydiffusion_best_of_k":
            selection_score = prompt_score

        elif self.method == "storydiffusion_identity_memory":
            selection_score = (
                0.70 * identity_score +
                0.30 * prompt_score
            )

        elif self.method == "storydiffusion_full":
            selection_score = final_score

        else:
            raise ValueError(f"Unknown StoryDiffusion method: {self.method}")

        return {
            "identity": identity_score,
            "prompt": prompt_score,
            "temporal": 0.0,
            "attribute": attribute_score,
            **attribute_scores,
            "selection_score": selection_score,
            "final": final_score,
            "passes_required": passes_required,
        }

    def pick_best(self, images: list[Image.Image], memory, prompt: str):
        all_results = []
        valid_results = []

        for img in images:
            scores = self.score_image(img, memory, prompt)
            all_results.append((img, scores))

            if scores.get("passes_required", False):
                valid_results.append((img, scores))

        if self.method == "storydiffusion_baseline":
            return all_results[0], all_results

        if self.method in ["storydiffusion_identity_memory", "storydiffusion_full"]:
            results = valid_results if len(valid_results) > 0 else all_results
        else:
            results = all_results

        results.sort(key=lambda x: x[1]["selection_score"], reverse=True)
        all_results.sort(key=lambda x: x[1]["selection_score"], reverse=True)

        return results[0], all_results