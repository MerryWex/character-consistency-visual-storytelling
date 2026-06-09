import torch
from PIL import Image

from src.appearance_encoder import AppearanceEncoder
from src.attribute_checker import AttributeChecker


class Reranker:
    def __init__(self, encoder: AppearanceEncoder):
        self.encoder = encoder
        self.attribute_checker = AttributeChecker()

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
    
    def score_image(self, img, memory, prompt: str, previous_image=None):
        identity_score = self.identity_similarity(img, memory)
        prompt_score = self.prompt_similarity(img, prompt)

        attribute_scores = self.attribute_checker.score(img, memory.profile)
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

        return {
            "identity": identity_score,
            "prompt": prompt_score,
            "temporal": 0.0,
            "attribute": attribute_score,
            **attribute_scores,
            "final": final_score,
            "passes_required": passes_required,
        }

    def pick_prompt_only(self, images, memory, prompt: str, previous_image=None):
        all_results = []

        for img in images:
            scores = self.score_image(img, memory, prompt, previous_image)
            scores["selection_score"] = scores["prompt"]
            all_results.append((img, scores))

        all_results.sort(key=lambda x: x[1]["prompt"], reverse=True)
        return all_results[0], all_results

    def pick_best(self, images, memory, prompt: str, previous_image=None):
        all_results = []
        valid_results = []

        required_attrs = memory.profile.get("required_attributes", [])
        min_required_score = float(memory.profile.get("min_required_attribute_score", 0.25))
        min_identity_score = float(memory.profile.get("min_identity_score", 0.0))

        for img in images:
            identity_score = self.identity_similarity(img, memory)
            prompt_score = self.prompt_similarity(img, prompt)

            attribute_scores = self.attribute_checker.score(img, memory.profile)
            attribute_score = attribute_scores["attribute_final"]

            scores = {
                "identity": identity_score,
                "prompt": prompt_score,
                "temporal": 0.0,
                "attribute": attribute_score,
                **attribute_scores,
            }

            passes_required = True

            if identity_score < min_identity_score:
                passes_required = False

            for attr in required_attrs:
                if scores.get(attr, 0.0) < min_required_score:
                    passes_required = False
                    break
            
            final_score = (
                0.50 * identity_score +
                0.10 * prompt_score +
                0.40 * attribute_score
            )

            scores["final"] = final_score
            scores["passes_required"] = passes_required

            all_results.append((img, scores))

            if passes_required:
                valid_results.append((img, scores))

        if len(valid_results) > 0:
            results = valid_results
            print(f"[INFO] Valid candidates after identity-memory filter: {len(valid_results)}/{len(all_results)}")
        else:
            results = all_results
            print("[WARN] No candidate passed identity-memory filter. Using fallback ranking.")

        results.sort(key=lambda x: x[1]["final"], reverse=True)
        all_results.sort(key=lambda x: x[1]["final"], reverse=True)

        return results[0], all_results