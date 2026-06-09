import numpy as np
from PIL import Image


class AttributeChecker:
    def color_presence_score(
        self,
        image: Image.Image,
        target_rgb,
        tolerance: int = 70,
    ) -> float:
        img = image.convert("RGB").resize((256, 256))
        arr = np.array(img).astype(np.int16)

        # evaluate the center of the image, that's where the character usually is
        arr = arr[35:235, 55:205, :]

        target = np.array(target_rgb).astype(np.int16)
        dist = np.linalg.norm(arr - target, axis=2)

        return float((dist < tolerance).mean())

    def score(self, image: Image.Image, profile: dict) -> dict:
        color_specs = profile.get("attribute_colors", [])

        if not color_specs:
            return {"attribute_final": 0.0}

        total_weight = sum(float(c.get("weight", 1.0)) for c in color_specs)
        if total_weight <= 0:
            total_weight = 1.0

        scores = {}
        weighted_final = 0.0

        for spec in color_specs:
            name = spec["name"]
            rgb = spec["rgb"]
            tolerance = int(spec.get("tolerance", 70))
            boost = float(spec.get("boost", 12))
            weight = float(spec.get("weight", 1.0)) / total_weight

            raw_presence = self.color_presence_score(
                image=image,
                target_rgb=rgb,
                tolerance=tolerance,
            )

            attribute_score = min(raw_presence * boost, 1.0)

            scores[name] = attribute_score
            weighted_final += weight * attribute_score

        minimum_score = min(scores.values()) if scores else 0.0

        scores["attribute_final"] = 0.75 * weighted_final + 0.25 * minimum_score
        return scores