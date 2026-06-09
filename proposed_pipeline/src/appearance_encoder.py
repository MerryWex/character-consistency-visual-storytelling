import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class AppearanceEncoder:
    def __init__(self, model_name="openai/clip-vit-base-patch32", device="cuda"):
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(device)
        self.model.eval()

    def _normalize(self, emb: torch.Tensor) -> torch.Tensor:
        emb = emb.detach().float().cpu().flatten()
        return emb / emb.norm(p=2)

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        vision_outputs = self.model.vision_model(pixel_values=pixel_values)
        pooled = vision_outputs.pooler_output
        image_emb = self.model.visual_projection(pooled)

        return self._normalize(image_emb[0])

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )

        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        text_outputs = self.model.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        pooled = text_outputs.pooler_output
        text_emb = self.model.text_projection(pooled)

        return self._normalize(text_emb[0])

    def encode(self, image: Image.Image) -> torch.Tensor:
        return self.encode_image(image)