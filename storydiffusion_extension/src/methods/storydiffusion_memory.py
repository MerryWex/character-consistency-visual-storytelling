import torch
from PIL import Image


class StoryIdentityMemory:
    def __init__(self, encoder, momentum: float = 0.7, profile: dict | None = None):
        self.encoder = encoder
        self.momentum = momentum
        self.profile = profile or {}

        self.appearance_embedding = None

    def initialize_from_images(self, images: list[Image.Image]):
        embeddings = []

        for img in images:
            emb = self.encoder.encode_image(img)
            emb = emb.flatten()
            emb = emb / emb.norm(p=2)
            embeddings.append(emb)

        if len(embeddings) == 0:
            raise ValueError("Cannot initialize StoryIdentityMemory from an empty image list.")

        self.appearance_embedding = torch.stack(embeddings, dim=0).mean(dim=0)
        self.appearance_embedding = (
            self.appearance_embedding / self.appearance_embedding.norm(p=2)
        )

    def update(self, image: Image.Image):
        new_emb = self.encoder.encode_image(image)
        new_emb = new_emb.flatten()
        new_emb = new_emb / new_emb.norm(p=2)

        if self.appearance_embedding is None:
            self.appearance_embedding = new_emb
        else:
            self.appearance_embedding = (
                self.momentum * self.appearance_embedding +
                (1.0 - self.momentum) * new_emb
            )
            self.appearance_embedding = (
                self.appearance_embedding / self.appearance_embedding.norm(p=2)
            )