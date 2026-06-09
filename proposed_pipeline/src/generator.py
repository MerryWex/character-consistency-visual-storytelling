import torch
from PIL import Image
from diffusers import (
    StableDiffusionXLPipeline,
    StableDiffusionXLControlNetPipeline,
    ControlNetModel,
)
class ImageGenerator:
    def __init__(
        self,
        model_name="stabilityai/stable-diffusion-xl-base-1.0",
        controlnet_name="thibaud/controlnet-openpose-sdxl-1.0",
        device="cuda",
        torch_dtype=torch.float16,
    ):
        self.device = device
        self.loaded_adapters = set()

        self.base_pipe = StableDiffusionXLPipeline.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            variant="fp16",
        ).to(device)

        try:
            self.base_pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

        controlnet = ControlNetModel.from_pretrained(
            controlnet_name,
            torch_dtype=torch_dtype,
        )

        self.pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            model_name,
            controlnet=controlnet,
            torch_dtype=torch_dtype,
            variant="fp16",
        ).to(device)

        try:
            self.pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

        self.pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl.bin",
        )

    def load_character_lora(self, character_id: str, lora_path: str | None):
        if not lora_path:
            return

        if character_id in self.loaded_adapters:
            return

        print(f"[INFO] Loading LoRA for {character_id}: {lora_path}")

        self.pipe.load_lora_weights(
            lora_path,
            adapter_name=character_id,
        )

        self.loaded_adapters.add(character_id)

    def set_character_lora(self, character_id: str, scale: float = 0.75):
        if character_id not in self.loaded_adapters:
            return

        self.pipe.set_adapters(
            [character_id],
            adapter_weights=[scale],
        )

    def generate_text_only_candidates(
        self,
        prompt: str,
        negative_prompt: str,
        num_candidates: int = 1,
        seed: int = 1234,
        guidance_scale: float = 8.0,
        num_inference_steps: int = 35,
        width: int = 768,
        height: int = 768,
        batch_size: int = 2,
    ):
        images = []
        remaining = num_candidates
        offset = 0

        while remaining > 0:
            current_batch = min(batch_size, remaining)

            generators = [
                torch.Generator(device=self.device).manual_seed(seed + offset + i)
                for i in range(current_batch)
            ]

            result = self.base_pipe(
                prompt=[prompt] * current_batch,
                negative_prompt=[negative_prompt] * current_batch,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                width=width,
                height=height,
                generator=generators,
            )

            images.extend(result.images)

            offset += current_batch
            remaining -= current_batch

        return images

    def disable_lora(self):
        if not self.loaded_adapters:
            return

        try:
            self.pipe.set_adapters(
                list(self.loaded_adapters),
                adapter_weights=[0.0] * len(self.loaded_adapters),
            )
        except Exception:
            try:
                self.pipe.disable_lora()
            except Exception:
                pass
            
    def generate_candidates(
        self,
        prompt: str,
        negative_prompt: str,
        reference_image: Image.Image,
        control_image: Image.Image,
        num_candidates: int = 10,
        seed: int = 1234,
        ip_adapter_scale: float = 0.20,
        controlnet_conditioning_scale: float = 0.25,
        guidance_scale: float = 8.0,
        num_inference_steps: int = 35,
        width: int = 768,
        height: int = 768,
        batch_size: int = 2,
    ):
        reference_image = reference_image.convert("RGB").resize((width, height))
        control_image = control_image.convert("RGB").resize((width, height))

        self.pipe.set_ip_adapter_scale(ip_adapter_scale)

        images = []
        remaining = num_candidates
        offset = 0

        while remaining > 0:
            current_batch = min(batch_size, remaining)

            generators = [
                torch.Generator(device=self.device).manual_seed(seed + offset + i)
                for i in range(current_batch)
            ]

            result = self.pipe(
                prompt=[prompt] * current_batch,
                negative_prompt=[negative_prompt] * current_batch,
                image=[control_image] * current_batch,
                ip_adapter_image=reference_image,
                controlnet_conditioning_scale=controlnet_conditioning_scale,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                width=width,
                height=height,
                generator=generators,
            )

            images.extend(result.images)

            offset += current_batch
            remaining -= current_batch

        return images