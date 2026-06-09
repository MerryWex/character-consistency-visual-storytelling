from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class StoryConfig:
    raw: dict

    @property
    def output_dir(self) -> Path:
        return Path(self.raw.get("output_dir", "outputs/storydiffusion_cli"))

    @property
    def project_name(self) -> str:
        return self.raw.get("project_name", "storydiffusion_run")

    @property
    def model(self) -> dict:
        return self.raw["model"]

    @property
    def story(self) -> dict:
        return self.raw["story"]

    @property
    def id_prompts(self) -> list[str]:
        return self.story.get("id_prompts", [])

    @property
    def frames(self) -> list[str]:
        return self.story["frames"]

    @property
    def negative_prompt(self) -> str:
        return self.story.get("negative_prompt", "")

    @property
    def style(self) -> str:
        return self.story.get("style", "")

    @property
    def character_prompt(self) -> str:
        name = self.story.get("character_name", "")
        desc = self.story.get("character_description", "")
        return ", ".join([x for x in [name, desc] if x])

    @property
    def character_profile(self) -> dict:
        return self.story.get("character_profile", {})

def load_config(path: str) -> StoryConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if "model" not in raw:
        raise ValueError("Missing 'model' section in config.")
    if "story" not in raw:
        raise ValueError("Missing 'story' section in config.")
    if "frames" not in raw["story"]:
        raise ValueError("Missing story.frames in config.")

    return StoryConfig(raw)
