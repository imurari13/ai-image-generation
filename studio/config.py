"""Paths, model names and generation settings."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
LORA_DIR = ROOT / "loras"

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
# SDXL's original VAE overflows in half precision; this one is patched for it.
VAE_ID = "madebyollin/sdxl-vae-fp16-fix"

# Resolutions SDXL was trained on (about one megapixel each).
SIZES = {
    "Square 1024 x 1024": (1024, 1024),
    "Landscape 1216 x 832": (1216, 832),
    "Portrait 832 x 1216": (832, 1216),
    "Wide 1344 x 768": (1344, 768),
    "Tall 768 x 1344": (768, 1344),
}

# name -> (text added to the prompt, text added to the negative prompt)
STYLES = {
    "None": ("", ""),
    "Photo": ("professional photograph, natural light, sharp focus", "drawing, cartoon, render"),
    "Cinematic": ("cinematic still, dramatic lighting, shallow depth of field", "cartoon, flat lighting"),
    "Digital art": ("detailed digital painting, concept art", "photograph, blurry"),
    "Anime": ("anime illustration, clean line art, vibrant colors", "photograph, 3d render"),
    "3D render": ("3d render, soft studio lighting, physically based materials", "sketch, flat"),
    "Watercolor": ("watercolor painting, soft washes, paper texture", "photograph, 3d render"),
}

MAX_SEED = 2**32 - 1


@dataclass(frozen=True)
class Settings:
    """Everything needed to reproduce one image."""

    prompt: str
    negative_prompt: str = ""
    style: str = "None"
    width: int = 1024
    height: int = 1024
    steps: int = 25
    guidance: float = 6.0
    seed: int = 0
    strength: float | None = None  # only set for image-to-image
    lora: str | None = None
    lora_weight: float = 0.8

    def __post_init__(self):
        if not self.prompt.strip():
            raise ValueError("Please enter a prompt.")
        if self.style not in STYLES:
            raise ValueError(f"Unknown style: {self.style}")
        if self.width % 8 or self.height % 8:
            raise ValueError("Width and height must be multiples of 8.")
        if not 1 <= self.steps <= 100:
            raise ValueError("Steps must be between 1 and 100.")
        if not 0 <= self.seed <= MAX_SEED:
            raise ValueError(f"Seed must be between 0 and {MAX_SEED}.")
        if self.strength is not None:
            if not 0 < self.strength <= 1:
                raise ValueError("Strength must be above 0 and at most 1.")
            if int(self.steps * self.strength) < 1:
                raise ValueError("Raise the steps or the strength: this would run no steps.")

    @property
    def full_prompt(self) -> str:
        return _join(self.prompt, STYLES[self.style][0])

    @property
    def full_negative_prompt(self) -> str:
        return _join(self.negative_prompt, STYLES[self.style][1])


def _join(*parts: str) -> str:
    return ", ".join(p.strip() for p in parts if p.strip())
