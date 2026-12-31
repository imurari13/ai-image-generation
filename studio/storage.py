"""Save images with their settings embedded, and read them back."""

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .config import OUTPUT_DIR, Settings

METADATA_KEY = "ai_image_studio"


def save_image(image: Image.Image, settings: Settings, folder: Path = OUTPUT_DIR) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    info = PngInfo()
    info.add_itxt(METADATA_KEY, json.dumps(asdict(settings), ensure_ascii=False))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = folder / f"{stamp}-{settings.seed}.png"
    image.save(path, pnginfo=info)
    return path


def read_settings(path: Path) -> dict | None:
    """Return the settings stored in an image, or None if it has none."""
    try:
        with Image.open(path) as image:
            image.load()
            return json.loads(image.info[METADATA_KEY])
    except (OSError, KeyError, ValueError):
        return None


def list_images(folder: Path = OUTPUT_DIR, limit: int = 60) -> list[str]:
    """Newest first. File names start with a timestamp, so they sort by age."""
    return [str(p) for p in sorted(folder.glob("*.png"), reverse=True)[:limit]]
