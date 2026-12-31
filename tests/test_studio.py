"""Fast tests: no model download or GPU needed."""

from types import SimpleNamespace

import pytest
from PIL import Image

from studio import storage
from studio.config import SIZES, Settings
from studio.engine import Cancelled, ImageEngine


class FakePipe:
    def __init__(self):
        self.calls, self.events = [], []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        steps = int(kwargs["num_inference_steps"] * kwargs.get("strength", 1))
        for i in range(steps):
            kwargs["callback_on_step_end"](self, i, 0, {})
        return SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.events.append(name)


@pytest.fixture
def engine(tmp_path):
    engine = ImageEngine(lora_dir=tmp_path)
    engine._pipes = {"text": FakePipe(), "image": FakePipe()}
    return engine


@pytest.mark.parametrize("bad", [
    {"prompt": "  "}, {"style": "nope"}, {"width": 1001}, {"steps": 0},
    {"seed": -1}, {"strength": 0}, {"steps": 5, "strength": 0.1},
])
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        Settings(**{"prompt": "a cat", **bad})


def test_style_extends_both_prompts():
    s = Settings(prompt="a cat", negative_prompt="blurry", style="Anime")
    assert s.full_prompt.startswith("a cat, anime")
    assert s.full_negative_prompt.startswith("blurry, photograph")


def test_all_sizes_are_valid():
    for width, height in SIZES.values():
        Settings(prompt="a cat", width=width, height=height)


def test_settings_survive_saving(tmp_path):
    s = Settings(prompt="ஒரு பூனை, café", seed=42)
    path = storage.save_image(Image.new("RGB", (8, 8)), s, tmp_path)
    assert Settings(**storage.read_settings(path)) == s


def test_foreign_image_has_no_settings(tmp_path):
    path = tmp_path / "other.png"
    Image.new("RGB", (8, 8)).save(path)
    assert storage.read_settings(path) is None


def test_gallery_is_newest_first(tmp_path):
    paths = [str(storage.save_image(Image.new("RGB", (8, 8)), Settings(prompt="x"), tmp_path)) for _ in range(3)]
    assert storage.list_images(tmp_path) == paths[::-1]


def test_progress_reaches_the_end(engine):
    seen = []
    engine.generate(Settings(prompt="x", steps=10), on_step=lambda *a: seen.append(a))
    assert seen[-1] == (10, 10)


def test_image_to_image_resizes_input(engine):
    s = Settings(prompt="x", width=832, height=1216, strength=0.5)
    engine.generate(s, Image.new("RGBA", (300, 100)))
    call = engine._pipes["image"].calls[0]
    assert call["image"].size == (832, 1216) and call["image"].mode == "RGB"


def test_strength_without_image_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.generate(Settings(prompt="x", strength=0.5))


def test_cancel_stops_and_engine_still_works(engine):
    with pytest.raises(Cancelled):
        engine.generate(Settings(prompt="x"), on_step=lambda *a: engine.cancel())
    engine.generate(Settings(prompt="x"))


def test_stop_during_final_decode_stops_the_next_image(engine):
    s = Settings(prompt="x", steps=5)
    engine.generate(s)
    engine.cancel()  # arrives after the last step, before the next image
    with pytest.raises(Cancelled):
        engine.generate(s)


def test_unknown_lora_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.generate(Settings(prompt="x", lora="../secret.safetensors"))
