"""Generate real images on the GPU, then report speed and memory use.

Run from the project folder: python -m scripts.gpu_check
"""

import time

from studio import storage  # isort: skip  (sets environment defaults first)

import torch

from studio.config import Settings
from studio.engine import Cancelled, ImageEngine


def main() -> None:
    engine = ImageEngine()
    start = time.perf_counter()
    engine._pipeline("text")
    print(f"load: {time.perf_counter() - start:.1f}s", flush=True)

    def timed(name, settings, image=None):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = engine.generate(settings, image)
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**30
        path = storage.save_image(result, settings)
        print(f"{name}: {seconds:.1f}s, peak {peak:.1f} GB, {path}", flush=True)
        return result

    base = Settings(
        prompt="a lighthouse on a rocky cliff at sunset, waves below", style="Photo", seed=7, steps=20
    )
    first = timed("text to image", base)
    timed(
        "image to image",
        Settings(prompt="a lighthouse on a cliff", style="Watercolor", seed=7, steps=16, strength=0.6),
        first,
    )
    try:
        engine.generate(base, on_step=lambda *_: engine.cancel())
        raise SystemExit("cancel: FAILED")
    except Cancelled:
        print("cancel: ok")


if __name__ == "__main__":
    main()
