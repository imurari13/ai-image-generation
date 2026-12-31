"""Loads SDXL and generates images on a consumer GPU."""

import threading
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import (
    AutoencoderKL,
    DPMSolverMultistepScheduler,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from peft.tuners.tuners_utils import BaseTunerLayer
from PIL import Image, ImageOps

from .config import LORA_DIR, MODEL_ID, VAE_ID, Settings

Progress = Callable[[int, int], None]


class Cancelled(Exception):
    """The user stopped the generation."""


def _from_pretrained(cls, model_id: str, **kwargs):
    """Use the local copy if there is one, so the app works offline."""
    try:
        return cls.from_pretrained(model_id, local_files_only=True, **kwargs)
    except OSError:
        return cls.from_pretrained(model_id, **kwargs)


@contextmanager
def _lora_layers_in_16_bit():
    """Load LoRA layers in 16 bits next to an 8-bit model.

    PEFT gives LoRA layers the storage type of the layer they extend. In 8 bits
    small LoRA values would round to zero, and the GPU cannot multiply them.
    """
    original = BaseTunerLayer._get_base_layer_device_and_dtype

    def device_and_dtype(self, base_layer):
        device, dtype = original(self, base_layer)
        return device, torch.float16 if dtype == torch.float8_e4m3fn else dtype

    with patch.object(BaseTunerLayer, "_get_base_layer_device_and_dtype", device_and_dtype):
        yield


class ImageEngine:
    def __init__(self, lora_dir: Path = LORA_DIR):
        self.lora_dir = lora_dir
        self._pipes: dict[str, object] = {}
        self._lora: str | None = None
        self._lock = threading.Lock()  # one GPU, one job at a time
        self._cancel = threading.Event()

    def available_loras(self) -> list[str]:
        return sorted(p.name for p in self.lora_dir.glob("*.safetensors"))

    def cancel(self) -> None:
        """Stop the current image, or the next one if none is mid-step."""
        self._cancel.set()

    def clear_cancel(self) -> None:
        """Forget earlier stop requests. Call once before a batch of images."""
        self._cancel.clear()

    def generate(
        self,
        settings: Settings,
        init_image: Image.Image | None = None,
        on_step: Progress | None = None,
    ) -> Image.Image:
        """Create one image. Pass init_image to transform an existing picture."""
        if (init_image is None) != (settings.strength is None):
            raise ValueError("An input image and a strength must be given together.")

        with self._lock:
            pipe = self._pipeline("text" if init_image is None else "image")
            self._apply_lora(pipe, settings)

            total = settings.steps
            if settings.strength is not None:
                total = int(settings.steps * settings.strength)

            def step_end(pipe, step, timestep, tensors):
                if self._cancel.is_set():
                    self._cancel.clear()
                    raise Cancelled
                if on_step:
                    on_step(step + 1, total)
                return tensors

            kwargs = dict(
                prompt=settings.full_prompt,
                negative_prompt=settings.full_negative_prompt or None,
                num_inference_steps=settings.steps,
                guidance_scale=settings.guidance,
                # A CPU generator gives the same image on any GPU.
                generator=torch.Generator("cpu").manual_seed(settings.seed),
                callback_on_step_end=step_end,
            )
            if init_image is None:
                kwargs.update(width=settings.width, height=settings.height)
            else:
                size = (settings.width, settings.height)
                kwargs.update(
                    image=ImageOps.fit(ImageOps.exif_transpose(init_image).convert("RGB"), size),
                    strength=settings.strength,
                )
            return pipe(**kwargs).images[0]

    def _pipeline(self, mode: str):
        if not self._pipes:
            self._load()
        return self._pipes[mode]

    def _load(self) -> None:
        """Load the model onto the GPU in a form that fits 8 GB cards."""
        if not torch.cuda.is_available():
            raise RuntimeError("No NVIDIA GPU found. Check your driver and the CUDA build of PyTorch.")
        half = {"dtype": torch.float16}

        # Store the largest network in 8 bits and compute in 16. This halves
        # its size (5 GB to 2.5 GB). It is shrunk before moving to the GPU:
        # doing it there leaves the freed memory fragmented and unusable.
        unet = _from_pretrained(
            UNet2DConditionModel, MODEL_ID, subfolder="unet", variant="fp16", **half
        )
        unet.enable_layerwise_casting(
            storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.float16
        )
        unet.to("cuda")

        vae = _from_pretrained(AutoencoderKL, VAE_ID, **half)
        # Decode in 512 px tiles: a full image at once is the largest memory peak.
        vae.enable_tiling()
        vae.tile_sample_min_size, vae.tile_latent_min_size = 512, 64

        text = _from_pretrained(
            StableDiffusionXLPipeline, MODEL_ID, unet=unet, vae=vae, variant="fp16", **half
        )
        text.to("cuda")
        text.scheduler = DPMSolverMultistepScheduler.from_config(
            text.scheduler.config, use_karras_sigmas=True
        )
        self._pipes = {
            "text": text,
            "image": StableDiffusionXLImg2ImgPipeline(**text.components),
        }

    def _apply_lora(self, pipe, settings: Settings) -> None:
        if settings.lora != self._lora:
            if self._lora:
                pipe.unload_lora_weights()
                self._lora = None
            if settings.lora:
                if settings.lora not in self.available_loras():
                    raise ValueError(f"LoRA not found: {settings.lora}")
                with _lora_layers_in_16_bit():
                    pipe.load_lora_weights(
                        str(self.lora_dir), weight_name=settings.lora, adapter_name="user"
                    )
                self._lora = settings.lora
        if settings.lora:
            pipe.set_adapters(["user"], [settings.lora_weight])
