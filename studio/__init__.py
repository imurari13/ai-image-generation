"""AI Image Studio: private, local image generation."""

import os

# These must be set before the libraries that read them are imported.
os.environ.setdefault("USE_HUB_KERNELS", "0")  # no optional downloads at load time
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
