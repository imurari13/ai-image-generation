"""Start the app: python app.py"""

import os

from studio.config import OUTPUT_DIR  # isort: skip  (sets environment defaults first)

import gradio as gr

from studio.engine import ImageEngine
from studio.ui import build_ui

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)
    build_ui(ImageEngine()).launch(
        server_name="127.0.0.1",  # this computer only
        inbrowser="NO_BROWSER" not in os.environ,
        allowed_paths=[str(OUTPUT_DIR)],
        theme=gr.themes.Soft(  # system fonts, so the page loads nothing from the web
            font=["Segoe UI", "system-ui", "sans-serif"], font_mono=["Consolas", "monospace"]
        ),
    )
