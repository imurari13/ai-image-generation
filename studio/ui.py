"""The Gradio interface."""

import random

import gradio as gr

from . import storage
from .config import MAX_SEED, SIZES, STYLES, Settings
from .engine import Cancelled, ImageEngine

NO_LORA = "None"


def build_ui(engine: ImageEngine) -> gr.Blocks:
    def run(prompt, negative, style, size, steps, guidance, seed, count, lora, lora_weight,
            init_image, strength, progress=gr.Progress()):
        width, height = SIZES[size]
        first_seed = random.randint(0, MAX_SEED) if seed is None or seed < 0 else int(seed)
        paths, count = [], int(count)
        engine.clear_cancel()
        progress(0, desc="Loading model (slow the first time)")
        try:
            for i in range(count):
                settings = Settings(
                    prompt=prompt,
                    negative_prompt=negative,
                    style=style,
                    width=width,
                    height=height,
                    steps=int(steps),
                    guidance=guidance,
                    seed=(first_seed + i) % (MAX_SEED + 1),
                    strength=strength if init_image is not None else None,
                    lora=None if lora == NO_LORA else lora,
                    lora_weight=lora_weight,
                )

                def on_step(step, total, i=i):
                    progress((i + step / total) / count, desc=f"Image {i + 1} of {count}, step {step}/{total}")

                image = engine.generate(settings, init_image, on_step)
                paths.append(str(storage.save_image(image, settings)))
        except Cancelled:
            gr.Info("Stopped.")
        except (ValueError, RuntimeError) as error:
            raise gr.Error(str(error), print_exception=False) from error
        return paths, first_seed, storage.list_images()

    def show_settings(event: gr.SelectData):
        images = storage.list_images()
        name = event.value["image"]["orig_name"]
        path = next((p for p in images if p.endswith(name)), None)
        return storage.read_settings(path) if path else None

    with gr.Blocks(title="AI Image Studio") as ui:
        gr.Markdown("# AI Image Studio\nImages generated on your own GPU. Prompts and pictures stay on this computer.")
        with gr.Tab("Create"):
            with gr.Row():
                with gr.Column():
                    prompt = gr.Textbox(label="Prompt", lines=3, placeholder="A lighthouse on a cliff at sunset")
                    negative = gr.Textbox(label="Avoid", placeholder="blurry, text, watermark")
                    with gr.Row():
                        style = gr.Dropdown(list(STYLES), value="None", label="Style")
                        size = gr.Dropdown(list(SIZES), value=next(iter(SIZES)), label="Size")
                    with gr.Row():
                        go = gr.Button("Generate", variant="primary")
                        stop = gr.Button("Stop")
                    with gr.Accordion("Start from an image", open=False):
                        init_image = gr.Image(type="pil", label="Input image")
                        strength = gr.Slider(0.1, 1.0, value=0.75, step=0.05, label="Strength",
                                             info="Low stays close to the input, high changes more")
                    with gr.Accordion("Advanced", open=False):
                        count = gr.Slider(1, 4, value=1, step=1, label="Number of images")
                        steps = gr.Slider(10, 60, value=25, step=1, label="Steps")
                        guidance = gr.Slider(1, 15, value=6, step=0.5, label="Guidance",
                                             info="How strictly to follow the prompt")
                        seed = gr.Number(value=-1, precision=0, label="Seed", info="-1 picks a random seed")
                        lora = gr.Dropdown([NO_LORA, *engine.available_loras()], value=NO_LORA, label="LoRA",
                                           info="Put .safetensors files in the loras folder")
                        lora_weight = gr.Slider(0, 1.5, value=0.8, step=0.05, label="LoRA weight")
                with gr.Column():
                    results = gr.Gallery(label="Result", columns=2, height=600, object_fit="contain")
                    used_seed = gr.Number(label="Seed used", interactive=False)
        with gr.Tab("Gallery"):
            history = gr.Gallery(label="Saved images", columns=4, height=600, allow_preview=True)
            details = gr.JSON(label="Settings of the selected image")

        gr.on(
            [go.click, prompt.submit],
            run,
            [prompt, negative, style, size, steps, guidance, seed, count, lora, lora_weight, init_image, strength],
            [results, used_seed, history],
            api_name="generate",
        )
        stop.click(engine.cancel, queue=False)
        history.select(show_settings, outputs=details)
        ui.load(storage.list_images, outputs=history)
        ui.load(lambda: gr.Dropdown(choices=[NO_LORA, *engine.available_loras()]), outputs=lora)
    return ui
