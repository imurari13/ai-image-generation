# AI Image Studio

A private image generator that runs entirely on a laptop GPU. It wraps Stable Diffusion XL in a simple web interface, with no API keys, no per-image cost and no internet connection needed after the first download.

![The app](docs/app.png)

| Text to image | Text to image | Image to image (watercolor) |
|---|---|---|
| ![Lighthouse](docs/lighthouse.jpg) | ![Fox](docs/fox.jpg) | ![Watercolor](docs/watercolor.jpg) |

## Features

- Text to image, with seven style options and five sizes
- Image to image: transform a picture with a prompt
- LoRA support: add custom styles or subjects by dropping a file into `loras/`
- Reproducible results: every PNG stores its prompt, seed and settings
- A gallery that shows the settings behind each image
- A Stop button that cancels a whole batch

## Fitting SDXL on an 8 GB laptop

The usual approach, keeping the model in RAM and moving parts to the GPU as needed, used about 13 GB of memory and ran out on a 16 GB laptop with other apps open. This project instead:

- **stores the UNet in 8 bits and computes in 16**, cutting it from 4.8 GB to 2.4 GB
- **converts it before moving it to the GPU**, because converting on the GPU left 1.5 GB of unusable fragments
- **decodes images in tiles**, which removes the largest memory peak
- **keeps LoRA layers in 16 bits**, since the LoRA library would otherwise copy the 8-bit type, which crashes and rounds small values

Measured on an RTX 4060 Laptop GPU (8 GB) with 16 GB of RAM, at 1024 x 1024:

| | Time | Peak GPU memory (PyTorch) |
|---|---|---|
| Load the model | about 30 s | |
| Text to image, 20 steps | 34 s | 4.8 GB |
| Image to image, 9 steps | 19 s | 4.8 GB |

Reproduce these with `python -m scripts.gpu_check`.

## Setup

You need Windows or Linux, an NVIDIA GPU with 8 GB of memory, Python 3.12 or 3.13, and about 15 GB of free disk space.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

The first image downloads the model (about 7 GB). The app then opens at http://127.0.0.1:7860 and is reachable only from your computer.

## Project layout

| Path | Purpose |
|---|---|
| `app.py` | Starts the app |
| `studio/engine.py` | Loads the model and generates images |
| `studio/ui.py` | Web interface |
| `studio/storage.py` | Saves images and reads their settings |
| `studio/config.py` | Model names, sizes, styles and validation |
| `tests/` | Fast tests that need no GPU or model: `python -m pytest` |

## Credits and license

The code in this repository is under the MIT license. The base model was not trained as part of this project: it is [Stable Diffusion XL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) by Stability AI, under the CreativeML Open RAIL++-M license, which includes use restrictions. The image decoder is [sdxl-vae-fp16-fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) by madebyollin. Model files are downloaded separately and are not included here.
