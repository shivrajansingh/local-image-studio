# Local Image Studio

A programmatic Stable Diffusion XL (SDXL) image generation toolkit with a small command line interface and a Python API. It bundles the Fooocus diffusion pipeline without any web UI, so you can generate images from a prompt on your own machine without running a browser app.

- **CLI:** `python generate_image.py -p "A cat sitting on a windowsill"`
- **Python API:** `from generate_image import generate_image`
- **License:** GPL-3.0 (see [License and attribution](#license-and-attribution))

> Local Image Studio is an independent re-branding and hardening of code derived from the GPL-3.0 open-source project [Fooocus](https://github.com/lllyasviel/Fooocus) (upstream version 2.5.5). It is not affiliated with or endorsed by the Fooocus authors.

## Features

- Text-to-image generation with SDXL checkpoints (`.safetensors` recommended)
- Style presets from the bundled `sdxl_styles/` JSON collections (270+ styles)
- Model presets in `presets/` (default, anime, realistic, lcm, playground, pony, sai)
- Optional Fooocus V2 prompt expansion (needs separate GPT-2 expansion weights)
- Optional performance presets that reduce the step count (LCM / Lightning / Hyper-SD LoRAs are supported when you supply the LoRA file)
- CPU / low-VRAM switches, tiled VAE decoding, adjustable sampler, scheduler, CFG, seed and resolution
- Offline self-test, argument validation, style/preset listing - all work without a GPU, PyTorch or model weights
- Lazy loading: importing `generate_image` or running `--help` never touches model weights, `sys.argv` or your working directory
- Safety hardening: safe `weights_only` model loading by default, validated download URLs, path-traversal guards, atomic model downloads

## Origin and attribution

This repository is a derivative work of [Fooocus](https://github.com/lllyasviel/Fooocus) by lllyasviel and Fooocus contributors, which is licensed under the GNU General Public License v3.0. The bundled diffusion runtime in `ldm_patched/` contains code from Fooocus, ComfyUI, k-diffusion, LDM, diffusers, transformers and other projects; their license notices are kept in `ldm_patched/licenses-3rd/` and `ldm_patched/pfn/architecture/LICENSE-*`.

Changes made in this repository relative to the upstream pipeline:

- Removed the Gradio web UI and UI-only dependencies; added a self-contained CLI with inspection modes
- Made pipeline and model loading lazy and anchored all configuration paths to the repository directory
- Added input validation, output-format handling, path-safety helpers and download hardening
- Switched model/LoRA loading to safe `weights_only` loading by default; unsafe pickle loading requires an explicit environment variable
- Replaced the unsafe preview-weight requirement (previews are optional and skipped when weights are absent)
- Added offline unit tests and a `--self-test` mode

The original GPL-3.0 `LICENSE` file is kept unchanged. See [License and attribution](#license-and-attribution) for the obligations that come with redistribution.

## Project structure

```
local-image-studio/
├── generate_image.py          # CLI entry point and generate_image() Python API
├── studio_info.py             # Application name/version metadata
├── fooocus_version.py         # Upstream Fooocus version (2.5.5)
├── args_manager.py            # Engine-level argument registration (--preset, --cpu, ...)
├── requirements_versions.txt  # Pinned runtime dependencies
├── pyproject.toml             # Package metadata (GPL-3.0)
├── modules/
│   ├── studio.py              # Pure, torch-free helpers (validation, prompts, presets)
│   ├── config.py              # Presets, paths and download helpers
│   ├── default_pipeline.py    # SDXL diffusion pipeline (lazy model loading)
│   ├── core.py                # Model loading, VAE/UNet helpers, sampler wrapper
│   ├── flags.py               # Enums for samplers, schedulers, performance presets
│   ├── sdxl_styles.py         # Style loader and prompt templating
│   ├── model_loader.py        # Hardened download helper
│   ├── patch*.py, sample_hijack.py, lora.py, util.py, extra_utils.py, ...
├── extras/
│   ├── expansion.py           # Optional Fooocus V2 prompt expansion (GPT-2)
│   ├── resampler.py           # Attention resampling helper
│   └── vae_interpose.py       # VAE interposer helper for SD1.5 refiners
├── ldm_patched/               # Patched diffusion runtime and third-party licenses
├── models/
│   ├── checkpoints/           # Place SDXL checkpoints here (empty by default)
│   ├── prompt_expansion/      # Expansion tokenizer/config/word list (no GPT-2 weights)
│   └── vae_approx/            # Optional preview model directory (empty by default)
├── presets/                   # Model presets (JSON)
├── sdxl_styles/               # Style definitions (JSON)
└── tests/test_studio.py       # Offline unit tests (stdlib unittest)
```

## Prerequisites

| Requirement | Details |
|---|---|
| Python | 3.10 - 3.12 (tested with 3.12) |
| PyTorch | 2.5.1 + torchvision 0.20.1 (CPU or CUDA build; install the CUDA build first on Windows) |
| GPU (recommended) | NVIDIA GPU with CUDA. 8 GB+ VRAM is a practical starting point for SDXL near 1024x1024; 12 GB+ is more comfortable. If no usable CUDA GPU is detected, the engine automatically falls back to CPU (or pass `--cpu` explicitly); CPU generation is very slow. |
| System RAM | 16 GB+ recommended for SDXL checkpoints |
| Disk | ~7 GB per SDXL checkpoint, plus optional LoRAs and expansion weights |
| Model weights | **Not bundled.** You must download an SDXL checkpoint and place it in `models/checkpoints/` |
| Prompt expansion (optional) | GPT-2 expansion weights in `models/prompt_expansion/fooocus_expansion/` (`transformers` is already a base requirement of the diffusion runtime) |

The pipeline targets SDXL checkpoints (base SDXL and optionally an SDXL refiner). SD1.5, SD3, FLUX and other architectures are not supported.

## Installation

Run from the repository root. A virtual environment is recommended.

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

Install PyTorch first so the CUDA build matches your driver, then install the pinned requirements:

```bash
# NVIDIA GPU (example: CUDA 12.4 wheels; pick the index for your driver from pytorch.org)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# CPU-only alternative
# pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements_versions.txt
```

`requirements_versions.txt` includes `torch==2.5.1` and `torchvision==0.20.1`; if PyTorch/torchvision are already installed from the matching index, pip keeps those builds. `torchvision` is required at import time because an upscaler architecture module imported by the pipeline uses its transforms. UI-only packages from upstream Fooocus (Gradio, rembg, onnxruntime, etc.) are intentionally not required.

Verify the checkout without downloading models or needing a GPU:

```bash
python generate_image.py --self-test
python -m unittest discover -s tests -v
```

## Quick start

### 1. Add a model

Put an SDXL checkpoint (`.safetensors` recommended) into `models/checkpoints/`. The bundled presets expect these file names:

| Preset | Checkpoint file | Upstream source listed in the preset |
|---|---|---|
| `default`, `lcm` | `juggernautXL_v8Rundiffusion.safetensors` | `huggingface.co/lllyasviel/fav_models` |
| `anime` | `animaPencilXL_v500.safetensors` | `huggingface.co/mashb1t/fav_models` |
| `realistic` | `realisticStockPhoto_v20.safetensors` | `huggingface.co/lllyasviel/fav_models` |
| `playground_v2.5` | `playground-v2.5-1024px-aesthetic.fp16.safetensors` | `huggingface.co/mashb1t/fav_models` |
| `pony_v6` | `ponyDiffusionV6XL.safetensors` | `huggingface.co/mashb1t/fav_models` |
| `sai` | `sd_xl_base_1.0_0.9vae.safetensors` + `sd_xl_refiner_1.0_0.9vae.safetensors` | `huggingface.co/stabilityai` |

The exact download URLs are stored in each `presets/*.json` under `checkpoint_downloads` as reference metadata. **The CLI does not download checkpoints automatically** - copy the URL into a browser or `curl` and move the file into `models/checkpoints/`, or use any other SDXL checkpoint with `--model` (or by editing `config.txt`/the preset). Respect each model's own license before use.

### 2. Generate an image

```bash
# Minimal (uses the default preset, checkpoint and "Fooocus Sharp" style)
python generate_image.py -p "A cat sitting on a windowsill"

# Pick a style, resolution and seed
python generate_image.py -p "A cyberpunk city at night" -s "Fooocus Cinematic" -r 896*1152 --seed 42 -o outputs/cyberpunk.png

# Random style, JPEG output, no prompt expansion
python generate_image.py -p "A dragon over a mountain" -s random -o dragon.jpg --no-expansion

# CPU-only machine (slow; --low-vram is ignored with --cpu)
python generate_image.py -p "A still life of fruit" --cpu --tiled -r 768*768

# GPU with limited VRAM
python generate_image.py -p "A still life of fruit" --low-vram --tiled -r 768*768
```

The first run creates `config.txt` and `config_modification_tutorial.txt` in the project root (both are git-ignored). `config.txt` is optional; edit it to change defaults such as `default_model`, `default_cfg_scale`, `path_checkpoints` or `path_outputs`. Environment variables with the same names override config values (for example `path_checkpoints`, `config_path`, `HF_MIRROR`).

### CLI reference

| Option | Description | Default |
|---|---|---|
| `-p, --prompt` | Text prompt | `"A beautiful sunset over the ocean"` |
| `-n, --negative` | Negative prompt | empty |
| `-s, --style` | Style name, `random`, `None`, or `Fooocus V2` | `"Fooocus Sharp"` |
| `-r, --resolution` | `WIDTH*HEIGHT` (multiples of 8, 64-4096 per side) | `1152*896` |
| `--performance` | `Quality` (60 steps), `Speed` (30), `Extreme Speed` (8), `Lightning` (4), `Hyper-SD` (4) | preset value (`Speed`) |
| `--steps` | Sampling steps (1-200) | from performance preset |
| `--cfg` | CFG guidance scale | preset value (typically 4.0) |
| `--seed` | Integer seed (0 to 2^32-1) | random |
| `--sampler` / `--scheduler` | Sampler and scheduler names (see `--help`) | preset values (`dpmpp_2m_sde_gpu` / `karras`) |
| `--model` | Checkpoint file name inside `models/checkpoints/` | preset model |
| `-o, --output` | Output file (`.png`, `.jpg`, `.jpeg`, `.webp`; missing extension becomes `.png`) | `output.png` |
| `--no-expansion` | Disable Fooocus V2 prompt expansion | expansion enabled |
| `--tiled` | Tiled VAE decoding to lower peak VRAM | off |
| `--preset` | Load `presets/NAME.json` before applying other options | `default` |
| `--cpu` | Force CPU inference | off |
| `--low-vram` | Enable low-VRAM offloading | off |
| `--list-styles` | Print all style names and exit (no GPU/torch needed) | - |
| `--list-presets` | List and validate bundled presets and exit | - |
| `--self-test` | Run offline self-tests and environment/model inventory | - |
| `--version` | Print version and upstream attribution | - |

Run `python generate_image.py --help` for the full option list. `--list-styles` prints the 277 bundled style names. Style names come from the upstream Fooocus collections (Fooocus, SAI, MRE, Twri, Diva, Marc K3nt3l); the `Fooocus V2` and `Random Style` entries are pseudo-styles. `None` disables the style template.

### Performance presets

| Preset | Steps | Tuned for LoRA (in `models/loras/`) |
|---|---|---|
| `Quality` | 60 | none |
| `Speed` | 30 | none |
| `Extreme Speed` | 8 | `sdxl_lcm_lora.safetensors` |
| `Lightning` | 4 | `sdxl_lightning_4step_lora.safetensors` |
| `Hyper-SD` | 4 | `sdxl_hyper_sd_4step_lora.safetensors` |

The accelerated presets only change the step count. If the matching LoRA file is present in `models/loras/`, the CLI loads it at weight 1.0 (and does not download it). If it is missing, the CLI warns and continues at the reduced step count, which usually lowers image quality. Obtain these LoRAs from their upstream publishers and respect their licenses.

### Prompt expansion (optional)

The `Fooocus V2` style name refers to the prompt-expansion feature. This repository ships its tokenizer, config and positive-word list in `models/prompt_expansion/fooocus_expansion/`, but **not** the GPT-2 model weights (the tokenizer files alone are a few MB; the weights are hundreds of MB). Without weights, the CLI prints a warning and continues without expansion - pass `--no-expansion` to skip the attempt entirely and avoid loading the expansion model.

To enable expansion, place the expansion weights (for example `model.safetensors` or `pytorch_model.bin` from the Fooocus prompt-expansion model) in `models/prompt_expansion/fooocus_expansion/`.

> **License note:** the header of `extras/expansion.py` states that the Fooocus GPT2 Expansion algorithm, word list, vocab and model are CC-BY-NC 4.0 when used outside Fooocus. Use of the expansion feature/assets may therefore be restricted to non-commercial purposes; review that notice before enabling or redistributing expansion assets.

## Python API

### High-level helper

```python
from generate_image import generate_image, GenerationError

img = generate_image(
    prompt="A beautiful landscape with mountains",
    negative_prompt="blurry, low quality",
    prompt_style="Fooocus Sharp",
    aspect_ratio="1152*896",
    performance="Speed",
    steps=30,
    cfg_scale=4.0,
    seed=42,
    output_path="outputs/landscape.png",
    use_expansion=False,   # True requires the optional GPT-2 expansion weights
    tiled=False,
)
print(img.size)
```

`generate_image()` validates all inputs before importing torch, loads the configured checkpoint lazily, and returns a `PIL.Image`. Errors you can act on (bad resolution, unknown style, missing model, missing dependencies) raise `GenerationError`.

### Low-level pipeline

The lower-level API lets you build prompt workloads yourself. Importing `modules.default_pipeline` no longer loads models; they are loaded on the first `clip_encode`/`process_diffusion` call using the active preset/config.

```python
import os
from PIL import Image

import modules.config as config
import modules.default_pipeline as pipeline
from modules.sdxl_styles import apply_style
from modules.util import remove_empty_str

prompt = "A beautiful landscape with mountains"
negative = "blurry, low quality"
width, height, seed, steps = 1152, 896, 42, 30

p, n, _ = apply_style("Fooocus Sharp", positive=prompt)
positive_workloads = remove_empty_str(p, default=prompt)
negative_workloads = remove_empty_str(n + [negative], default=negative)

positive_cond = pipeline.clip_encode(texts=positive_workloads, pool_top_k=len(positive_workloads))
negative_cond = pipeline.clip_encode(texts=negative_workloads, pool_top_k=len(negative_workloads))

images = pipeline.process_diffusion(
    positive_cond=positive_cond,
    negative_cond=negative_cond,
    steps=steps,
    switch=max(1, int(steps * 0.8)),
    width=width,
    height=height,
    image_seed=seed,
    callback=lambda *args: None,
    sampler_name=config.default_sampler,
    scheduler_name=config.default_scheduler,
    cfg_scale=config.default_cfg_scale,
    disable_preview=True,
)
Image.fromarray(images[0]).save("outputs/landscape.png")
```

To add prompt expansion in the low-level API, call `expansion = pipeline.expand_prompt(prompt, seed)` and pass `studio.compose_prompt_workloads(...)`-style workloads, or simply use `generate_image()`.

### Using your own engine options in Python

Engine flags (`--always-cpu`, `--always-low-vram`, `--preset`, ...) are parsed only from an explicit argument list so library imports never consume your process arguments. Configure them before importing `modules.config`:

```python
import args_manager  # registers --preset and default engine options
import ldm_patched.modules.args_parser as args_parser

args_parser.args = args_parser.parser.parse_args(["--always-low-vram", "--preset", "realistic"])
args_manager.args = args_parser.args
args_parser.configured = True

import modules.config  # now sees the configured values
```

## Verification and offline self-test

No GPU, PyTorch or model weights are needed for the following:

```bash
python generate_image.py --help          # fast, does not import torch
python generate_image.py --version
python generate_image.py --list-styles   # 277 styles from sdxl_styles/*.json
python generate_image.py --list-presets  # parses and validates presets/*.json
python generate_image.py --self-test     # helper, style, preset and environment checks
python -m unittest discover -s tests -v  # 32 offline unit tests
```

`--self-test` checks version metadata, style loading/templating, preset validity, resolution/seed/path/output/URL validation and prompt-workload composition. It also prints which inference packages, checkpoints and expansion weights are present. A passing self-test means the software helpers are healthy; it does **not** run diffusion and is not a GPU/model smoke test.

## Configuration and environment variables

| Variable | Purpose |
|---|---|
| `HF_MIRROR` | Base URL of a Hugging Face mirror (default `https://huggingface.co`). Must be an `http(s)` base URL without path/credentials; applied only to `huggingface.co` download URLs. |
| `STUDIO_ALLOW_UNSAFE_PICKLE` | Set to `1` only if you must load a legacy pickle checkpoint/LoRA that cannot be loaded with `weights_only=True`. **This allows arbitrary code execution from a crafted file.** |
| `config_path` / `config_example_path` | Override the location of `config.txt` / the tutorial file. |
| `path_checkpoints`, `path_loras`, `path_vae`, `path_outputs`, ... | Override the corresponding config keys as environment variables. |

`config.txt` keys follow upstream Fooocus (for example `default_model`, `default_refiner`, `default_cfg_scale`, `default_performance`, `default_styles`, `default_aspect_ratio`, `checkpoint_downloads`). Paths in JSON must escape backslashes (`\\`). The generated `config_modification_tutorial.txt` documents the keys read on your installation.

## Security notes

- `.safetensors` weights are loaded without pickle. Other checkpoint/LoRA files use `torch.load(..., weights_only=True)` by default; unsafe pickle loading is refused unless `STUDIO_ALLOW_UNSAFE_PICKLE=1` is set.
- Only download models from sources you trust, and check the license of every checkpoint, LoRA, VAE and auxiliary model you use.
- Downloads performed by the helper modules accept only `http(s)` URLs without embedded credentials, reject unsafe file names, and write to a temporary `.part` file before moving it into place.
- Model file names, preset names and output paths are validated; traversal outside the model/preset directories is rejected.
- Images are saved using the format implied by the output extension (`.png`, `.jpg`/`.jpeg`, `.webp`); unsupported extensions are rejected instead of silently writing a mislabeled file.

## Limitations

- **SDXL only.** Non-SDXL checkpoints are rejected by the pipeline.
- **Text-to-image CLI only.** Image-to-image, inpainting, ControlNet, IP-Adapter, upscaling and img2img features from the full Fooocus app are not exposed by the CLI; some internal helper modules remain because the pipeline imports them.
- **No web UI**, no batch/queue server, no automatic checkpoint download, and no model manager.
- **Prompt expansion is off the happy path** unless you supply GPT-2 expansion weights.
- **Performance presets need their LoRA files** (warned and skipped when missing).
- **CPU inference is slow.** The engine falls back to CPU automatically when CUDA is unavailable (or with `--cpu`); `--low-vram` is ignored in CPU mode. `--low-vram` and `--tiled` trade speed for lower VRAM on GPUs and do not guarantee a fit on every GPU.
- **Inference is not exercised by the offline tests.** Without a CUDA GPU and a downloaded checkpoint, only the pure-Python helpers, CLI inspection modes and import graph can be verified locally.
- **Third-party weight licenses vary.** SDXL base/refiner (CreativeML OpenRAIL++-M), community checkpoints (such as Juggernaut XL, Pony, Playground), SAM and other auxiliary weights have their own terms that you must follow.

## Deployment

Local Image Studio is a local GPU/model tool. It is not a fit for serverless or edge static hosting: it needs Python, PyTorch, a multi-gigabyte checkpoint and ideally a CUDA GPU. Distribute it as a public source repository on GitHub; deployment into a hosted web service is out of scope.

## License and attribution

- **Project license:** GNU General Public License v3.0 - see [LICENSE](LICENSE). The license file is the unchanged GPL-3.0 text.
- **Upstream:** derived from [Fooocus](https://github.com/lllyasviel/Fooocus) by lllyasviel and Fooocus contributors (GPL-3.0). The pipeline corresponds to upstream Fooocus 2.5.5 (`fooocus_version.py`).
- **Third-party components:** `ldm_patched/` includes code from ComfyUI, k-diffusion, LDM, diffusers, transformers, UniPC, T2I-Adapter, ControlNet and others. Their license texts are preserved in `ldm_patched/licenses-3rd/` and `ldm_patched/pfn/architecture/LICENSE-*` (including OmniSR, GFPGAN, CodeFormer, Swin2SR, ESRGAN and related headers).
- **Styles:** the JSON style collections in `sdxl_styles/` originate from upstream Fooocus and its contributors (Fooocus, SAI, MRE, Twri, Diva, Marc K3nt3l collections); they are redistributed as part of the GPL-3.0 project.
- **Models and assets:** no checkpoint weights are bundled. Checkpoints, LoRAs, VAEs and the optional GPT-2 prompt-expansion model keep their own licenses; the expansion feature carries a CC-BY-NC 4.0 notice for use outside Fooocus (see [Prompt expansion](#prompt-expansion-optional)).

Because the project is GPL-3.0, anyone who redistributes it or a modified version must provide the corresponding source under GPL-3.0, keep the license and copyright notices, and state significant changes. Running it locally to generate images does not make the generated images GPL-licensed; the licenses of the model weights you use may impose their own conditions on outputs.

## Credits

- [Fooocus](https://github.com/lllyasviel/Fooocus) - original pipeline and UI, by lllyasviel and contributors
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) - diffusion runtime components used in `ldm_patched/`
- [Stable Diffusion XL](https://arxiv.org/abs/2307.01952) - base model architecture by Stability AI
- All style, sampler, upscaler and auxiliary-model authors whose work is included with license notices in this repository
