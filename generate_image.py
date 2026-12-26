#!/usr/bin/env python3
"""Local Image Studio - programmatic SDXL image generation.

A small command line front end around the Fooocus-derived SDXL pipeline.
Heavy dependencies (torch, transformers, model weights) are imported lazily so
that ``--help``, ``--version``, ``--list-styles``, ``--list-presets`` and
``--self-test`` work on a fresh checkout without a GPU or downloaded models.
"""

import argparse
import os
import random
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import studio_info
from modules import flags as studio_flags
from modules import sdxl_styles, studio

DEFAULT_OUTPUT = "output.png"
DEFAULT_PROMPT = "A beautiful sunset over the ocean"
DEFAULT_STYLE = "Fooocus Sharp"
DEFAULT_RESOLUTION = "1152*896"
DEFAULT_PERFORMANCE = studio_flags.Performance.SPEED.value
DEFAULT_STEPS_LIMIT = 200


class GenerationError(RuntimeError):
    """Raised when image generation cannot start or complete."""


def parse_resolution(aspect_ratio_str):
    """Parse a resolution string like ``1152*896`` into ``(width, height)``."""
    return studio.parse_resolution(aspect_ratio_str)


def _resolution_arg(value):
    try:
        width, height = studio.parse_resolution(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return studio.format_resolution(width, height)


def _positive_int(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not an integer.") from None
    if number < 1 or number > DEFAULT_STEPS_LIMIT:
        raise argparse.ArgumentTypeError(f"Steps must be between 1 and {DEFAULT_STEPS_LIMIT}.")
    return number


def _positive_float(value):
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not a number.") from None
    if not (number > 0) or number != number or number == float("inf"):
        raise argparse.ArgumentTypeError("CFG scale must be a positive number.")
    return number


def _seed_arg(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not an integer.") from None
    if number < 0 or number > studio.MAX_SEED:
        raise argparse.ArgumentTypeError(f"Seed must be between 0 and {studio.MAX_SEED}.")
    return number


def build_parser():
    parser = argparse.ArgumentParser(
        prog="generate_image.py",
        description=(
            f"{studio_info.APP_NAME} {studio_info.VERSION} - generate SDXL images locally from a text prompt. "
            f"Based on Fooocus {studio_info.UPSTREAM_VERSION} (GPL-3.0)."
        ),
        epilog=(
            "Examples:\n"
            "  python generate_image.py -p \"A cat sitting on a windowsill\"\n"
            "  python generate_image.py -p \"A cyberpunk city\" -s \"Fooocus Cinematic\" -r 896*1152 --seed 42\n"
            "  python generate_image.py --self-test\n"
            "  python generate_image.py --list-styles\n"
            "\nModel weights are not bundled. Place an SDXL checkpoint (.safetensors) in models/checkpoints/."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version",
                        version=f"{studio_info.APP_NAME} {studio_info.VERSION} "
                                f"(based on {studio_info.UPSTREAM_NAME} {studio_info.UPSTREAM_VERSION})")

    info = parser.add_argument_group("inspection (no GPU, torch or model weights required)")
    info.add_argument("--list-styles", action="store_true", help="List available style names and exit.")
    info.add_argument("--list-presets", action="store_true", help="List bundled presets and validate them, then exit.")
    info.add_argument("--self-test", action="store_true",
                      help="Run offline self-tests for helpers, styles, presets and the local environment, then exit.")

    gen = parser.add_argument_group("generation")
    gen.add_argument("--prompt", "-p", type=str, default=DEFAULT_PROMPT, help="Text prompt for image generation.")
    gen.add_argument("--negative", "-n", type=str, default="", help="Negative prompt (what to avoid).")
    gen.add_argument("--style", "-s", type=str, default=DEFAULT_STYLE,
                     help="Style name, 'random', or 'None' (default: %(default)s). See --list-styles.")
    gen.add_argument("--resolution", "-r", type=_resolution_arg, default=DEFAULT_RESOLUTION,
                     metavar="WIDTH*HEIGHT",
                     help="Output resolution as WIDTH*HEIGHT, multiples of 8 (default: %(default)s).")
    gen.add_argument("--performance", type=str, choices=studio_flags.Performance.values(), default=None,
                     help="Speed/quality preset (default: the active preset's value, usually 'Speed').")
    gen.add_argument("--steps", type=_positive_int, default=None,
                     help="Number of sampling steps (default: chosen by --performance).")
    gen.add_argument("--cfg", type=_positive_float, default=None,
                     help="CFG guidance scale (default: the active preset's value, usually 4.0).")
    gen.add_argument("--seed", type=_seed_arg, default=None, help="Random seed (default: random).")
    gen.add_argument("--sampler", type=str, choices=studio_flags.sampler_list, default=None,
                     help="Sampler name (default: the active preset's value).")
    gen.add_argument("--scheduler", type=str, choices=studio_flags.scheduler_list, default=None,
                     help="Scheduler name (default: the active preset's value).")
    gen.add_argument("--model", type=str, default=None, metavar="FILE",
                     help="Checkpoint file name inside models/checkpoints/ (default: the active preset's model).")
    gen.add_argument("--output", "-o", type=str, default=DEFAULT_OUTPUT,
                     help="Output image path (.png, .jpg/.jpeg or .webp; default: %(default)s).")
    gen.add_argument("--no-expansion", action="store_true",
                     help="Disable Fooocus V2 prompt expansion (no expansion weights are loaded).")
    gen.add_argument("--tiled", action="store_true", help="Use tiled VAE decoding to reduce peak VRAM usage.")

    engine = parser.add_argument_group("engine")
    engine.add_argument("--preset", type=str, default=None, metavar="NAME",
                        help="Load presets/NAME.json before applying other options (e.g. default, anime, realistic).")
    engine.add_argument("--cpu", action="store_true", help="Force CPU inference (slow; useful without a GPU).")
    engine.add_argument("--low-vram", action="store_true", help="Enable low-VRAM model offloading.")
    return parser


def _print_styles():
    print(f"Styles ({len(sdxl_styles.styles)} total) - pass a name to --style:")
    print(f"  {sdxl_styles.fooocus_expansion}  (prompt expansion pseudo-style; no template)")
    for name in studio.list_style_names():
        print(f"  {name}")
    print("  None  (no style)")
    print("  random  (pick a random style from the list above)")


def _print_presets():
    presets, errors = studio.load_preset_files(os.path.join(ROOT, "presets"))
    print(f"Presets ({len(presets)} found in presets/):")
    for name, data in presets.items():
        print(f"  {name:<18} model={data.get('default_model', '?')}  "
              f"performance={data.get('default_performance', '?')}  "
              f"resolution={data.get('default_aspect_ratio', '?')}")
    if errors:
        print("\nPreset validation errors:")
        for error in errors:
            print(f"  - {error}")
        return 1
    return 0


def _package_status():
    import importlib.util
    packages = (
        "torch", "numpy", "PIL", "cv2", "transformers", "tokenizers", "safetensors",
        "einops", "psutil", "tqdm", "torchsde", "scipy", "yaml", "packaging",
    )
    return {name: importlib.util.find_spec(name) is not None for name in packages}


def run_self_test():
    """Run offline checks; returns a process exit code (0 = all software checks passed)."""
    checks = []

    def check(name, func):
        try:
            detail = func()
            checks.append((True, name, "" if detail is None else str(detail)))
        except Exception as exc:  # noqa: BLE001 - self-test reports every failure
            checks.append((False, name, f"{type(exc).__name__}: {exc}"))

    def _metadata():
        assert studio_info.APP_NAME == "Local Image Studio"
        assert studio_info.VERSION and studio_info.UPSTREAM_VERSION
        return f"{studio_info.APP_NAME} {studio_info.VERSION} (upstream Fooocus {studio_info.UPSTREAM_VERSION})"

    def _styles():
        assert len(sdxl_styles.styles) > 0, "no styles loaded"
        assert "Fooocus Sharp" in sdxl_styles.styles
        assert sdxl_styles.fooocus_expansion in sdxl_styles.legal_style_names
        positive, negative, has_prompt = sdxl_styles.apply_style("Fooocus Sharp", positive="a red fox")
        assert any("a red fox" in line for line in positive), "prompt was not interpolated by apply_style"
        assert isinstance(negative, list) and has_prompt is True
        return f"{len(sdxl_styles.styles)} styles loaded"

    def _presets():
        presets, errors = studio.load_preset_files(os.path.join(ROOT, "presets"))
        assert not errors, "; ".join(errors)
        assert "default" in presets, "presets/default.json is missing"
        return f"{len(presets)} presets parsed and validated"

    def _resolution():
        assert studio.parse_resolution("1152*896") == (1152, 896)
        assert studio.parse_resolution("1024x1024") == (1024, 1024)
        assert studio.parse_resolution("896 1152") == (896, 1152)
        for bad in ("", "1152", "0*0", "1153*896", "99999*64", "abc*def", "-64*64"):
            try:
                studio.parse_resolution(bad)
            except ValueError:
                continue
            raise AssertionError(f"parse_resolution accepted invalid value {bad!r}")
        return "valid/invalid resolution inputs handled"

    def _seeds():
        assert studio.normalize_seed(42) == 42
        generated = studio.normalize_seed(None, random.Random(7))
        assert 0 <= generated <= studio.MAX_SEED
        for bad in (-1, studio.MAX_SEED + 1, "42", 1.5, True):
            try:
                studio.normalize_seed(bad)
            except ValueError:
                continue
            raise AssertionError(f"normalize_seed accepted invalid value {bad!r}")
        return "seed validation and random fallback handled"

    def _paths():
        base = os.path.join(ROOT, "models")
        assert studio.safe_join(base, "checkpoints") == os.path.realpath(os.path.join(base, "checkpoints"))
        assert studio.safe_join(base, "loras/detail.safetensors").endswith("detail.safetensors")
        for bad in ("", "..", "../outside", "a/../../outside", "/etc/passwd", "C:\\Windows\\win.ini", "a\x00b"):
            try:
                studio.safe_join(base, bad)
            except ValueError:
                continue
            raise AssertionError(f"safe_join accepted unsafe path {bad!r}")
        assert studio.is_safe_filename("model.safetensors")
        for bad in ("", ".", "..", "a/b", "a\\b", "C:model", "bad\x00name"):
            assert not studio.is_safe_filename(bad), f"is_safe_filename accepted {bad!r}"
        return "path traversal and file name guards held"

    def _outputs():
        path, fmt = studio.normalize_output_path("sample", cwd=os.path.join(ROOT, "outputs"))
        assert path.endswith("sample.png") and fmt == "PNG"
        path, fmt = studio.normalize_output_path("nested/sample.JPG", cwd=os.path.join(ROOT, "outputs"))
        assert path.endswith("sample.JPG") and fmt == "JPEG"
        for bad in ("", "image.gif", ROOT):
            try:
                studio.normalize_output_path(bad, cwd=os.path.join(ROOT, "outputs"))
            except ValueError:
                continue
            raise AssertionError(f"normalize_output_path accepted invalid output {bad!r}")
        return "output path and format normalization handled"

    def _downloads():
        hf = "https://huggingface.co/lllyasviel/misc/resolve/main/fooocus_upscaler_s409985e5.bin"
        assert studio.validate_download_url(hf) == hf
        assert studio.resolve_mirror_url(None) == "https://huggingface.co"
        assert studio.resolve_mirror_url("https://hf-mirror.com/") == "https://hf-mirror.com"
        mirrored = studio.apply_mirror(hf, "https://hf-mirror.com")
        assert mirrored.startswith("https://hf-mirror.com/lllyasviel/")
        for bad in ("file:///etc/passwd", "ftp://example.com/a.bin", "https://user:secret@example.com/a.bin", "", "not a url"):
            try:
                studio.validate_download_url(bad)
            except ValueError:
                continue
            raise AssertionError(f"validate_download_url accepted unsafe URL {bad!r}")
        for bad in ("file:///tmp/mirror", "https://mirror.example.com/subpath", "https://mirror.example.com/?a=1"):
            try:
                studio.resolve_mirror_url(bad)
            except ValueError:
                continue
            raise AssertionError(f"resolve_mirror_url accepted unsafe mirror {bad!r}")
        return "download URL and mirror validation held"

    def _prompts():
        plain = studio.compose_prompt_workloads("a red fox", "blurry", "None")
        assert plain["positive"] == ["a red fox"] and plain["negative"] == ["blurry"] and plain["pool_top_k"] == 1
        styled = studio.compose_prompt_workloads("a red fox", "blurry", "Fooocus Sharp", expansion_text="highly detailed")
        assert styled["pool_top_k"] == len(styled["positive"]) - 1
        assert styled["positive"][-1] == "highly detailed"
        assert len(styled["positive"]) >= 2 and styled["style"] == "Fooocus Sharp"
        empty = studio.compose_prompt_workloads("", "", "None")
        assert empty["positive"] == [""], "empty prompt should fall back to ['']"
        assert studio.resolve_style_name("random", random.Random(3)) in sdxl_styles.styles
        assert studio.resolve_style_name("Fooocus V2") == "Fooocus V2"
        try:
            studio.compose_prompt_workloads("x", "", "No Such Style")
        except ValueError:
            pass
        else:
            raise AssertionError("unknown style was accepted")
        return "prompt/style workload composition handled"

    check("metadata", _metadata)
    check("style library", _styles)
    check("presets and configs", _presets)
    check("resolution parser", _resolution)
    check("seed handling", _seeds)
    check("path safety", _paths)
    check("output path handling", _outputs)
    check("download URL validation", _downloads)
    check("prompt workload composition", _prompts)

    packages = _package_status()
    checkpoints = studio.find_model_files(os.path.join(ROOT, "models", "checkpoints"))
    expansion_dir = os.path.join(ROOT, "models", "prompt_expansion", "fooocus_expansion")
    expansion_ready = studio.expansion_weights_present(expansion_dir)
    presets, _ = studio.load_preset_files(os.path.join(ROOT, "presets"))
    default_model = presets.get("default", {}).get("default_model", "unknown")

    print(f"{studio_info.APP_NAME} {studio_info.VERSION} offline self-test "
          f"(upstream Fooocus {studio_info.UPSTREAM_VERSION})")
    print("=" * 64)
    for ok, name, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}" + (f": {detail}" if detail else ""))
    print("-" * 64)
    missing = [name for name, present in packages.items() if not present]
    present = [name for name, present in packages.items() if present]
    print(f"[INFO] Python packages present: {', '.join(present) if present else '(none)'}")
    print(f"[INFO] Python packages missing: {', '.join(missing) if missing else '(none)'}")
    print(f"[INFO] Checkpoints in models/checkpoints: {', '.join(checkpoints) if checkpoints else '(none)'}")
    print(f"[INFO] Default preset model '{default_model}': "
          f"{'found' if default_model in checkpoints else 'not found'}")
    print(f"[INFO] Prompt expansion weights: {'found' if expansion_ready else 'not found (use --no-expansion)'}")
    if missing:
        print("[INFO] Install requirements_versions.txt before generating images.")
    print("-" * 64)
    failed = [name for ok, name, _ in checks if not ok]
    if failed:
        print(f"Offline self-test FAILED ({len(failed)} check(s)): {', '.join(failed)}")
        return 1
    print(f"Offline self-test passed ({len(checks)} checks). "
          "Model inference was NOT exercised; it needs PyTorch and downloaded weights.")
    return 0


def _configure_engine_args(args):
    """Apply engine-level CLI options (preset/CPU/VRAM) before config is imported."""
    import args_manager  # noqa: F401 - registers --preset and default engine args
    import ldm_patched.modules.args_parser as args_parser

    engine_argv = []
    if args.preset:
        engine_argv += ["--preset", args.preset]
    if args.cpu:
        # The engine treats --always-cpu and --always-low-vram as mutually exclusive.
        if args.low_vram:
            print("Note: --low-vram is ignored when --cpu is set.")
        engine_argv.append("--always-cpu")
    elif args.low_vram:
        engine_argv.append("--always-low-vram")
    if engine_argv:
        args_parser.args = args_parser.parser.parse_args(engine_argv)
        args_manager.args = args_parser.args
    args_parser.configured = True


def generate_image(
    prompt: str,
    negative_prompt: str = "",
    prompt_style: str = DEFAULT_STYLE,
    aspect_ratio: str = DEFAULT_RESOLUTION,
    performance: str | None = None,
    steps: int | None = None,
    cfg_scale: float | None = None,
    seed: int | None = None,
    output_path: str = DEFAULT_OUTPUT,
    use_expansion: bool = True,
    model_name: str | None = None,
    sampler_name: str | None = None,
    scheduler_name: str | None = None,
    tiled: bool = False,
):
    """Generate an SDXL image and return it as a ``PIL.Image``.

    Pipeline imports and model loading happen inside this function, so importing
    this module has no side effects. Call ``_configure_engine_args``-style engine
    options (or set them in ``ldm_patched.modules.args_parser``) before the first
    call if you need CPU/low-VRAM defaults.
    """
    try:
        width, height = studio.parse_resolution(aspect_ratio)
    except ValueError as exc:
        raise GenerationError(str(exc)) from None
    try:
        seed = studio.normalize_seed(seed)
        style_name = studio.resolve_style_name(prompt_style)
        output_file, output_format = studio.normalize_output_path(output_path)
    except ValueError as exc:
        raise GenerationError(str(exc)) from None
    if not isinstance(prompt, str) or prompt.strip() == "":
        raise GenerationError("Prompt must be a non-empty string.")
    if performance is not None:
        try:
            perf = studio_flags.Performance(performance)
        except ValueError:
            allowed = ", ".join(studio_flags.Performance.values())
            raise GenerationError(f"Unknown performance preset '{performance}'. Choose one of: {allowed}.") from None
    else:
        perf = None
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= DEFAULT_STEPS_LIMIT):
        raise GenerationError(f"Steps must be an integer between 1 and {DEFAULT_STEPS_LIMIT}.")

    print(f"\n{'=' * 50}")
    print(f"{studio_info.APP_NAME} {studio_info.VERSION}")
    print("Generating image with:")
    print(f"  Prompt: {prompt}")
    print(f"  Negative: {negative_prompt or '(none)'}")
    print(f"  Style: {style_name or 'None'}")
    print(f"  Resolution: {width}x{height}")
    print(f"  Seed: {seed}")
    print(f"{'=' * 50}\n")

    try:
        import torch
        from PIL import Image
        import modules.config as config
        import modules.default_pipeline as pipeline
        import modules.patch
        from modules.util import get_enabled_loras
    except ImportError as exc:
        raise GenerationError(
            f"Missing inference dependency: {exc}. Install requirements_versions.txt first "
            "(see README.md, Prerequisites)."
        ) from None
    except GenerationError:
        raise
    except Exception as exc:  # noqa: BLE001 - report runtime startup failures without a traceback
        raise GenerationError(
            f"Failed to initialise the inference runtime: {type(exc).__name__}: {exc}"
        ) from exc

    if perf is None:
        perf = studio_flags.Performance(config.default_performance)
    if steps is None:
        steps = perf.steps() or studio_flags.Steps.SPEED.value
    if cfg_scale is None:
        cfg_scale = float(config.default_cfg_scale)
    if not (isinstance(cfg_scale, (int, float)) and cfg_scale > 0):
        raise GenerationError("CFG scale must be a positive number.")
    sampler_name = sampler_name or config.default_sampler
    scheduler_name = scheduler_name or config.default_scheduler
    if sampler_name not in studio_flags.sampler_list:
        raise GenerationError(f"Unknown sampler '{sampler_name}'.")
    if scheduler_name not in studio_flags.scheduler_list:
        raise GenerationError(f"Unknown scheduler '{scheduler_name}'.")

    print(f"  Performance: {perf.value} ({steps} steps)")
    print(f"  CFG Scale: {cfg_scale}")
    print(f"  Sampler: {sampler_name} / {scheduler_name}")

    devices = [f"PyTorch {torch.__version__}"]
    devices.append("CUDA available" if torch.cuda.is_available() else "CUDA not available")
    if torch.cuda.is_available():
        devices.append(torch.cuda.get_device_name(0))
    print(f"  Runtime: {', '.join(devices)}")
    if not torch.cuda.is_available():
        print("  Note: no CUDA GPU detected; inference may be very slow or fail on CPU/MPS without tuning.")

    pid = os.getpid()
    if pid not in modules.patch.patch_settings:
        modules.patch.patch_settings[pid] = modules.patch.PatchSettings()

    config.update_files()
    resolved_model = model_name or config.default_base_model_name
    try:
        for folder in config.paths_checkpoints:
            studio.safe_join(folder, resolved_model)
    except ValueError:
        raise GenerationError(f"Unsafe model file name: '{resolved_model}'.") from None
    if resolved_model not in config.model_filenames:
        available = ", ".join(config.model_filenames) if config.model_filenames else "(none)"
        raise GenerationError(
            f"Model '{resolved_model}' was not found in {config.paths_checkpoints}. "
            f"Available checkpoints: {available}. Place an SDXL checkpoint (.safetensors) there "
            "or pass --model. No weights are bundled with this repository."
        )
    if config.default_refiner_model_name not in (None, "None") and config.default_refiner_model_name not in config.model_filenames:
        raise GenerationError(
            f"Refiner model '{config.default_refiner_model_name}' required by the active preset was not found in "
            f"{config.paths_checkpoints}. Available checkpoints: {', '.join(config.model_filenames) or '(none)'}."
        )

    expansion_text = None
    if use_expansion and prompt:
        print("Expanding prompt...")
        try:
            expansion_text = pipeline.expand_prompt(prompt, seed)
            if expansion_text:
                print(f"Expanded: {expansion_text}")
        except Exception as exc:  # noqa: BLE001 - expansion is optional
            expansion_text = None
            print(f"Warning: prompt expansion unavailable ({exc}). Continuing without prompt expansion; "
                  "pass --no-expansion to silence this.")

    workloads = studio.compose_prompt_workloads(
        prompt=prompt,
        negative_prompt=negative_prompt,
        style_name=style_name,
        expansion_text=expansion_text,
    )

    loras = get_enabled_loras(config.default_loras)
    perf_lora = perf.lora_filename()
    if perf_lora is not None:
        lora_found = any(os.path.isfile(os.path.join(folder, perf_lora)) for folder in config.paths_loras)
        if lora_found:
            loras.append((perf_lora, 1.0))
        else:
            print(f"Warning: performance preset '{perf.value}' is tuned for LoRA '{perf_lora}', "
                  f"which was not found in {config.paths_loras}. Continuing at {steps} steps without it; "
                  "quality may be reduced. See README.md (Performance presets).")

    print("Loading models...")
    pipeline.refresh_everything(
        refiner_model_name=config.default_refiner_model_name,
        base_model_name=resolved_model,
        loras=loras,
        vae_name=config.default_vae,
    )

    print("Encoding prompts...")
    positive_cond = pipeline.clip_encode(texts=workloads["positive"], pool_top_k=workloads["pool_top_k"])
    negative_cond = pipeline.clip_encode(texts=workloads["negative"], pool_top_k=len(workloads["negative"]))

    if config.default_refiner_model_name not in (None, "None"):
        switch = max(1, int(steps * float(config.default_refiner_switch)))
    else:
        switch = max(1, int(steps * 0.8))

    def callback(step, x0, x, total_steps, preview=None):
        print(f"Step {step}/{total_steps}")

    print("Generating image...")
    images = pipeline.process_diffusion(
        positive_cond=positive_cond,
        negative_cond=negative_cond,
        steps=steps,
        switch=switch,
        width=width,
        height=height,
        image_seed=seed,
        callback=callback,
        sampler_name=sampler_name,
        scheduler_name=scheduler_name,
        latent=None,
        denoise=1.0,
        tiled=tiled,
        cfg_scale=cfg_scale,
        refiner_swap_method="joint",
        disable_preview=True,
    )

    print("Converting to image...")
    img = Image.fromarray(images[0])

    parent = os.path.dirname(output_file)
    if parent:
        os.makedirs(parent, exist_ok=True)
    img.save(output_file, format=output_format)
    print(f"Image saved to: {output_file}")
    return img


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_styles:
        _print_styles()
        return 0
    if args.list_presets:
        return _print_presets()
    if args.self_test:
        return run_self_test()

    if args.preset is not None:
        if not studio.is_valid_preset_name(args.preset):
            parser.error(f"invalid --preset name '{args.preset}' (use letters, digits, '_', '-', '.')")
        if not os.path.isfile(os.path.join(ROOT, "presets", f"{args.preset}.json")):
            parser.error(f"preset '{args.preset}' not found in presets/ (run --list-presets)")
    try:
        studio.normalize_output_path(args.output)
        studio.resolve_style_name(args.style)
    except ValueError as exc:
        parser.error(str(exc))

    _configure_engine_args(args)
    if args.model is not None and not studio.is_safe_filename(args.model):
        parser.error(f"invalid --model file name '{args.model}' (pass a plain file name, not a path)")

    try:
        img = generate_image(
            prompt=args.prompt,
            negative_prompt=args.negative,
            prompt_style=args.style,
            aspect_ratio=args.resolution,
            performance=args.performance,
            steps=args.steps,
            cfg_scale=args.cfg,
            seed=args.seed,
            output_path=args.output,
            use_expansion=not args.no_expansion,
            model_name=args.model,
            sampler_name=args.sampler,
            scheduler_name=args.scheduler,
            tiled=args.tiled,
        )
    except GenerationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130

    print(f"\nFinal image size: {img.size[0]}x{img.size[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
