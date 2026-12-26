"""Offline unit tests for pure helpers and CLI inspection modes.

Run with:  python -m unittest discover -s tests -v
No GPU, torch or model weights are required.
"""

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules import sdxl_styles, studio  # noqa: E402
from modules.model_loader import download_target_path  # noqa: E402


class ResolutionTests(unittest.TestCase):
    def test_valid_formats(self):
        self.assertEqual(studio.parse_resolution("1152*896"), (1152, 896))
        self.assertEqual(studio.parse_resolution("1024x1024"), (1024, 1024))
        self.assertEqual(studio.parse_resolution(" 896 X 1152 "), (896, 1152))
        self.assertEqual(studio.parse_resolution("704 1408"), (704, 1408))
        self.assertEqual(studio.format_resolution(1152, 896), "1152*896")

    def test_invalid_values(self):
        for bad in ("", "   ", "1152", "1152*896*64", "0*0", "64*32", "65*64", "1153*896", "99999*64", "a*b", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    studio.parse_resolution(bad)


class SeedTests(unittest.TestCase):
    def test_explicit_seed(self):
        self.assertEqual(studio.normalize_seed(0), 0)
        self.assertEqual(studio.normalize_seed(studio.MAX_SEED), studio.MAX_SEED)

    def test_random_seed_is_deterministic_with_rng(self):
        self.assertEqual(
            studio.normalize_seed(None, random.Random(123)),
            studio.normalize_seed(None, random.Random(123)),
        )
        self.assertTrue(0 <= studio.normalize_seed(None, random.Random(1)) <= studio.MAX_SEED)

    def test_invalid_seed(self):
        for bad in (-1, studio.MAX_SEED + 1, "5", 1.5, True, False):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    studio.normalize_seed(bad)


class PathSafetyTests(unittest.TestCase):
    def setUp(self):
        self.base = os.path.join(ROOT, "models")

    def test_safe_join_allows_nested_relative_paths(self):
        self.assertEqual(
            studio.safe_join(self.base, "checkpoints"),
            os.path.realpath(os.path.join(self.base, "checkpoints")),
        )
        self.assertEqual(
            studio.safe_join(self.base, "loras/detail.safetensors"),
            os.path.realpath(os.path.join(self.base, "loras", "detail.safetensors")),
        )

    def test_safe_join_blocks_escapes(self):
        for bad in ("", " ", ".", "..", "../x", "a/../../x", "/etc/passwd", "\\\\server\\share", "C:\\Windows\\win.ini", "C:relative", "a\x00b"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    studio.safe_join(self.base, bad)

    def test_is_safe_filename(self):
        self.assertTrue(studio.is_safe_filename("juggernautXL_v8Rundiffusion.safetensors"))
        for bad in ("", ".", "..", "a/b", "a\\b", "C:model", "bad\x00name", " lead", "trail ", "tab\tname"):
            with self.subTest(bad=bad):
                self.assertFalse(studio.is_safe_filename(bad))

    def test_preset_name_validation(self):
        for good in ("default", "playground_v2.5", "my-preset"):
            self.assertTrue(studio.is_valid_preset_name(good))
        for bad in ("", "..", "../default", "a/b", "a\\b", ".hidden", "a" * 80, None):
            self.assertFalse(studio.is_valid_preset_name(bad))


class OutputPathTests(unittest.TestCase):
    def test_extension_default_and_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, fmt = studio.normalize_output_path("art", cwd=tmp)
            self.assertEqual(path, os.path.join(os.path.abspath(tmp), "art.png"))
            self.assertEqual(fmt, "PNG")
            path, fmt = studio.normalize_output_path("nested/photo.JPG", cwd=tmp)
            self.assertEqual(fmt, "JPEG")
            self.assertTrue(path.endswith("photo.JPG"))
            _, fmt = studio.normalize_output_path("pic.webp", cwd=tmp)
            self.assertEqual(fmt, "WEBP")

    def test_invalid_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad in ("", "  ", "image.gif", "image.bmp", tmp):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        studio.normalize_output_path(bad, cwd=tmp)


class DownloadSafetyTests(unittest.TestCase):
    HF_URL = "https://huggingface.co/lllyasviel/misc/resolve/main/fooocus_upscaler_s409985e5.bin"

    def test_validate_url(self):
        self.assertEqual(studio.validate_download_url(self.HF_URL), self.HF_URL)
        self.assertTrue(studio.validate_download_url("http://example.com/model.safetensors").startswith("http://"))
        for bad in ("", "file:///etc/passwd", "ftp://example.com/a", "https://user:pw@example.com/a", "https:///nohost", "not a url", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    studio.validate_download_url(bad)

    def test_mirror(self):
        self.assertEqual(studio.resolve_mirror_url(None), "https://huggingface.co")
        self.assertEqual(studio.resolve_mirror_url(""), "https://huggingface.co")
        self.assertEqual(studio.resolve_mirror_url("https://hf-mirror.com/"), "https://hf-mirror.com")
        self.assertEqual(
            studio.apply_mirror(self.HF_URL, "https://hf-mirror.com"),
            "https://hf-mirror.com/lllyasviel/misc/resolve/main/fooocus_upscaler_s409985e5.bin",
        )
        self.assertEqual(
            studio.apply_mirror("https://example.com/weights.bin", "https://hf-mirror.com"),
            "https://example.com/weights.bin",
        )
        for bad in ("file:///tmp/mirror", "https://mirror.example.com/sub", "https://mirror.example.com/?a=1", "https://user:pw@mirror.example.com"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    studio.resolve_mirror_url(bad)

    def test_download_target_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = download_target_path(tmp, self.HF_URL)
            self.assertEqual(target, os.path.realpath(os.path.join(tmp, "fooocus_upscaler_s409985e5.bin")))
            with self.assertRaises(ValueError):
                download_target_path(tmp, self.HF_URL, "../escape.bin")
            with self.assertRaises(ValueError):
                download_target_path(tmp, "file:///etc/passwd", "passwd")


class StyleAndPromptTests(unittest.TestCase):
    def test_styles_loaded(self):
        self.assertGreater(len(sdxl_styles.styles), 100)
        self.assertIn("Fooocus Sharp", sdxl_styles.styles)
        self.assertIn("SAI Photographic", sdxl_styles.styles)
        self.assertEqual(sdxl_styles.fooocus_expansion, "Fooocus V2")
        self.assertIn("None", ["None", *sdxl_styles.legal_style_names])

    def test_apply_style(self):
        positive, negative, has_prompt = sdxl_styles.apply_style("Fooocus Sharp", positive="a red fox")
        self.assertTrue(has_prompt)
        self.assertTrue(any("a red fox" in line for line in positive))
        self.assertIsInstance(negative, list)
        with self.assertRaises(KeyError):
            sdxl_styles.apply_style("Definitely Not A Style", positive="x")

    def test_resolve_style_name(self):
        self.assertIsNone(studio.resolve_style_name(None))
        self.assertIsNone(studio.resolve_style_name("None"))
        self.assertEqual(studio.resolve_style_name("Fooocus V2"), "Fooocus V2")
        picked = studio.resolve_style_name("random", random.Random(42))
        self.assertIn(picked, sdxl_styles.styles)
        self.assertEqual(picked, studio.resolve_style_name("random", random.Random(42)))
        with self.assertRaises(ValueError):
            studio.resolve_style_name("No Such Style")

    def test_compose_plain(self):
        result = studio.compose_prompt_workloads("a red fox", "blurry", "None")
        self.assertEqual(result["positive"], ["a red fox"])
        self.assertEqual(result["negative"], ["blurry"])
        self.assertEqual(result["pool_top_k"], 1)
        self.assertIsNone(result["style"])

    def test_compose_with_style_and_expansion(self):
        result = studio.compose_prompt_workloads("a red fox", "blurry", "Fooocus Sharp", expansion_text="highly detailed")
        self.assertEqual(result["style"], "Fooocus Sharp")
        self.assertEqual(result["pool_top_k"], len(result["positive"]) - 1)
        self.assertEqual(result["positive"][-1], "highly detailed")
        self.assertTrue(any("a red fox" in line for line in result["positive"][:-1]))
        self.assertTrue(any("blurry" in line for line in result["negative"]))

    def test_compose_empty_and_unknown(self):
        result = studio.compose_prompt_workloads("", "", "None")
        self.assertEqual(result["positive"], [""])
        self.assertEqual(result["negative"], [""])
        with self.assertRaises(ValueError):
            studio.compose_prompt_workloads("x", "", "Unknown Style")


class PresetAndInventoryTests(unittest.TestCase):
    def test_bundled_presets_are_valid(self):
        presets, errors = studio.load_preset_files(os.path.join(ROOT, "presets"))
        self.assertEqual(errors, [])
        self.assertIn("default", presets)
        self.assertGreaterEqual(len(presets), 6)

    def test_validate_preset_data_reports_problems(self):
        bad = {
            "default_model": "",
            "default_styles": ["Fooocus Sharp", "Not A Real Style"],
            "default_aspect_ratio": "not-a-resolution",
            "default_performance": "Ludicrous Speed",
            "checkpoint_downloads": {"../evil.bin": "file:///tmp/evil"},
        }
        errors = studio.validate_preset_data(bad, source="bad.json")
        joined = "\n".join(errors)
        self.assertIn("default_model", joined)
        self.assertIn("Not A Real Style", joined)
        self.assertIn("Invalid resolution", joined)
        self.assertIn("Ludicrous Speed", joined)
        self.assertIn("unsafe checkpoint file name", joined)
        self.assertIn("Unsupported download URL scheme", joined)

    def test_expansion_weights_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(studio.expansion_weights_present(tmp))
            self.assertFalse(studio.expansion_weights_present(os.path.join(tmp, "missing")))
            open(os.path.join(tmp, "config.json"), "w").close()
            self.assertFalse(studio.expansion_weights_present(tmp))
            with open(os.path.join(tmp, "model.safetensors"), "wb") as handle:
                handle.write(b"stub")
            self.assertTrue(studio.expansion_weights_present(tmp))

    def test_find_model_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "nested"))
            for rel in ("a.safetensors", "nested/b.ckpt", "notes.txt", "c.bin"):
                with open(os.path.join(tmp, rel), "wb") as handle:
                    handle.write(b"x")
            self.assertEqual(studio.find_model_files(tmp), ["a.safetensors", "c.bin", "nested/b.ckpt"])
            self.assertEqual(studio.find_model_files(os.path.join(tmp, "missing")), [])


class EngineArgsTests(unittest.TestCase):
    def test_engine_flags_are_forwarded(self):
        import args_manager
        import generate_image
        import ldm_patched.modules.args_parser as args_parser

        parser = generate_image.build_parser()
        args = parser.parse_args(["-p", "x", "--cpu", "--low-vram", "--preset", "anime"])
        generate_image._configure_engine_args(args)
        self.assertEqual(args_manager.args.always_cpu, -1)
        self.assertFalse(args_manager.args.always_low_vram)
        self.assertEqual(args_manager.args.preset, "anime")
        self.assertIs(args_manager.args, args_parser.args)
        self.assertTrue(args_parser.configured)

    def test_low_vram_flag_without_cpu(self):
        import args_manager
        import generate_image

        parser = generate_image.build_parser()
        args = parser.parse_args(["-p", "x", "--low-vram"])
        generate_image._configure_engine_args(args)
        self.assertTrue(args_manager.args.always_low_vram)
        self.assertFalse(args_manager.args.always_cpu)


class CliTests(unittest.TestCase):
    def run_cli(self, *args, cwd=None, timeout=60):
        return subprocess.run(
            [sys.executable, os.path.join(ROOT, "generate_image.py"), *args],
            cwd=cwd or ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def test_help_and_version(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Local Image Studio", result.stdout)
        self.assertIn("--self-test", result.stdout)
        result = self.run_cli("--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Local Image Studio", result.stdout)

    def test_list_styles(self):
        result = self.run_cli("--list-styles")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Fooocus Sharp", result.stdout)
        self.assertIn("SAI Photographic", result.stdout)

    def test_list_presets(self):
        result = self.run_cli("--list-presets")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("default", result.stdout)
        self.assertNotIn("Preset validation errors", result.stdout)

    def test_self_test_passes(self):
        result = self.run_cli("--self-test")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Offline self-test passed", result.stdout)
        self.assertNotIn("[FAIL]", result.stdout)

    def test_invalid_arguments_are_rejected_before_importing_torch(self):
        for args in (["-r", "1153*896"], ["-s", "No Such Style"], ["-o", "image.gif"], ["--preset", "../default"],
                     ["--model", "../model.safetensors"], ["--steps", "0"]):
            with self.subTest(args=args):
                result = self.run_cli("-p", "x", *args)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)

    def test_generation_without_weights_fails_cleanly(self):
        try:
            import torch  # noqa: F401
            torch_available = True
        except Exception:
            torch_available = False
        checkpoints = studio.find_model_files(os.path.join(ROOT, "models", "checkpoints"))
        if torch_available and checkpoints:
            self.skipTest("torch and checkpoints are installed; refusing to run real inference from unit tests")

        tracked = [os.path.join(ROOT, "config.txt"), os.path.join(ROOT, "config_modification_tutorial.txt")]
        existed = {path: os.path.exists(path) for path in tracked}
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_cli("-p", "a red fox", "--no-expansion", "-o", os.path.join(tmp, "out.png"), cwd=tmp, timeout=120)
            self.assertFalse(os.path.exists(os.path.join(tmp, "out.png")))
        for path, before in existed.items():
            if not before and os.path.exists(path):
                os.remove(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertTrue(
            "Missing inference dependency" in result.stderr or "was not found in" in result.stderr,
            result.stderr,
        )


if __name__ == "__main__":
    unittest.main()
