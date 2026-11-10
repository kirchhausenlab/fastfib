from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf
import torch

from fastfib.run.megacache import (
    compute_model_signature,
    compute_shape_signature,
    initialize_task_megacache,
    megacache_shape_path,
    prepare_model_cache_dir,
    resolve_compile_components,
)


def _build_cfg(*, fourier_blur_pad_sigma: int = 5, inference_sigma=None):
    data = {
        "model_ndim": 3,
        "model": {
            "condition_on_input_stats": True,
            "chs_hidden": 8,
            "chs_in": 1,
            "chs_out": 1,
            "depth": 2,
            "kernel_size": 3,
        },
        "train_deblur": {
            "compile": True,
            "enable_megacache": True,
            "sigma_max": [6, 6, 6],
            "fourier_blur_pad_sigma": fourier_blur_pad_sigma,
        },
    }
    if inference_sigma is not None:
        data["inference"] = {"sigma": inference_sigma}
    return OmegaConf.create(data)


MODEL = {"network": {"chs_hidden": 8, "depth": 2}, "sigma_max": [6, 6, 6]}


class MegaCacheIsolationTests(unittest.TestCase):
    def test_inference_init_does_not_delete_train_mode_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_root = Path(tmpdir) / "megacache"

            prepare_model_cache_dir(
                cache_root,
                "train_signature",
                {"mode": "train"},
                mode="train",
            )
            train_blob = megacache_shape_path(cache_root, "train", "shape_train")
            train_blob.parent.mkdir(parents=True, exist_ok=True)
            train_blob.write_bytes(b"train")

            status = prepare_model_cache_dir(
                cache_root,
                "inference_signature",
                {"mode": "inference"},
                mode="inference",
            )

            self.assertEqual(status, "created")
            self.assertTrue(train_blob.exists())
            self.assertTrue((cache_root / "train" / "model_signature.json").exists())
            self.assertTrue((cache_root / "inference" / "model_signature.json").exists())

    def test_a_folder_that_is_not_a_cache_is_never_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_root = Path(tmpdir) / "my_folder"
            (cache_root / "train").mkdir(parents=True)
            (cache_root / "train" / "results.csv").write_text("kept")

            with self.assertRaisesRegex(FileExistsError, "is not a FastFIB compile cache"):
                prepare_model_cache_dir(cache_root, "signature", {"mode": "train"}, mode="train")
            self.assertEqual((cache_root / "train" / "results.csv").read_text(), "kept")
            self.assertFalse((cache_root / "train" / "model_signature.json").exists())

            # An empty folder is taken over.
            (cache_root / "inference").mkdir()
            status = prepare_model_cache_dir(cache_root, "signature", {"mode": "inference"}, mode="inference")
            self.assertEqual(status, "created")
            self.assertTrue((cache_root / "inference" / "model_signature.json").exists())

    def test_signature_reset_is_scoped_to_single_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_root = Path(tmpdir) / "megacache"

            prepare_model_cache_dir(
                cache_root,
                "train_signature_v1",
                {"mode": "train"},
                mode="train",
            )
            prepare_model_cache_dir(
                cache_root,
                "inference_signature",
                {"mode": "inference"},
                mode="inference",
            )

            train_blob = megacache_shape_path(cache_root, "train", "shape_train")
            infer_blob = megacache_shape_path(cache_root, "inference", "shape_inference")
            train_blob.parent.mkdir(parents=True, exist_ok=True)
            infer_blob.parent.mkdir(parents=True, exist_ok=True)
            train_blob.write_bytes(b"train")
            infer_blob.write_bytes(b"inference")

            status = prepare_model_cache_dir(
                cache_root,
                "train_signature_v2",
                {"mode": "train"},
                mode="train",
            )

            self.assertEqual(status, "reset")
            self.assertFalse(train_blob.exists())
            self.assertTrue(infer_blob.exists())
            self.assertTrue((cache_root / "inference" / "model_signature.json").exists())

    def test_compile_state_is_part_of_model_signature(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = OmegaConf.create({"model": {"chs_hidden": 8}})
            models_dir = Path(tmpdir) / "models"
            models_dir.mkdir()

            compiled_signature, compiled_payload = compute_model_signature(
                cfg,
                "cpu",
                models_dir,
                model=MODEL,
                compiled_components={"model": True},
            )
            eager_signature, eager_payload = compute_model_signature(
                cfg,
                "cpu",
                models_dir,
                model=MODEL,
                compiled_components={"model": False},
            )

            self.assertNotEqual(compiled_signature, eager_signature)
            self.assertTrue(compiled_payload["compile"])
            self.assertFalse(eager_payload["compile"])

    def test_compile_component_is_resolved(self) -> None:
        section = OmegaConf.create({"compile": True})

        self.assertEqual(
            resolve_compile_components(section),
            {"model": True},
        )

    def test_deblur_compile_enables_megacache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            cfg = _build_cfg()
            cfg.train_deblur.megacache_dir = str(tmp_path / "megacache")
            models_dir = tmp_path / "models"
            models_dir.mkdir()
            messages = []
            owner = SimpleNamespace(
                rank=0,
                world_size=1,
                device="cpu",
                log=messages.append,
            )

            initialize_task_megacache(
                owner,
                cfg=cfg,
                section=cfg.train_deblur,
                run_dir=tmp_path / "train_deblur",
                mode="train_deblur",
                model=MODEL,
                models_dir=models_dir,
            )

            self.assertTrue(owner.megacache_enabled)
            self.assertEqual(
                owner.megacache_compile_components,
                {"model": True},
            )
            self.assertTrue((tmp_path / "megacache" / "train_deblur" / "model_signature.json").exists())
            self.assertTrue(messages)

    def test_megacache_disables_when_all_compile_components_are_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _build_cfg()
            cfg.train_deblur.compile = False
            messages = []
            owner = SimpleNamespace(
                rank=0,
                world_size=1,
                device="cpu",
                log=messages.append,
            )

            initialize_task_megacache(
                owner,
                cfg=cfg,
                section=cfg.train_deblur,
                run_dir=Path(tmpdir) / "train_deblur",
                mode="train_deblur",
                model=MODEL,
                models_dir=Path(tmpdir) / "models",
            )

            self.assertFalse(owner.megacache_enabled)
            self.assertEqual(
                owner.megacache_compile_components,
                {"model": False},
            )
            self.assertEqual(messages, [])

    def test_compile_components_are_part_of_model_signature(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _build_cfg()
            models_dir = Path(tmpdir) / "models"
            models_dir.mkdir()

            compiled_signature, compiled_payload = compute_model_signature(
                cfg,
                "cpu",
                models_dir,
                model=MODEL,
                compiled_components={"model": True},
                mode="train_deblur",
            )
            eager_signature, eager_payload = compute_model_signature(
                cfg,
                "cpu",
                models_dir,
                model=MODEL,
                compiled_components={"model": False},
                mode="train_deblur",
            )

            self.assertNotEqual(compiled_signature, eager_signature)
            self.assertEqual(
                compiled_payload["compiled_components"],
                {"model": True},
            )
            self.assertIn("deblur", compiled_payload["cache_config"])
            self.assertNotIn("deblur", eager_payload["cache_config"])

    def test_deblur_model_settings_are_part_of_model_signature(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir) / "models"
            models_dir.mkdir()

            signature_a, _payload_a = compute_model_signature(
                _build_cfg(fourier_blur_pad_sigma=5),
                "cpu",
                models_dir,
                model=MODEL,
                compiled_components={"model": True},
                mode="train_deblur",
            )
            signature_b, payload_b = compute_model_signature(
                _build_cfg(fourier_blur_pad_sigma=6),
                "cpu",
                models_dir,
                model=MODEL,
                compiled_components={"model": True},
                mode="train_deblur",
            )

            self.assertNotEqual(signature_a, signature_b)
            self.assertEqual(
                payload_b["cache_config"]["deblur"]["fourier_blur_pad_sigma"],
                6,
            )

    def test_inference_signature_distinguishes_base_and_deblur_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir) / "models"
            models_dir.mkdir()

            base_signature, base_payload = compute_model_signature(
                _build_cfg(inference_sigma=[0, 0, 0]),
                "cpu",
                models_dir,
                model=MODEL,
                compiled_components={"model": True},
                mode="inference",
            )
            deblur_signature, deblur_payload = compute_model_signature(
                _build_cfg(inference_sigma=[1, 0, 0]),
                "cpu",
                models_dir,
                model=MODEL,
                compiled_components={"model": True},
                mode="inference",
            )

            self.assertNotEqual(base_signature, deblur_signature)
            self.assertFalse(base_payload["cache_config"]["inference_uses_deblur"])
            self.assertTrue(deblur_payload["cache_config"]["inference_uses_deblur"])
            self.assertIn("deblur", deblur_payload["cache_config"])

    def test_shape_signature_includes_strides(self) -> None:
        tensor = torch.empty((2, 2, 4, 4, 4), dtype=torch.float16)
        channels_last = tensor.contiguous(memory_format=torch.channels_last_3d)

        contiguous_signature, contiguous_payload = compute_shape_signature(
            tensor,
            mixed_precision=True,
        )
        channels_last_signature, channels_last_payload = compute_shape_signature(
            channels_last,
            mixed_precision=True,
        )

        self.assertNotEqual(contiguous_signature, channels_last_signature)
        self.assertNotEqual(contiguous_payload["stride"], channels_last_payload["stride"])

    def test_model_signature_needs_no_model_section_and_follows_the_model(self) -> None:
        """Fine-tune and inference configs take the network from the checkpoint records."""
        cfg = OmegaConf.create({"model_ndim": 3, "finetune": {"base": {"compile": True}}})
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir) / "models"
            models_dir.mkdir()

            def signature(model):
                return compute_model_signature(cfg, "cpu", models_dir, model=model, mode="finetune_base")[0]

            one = signature({"network": {"chs_hidden": 8}})
            self.assertEqual(one, signature({"network": {"chs_hidden": 8}}))
            self.assertNotEqual(one, signature({"network": {"chs_hidden": 16}}))
            self.assertNotEqual(
                signature({"network": {"chs_hidden": 8}, "sigma_max": [6, 6, 6]}),
                signature({"network": {"chs_hidden": 8}, "sigma_max": [4, 4, 4]}),
            )


if __name__ == "__main__":
    unittest.main()
