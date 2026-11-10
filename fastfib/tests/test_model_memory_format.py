from __future__ import annotations

import unittest

import torch
from omegaconf import OmegaConf

from fastfib.models.models import get_base_model, get_deblur_model, get_input_memory_format


def _build_cfg(
    model_ndim: int,
    *,
    channels_last_3d: bool = False,
    fourier_blur_pad_sigma: int = 5,
):
    sigma_max = [0, 0] if model_ndim == 2 else [0, 0, 0]
    return OmegaConf.create(
        {
            "model_ndim": model_ndim,
            "train": {
                "mixed_precision": False,
                "channels_last_3d": channels_last_3d,
            },
            "train_deblur": {
                "mixed_precision": False,
                "channels_last_3d": channels_last_3d,
                "fourier_blur_pad_sigma": fourier_blur_pad_sigma,
                "sigma_max": sigma_max,
            },
            "model": {
                "condition_on_input_stats": True,
                "chs_hidden": 8,
                "chs_in": 1,
                "chs_out": 1,
                "depth": 2,
                "kernel_size": 3,
            },
        }
    )


def _base(cfg):
    """The base model of ``cfg``'s network and train settings (the network is passed explicitly)."""
    return get_base_model(
        cfg.model_ndim,
        dict(cfg.model),
        device="cpu",
        world_size=1,
        compile=False,
        channels_last_3d=bool(cfg.train.channels_last_3d),
    )


def _deblur(cfg):
    return get_deblur_model(
        cfg.model_ndim,
        dict(cfg.model),
        list(cfg.train_deblur.sigma_max),
        device="cpu",
        world_size=1,
        compile=False,
        fourier_blur_pad_sigma=int(cfg.train_deblur.fourier_blur_pad_sigma),
        channels_last_3d=bool(cfg.train_deblur.channels_last_3d),
    )


class ModelMemoryFormatTests(unittest.TestCase):
    def test_get_input_memory_format_is_channels_last_for_2d(self) -> None:
        self.assertIs(get_input_memory_format(2), torch.channels_last)

    def test_get_input_memory_format_is_none_for_3d_by_default(self) -> None:
        self.assertIsNone(get_input_memory_format(3, channels_last_3d=False))

    def test_get_input_memory_format_is_channels_last_3d_when_enabled(self) -> None:
        self.assertIs(
            get_input_memory_format(3, channels_last_3d=True),
            torch.channels_last_3d,
        )

    def test_get_base_model_applies_channels_last_layout_in_2d(self) -> None:
        cfg = _build_cfg(model_ndim=2)
        model = _base(cfg)

        out_conv_weight = model.network.out_conv.weight
        self.assertEqual(tuple(out_conv_weight.shape), (1, 8, 1, 1))
        self.assertEqual(tuple(out_conv_weight.stride()), (8, 1, 8, 8))

    def test_get_base_model_applies_channels_last_3d_layout_when_enabled(self) -> None:
        cfg = _build_cfg(model_ndim=3, channels_last_3d=True)
        model = _base(cfg)

        out_conv_weight = model.network.out_conv.weight
        self.assertEqual(tuple(out_conv_weight.shape), (1, 8, 1, 1, 1))
        self.assertEqual(tuple(out_conv_weight.stride()), (8, 1, 8, 8, 8))

    def test_deblur_blur_kernel_uses_compilable_path(self) -> None:
        cfg = _build_cfg(model_ndim=3)
        cfg.train_deblur.sigma_max = [2, 2, 2]
        model = _deblur(cfg)

        self.assertTrue(callable(model.blur_kernel._apply_fourier_blur))

    def test_base_model_forward_features_returns_output_and_guides(self) -> None:
        cfg = _build_cfg(model_ndim=2)
        model = _base(cfg)

        x = torch.randn(2, 1, 16, 16)
        input_stats = torch.tensor([[100.0, 12.0], [110.0, 14.0]], dtype=torch.float32)
        y0, guides = model(x, input_stats=input_stats, return_features=True)

        self.assertEqual(tuple(y0.shape), tuple(x.shape))
        self.assertEqual(len(guides), cfg.model.depth)

    def test_base_model_requires_input_stats_when_conditioning_enabled(self) -> None:
        cfg = _build_cfg(model_ndim=2)
        model = _base(cfg)

        x = torch.randn(2, 1, 16, 16)
        with self.assertRaisesRegex(ValueError, "input stats conditioning tensor is required"):
            _ = model(x)

    def test_deblur_output_conv_uses_normal_initialization(self) -> None:
        cfg = _build_cfg(model_ndim=2)
        cfg.train_deblur.sigma_max = [2, 2]
        model = _deblur(cfg)

        out_conv = model.decoder.out_conv
        self.assertGreater(float(out_conv.weight.abs().max().item()), 0.0)
        cond_proj = model.decoder.final_conv.block2.cond_proj.weight
        self.assertGreater(float(cond_proj.abs().max().item()), 0.0)

    def test_deblur_forward_requires_sigma(self) -> None:
        cfg = _build_cfg(model_ndim=2)
        cfg.train_deblur.sigma_max = [2, 2]
        base = _base(cfg)
        deblur = _deblur(cfg)

        x = torch.randn(2, 1, 16, 16)
        input_stats = torch.tensor([[100.0, 12.0], [110.0, 14.0]], dtype=torch.float32)
        _y0, guides = base(x, input_stats=input_stats, return_features=True)
        with self.assertRaisesRegex(ValueError, "sigma conditioning tensor is required"):
            _ = deblur(guides, sigma=None, input_stats=input_stats)

    def test_deblur_forward_accepts_per_sample_runtime_sigma_2d(self) -> None:
        cfg = _build_cfg(model_ndim=2)
        cfg.train_deblur.sigma_max = [2, 2]
        base = _base(cfg)
        deblur = _deblur(cfg)

        x = torch.randn(3, 1, 16, 16)
        sigma = torch.tensor(
            [
                [0.0, 0.0],
                [0.5, 1.0],
                [2.0, 0.25],
            ],
            dtype=torch.float32,
        )
        input_stats = torch.tensor(
            [
                [100.0, 12.0],
                [110.0, 14.0],
                [130.0, 16.0],
            ],
            dtype=torch.float32,
        )
        _y0, guides = base(x, input_stats=input_stats, return_features=True)
        y = deblur(guides, sigma=sigma, input_stats=input_stats)
        y_blur = deblur.apply_blur_kernel(y, sigma)

        self.assertEqual(tuple(y.shape), (3, 1, 16, 16))
        self.assertEqual(tuple(y_blur.shape), (3, 1, 16, 16))
        self.assertTrue(torch.allclose(y[0], y_blur[0]))

    def test_deblur_forward_can_disable_input_stats_conditioning(self) -> None:
        cfg = _build_cfg(model_ndim=2)
        cfg.model.condition_on_input_stats = False
        cfg.train_deblur.sigma_max = [2, 2]
        base = _base(cfg)
        deblur = _deblur(cfg)

        x = torch.randn(1, 1, 16, 16)
        sigma = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
        _y0, guides = base(x, input_stats=None, return_features=True)
        y = deblur(guides, sigma=sigma, input_stats=None)

        self.assertEqual(tuple(y.shape), tuple(x.shape))

    def test_blur_2d_preserves_identity_at_zero_sigma(self) -> None:
        cfg = _build_cfg(model_ndim=2)
        cfg.train_deblur.sigma_max = [2, 2]
        model = _deblur(cfg)

        x = torch.randn(2, 1, 16, 16)
        sigma = torch.zeros(2, 2, dtype=torch.float32)
        y = model.apply_blur_kernel(x, sigma)

        torch.testing.assert_close(y, x)

    def test_blur_3d_preserves_identity_at_zero_sigma(self) -> None:
        cfg = _build_cfg(model_ndim=3)
        cfg.train_deblur.sigma_max = [2, 2, 2]
        model = _deblur(cfg)

        x = torch.randn(2, 1, 8, 8, 8)
        sigma = torch.zeros(2, 3, dtype=torch.float32)
        y = model.apply_blur_kernel(x, sigma)

        torch.testing.assert_close(y, x)


if __name__ == "__main__":
    unittest.main()
