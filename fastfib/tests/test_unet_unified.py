from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from fastfib.models.unet import BaseUNetPath, DirectDeblurDecoder


def _base_args(
    model_ndim: int,
    *,
    condition_on_input_stats: bool = True,
) -> SimpleNamespace:
    _ = model_ndim
    return SimpleNamespace(
        chs_in=1,
        chs_out=1,
        chs_hidden=8,
        depth=2,
        kernel_size=3,
        condition_on_input_stats=condition_on_input_stats,
    )


def _deblur_decoder(
    base: BaseUNetPath,
    model_ndim: int,
    *,
    condition_on_input_stats: bool = True,
) -> DirectDeblurDecoder:
    sigma_max = [2, 2] if model_ndim == 2 else [6, 6, 6]
    return DirectDeblurDecoder(
        ndim=model_ndim,
        guide_channels=base.decoder_feature_channels,
        output_channels=1,
        kernel_size=3,
        sigma_max=sigma_max,
        condition_on_input_stats=condition_on_input_stats,
        base_hidden_channels=8,
    )


class SplitUNetPathTests(unittest.TestCase):
    def test_base_path_2d_shape_is_preserved(self) -> None:
        base = BaseUNetPath(_base_args(2), dim=2)
        x = torch.randn(2, 1, 64, 64)
        input_stats = torch.tensor([[100.0, 12.0], [140.0, 18.0]], dtype=torch.float32)

        y0, guides = base(x, input_stats=input_stats)

        self.assertEqual(tuple(y0.shape), tuple(x.shape))
        self.assertEqual(len(guides), 2)

    def test_base_path_3d_shape_is_preserved(self) -> None:
        base = BaseUNetPath(_base_args(3), dim=3)
        x = torch.randn(2, 1, 16, 32, 32)
        input_stats = torch.tensor([[100.0, 12.0], [140.0, 18.0]], dtype=torch.float32)

        y0, guides = base(x, input_stats=input_stats)

        self.assertEqual(tuple(y0.shape), tuple(x.shape))
        self.assertEqual(len(guides), 2)

    def test_deblur_decoder_uses_base_guides_and_preserves_shape(self) -> None:
        base = BaseUNetPath(_base_args(2), dim=2)
        deblur = _deblur_decoder(base, 2)
        x = torch.randn(2, 1, 64, 64)
        sigma = torch.tensor([[0.5, 1.0], [2.0, 0.25]], dtype=torch.float32)
        input_stats = torch.tensor([[100.0, 12.0], [140.0, 18.0]], dtype=torch.float32)

        _y0, guides = base(x, input_stats=input_stats)
        y_deblur = deblur([guide.detach() for guide in guides], sigma, input_stats=input_stats)

        self.assertEqual(tuple(y_deblur.shape), tuple(x.shape))

    def test_paths_use_layernorm_and_not_groupnorm(self) -> None:
        base = BaseUNetPath(_base_args(2), dim=2)
        deblur = _deblur_decoder(base, 2)
        modules = list(base.modules()) + list(deblur.modules())

        self.assertTrue(any(isinstance(m, nn.LayerNorm) for m in modules))
        self.assertFalse(any(isinstance(m, nn.GroupNorm) for m in modules))

    def test_base_path_raises_for_non_divisible_input_shape(self) -> None:
        base = BaseUNetPath(_base_args(2), dim=2)
        x = torch.randn(2, 1, 62, 64)  # depth=2 -> divisible by 4 is required

        with self.assertRaisesRegex(ValueError, "divisible by 4"):
            _ = base(
                x,
                input_stats=torch.tensor(
                    [[100.0, 12.0], [100.0, 12.0]],
                    dtype=torch.float32,
                ),
            )

    def test_deblur_decoder_requires_sigma_conditioning(self) -> None:
        base = BaseUNetPath(_base_args(2), dim=2)
        deblur = _deblur_decoder(base, 2)
        x = torch.randn(2, 1, 64, 64)
        input_stats = torch.tensor([[100.0, 12.0], [140.0, 18.0]], dtype=torch.float32)

        _y0, guides = base(x, input_stats=input_stats)
        with self.assertRaisesRegex(ValueError, "sigma conditioning tensor is required"):
            _ = deblur(guides, sigma=None, input_stats=input_stats)

    def test_base_path_requires_input_stats_conditioning(self) -> None:
        base = BaseUNetPath(_base_args(2), dim=2)
        x = torch.randn(2, 1, 64, 64)

        with self.assertRaisesRegex(ValueError, "input stats conditioning tensor is required"):
            _ = base(x, input_stats=None)

    def test_base_conditioning_is_zero_init_at_start(self) -> None:
        base = BaseUNetPath(_base_args(2), dim=2)
        base.zero_init_conditioning()
        x = torch.randn(2, 1, 64, 64)
        input_stats_a = torch.tensor([[100.0, 12.0], [120.0, 15.0]], dtype=torch.float32)
        input_stats_b = torch.tensor([[140.0, 18.0], [160.0, 20.0]], dtype=torch.float32)

        y0_a, _guides_a = base(x, input_stats=input_stats_a)
        y0_b, _guides_b = base(x, input_stats=input_stats_b)

        self.assertTrue(torch.allclose(y0_a, y0_b))

    def test_paths_can_disable_input_stats_conditioning(self) -> None:
        args = _base_args(2, condition_on_input_stats=False)
        base = BaseUNetPath(args, dim=2)
        deblur = _deblur_decoder(base, 2, condition_on_input_stats=False)
        x = torch.randn(2, 1, 64, 64)
        sigma = torch.tensor([[0.5, 1.0], [2.0, 0.25]], dtype=torch.float32)

        _y0, guides = base(x, input_stats=None)
        y_deblur = deblur(guides, sigma, input_stats=None)

        self.assertEqual(tuple(y_deblur.shape), tuple(x.shape))

    def test_deblur_decoder_output_shape_at_zero_sigma(self) -> None:
        base = BaseUNetPath(_base_args(2), dim=2)
        deblur = _deblur_decoder(base, 2)
        x = torch.randn(2, 1, 64, 64)
        sigma = torch.zeros(2, 2, dtype=torch.float32)
        input_stats = torch.tensor([[100.0, 12.0], [140.0, 18.0]], dtype=torch.float32)

        _y0, guides = base(x, input_stats=input_stats)
        y_deblur = deblur([guide.detach() for guide in guides], sigma, input_stats=input_stats)

        self.assertEqual(tuple(y_deblur.shape), tuple(x.shape))

    def test_deblur_decoder_does_not_backpropagate_into_base_guides(self) -> None:
        base = BaseUNetPath(_base_args(2), dim=2)
        deblur = _deblur_decoder(base, 2)
        x = torch.randn(2, 1, 64, 64)
        sigma = torch.tensor([[0.5, 1.0], [2.0, 0.25]], dtype=torch.float32)
        input_stats = torch.tensor([[100.0, 12.0], [140.0, 18.0]], dtype=torch.float32)

        _y0, guides = base(x, input_stats=input_stats)
        y_deblur = deblur([guide.detach() for guide in guides], sigma, input_stats=input_stats)
        y_deblur.sum().backward()

        base_grads = [param.grad for param in base.parameters()]
        self.assertTrue(all(grad is None or float(grad.abs().sum().item()) == 0.0 for grad in base_grads))
        self.assertIsNotNone(deblur.out_conv.bias.grad)
        self.assertGreater(float(deblur.out_conv.bias.grad.abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
