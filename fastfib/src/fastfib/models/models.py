from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from fastfib.models.blur import BlurKernel
from fastfib.models.unet import BaseUNetPath, DirectDeblurDecoder


def get_input_memory_format(model_ndim: int, *, channels_last_3d: bool = False):
    # 2D training can hit DDP bucket/grad stride mismatches unless layout is explicit.
    ndim = int(model_ndim)
    if ndim == 2:
        return torch.channels_last
    if ndim == 3 and bool(channels_last_3d):
        return torch.channels_last_3d
    return None


def _model_args(network: dict):
    return SimpleNamespace(**network)


def _base_decoder_feature_channels(network: dict) -> list[int]:
    hidden = int(network["chs_hidden"])
    depth = int(network["depth"])
    channels = [hidden * (2**d) for d in range(depth + 1)]
    return list(reversed(channels[:-1]))


def _init_common_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.LayerNorm):
        nn.init.constant_(module.bias, 0)
        nn.init.constant_(module.weight, 1.0)


class BaseDenoiser(nn.Module):
    """The base denoiser of ``network`` (a record's network, see ``models/record.py``)."""

    def __init__(self, model_ndim: int, network: dict):
        super().__init__()
        self.model_ndim = int(model_ndim)
        self.condition_on_input_stats = bool(network["condition_on_input_stats"])
        self.network = BaseUNetPath(_model_args(network), dim=self.model_ndim)
        self.apply(_init_common_weights)
        self.network.zero_init_conditioning()

    def forward_features(self, x, input_stats=None):
        if not self.condition_on_input_stats:
            input_stats = None
        return self.network(x, input_stats=input_stats)

    def forward(self, x, input_stats=None, return_features: bool = False):
        y0, decoder_features = self.forward_features(x, input_stats=input_stats)
        if return_features:
            return y0, decoder_features
        return y0


class DeblurModel(nn.Module):
    """The deblur decoder on top of the base network ``network``, for blur up to ``sigma_max``."""

    def __init__(self, model_ndim: int, network: dict, sigma_max, *, fourier_blur_pad_sigma: int = 5):
        super().__init__()
        self.model_ndim = int(model_ndim)
        sigma_max = [float(v) for v in sigma_max]
        self.blur_kernel = BlurKernel(
            model_ndim=self.model_ndim,
            sigma_max=sigma_max,
            fourier_blur_pad_sigma=int(fourier_blur_pad_sigma),
        )
        self.sigma_max = self.blur_kernel.sigma_max
        self.condition_on_input_stats = bool(network["condition_on_input_stats"])
        self.decoder = DirectDeblurDecoder(
            ndim=self.model_ndim,
            guide_channels=_base_decoder_feature_channels(network),
            output_channels=int(network["chs_out"]),
            kernel_size=int(network["kernel_size"]),
            sigma_max=sigma_max,
            condition_on_input_stats=self.condition_on_input_stats,
            base_hidden_channels=int(network["chs_hidden"]),
        )
        self.apply(_init_common_weights)

    def forward(self, decoder_features, sigma, input_stats=None):
        if not self.condition_on_input_stats:
            input_stats = None
        return self.decoder(decoder_features, sigma, input_stats=input_stats)

    def apply_blur_kernel(self, rec, sigma):
        return self.blur_kernel(rec, sigma)


def _prepare_model(
    model: nn.Module,
    *,
    device,
    world_size: int,
    compile: bool,
    channels_last_3d: bool,
):
    model = model.to(device=device)
    memory_format = get_input_memory_format(
        model.model_ndim,
        channels_last_3d=bool(channels_last_3d),
    )
    if memory_format is not None:
        model = model.to(memory_format=memory_format)
    if compile:
        model = torch.compile(model)
    if world_size > 1:
        ddp_kwargs = {
            "find_unused_parameters": False,
            "broadcast_buffers": False,
        }
        is_cuda = (
            isinstance(device, int)
            or (isinstance(device, torch.device) and device.type == "cuda")
            or (isinstance(device, str) and device.startswith("cuda"))
        )
        if is_cuda:
            ddp_kwargs["device_ids"] = [device]
            ddp_kwargs["output_device"] = device
        model = DDP(model, **ddp_kwargs)
    return model


def get_base_model(
    model_ndim: int,
    network: dict,
    device,
    world_size,
    compile,
    *,
    channels_last_3d: bool = False,
):
    return _prepare_model(
        BaseDenoiser(model_ndim, network),
        device=device,
        world_size=world_size,
        compile=compile,
        channels_last_3d=channels_last_3d,
    )


def get_deblur_model(
    model_ndim: int,
    network: dict,
    sigma_max,
    device,
    world_size,
    compile,
    *,
    fourier_blur_pad_sigma: int = 5,
    channels_last_3d: bool = False,
):
    return _prepare_model(
        DeblurModel(model_ndim, network, sigma_max, fourier_blur_pad_sigma=fourier_blur_pad_sigma),
        device=device,
        world_size=world_size,
        compile=compile,
        channels_last_3d=channels_last_3d,
    )
