from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class BlurKernel(nn.Module):
    def __init__(
        self,
        *,
        model_ndim: int,
        sigma_max: Sequence[float],
        fourier_blur_pad_sigma: int = 5,
    ):
        super().__init__()
        self.model_ndim = int(model_ndim)
        self.sigma_max = [float(v) for v in sigma_max]
        self.fourier_blur_pad_sigma = int(fourier_blur_pad_sigma)
        self.fourier_blur_pad = tuple(
            int(math.ceil(float(self.fourier_blur_pad_sigma) * sigma_value)) for sigma_value in self.sigma_max
        )

    def _reflect_pad_nd(self, rec, *, pad_sizes):
        padded = rec

        for axis_offset, pad in enumerate(reversed(tuple(int(v) for v in pad_sizes))):
            if pad <= 0:
                continue
            remaining = int(pad)
            while remaining > 0:
                axis_length = int(padded.shape[-1 - axis_offset])
                pad_spec = [0] * (2 * len(pad_sizes))
                pad_spec[2 * axis_offset : 2 * axis_offset + 2] = [remaining, remaining]
                if axis_length <= 1:
                    padded = F.pad(padded, tuple(pad_spec), mode="replicate")
                    break
                step = min(remaining, axis_length - 1)
                pad_spec[2 * axis_offset : 2 * axis_offset + 2] = [step, step]
                padded = F.pad(padded, tuple(pad_spec), mode="reflect")
                remaining -= step

        return padded

    def _build_fourier_transfer(self, spatial_shape, sigma):
        sigma = sigma.to(dtype=torch.float32)
        view_shape = (-1,) + (1,) * self.model_ndim
        total = None

        for axis_index, axis_size in enumerate(spatial_shape):
            freq = (
                torch.fft.rfftfreq(axis_size, d=1.0, device=sigma.device)
                if axis_index == self.model_ndim - 1
                else torch.fft.fftfreq(axis_size, d=1.0, device=sigma.device)
            )
            freq_shape = [1] * self.model_ndim
            freq_shape[axis_index] = -1
            freq_sq = freq.view(*freq_shape).square()
            sigma_sq = sigma[:, axis_index].view(view_shape).square()
            total = sigma_sq * freq_sq if total is None else total + sigma_sq * freq_sq

        return torch.exp(-2.0 * (torch.pi**2) * total).unsqueeze(1)

    def _apply_fourier_blur(self, rec, sigma):
        batch_size = int(rec.shape[0])
        expected_rank = self.model_ndim + 2
        if rec.ndim != expected_rank:
            raise ValueError(f"Expected {self.model_ndim}D rec tensor rank {expected_rank}, got rank {rec.ndim}.")
        if sigma.ndim != 2 or sigma.shape[0] != batch_size or sigma.shape[1] != self.model_ndim:
            raise ValueError(f"sigma must have shape [{batch_size}, {self.model_ndim}], got {tuple(sigma.shape)}.")

        rec_float = rec.to(dtype=torch.float32)
        sigma = sigma.to(device=rec.device, dtype=torch.float32)
        pad_sizes = tuple(int(v) for v in self.fourier_blur_pad)
        if any(pad_sizes):
            padded = self._reflect_pad_nd(rec_float, pad_sizes=pad_sizes)
        else:
            padded = rec_float

        spatial_shape = tuple(int(v) for v in padded.shape[-self.model_ndim :])
        dims = tuple(range(-self.model_ndim, 0))
        transfer = self._build_fourier_transfer(spatial_shape, sigma)
        fft = torch.fft.rfftn(padded, dim=dims)
        blurred = torch.fft.irfftn(fft * transfer, s=spatial_shape, dim=dims)

        if any(pad_sizes):
            slices = tuple(slice(pad, pad + int(size)) for pad, size in zip(pad_sizes, rec.shape[-self.model_ndim :]))
            blurred = blurred[(...,) + slices]
        zero_sigma_mask = torch.all(sigma == 0, dim=1).view(
            -1,
            1,
            *([1] * self.model_ndim),
        )
        blurred = torch.where(zero_sigma_mask, rec_float, blurred)
        return blurred.to(dtype=rec.dtype)

    def forward(self, rec, sigma):
        if max(self.sigma_max) <= 0:
            return rec

        batch_size = int(rec.shape[0])
        if sigma.ndim != 2 or sigma.shape[0] != batch_size or sigma.shape[1] != self.model_ndim:
            raise ValueError(f"sigma must have shape [{batch_size}, {self.model_ndim}], got {tuple(sigma.shape)}.")

        return self._apply_fourier_blur(rec, sigma)
