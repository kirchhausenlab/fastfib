import torch
import torch.nn as nn
import math


def _validate_ndim(dim: int) -> int:
    if type(dim) is not int:
        raise ValueError("model dim must be an integer (2 or 3).")
    if dim not in {2, 3}:
        raise ValueError(f"model dim must be 2 or 3, got {dim!r}.")
    return dim


def _as_nd_kernel_size(kernel_size, ndim: int) -> tuple[int, ...]:
    if isinstance(kernel_size, int):
        return (kernel_size,) * ndim

    values = tuple(int(v) for v in kernel_size)
    if len(values) != ndim:
        raise ValueError(f"kernel_size must have {ndim} values for {ndim}d mode, got {len(values)}.")
    return values


class LayerNormChannelsLast(nn.Module):
    """Apply LayerNorm over channels for NCHW/NCDHW tensors."""

    def __init__(self, channels: int, eps: float = 1e-6, affine: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps, elementwise_affine=affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.movedim(1, -1)
        x = self.norm(x)
        x = x.movedim(-1, 1)
        return x


class SigmaConditioning(nn.Module):
    def __init__(self, ndim: int, sigma_max, cond_dim: int):
        super().__init__()
        self.ndim = ndim
        sigma_max = torch.tensor(tuple(float(v) for v in sigma_max), dtype=torch.float32)
        sigma_max_log = torch.log1p(sigma_max.square())
        self.register_buffer(
            "sigma_max_log",
            torch.where(sigma_max_log > 0, sigma_max_log, torch.ones_like(sigma_max_log)),
            persistent=False,
        )
        self.register_buffer(
            "sigma_max_positive",
            sigma_max_log > 0,
            persistent=False,
        )
        self.mlp = nn.Sequential(
            nn.Linear(ndim, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, sigma: torch.Tensor, batch_size: int) -> torch.Tensor:
        if sigma is None:
            raise ValueError("sigma conditioning tensor is required.")
        if sigma.ndim != 2 or sigma.shape[0] != batch_size or sigma.shape[1] != self.ndim:
            raise ValueError(f"sigma must have shape [{batch_size}, {self.ndim}], got {tuple(sigma.shape)}.")

        sigma = sigma.to(device=self.sigma_max_log.device, dtype=torch.float32)
        features = torch.log1p(sigma.square()) / self.sigma_max_log
        features = torch.where(
            self.sigma_max_positive.unsqueeze(0),
            features,
            torch.zeros_like(features),
        )
        return self.mlp(features)


class InputStatsConditioning(nn.Module):
    def __init__(self, cond_dim: int):
        super().__init__()
        self.log_std_scale = math.log(256.0)
        self.mlp = nn.Sequential(
            nn.Linear(2, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, input_stats: torch.Tensor, batch_size: int) -> torch.Tensor:
        if input_stats is None:
            raise ValueError("input stats conditioning tensor is required.")
        if input_stats.ndim != 2 or input_stats.shape[0] != batch_size or input_stats.shape[1] != 2:
            raise ValueError(f"input_stats must have shape [{batch_size}, 2], got {tuple(input_stats.shape)}.")

        input_stats = input_stats.to(dtype=torch.float32)
        mean, std = input_stats.unbind(dim=1)
        mean = mean / 127.5 - 1.0
        std = torch.log1p(std.clamp_min(0.0)) / self.log_std_scale
        features = torch.stack((mean, std), dim=1)
        return self.mlp(features)


class GlobalConditioning(nn.Module):
    def __init__(
        self,
        ndim: int,
        sigma_max,
        cond_dim: int,
        *,
        condition_on_input_stats: bool,
    ):
        super().__init__()
        self.condition_on_input_stats = bool(condition_on_input_stats)
        self.sigma_conditioning = SigmaConditioning(ndim, sigma_max, cond_dim)
        if self.condition_on_input_stats:
            self.input_stats_conditioning = InputStatsConditioning(cond_dim)
            self.fuse = nn.Sequential(
                nn.Linear(2 * cond_dim, cond_dim),
                nn.GELU(),
                nn.Linear(cond_dim, cond_dim),
            )
        else:
            self.input_stats_conditioning = None
            self.fuse = None

    def forward(
        self,
        sigma: torch.Tensor,
        input_stats: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        sigma_features = self.sigma_conditioning(sigma, batch_size=batch_size)
        if not self.condition_on_input_stats:
            return sigma_features
        input_stats_features = self.input_stats_conditioning(input_stats, batch_size=batch_size)
        return self.fuse(torch.cat((sigma_features, input_stats_features), dim=1))


class InputStatsOnlyConditioning(nn.Module):
    def __init__(self, cond_dim: int, *, condition_on_input_stats: bool):
        super().__init__()
        self.condition_on_input_stats = bool(condition_on_input_stats)
        if self.condition_on_input_stats:
            self.input_stats_conditioning = InputStatsConditioning(cond_dim)
        else:
            self.input_stats_conditioning = None

    def forward(
        self,
        input_stats: torch.Tensor | None,
        batch_size: int,
    ) -> torch.Tensor | None:
        if not self.condition_on_input_stats:
            return None
        return self.input_stats_conditioning(input_stats, batch_size=batch_size)


class ConvBlock(nn.Module):
    def __init__(
        self,
        ndim: int,
        in_channels: int,
        out_channels: int,
        kernel_size=3,
        cond_dim: int | None = None,
    ):
        super().__init__()
        self.ndim = ndim
        self.out_channels = out_channels
        conv_cls = nn.Conv2d if ndim == 2 else nn.Conv3d
        kernel_size = _as_nd_kernel_size(kernel_size, ndim)
        padding = tuple((k - 1) // 2 for k in kernel_size)

        self.conv = conv_cls(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            padding_mode="zeros",
            bias=False,
        )
        self.norm = LayerNormChannelsLast(out_channels)
        self.act = nn.GELU()
        self.cond_proj = nn.Linear(cond_dim, 2 * out_channels) if cond_dim is not None else None

    def zero_init_conditioning(self) -> None:
        if self.cond_proj is None:
            return
        nn.init.constant_(self.cond_proj.weight, 0)
        nn.init.constant_(self.cond_proj.bias, 0)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        if self.cond_proj is not None:
            if cond is None:
                raise ValueError("Conditioning embedding is required for ConvBlock.")
            scale, shift = self.cond_proj(cond).chunk(2, dim=1)
            shape = (x.shape[0], self.out_channels) + (1,) * self.ndim
            scale = scale.to(dtype=x.dtype).view(shape)
            shift = shift.to(dtype=x.dtype).view(shape)
            x = x * (1 + scale) + shift
        x = self.act(x)
        return x


class DoubleConvBlock(nn.Module):
    def __init__(
        self,
        ndim: int,
        in_channels: int,
        out_channels: int,
        mid_channels: int | None = None,
        kernel_size=3,
        cond_dim: int | None = None,
    ):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.block1 = ConvBlock(
            ndim,
            in_channels,
            mid_channels,
            kernel_size=kernel_size,
            cond_dim=cond_dim,
        )
        self.block2 = ConvBlock(
            ndim,
            mid_channels,
            out_channels,
            kernel_size=kernel_size,
            cond_dim=cond_dim,
        )

    def zero_init_conditioning(self) -> None:
        self.block1.zero_init_conditioning()
        self.block2.zero_init_conditioning()

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        x = self.block1(x, cond)
        x = self.block2(x, cond)
        return x


class EncoderBlock(nn.Module):
    def __init__(
        self,
        ndim: int,
        in_channels: int,
        out_channels: int,
        kernel_size=3,
        cond_dim: int | None = None,
    ):
        super().__init__()
        conv_cls = nn.Conv2d if ndim == 2 else nn.Conv3d
        self.down = conv_cls(in_channels, in_channels, kernel_size=2, stride=2)
        self.conv = DoubleConvBlock(
            ndim,
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            cond_dim=cond_dim,
        )

    def zero_init_conditioning(self) -> None:
        self.conv.zero_init_conditioning()

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        x = self.down(x)
        x = self.conv(x, cond)
        return x


class DecoderBlock(nn.Module):
    def __init__(
        self,
        ndim: int,
        x_channels: int,
        skip_channels: int,
        out_channels: int,
        kernel_size=3,
        cond_dim: int | None = None,
    ):
        super().__init__()
        self.ndim = ndim
        up_mode = "bilinear" if ndim == 2 else "trilinear"
        conv_cls = nn.Conv2d if ndim == 2 else nn.Conv3d

        self.up = nn.Upsample(scale_factor=2, mode=up_mode, align_corners=False)
        if x_channels == skip_channels:
            self.up_proj = nn.Identity()
        else:
            self.up_proj = conv_cls(x_channels, skip_channels, kernel_size=1)

        self.conv = DoubleConvBlock(
            ndim,
            2 * skip_channels,
            out_channels,
            kernel_size=kernel_size,
            cond_dim=cond_dim,
        )

    def zero_init_conditioning(self) -> None:
        self.conv.zero_init_conditioning()

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.up(x)
        x = self.up_proj(x)
        if x.shape[-self.ndim :] != skip.shape[-self.ndim :]:
            raise ValueError(
                "Decoder upsampled tensor and skip connection shapes do not match. "
                f"Got upsampled shape {tuple(x.shape)} and skip shape {tuple(skip.shape)}."
            )
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x, cond)
        return x


class BaseUNetPath(nn.Module):
    def __init__(self, args, dim: int):
        super().__init__()

        self.ndim = _validate_ndim(dim)
        conv_cls = nn.Conv2d if self.ndim == 2 else nn.Conv3d

        self.chs_in = args.chs_in
        self.chs_out = args.chs_out
        self.chs_hidden = args.chs_hidden
        self.depth = args.depth
        self.kernel_size = _as_nd_kernel_size(args.kernel_size, self.ndim)
        self.condition_on_input_stats = bool(getattr(args, "condition_on_input_stats", True))
        self.cond_dim = 4 * self.chs_hidden
        self.block_cond_dim = self.cond_dim if self.condition_on_input_stats else None
        self.global_conditioning = InputStatsOnlyConditioning(
            self.cond_dim,
            condition_on_input_stats=self.condition_on_input_stats,
        )

        self.in_conv = DoubleConvBlock(
            self.ndim,
            self.chs_in,
            self.chs_hidden,
            kernel_size=self.kernel_size,
            cond_dim=self.block_cond_dim,
        )

        channels = [self.chs_hidden * (2**d) for d in range(self.depth + 1)]
        self.channels = channels
        self.decoder_feature_channels = list(reversed(channels[:-1]))
        self.encoders = nn.ModuleList()
        for in_channels, out_channels in zip(channels[:-1], channels[1:]):
            self.encoders.append(
                EncoderBlock(
                    self.ndim,
                    in_channels,
                    out_channels,
                    self.kernel_size,
                    cond_dim=self.block_cond_dim,
                )
            )

        self.bottleneck = nn.ModuleList(
            [
                DoubleConvBlock(
                    self.ndim,
                    channels[-1],
                    channels[-1],
                    kernel_size=self.kernel_size,
                    cond_dim=self.block_cond_dim,
                ),
                DoubleConvBlock(
                    self.ndim,
                    channels[-1],
                    channels[-1],
                    kernel_size=self.kernel_size,
                    cond_dim=self.block_cond_dim,
                ),
            ]
        )

        self.decoders = nn.ModuleList()
        x_channels = channels[-1]
        for skip_channels in reversed(channels[:-1]):
            out_channels = skip_channels
            self.decoders.append(
                DecoderBlock(
                    self.ndim,
                    x_channels,
                    skip_channels,
                    out_channels,
                    self.kernel_size,
                    cond_dim=self.block_cond_dim,
                )
            )
            x_channels = out_channels

        self.out_conv = conv_cls(channels[0], self.chs_out, kernel_size=1)
        self.zero_init_conditioning()

    def zero_init_conditioning(self) -> None:
        self.in_conv.zero_init_conditioning()
        for encoder in self.encoders:
            encoder.zero_init_conditioning()
        for bottleneck in self.bottleneck:
            bottleneck.zero_init_conditioning()
        for decoder in self.decoders:
            decoder.zero_init_conditioning()

    def _validate_input_shape(self, x: torch.Tensor) -> None:
        expected_rank = self.ndim + 2
        if x.ndim != expected_rank:
            raise ValueError(f"Expected input rank {expected_rank} for {self.ndim}D model, got rank {x.ndim}.")

        spatial = tuple(int(v) for v in x.shape[-self.ndim :])
        factor = 2**self.depth
        if factor <= 1:
            return

        if self.ndim == 2:
            dim_names = ("H", "W")
        else:
            dim_names = ("D", "H", "W")

        invalid = [f"{name}={size}" for name, size in zip(dim_names, spatial) if size % factor != 0]
        if invalid:
            raise ValueError(
                f"Input spatial shape {spatial} is incompatible with depth={self.depth}. "
                f"Each spatial dimension must be divisible by {factor} "
                f"(invalid: {', '.join(invalid)})."
            )

    def forward(
        self,
        x: torch.Tensor,
        input_stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self._validate_input_shape(x)
        cond = self.global_conditioning(
            input_stats,
            batch_size=x.shape[0],
        )
        x = self.in_conv(x, cond)

        skips = []
        for encoder in self.encoders:
            skips.append(x)
            x = encoder(x, cond)

        for bottleneck in self.bottleneck:
            x = bottleneck(x, cond)

        decoder_features = []
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip, cond)
            decoder_features.append(x)

        y0 = self.out_conv(x)
        return y0, decoder_features


class DeblurDecoderBlock(nn.Module):
    def __init__(
        self,
        ndim: int,
        in_channels: int,
        guide_channels: int,
        out_channels: int,
        kernel_size=3,
        cond_dim: int | None = None,
    ):
        super().__init__()
        self.ndim = ndim
        up_mode = "bilinear" if ndim == 2 else "trilinear"
        conv_cls = nn.Conv2d if ndim == 2 else nn.Conv3d
        self.up = nn.Upsample(scale_factor=2, mode=up_mode, align_corners=False)
        self.up_proj = (
            nn.Identity() if in_channels == out_channels else conv_cls(in_channels, out_channels, kernel_size=1)
        )
        self.guide_proj = conv_cls(guide_channels, out_channels, kernel_size=1)
        self.conv = DoubleConvBlock(
            ndim,
            2 * out_channels,
            out_channels,
            kernel_size=kernel_size,
            cond_dim=cond_dim,
        )

    def forward(
        self,
        x: torch.Tensor,
        guide: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.up(x)
        x = self.up_proj(x)
        guide = self.guide_proj(guide)
        if x.shape[-self.ndim :] != guide.shape[-self.ndim :]:
            raise ValueError(
                "Deblur decoder tensor and guide feature shapes do not match. "
                f"Got tensor shape {tuple(x.shape)} and guide shape {tuple(guide.shape)}."
            )
        x = torch.cat([x, guide], dim=1)
        return self.conv(x, cond)


class DirectDeblurDecoder(nn.Module):
    def __init__(
        self,
        *,
        ndim: int,
        guide_channels: list[int],
        output_channels: int,
        kernel_size,
        sigma_max,
        condition_on_input_stats: bool,
        base_hidden_channels: int,
    ):
        super().__init__()
        self.ndim = _validate_ndim(ndim)
        if len(guide_channels) == 0:
            raise ValueError("DirectDeblurDecoder requires at least one guide feature.")

        conv_cls = nn.Conv2d if self.ndim == 2 else nn.Conv3d
        self.kernel_size = _as_nd_kernel_size(kernel_size, self.ndim)
        self.guide_channels = [int(v) for v in guide_channels]
        self.deblur_channels = [max(4, int(channel)) for channel in self.guide_channels]
        self.cond_dim = 4 * int(base_hidden_channels)
        self.global_conditioning = GlobalConditioning(
            self.ndim,
            sigma_max,
            self.cond_dim,
            condition_on_input_stats=condition_on_input_stats,
        )

        self.input_proj = conv_cls(
            self.guide_channels[0],
            self.deblur_channels[0],
            kernel_size=1,
        )
        self.input_conv = DoubleConvBlock(
            self.ndim,
            self.deblur_channels[0],
            self.deblur_channels[0],
            kernel_size=self.kernel_size,
            cond_dim=self.cond_dim,
        )

        self.blocks = nn.ModuleList()
        for in_channels, guide_channel, out_channels in zip(
            self.deblur_channels[:-1],
            self.guide_channels[1:],
            self.deblur_channels[1:],
        ):
            self.blocks.append(
                DeblurDecoderBlock(
                    self.ndim,
                    in_channels,
                    guide_channel,
                    out_channels,
                    kernel_size=self.kernel_size,
                    cond_dim=self.cond_dim,
                )
            )

        final_channels = self.deblur_channels[-1]
        self.final_conv = DoubleConvBlock(
            self.ndim,
            final_channels,
            final_channels,
            kernel_size=self.kernel_size,
            cond_dim=self.cond_dim,
        )
        self.out_conv = conv_cls(final_channels, int(output_channels), kernel_size=1)

    def forward(
        self,
        decoder_features: list[torch.Tensor],
        sigma: torch.Tensor,
        input_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if len(decoder_features) != len(self.guide_channels):
            raise ValueError(f"Expected {len(self.guide_channels)} deblur guide features, got {len(decoder_features)}.")
        cond = self.global_conditioning(
            sigma,
            input_stats,
            batch_size=decoder_features[0].shape[0],
        )
        x = self.input_proj(decoder_features[0])
        x = self.input_conv(x, cond)
        for block, guide in zip(self.blocks, decoder_features[1:]):
            x = block(x, guide, cond)
        final_guide = decoder_features[-1]
        if x.shape[-self.ndim :] != final_guide.shape[-self.ndim :]:
            raise ValueError(
                "Final deblur decoder tensor and guide feature shapes do not match. "
                f"Got tensor shape {tuple(x.shape)} and guide shape {tuple(final_guide.shape)}."
            )
        x = self.final_conv(x, cond)
        return self.out_conv(x)
