import itertools
from typing import Self

import torch
from torch import nn


class ConvBlock(nn.Module):
    """``n_blocks`` pairs of convolutions, each followed by BatchNorm and ReLU.

    Keeps the spatial size (padding ``kernel_size // 2``) and maps
    ``in_channels`` to ``out_channels`` in the first pair. This is the swappable feature block of
    the U-Net (e.g. for a residual block).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        kernel_size: int,
        n_blocks: int = 1,
    ):
        """
        Args:
            in_channels: Channels of the input.
            hidden_channels: Channels between the two convolutions.
            out_channels: Channels of the output.
            kernel_size: Convolution kernel size; must be odd to keep the
                spatial size.
            n_blocks: Number of stacked convolution pairs.
        """
        super().__init__()

        padding: int = kernel_size // 2
        # One flat Sequential, so checkpoints from before n_blocks still load.
        layers: list[nn.Module] = []
        for i in range(n_blocks):
            for in_ch, out_ch in (
                (in_channels if i == 0 else out_channels, hidden_channels),
                (hidden_channels, out_channels),
            ):
                layers += [
                    nn.Conv2d(
                        in_channels=in_ch,
                        out_channels=out_ch,
                        kernel_size=kernel_size,
                        stride=1,
                        padding=padding,
                        bias=False,
                    ),
                    nn.BatchNorm2d(num_features=out_ch),
                    nn.ReLU(),
                ]
        self.block: nn.Sequential = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, in_channels, H, W)`` to ``(B, out_channels, H, W)``."""
        return self.block(x)


class DownBlock(nn.Module):
    """Encoder step: 2x2 max pooling followed by a ``ConvBlock``.

    Halves the spatial size and maps ``in_channels`` to ``out_channels``.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        kernel_size: int,
        n_blocks: int = 1,
    ):
        """
        Args:
            in_channels: Channels of the input.
            hidden_channels: Hidden channels of the ``ConvBlock``.
            out_channels: Channels of the output.
            kernel_size: Kernel size of the ``ConvBlock``.
            n_blocks: Number of stacked convolution pairs in the ``ConvBlock``.
        """
        super().__init__()

        self.pool: nn.MaxPool2d = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.conv_block: ConvBlock = ConvBlock(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            n_blocks=n_blocks,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, in_channels, H, W)`` to ``(B, out_channels, H/2, W/2)``."""
        x = self.pool(x)
        return self.conv_block(x)


class UpBlock(nn.Module):
    """Decoder step: transposed convolution, skip concatenation, ``ConvBlock``.

    Doubles the spatial size with a 2x2 transposed convolution
    (``in_channels`` to ``out_channels``), concatenates the encoder skip
    along the channels, and maps ``out_channels + skip_channels`` to
    ``out_channels``.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        skip_channels: int,
        kernel_size: int,
        n_blocks: int = 1,
    ):
        """
        Args:
            in_channels: Channels of the input from the level below.
            hidden_channels: Hidden channels of the ``ConvBlock``.
            out_channels: Channels after upsampling and of the output.
            skip_channels: Channels of the encoder skip tensor.
            kernel_size: Kernel size of the ``ConvBlock``.
            n_blocks: Number of stacked convolution pairs in the ``ConvBlock``.
        """
        super().__init__()

        self.upconv: nn.ConvTranspose2d = nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=2,
            stride=2,
        )
        self.conv_block: ConvBlock = ConvBlock(
            in_channels=out_channels + skip_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            n_blocks=n_blocks,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample ``x`` and fuse it with ``skip``.

        Args:
            x: Tensor of shape ``(B, in_channels, H, W)``.
            skip: Encoder tensor of shape ``(B, skip_channels, 2H, 2W)``.

        Returns:
            Tensor of shape ``(B, out_channels, 2H, 2W)``.
        """
        x: torch.Tensor = self.upconv(x)
        return self.conv_block(torch.cat([x, skip], dim=1))


class UNet(nn.Module):
    """U-Net for image-to-image prediction with configurable depth, width, and blocks per level.

    One resolution level per entry in ``widths``: a ``ConvBlock`` stem at full
    resolution, one ``DownBlock`` and one ``UpBlock`` per following level, skip
    connections between matching levels, and a 1x1 convolution head.

    The input height and width must be divisible by
    ``2 ** (len(widths) - 1)``. The output has the same spatial size as the
    input and contains logits (no final activation).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        widths: list[int],
        kernel_size: int = 3,
        n_blocks: int = 1,
    ):
        """
        Args:
            in_channels: Channels of the input.
            out_channels: Channels of the output (e.g. 1 for binary occupancy).
            widths: Channels per resolution level, from full resolution to the
                bottleneck, e.g. ``[32, 64, 128]``. Its length is the depth.
            kernel_size: Kernel size of all ``ConvBlock``s; must be odd.
            n_blocks: Number of stacked convolution pairs per resolution level.
        """
        super().__init__()
        self.config: dict = {
            "type": "unet",
            "in_channels": in_channels,
            "out_channels": out_channels,
            "widths": list(widths),
            "kernel_size": kernel_size,
            "n_blocks": n_blocks,
        }

        self.stem: ConvBlock = ConvBlock(
            in_channels=in_channels,
            hidden_channels=widths[0],
            out_channels=widths[0],
            kernel_size=kernel_size,
            n_blocks=n_blocks,
        )
        self.down_blocks: nn.ModuleList = nn.ModuleList(
            [
                DownBlock(
                    in_channels=in_ch,
                    hidden_channels=out_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    n_blocks=n_blocks,
                )
                for in_ch, out_ch in itertools.pairwise(widths)
            ]
        )
        self.up_blocks: nn.ModuleList = nn.ModuleList(
            [
                UpBlock(
                    in_channels=in_ch,
                    hidden_channels=out_ch,
                    out_channels=out_ch,
                    skip_channels=out_ch,
                    kernel_size=kernel_size,
                    n_blocks=n_blocks,
                )
                for in_ch, out_ch in itertools.pairwise(reversed(widths))
            ]
        )
        self.head: nn.Conv2d = nn.Conv2d(
            in_channels=widths[0],
            out_channels=out_channels,
            kernel_size=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, in_channels, H, W)`` to logits ``(B, out_channels, H, W)``."""
        x = self.stem(x)
        skips: list[torch.Tensor] = []
        for down_block in self.down_blocks:
            skips.append(x)
            x = down_block(x)
        for up_block in self.up_blocks:
            x = up_block(x, skip=skips.pop())
        return self.head(x)

    @classmethod
    def from_depth(
        cls,
        in_channels: int,
        out_channels: int,
        depth: int,
        base_width: int,
        max_width: int | None = None,
        kernel_size: int = 3,
        n_blocks: int = 1,
    ) -> Self:
        """Create a U-Net with ``depth`` levels and ``width`` channels per level.

        Args:
            in_channels: Channels of the input.
            out_channels: Channels of the output (e.g. 1 for binary occupancy).
            depth: Number of resolution levels (including the bottleneck).
            base_width: Channels per level.
            max_width: Maximum channels per level.
            kernel_size: Kernel size of all ``ConvBlock``s; must be odd.
            n_blocks: Number of stacked convolution pairs per resolution level.

        Returns:
            A U-Net instance.
        """
        widths: list[int] = [base_width * 2**i for i in range(depth)]
        if max_width is not None:
            widths = [min(width, max_width) for width in widths]

        return cls(
            in_channels=in_channels,
            out_channels=out_channels,
            widths=widths,
            kernel_size=kernel_size,
            n_blocks=n_blocks,
        )
