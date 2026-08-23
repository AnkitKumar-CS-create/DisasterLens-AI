"""Stage 2: shared-encoder Siamese U-Net for per-pixel damage classification.

Encodes pre- and post-disaster images with the same (shared-weight) encoder,
concatenates the two feature maps channel-wise at every encoder stage, and
decodes the concatenated pyramid into a per-pixel damage-class map. Mirrors
the architecture documented for the official xView2 baseline and top
challenge solutions (feature-space comparison via a shared encoder, rather
than diffing raw pixels or stacking pre/post into one 6-channel input).
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder


class SiameseUNet(nn.Module):
    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str | None = "imagenet",
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16),
        num_classes: int = 5,
    ):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(encoder_name, weights=encoder_weights)
        doubled_channels = [c * 2 for c in self.encoder.out_channels]
        self.decoder = UnetDecoder(
            encoder_channels=doubled_channels,
            decoder_channels=decoder_channels,
            n_blocks=len(decoder_channels),
        )
        self.head = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)

    def forward(self, pre_image: torch.Tensor, post_image: torch.Tensor) -> torch.Tensor:
        pre_feats = self.encoder(pre_image)
        post_feats = self.encoder(post_image)
        merged = [torch.cat([a, b], dim=1) for a, b in zip(pre_feats, post_feats)]
        decoded = self.decoder(merged)
        return self.head(decoded)
