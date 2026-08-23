"""Stage 1: plain U-Net for binary building footprint localization."""

import segmentation_models_pytorch as smp


def build_localization_model(
    encoder_name: str = "resnet34", encoder_weights: str | None = "imagenet"
):
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
    )
