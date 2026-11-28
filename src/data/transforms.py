"""Albumentations pipeline shared by pre/post images and pre/post masks.

Uses `additional_targets` so the same geometric transform (resize, flips,
rotation) is applied identically to both images and both masks in one call
- required to keep the pre/post pair spatially aligned.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ADDITIONAL_TARGETS = {"post_image": "image", "pre_mask": "mask", "post_mask": "mask"}


def build_transform(img_size: int, augment: bool, seed: int | None = None) -> A.Compose:
    ops = [A.Resize(img_size, img_size)]
    if augment:
        ops += [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
        ]
    ops += [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    return A.Compose(ops, additional_targets=ADDITIONAL_TARGETS, seed=seed)
