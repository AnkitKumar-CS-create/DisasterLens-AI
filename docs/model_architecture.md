# Model Architecture — Two-Stage xBD Damage Assessment

> **Historical design-rationale document.** This finalizes the task
> formulation chosen earlier (Task E — semantic segmentation localization +
> damage classification, post-processed into per-building instances later)
> and records *why* the architectural choices below were made. Both stages
> have since been fully trained; for final metrics, checkpoints, and current
> status see README.md's "The two-stage ML system" section — this document
> is not a live status page.

Two independently-trainable stages, sharing one data pipeline.

## Stage 1 — Building footprint localization

- **Input:** pre-disaster image only (3-channel RGB).
- **Target:** `*_pre_disaster_target.png` — already-rasterized binary mask
  (0 = background, 1 = building), verified during the dataset audit.
- **Model:** `smp.Unet` (segmentation_models_pytorch), ResNet34 encoder,
  ImageNet-pretrained, 1-channel logit output (binary segmentation).
- **Why a plain U-Net here:** this is a standard binary segmentation
  problem with no change-detection component — no need for the added
  complexity of a dual-input architecture.

## Stage 2 — Per-pixel 4-class damage classification

- **Input:** pre-disaster **and** post-disaster image pair (aligned).
- **Target:** `*_post_disaster_target.png` — 5-class mask (0 = background,
  1 = no-damage, 2 = minor-damage, 3 = major-damage, 4 = destroyed).
- **Model:** `SiameseUNet` (custom, built on `smp` primitives) — a single
  shared-weight encoder run twice (once per pre/post image), producing two
  feature pyramids; features at every encoder stage are concatenated
  channel-wise, then decoded by a standard U-Net decoder
  (`segmentation_models_pytorch.decoders.unet.decoder.UnetDecoder`) into a
  5-class per-pixel map.
- **Why Siamese feature concatenation, not channel-stacking the two raw
  images:** this mirrors the architecture documented for the official
  xView2 baseline and the top challenge solutions — a shared encoder
  forces the network to represent pre/post in a common feature space
  before comparing them, which is more robust to the pre/post capture
  differences (lighting, off-nadir angle, sometimes different sensor
  passes — confirmed present in this dataset's metadata) than diffing
  raw pixels or stacking 6 raw channels into a single-encoder input.

## Why two separately-trained stages, not one joint model

Matches the established xView2 baseline decomposition: localization is a
simpler, better-behaved training problem (binary, less severe imbalance)
and gets a clean signal from pre-disaster imagery alone; damage
classification is harder and benefits from initializing on a network
that already understands "where buildings are" from stage 1 — stage 2's
encoder is in fact seeded from stage 1's trained weights rather than plain
ImageNet (see `src/training/train_stage2.py`), once stage 1 had actually
been trained. Splitting the stages also means each one is independently
debuggable.

## Class imbalance handling

Per the dataset audit, pixel-level class frequency is severely skewed:
background 94.05%, no-damage 5.17%, minor-damage 0.27%, major-damage
0.34%, destroyed 0.16% (combined pre+post). Both stages combine two
complementary loss terms:

- **Stage 1:** `BCEWithLogitsLoss(pos_weight=...)` + `DiceLoss(mode="binary")`.
- **Stage 2:** `CrossEntropyLoss(weight=...)` + `DiceLoss(mode="multiclass")`.

Class weights are **not** the audit's combined pre+post histogram (that
mixes pre-disaster "is a building" pixels into the same bucket as
post-disaster "no-damage" pixels, which are conceptually different) and
are **not** computed over the full dataset (that would leak validation
pixel statistics into training). Instead `src/data/compute_class_weights.py`
recomputes both histograms from **train-split tiles only**, split
correctly by phase (pre-disaster pixels for stage 1, post-disaster
pixels for stage 2), and applies inverse-**square-root** frequency
weighting (rather than raw inverse frequency) — raw inverse frequency on
a class this rare (destroyed = 0.16%) would produce a weight in the
hundreds, which tends to destabilize CE training; the Dice term already
contributes independent pressure against the imbalance, so the CE
weighting only needs to be dampened, not extreme.

## Status

Both stages have completed real training runs (not just the smoke test this
document originally described): Stage 1 ran 12 epochs, Stage 2 ran 8, both
at 256×256 on MPS. Final validation metrics, per-class results, and the
trained checkpoints they produced are reported in README.md's "The
two-stage ML system" section and in `runs/stage1_run2/training_log.json` /
`runs/stage2_run2/training_log.json` (full per-epoch history and confusion
matrices). The rationale above (architecture choices, loss design, class
imbalance handling) remains accurate and is unchanged by training having
completed.
