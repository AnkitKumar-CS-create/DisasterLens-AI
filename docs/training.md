# Train and provision the models

The upstream project documents bring-your-own weights. No compatible pair was
located in its public repository or Releases page during this audit. Generic
xBD models may use a different input pipeline, architecture or class order.
Do not rename unrelated weights to make them appear compatible.

- [TerraShield AI upstream](https://github.com/soyebmohammad03-dev/TerraShield-AI)
- [Upstream Releases](https://github.com/soyebmohammad03-dev/TerraShield-AI/releases)
- [xView2 dataset project](https://xview2.org/)

Obtain xBD through authorized channels. Review the provider's terms before
sharing imagery or derived artifacts. The repository's MIT license covers the
code and contains the original copyright notice.

## Reproduce the training procedure

1. Use the same revision, Python environment, split manifest and dataset
   layout. Place the authorized training archive under `data/raw/train` with
   `images/`, `labels/`, and rasterized masks in `targets/`. The committed
   CSV lists the expected filenames. Stage 1 expects binary footprint masks.
   Stage 2 expects classes 0–4 in the order background, no damage, minor
   damage, major damage, destroyed.
2. Keep whole source scenes in one partition. The existing split is suitable
   for repeating the upstream experiment. If you have a different dataset
   snapshot, validate scene membership and regenerate train-only class weights.
3. Back up any existing local checkpoints before training. The training scripts
   write `best.pt` and `last.pt` under each stage directory. Stage 1's training
   recipe initializes from ImageNet weights and needs an authorized local cache
   or network access to the encoder provider. Serving uses the saved tensors.

```bash
export PYTHONPATH=src
export NO_ALBUMENTATIONS_UPDATE=1
.venv/bin/python -m training.train_stage1
.venv/bin/python -m training.train_stage2
.venv/bin/python -m inference.calibrate_confidence --output checkpoints/calibration.json
TERRASHIELD_CALIBRATION_REPORT=checkpoints/calibration.json .venv/bin/uvicorn api.main:app
```

Stage 2 initializes its encoder from the Stage 1 checkpoint. Training logs and
validation metrics are saved under `runs/`. Record the Git revision, dataset
snapshot, split hash, dependency versions, hardware, configuration and both
checkpoint hashes with each run. Seeded augmentation and sampling improve
repeatability. GPU kernels and platform differences can still change results.

## Validate before sharing

Confirm startup reports both epochs. Run `python -m pytest -ra` with the
authorized sample pair and both checkpoints configured. Record Stage 1
Dice/IoU and Stage 2 per-class F1 on the documented evaluation partition.
Check an authorized aligned pair end to end and report latency on the hardware
used. The default checked-in calibration report is historical. Generate a new
one for the exact Stage 2 checkpoint. Serving rejects reports whose SHA-256
does not match or whose temperature is invalid.

Serving uses PyTorch's restricted weights-only loader and never falls back to
arbitrary object deserialization. Use trusted artifacts and verify their
published hashes. A hash identifies bytes, while trust in the source determines
whether those bytes should be used. The deterministic arrays in tests establish
API behavior only. No trained checkpoints or new model metrics were produced
during this implementation.
