# Train/Validation Split Rationale

Manifest: `splits/train_val_split.csv`
Generator: `src/data/make_split.py` (deterministic, seed = 42)

## Split unit: catalog_id (source scene), not tile_id

**This replaces an earlier per-tile-random split**, which was investigated
and found to leak. The full investigation is summarized below; the
short version: an initial split shuffled individual `(disaster, tile_id)`
units within each event. Checking the `catalog_id` field in each tile's
label metadata (the satellite capture a tile was cut from) showed:

- All 2,799 tiles trace back to only **25** distinct `(disaster,
  catalog_id)` source scenes — 2–5 per event.
- Tiles sharing a `catalog_id` are contiguous, adjacent crops of one
  larger scene — confirmed by checking `lng_lat` bounding boxes:
  consecutive tile IDs within a catalog group tile a spatial grid with
  abutting/adjacent coordinates.
- Under the per-tile-random split, **24 of 25 catalog groups had tiles
  on both sides of the train/val boundary**, and **2,793 of 2,799 tiles
  (99.8%)** sat in such a mixed group.

That means the old split routinely put geographically adjacent tiles —
same neighborhood, same imaging pass, same lighting/off-nadir angle,
often visually near-duplicate — on opposite sides of train/val.
Validation performance under that split would be an inflated estimate
of true generalization to unseen locations, not a trustworthy one.

**The fix**: make the split unit `(disaster, catalog_id)` instead of
`(disaster, tile_id)`. Every tile cut from the same source scene is
now assigned to the same split, so no two geographically related tiles
can ever land on opposite sides.

## Why this is preferable to both prior designs

| Strategy | Spatial leakage | Per-event representativeness |
|---|---|---|
| Per-tile random (previous) | Present — 99.8% of tiles in a mixed catalog group | Good |
| Whole-event holdout (considered, rejected earlier) | None | Poor — event sizes range 18→823 tiles; each event has a distinct damage signature (ash burial vs. wind vs. fire vs. flood), so holding one out entirely would either starve training of a damage pattern or produce an unrepresentative val set |
| **Catalog/source-scene group split (current)** | **None** — same zero-leakage guarantee as whole-event holdout | **Good** — every event has ≥2 independent source scenes, so holding out whole scenes still leaves every event represented in both train and val |

This gets whole-event holdout's leakage guarantee without its
representativeness cost, using metadata (`catalog_id`) that was already
present in every label JSON.

## Assignment algorithm

For each disaster event, its catalog groups are known (sizes vary
widely, e.g. `hurricane-matthew`: 142/81/15 tiles, `socal-fire`:
595/140/88). All non-empty, non-full subsets of that event's groups are
enumerated, and the subset whose total tile count is closest to 15% of
the event's tiles is assigned to val (ties broken with a seeded RNG for
reproducibility). Excluding the empty and full-set subsets guarantees
that any event with ≥2 catalog groups is represented in **both** train
and val — matching the same reasoning as the rejected whole-event
holdout, but applied within each event instead of across the whole
dataset.

**Group integrity is prioritized over hitting 85/15 exactly**, as
directed. Because catalog groups are large and few (2–5 per event),
the achievable val fraction per event varies substantially — from 3.1%
(`hurricane-florence`, whose two scenes are 309 and 10 tiles, so the
only way to keep the smaller scene intact as val is to accept 3.1%) up
to 44.4% (`guatemala-volcano`, whose two scenes are nearly equal in
size, 10 and 8 tiles). The **global** ratio nonetheless lands close to
target because over- and under-shoots partially cancel across events.

## Reproducibility

Catalog group → split assignment uses `random.Random(f"{SEED}-{disaster}")`
(seed 42) only to break ties among equally-good subset choices; the
subset search itself is exhaustive and deterministic. Re-running
`make_split.py` against the same `data/raw/train` contents reproduces
an identical `train_val_split.csv` (verified byte-for-byte on rerun).

## Result

| | Tiles | Groups |
|---|---|---|
| Train | 2,341 | 15 |
| Val | 458 | 10 |
| Total | 2,799 | 25 |

Overall val fraction: **16.4%** (close to the 15% target despite large
per-event swings — see table below).

| Disaster | Train | Val | Val % | Groups (train/val) |
|---|---|---|---|---|
| guatemala-volcano | 10 | 8 | 44.4% | 1/1 |
| hurricane-florence | 309 | 10 | 3.1% | 1/1 |
| hurricane-harvey | 291 | 28 | 8.8% | 1/1 |
| hurricane-matthew | 223 | 15 | 6.3% | 2/1 |
| hurricane-michael | 253 | 90 | 26.2% | 1/1 |
| mexico-earthquake | 99 | 22 | 18.2% | 1/1 |
| midwest-flooding | 233 | 46 | 16.5% | 1/1 |
| palu-tsunami | 95 | 18 | 15.9% | 4/1 |
| santa-rosa-wildfire | 145 | 81 | 35.8% | 1/1 |
| socal-fire | 683 | 140 | 17.0% | 2/1 |

Verified after generation: **zero `(disaster, catalog_id)` groups
appear in both train and val** (checked both inside the generator and
independently afterward), every event has ≥1 group in each split, the
manifest is byte-identical across repeated runs, and no files were
copied or moved — the manifest stores paths relative to
`data/raw/train/`, resolved against the existing raw archive at load
time.

## Known caveats carried forward

- **Per-event val fraction is highly uneven** (3.1%–44.4%), an
  unavoidable consequence of prioritizing group integrity when an
  event has few, unevenly-sized source scenes. `hurricane-florence`'s
  val set (10 tiles, one scene) and `guatemala-volcano`'s (8 tiles,
  one scene) are both small enough that per-event metrics for those
  disasters should be read as low-confidence/high-variance; the
  aggregate/global metric is the more reliable number to report.
- 37% of tiles (1,032/2,799) have zero building instances in their
  post-disaster label (empty/background-only scenes) — see
  `docs/data_audit_report.md`. Unchanged by this split redesign;
  still proportionally distributed via each catalog group's contents.
- `un-classified` building handling is unchanged by this update — see
  the investigation notes from the previous session (not modified
  here per instruction).
