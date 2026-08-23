# xBD Raw Training Data — Integrity Audit Report

Scanned directory: `/Users/soyebmohammad/Projects/DisasterVision-AI/data/raw/train`

- Tile IDs discovered (disaster + 8-digit id): **2799**
- Files not matching expected naming pattern: **0**
- Corrupt/unreadable files: **0**
- Tiles with an empty (0-building) post-disaster label: **1032**

## Tile count per disaster event

| Disaster | Tile count |
|---|---|
| guatemala-volcano | 18 |
| hurricane-florence | 319 |
| hurricane-harvey | 319 |
| hurricane-matthew | 238 |
| hurricane-michael | 343 |
| mexico-earthquake | 121 |
| midwest-flooding | 279 |
| palu-tsunami | 113 |
| santa-rosa-wildfire | 226 |
| socal-fire | 823 |

## Missing files

None found — every discovered tile has image+label+target for both pre and post phases.

## Corrupt / unreadable files

None found.

## Image dimensions

| Size | Count |
|---|---|
| 1024x1024 | 5598 |

## Image color modes (channels)

| Mode | Count |
|---|---|
| RGB | 5598 |

## Target mask pixel-class distribution (all tiles, pre+post combined)

| Class | Pixel count | Share |
|---|---|---|
| background | 5,520,674,380 | 94.0501% |
| no-damage | 303,689,524 | 5.1736% |
| minor-damage | 15,935,603 | 0.2715% |
| major-damage | 20,121,556 | 0.3428% |
| destroyed | 9,507,385 | 0.1620% |

## Label polygon subtype feature counts (from JSON, post+pre combined)

| Subtype | Feature count |
|---|---|
| building | 162,787 |
| no-damage | 117,426 |
| minor-damage | 14,980 |
| major-damage | 14,161 |
| destroyed | 13,227 |
| un-classified | 2,993 |

## Buildings per post-disaster tile

- min: 0, max: 1843, mean: 58.16, median: 17.0
- total building instances (post labels): 162,787 across 2799 tiles

## JSON metadata vs. actual image dimension mismatches

None found — label JSON width/height metadata matches actual PNG dimensions everywhere checked.

## Unexpected target pixel values

None found — pre-disaster targets are strictly {0,1}; post-disaster targets are within {0,1,2,3,4}.
