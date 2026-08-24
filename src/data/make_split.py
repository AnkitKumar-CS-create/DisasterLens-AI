"""Generate a reproducible train/validation split manifest for the xBD raw
training archive, without copying or moving any dataset files.

Split unit = one (disaster, catalog_id) source-scene group, where catalog_id
identifies the single satellite capture a tile was cut from (read from each
tile's pre-disaster label metadata). All tiles sharing a catalog_id are
adjacent crops of the same larger scene, so grouping at this granularity
prevents geographically adjacent / near-duplicate tiles from being split
across train and val — a leakage risk confirmed present in the earlier
per-tile-random split. See splits/SPLIT_RATIONALE.md for the full
investigation and rationale.

Each event's catalog groups are assigned to train/val by exhaustively
searching all non-empty, non-full subsets of that event's groups and picking
the subset whose tile count is closest to VAL_FRACTION of the event's total
(ties broken with a seeded RNG). This guarantees:
  - a catalog group is never split across train and val,
  - every event with >=2 catalog groups is represented in both splits,
  - the global train/val ratio lands close to VAL_FRACTION even though
    individual events can deviate substantially when their groups are large
    and few (group integrity is prioritized over hitting the ratio exactly).

Usage:
    python src/data/make_split.py
"""

import csv
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from audit_dataset import LABELS_DIR, discover_tiles, parse_stem

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_CSV = PROJECT_ROOT / "splits" / "train_val_split.csv"

SEED = 42
VAL_FRACTION = 0.15


def relpath(p: Path | None) -> str:
    if p is None:
        return ""
    return str(p.relative_to(PROJECT_ROOT / "data" / "raw" / "train"))


def load_catalog_ids() -> dict:
    """Map (disaster, tile_id) -> catalog_id, from each tile's pre-disaster
    label metadata (the source satellite scene the tile was cut from)."""
    catalog_by_tile = {}
    for path in sorted(LABELS_DIR.glob("*_pre_disaster.json")):
        parsed = parse_stem(path.stem)
        if not parsed:
            continue
        disaster, tile_id, _phase = parsed
        with open(path) as f:
            meta = json.load(f).get("metadata", {})
        catalog_id = meta.get("catalog_id")
        if not catalog_id:
            raise RuntimeError(f"Missing catalog_id in metadata for {path}")
        catalog_by_tile[(disaster, tile_id)] = catalog_id
    return catalog_by_tile


def choose_val_groups(group_items, target, seed_key):
    """group_items: list of (catalog_id, tile_list) for one disaster event.
    Returns the set of catalog_ids assigned to val.

    Searches all non-empty, non-full subsets (so >=1 group stays in each of
    train/val whenever the event has >=2 groups) and picks the subset whose
    total tile count is closest to `target`. Ties are broken deterministically
    via a seeded RNG so the result is reproducible.
    """
    n = len(group_items)
    if n < 2:
        # Only one source scene for this event: cannot split without either
        # breaking group integrity or dropping the event from one split.
        # Group integrity wins — the whole event stays in train.
        return set()

    candidates = []
    for r in range(1, n):  # exclude empty (r=0) and full set (r=n)
        for combo in itertools.combinations(group_items, r):
            size = sum(len(tiles) for _, tiles in combo)
            diff = abs(size - target)
            cat_ids = tuple(sorted(cid for cid, _ in combo))
            candidates.append((diff, cat_ids, combo))

    min_diff = min(c[0] for c in candidates)
    best = [c for c in candidates if c[0] == min_diff]
    best.sort(key=lambda c: c[1])  # deterministic order before random tie-break
    rng = random.Random(seed_key)
    chosen = rng.choice(best)
    return {cid for cid, _ in chosen[2]}


def main():
    tiles, unparsed = discover_tiles()
    if unparsed:
        raise RuntimeError(
            f"{len(unparsed)} unparsed files found during discovery; "
            "re-run the audit and resolve before splitting."
        )

    catalog_by_tile = load_catalog_ids()

    # Group tiles by (disaster, catalog_id)
    groups = defaultdict(list)  # (disaster, catalog_id) -> [(tile_id, phases), ...]
    for (disaster, tile_id), phases in tiles.items():
        catalog_id = catalog_by_tile.get((disaster, tile_id))
        if catalog_id is None:
            raise RuntimeError(f"No catalog_id resolved for {disaster}_{tile_id}")
        groups[(disaster, catalog_id)].append((tile_id, phases))

    by_disaster = defaultdict(list)  # disaster -> [(catalog_id, tile_list), ...]
    for (disaster, catalog_id), tile_list in groups.items():
        by_disaster[disaster].append((catalog_id, tile_list))

    rows = []
    group_split_assignment = {}  # (disaster, catalog_id) -> split, for verification
    for disaster, group_items in sorted(by_disaster.items()):
        group_items = sorted(group_items, key=lambda x: x[0])  # stable order
        total = sum(len(tiles) for _, tiles in group_items)
        target = total * VAL_FRACTION
        val_catalogs = choose_val_groups(group_items, target, f"{SEED}-{disaster}")

        for catalog_id, tile_list in group_items:
            split = "val" if catalog_id in val_catalogs else "train"
            group_split_assignment[(disaster, catalog_id)] = split
            for tile_id, phases in tile_list:
                pre, post = phases.get("pre", {}), phases.get("post", {})
                rows.append(
                    {
                        "disaster": disaster,
                        "catalog_id": catalog_id,
                        "tile_id": tile_id,
                        "split": split,
                        "pre_image": relpath(pre.get("image")),
                        "post_image": relpath(post.get("image")),
                        "pre_label": relpath(pre.get("label")),
                        "post_label": relpath(post.get("label")),
                        "pre_target": relpath(pre.get("target")),
                        "post_target": relpath(post.get("target")),
                    }
                )

    rows.sort(key=lambda r: (r["disaster"], r["catalog_id"], r["tile_id"]))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # --- Verification: no catalog group ever appears in both splits ---
    splits_per_group = defaultdict(set)
    for r in rows:
        splits_per_group[(r["disaster"], r["catalog_id"])].add(r["split"])
    violations = {k: v for k, v in splits_per_group.items() if len(v) > 1}
    if violations:
        raise RuntimeError(f"Catalog-group split integrity violated: {violations}")

    # --- Summary ---
    train_n = sum(1 for r in rows if r["split"] == "train")
    val_n = sum(1 for r in rows if r["split"] == "val")
    print(f"Wrote {OUT_CSV}")
    print(f"Total tiles: {len(rows)}  train: {train_n}  val: {val_n}  "
          f"(val fraction = {val_n/len(rows):.3%})")
    print(f"Total (disaster, catalog_id) groups: {len(group_split_assignment)}")
    print("Verified: zero catalog groups appear in both train and val.\n")

    print("Per-disaster split counts (tiles) and group composition:")
    per_event = Counter((r["disaster"], r["split"]) for r in rows)
    for disaster, group_items in sorted(by_disaster.items()):
        t = per_event[(disaster, "train")]
        v = per_event[(disaster, "val")]
        total = t + v
        frac = v / total if total else 0.0
        n_train_groups = sum(
            1 for cid, _ in group_items if group_split_assignment[(disaster, cid)] == "train"
        )
        n_val_groups = sum(
            1 for cid, _ in group_items if group_split_assignment[(disaster, cid)] == "val"
        )
        print(
            f"  {disaster:22s} train={t:4d} val={v:4d} "
            f"val_frac={frac:6.1%}  groups(train/val)={n_train_groups}/{n_val_groups}"
        )


if __name__ == "__main__":
    main()
