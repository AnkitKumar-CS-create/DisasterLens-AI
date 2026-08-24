"""Dataset integrity audit for the xBD/xView2 raw training archive.

Verifies image/label/target correspondence, dimensions, channel counts,
target pixel-value distributions, and pre/post pairing across
data/raw/train. Read-only: never modifies files under data/raw.

Usage:
    python src/data/audit_dataset.py
"""

import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = PROJECT_ROOT / "data" / "raw" / "train"
IMAGES_DIR = TRAIN_DIR / "images"
LABELS_DIR = TRAIN_DIR / "labels"
TARGETS_DIR = TRAIN_DIR / "targets"

REPORT_JSON = PROJECT_ROOT / "docs" / "data_audit_report.json"
REPORT_MD = PROJECT_ROOT / "docs" / "data_audit_report.md"

TILE_RE = re.compile(r"^(?P<disaster>.+)_(?P<tile>\d{8})_(?P<phase>pre|post)_disaster$")

# Damage class encoding used by the official xView2 mask_polygons.py raster targets.
TARGET_CLASS_NAMES = {
    0: "background",
    1: "no-damage",
    2: "minor-damage",
    3: "major-damage",
    4: "destroyed",
}
VALID_TARGET_VALUES = set(TARGET_CLASS_NAMES)


def parse_stem(stem: str):
    m = TILE_RE.match(stem)
    if not m:
        return None
    return m.group("disaster"), m.group("tile"), m.group("phase")


def discover_tiles():
    """Group every (disaster, tile_id) pair discovered from images/labels/targets."""
    tiles = defaultdict(lambda: {"pre": {}, "post": {}})
    unparsed = []

    for path in sorted(IMAGES_DIR.glob("*.png")):
        parsed = parse_stem(path.stem)
        if not parsed:
            unparsed.append(str(path))
            continue
        disaster, tile_id, phase = parsed
        tiles[(disaster, tile_id)][phase]["image"] = path

    for path in sorted(LABELS_DIR.glob("*.json")):
        parsed = parse_stem(path.stem)
        if not parsed:
            unparsed.append(str(path))
            continue
        disaster, tile_id, phase = parsed
        tiles[(disaster, tile_id)][phase]["label"] = path

    for path in sorted(TARGETS_DIR.glob("*_target.png")):
        stem = path.stem[: -len("_target")]
        parsed = parse_stem(stem)
        if not parsed:
            unparsed.append(str(path))
            continue
        disaster, tile_id, phase = parsed
        tiles[(disaster, tile_id)][phase]["target"] = path

    return tiles, unparsed


def check_image(path: Path):
    """Header-level integrity + corruption check (no full pixel decode needed)."""
    result = {"path": str(path), "ok": True, "error": None, "size": None, "mode": None}
    try:
        with Image.open(path) as im:
            result["size"] = im.size
            result["mode"] = im.mode
        with Image.open(path) as im2:
            im2.verify()
    except Exception as e:  # noqa: BLE001 - we want to record any decode failure
        result["ok"] = False
        result["error"] = f"{type(e).__name__}: {e}"
    return result


def check_target(path: Path, expect_binary: bool):
    """Load pixel data, return value histogram and any out-of-range values."""
    result = {
        "path": str(path),
        "ok": True,
        "error": None,
        "size": None,
        "mode": None,
        "hist": {},
        "unexpected_values": [],
    }
    try:
        with Image.open(path) as im:
            result["size"] = im.size
            result["mode"] = im.mode
            arr = np.array(im)
        values, counts = np.unique(arr, return_counts=True)
        result["hist"] = {int(v): int(c) for v, c in zip(values, counts)}
        bad = [int(v) for v in values if int(v) not in VALID_TARGET_VALUES]
        if expect_binary:
            bad += [int(v) for v in values if int(v) not in (0, 1) and int(v) not in bad]
        result["unexpected_values"] = sorted(set(bad))
    except Exception as e:  # noqa: BLE001
        result["ok"] = False
        result["error"] = f"{type(e).__name__}: {e}"
    return result


def check_label(path: Path):
    result = {
        "path": str(path),
        "ok": True,
        "error": None,
        "width": None,
        "height": None,
        "num_features": 0,
        "subtypes": Counter(),
    }
    try:
        with open(path) as f:
            d = json.load(f)
        meta = d.get("metadata", {})
        result["width"] = meta.get("width")
        result["height"] = meta.get("height")
        feats = d.get("features", {}).get("xy", [])
        result["num_features"] = len(feats)
        for feat in feats:
            props = feat.get("properties", {})
            subtype = props.get("subtype", props.get("feature_type", "unknown"))
            result["subtypes"][subtype] += 1
    except Exception as e:  # noqa: BLE001
        result["ok"] = False
        result["error"] = f"{type(e).__name__}: {e}"
    return result


def process_tile(item):
    (disaster, tile_id), phases = item
    out = {"disaster": disaster, "tile_id": tile_id, "phases": {}}
    for phase in ("pre", "post"):
        entry = phases.get(phase, {})
        phase_out = {
            "has_image": "image" in entry,
            "has_label": "label" in entry,
            "has_target": "target" in entry,
        }
        if "image" in entry:
            phase_out["image"] = check_image(entry["image"])
        if "label" in entry:
            phase_out["label"] = check_label(entry["label"])
        if "target" in entry:
            phase_out["target"] = check_target(entry["target"], expect_binary=(phase == "pre"))
        out["phases"][phase] = phase_out
    return out


def main():
    print(f"Scanning {TRAIN_DIR} ...")
    tiles, unparsed = discover_tiles()
    print(f"Discovered {len(tiles)} candidate tile IDs across images/labels/targets.")
    if unparsed:
        print(f"WARNING: {len(unparsed)} files did not match the expected naming pattern.")

    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(process_tile, item): item[0] for item in tiles.items()}
        done = 0
        for fut in as_completed(futures):
            results.append(fut.result())
            done += 1
            if done % 500 == 0 or done == len(futures):
                print(f"  processed {done}/{len(futures)} tiles")

    # --- Aggregate ---
    disaster_tile_counts = Counter(r["disaster"] for r in results)
    missing = defaultdict(list)  # phase+kind -> list of tile refs
    corrupt = []
    dim_counter = Counter()
    mode_counter = Counter()
    target_hist_by_class = Counter()
    target_hist_by_disaster = defaultdict(Counter)
    unexpected_target_values = []
    label_subtype_counts = Counter()
    label_meta_dim_mismatches = []
    empty_label_tiles = []
    building_counts_post = []

    for r in results:
        disaster = r["disaster"]
        tile_id = r["tile_id"]
        for phase, p in r["phases"].items():
            ref = f"{disaster}_{tile_id}_{phase}"
            if not p["has_image"]:
                missing[f"{phase}_image"].append(ref)
            if not p["has_label"]:
                missing[f"{phase}_label"].append(ref)
            if not p["has_target"]:
                missing[f"{phase}_target"].append(ref)

            img = p.get("image")
            if img:
                if not img["ok"]:
                    corrupt.append({"file": img["path"], "error": img["error"]})
                else:
                    dim_counter[img["size"]] += 1
                    mode_counter[img["mode"]] += 1

            tgt = p.get("target")
            if tgt:
                if not tgt["ok"]:
                    corrupt.append({"file": tgt["path"], "error": tgt["error"]})
                else:
                    for cls_val, cnt in tgt["hist"].items():
                        target_hist_by_class[cls_val] += cnt
                        target_hist_by_disaster[disaster][cls_val] += cnt
                    if tgt["unexpected_values"]:
                        unexpected_target_values.append(
                            {"file": tgt["path"], "values": tgt["unexpected_values"]}
                        )

            lbl = p.get("label")
            if lbl:
                if not lbl["ok"]:
                    corrupt.append({"file": lbl["path"], "error": lbl["error"]})
                else:
                    for subtype, cnt in lbl["subtypes"].items():
                        label_subtype_counts[subtype] += cnt
                    if lbl["num_features"] == 0:
                        empty_label_tiles.append(ref)
                    if img and img["ok"] and lbl["width"] and lbl["height"]:
                        if (lbl["width"], lbl["height"]) != img["size"]:
                            label_meta_dim_mismatches.append(
                                {
                                    "file": lbl["path"],
                                    "json_wh": [lbl["width"], lbl["height"]],
                                    "actual_wh": list(img["size"]),
                                }
                            )
                    if phase == "post":
                        building_counts_post.append(lbl["num_features"])

    building_counts_post_np = np.array(building_counts_post) if building_counts_post else np.array([0])

    report = {
        "train_dir": str(TRAIN_DIR),
        "num_tiles_discovered": len(tiles),
        "num_unparsed_files": len(unparsed),
        "unparsed_files": unparsed,
        "disaster_tile_counts": dict(sorted(disaster_tile_counts.items())),
        "missing_files": {k: v for k, v in missing.items() if v},
        "missing_files_counts": {k: len(v) for k, v in missing.items()},
        "corrupt_files": corrupt,
        "num_corrupt_files": len(corrupt),
        "image_dimension_distribution": {f"{w}x{h}": c for (w, h), c in dim_counter.items()},
        "image_mode_distribution": dict(mode_counter),
        "target_class_pixel_histogram": {
            TARGET_CLASS_NAMES.get(k, str(k)): v for k, v in sorted(target_hist_by_class.items())
        },
        "target_class_pixel_histogram_by_disaster": {
            disaster: {TARGET_CLASS_NAMES.get(k, str(k)): v for k, v in sorted(hist.items())}
            for disaster, hist in sorted(target_hist_by_disaster.items())
        },
        "unexpected_target_values": unexpected_target_values,
        "label_subtype_feature_counts": dict(label_subtype_counts),
        "label_json_dimension_mismatches": label_meta_dim_mismatches,
        "empty_label_tiles": empty_label_tiles,
        "num_empty_label_tiles": len(empty_label_tiles),
        "buildings_per_post_tile": {
            "min": int(building_counts_post_np.min()),
            "max": int(building_counts_post_np.max()),
            "mean": float(building_counts_post_np.mean()),
            "median": float(np.median(building_counts_post_np)),
            "total": int(building_counts_post_np.sum()),
            "num_tiles": len(building_counts_post),
        },
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_JSON, "w") as f:
        json.dump(report, f, indent=2)

    write_markdown_report(report)
    print(f"\nWrote {REPORT_JSON}")
    print(f"Wrote {REPORT_MD}")


def write_markdown_report(report: dict):
    lines = []
    lines.append("# xBD Raw Training Data — Integrity Audit Report\n")
    lines.append(f"Scanned directory: `{report['train_dir']}`\n")
    lines.append(f"- Tile IDs discovered (disaster + 8-digit id): **{report['num_tiles_discovered']}**")
    lines.append(f"- Files not matching expected naming pattern: **{report['num_unparsed_files']}**")
    lines.append(f"- Corrupt/unreadable files: **{report['num_corrupt_files']}**")
    lines.append(f"- Tiles with an empty (0-building) post-disaster label: **{report['num_empty_label_tiles']}**\n")

    lines.append("## Tile count per disaster event\n")
    lines.append("| Disaster | Tile count |")
    lines.append("|---|---|")
    for d, c in report["disaster_tile_counts"].items():
        lines.append(f"| {d} | {c} |")
    lines.append("")

    lines.append("## Missing files\n")
    if report["missing_files_counts"]:
        lines.append("| Category | Missing count |")
        lines.append("|---|---|")
        for k, v in report["missing_files_counts"].items():
            lines.append(f"| {k} | {v} |")
    else:
        lines.append("None found — every discovered tile has image+label+target for both pre and post phases.")
    lines.append("")

    lines.append("## Corrupt / unreadable files\n")
    if report["corrupt_files"]:
        for c in report["corrupt_files"][:50]:
            lines.append(f"- `{c['file']}`: {c['error']}")
        if len(report["corrupt_files"]) > 50:
            lines.append(f"- ... and {len(report['corrupt_files']) - 50} more (see JSON report)")
    else:
        lines.append("None found.")
    lines.append("")

    lines.append("## Image dimensions\n")
    lines.append("| Size | Count |")
    lines.append("|---|---|")
    for size, c in report["image_dimension_distribution"].items():
        lines.append(f"| {size} | {c} |")
    lines.append("")

    lines.append("## Image color modes (channels)\n")
    lines.append("| Mode | Count |")
    lines.append("|---|---|")
    for mode, c in report["image_mode_distribution"].items():
        lines.append(f"| {mode} | {c} |")
    lines.append("")

    lines.append("## Target mask pixel-class distribution (all tiles, pre+post combined)\n")
    lines.append("| Class | Pixel count | Share |")
    lines.append("|---|---|---|")
    total_px = sum(report["target_class_pixel_histogram"].values()) or 1
    for cls, cnt in report["target_class_pixel_histogram"].items():
        lines.append(f"| {cls} | {cnt:,} | {cnt/total_px:.4%} |")
    lines.append("")

    lines.append("## Label polygon subtype feature counts (from JSON, post+pre combined)\n")
    lines.append("| Subtype | Feature count |")
    lines.append("|---|---|")
    for k, v in sorted(report["label_subtype_feature_counts"].items(), key=lambda x: -x[1]):
        lines.append(f"| {k} | {v:,} |")
    lines.append("")

    lines.append("## Buildings per post-disaster tile\n")
    b = report["buildings_per_post_tile"]
    lines.append(f"- min: {b['min']}, max: {b['max']}, mean: {b['mean']:.2f}, median: {b['median']}")
    lines.append(f"- total building instances (post labels): {b['total']:,} across {b['num_tiles']} tiles\n")

    lines.append("## JSON metadata vs. actual image dimension mismatches\n")
    if report["label_json_dimension_mismatches"]:
        for m in report["label_json_dimension_mismatches"][:50]:
            lines.append(f"- `{m['file']}`: json={m['json_wh']} actual={m['actual_wh']}")
    else:
        lines.append("None found — label JSON width/height metadata matches actual PNG dimensions everywhere checked.")
    lines.append("")

    lines.append("## Unexpected target pixel values\n")
    if report["unexpected_target_values"]:
        for u in report["unexpected_target_values"][:50]:
            lines.append(f"- `{u['file']}`: unexpected values {u['values']}")
    else:
        lines.append("None found — pre-disaster targets are strictly {0,1}; post-disaster targets are within {0,1,2,3,4}.")
    lines.append("")

    if report["unparsed_files"]:
        lines.append("## Unparsed filenames\n")
        for f in report["unparsed_files"][:50]:
            lines.append(f"- `{f}`")
        lines.append("")

    REPORT_MD.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
