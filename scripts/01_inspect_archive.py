"""Inspect the extracted Fresh and Rotten Fruits dataset (read-only).

Checks, in order:
  1. The 16 expected class folders exist.
  2. File counts per folder (200 expected).
  3. For the 4 pilot classes: file-name prefix == folder name, numbers 1..200
     with no gaps or duplicates.
  4. Every pilot image opens (Pillow verify); records size and colour mode.
  5. Exact byte-duplicates (SHA-256), including cross-class pairs.
  6. Peeks inside `Augmented Image.zip` without extracting it, to re-check the
     augmented counts and the FreshOrange naming anomaly.

Writes outputs/inspect_report.json and prints a summary. Exit code 1 if a
hard check (1-4) fails.

Usage:
    python scripts/01_inspect_archive.py
    python scripts/01_inspect_archive.py --root <Original Image dir> --aug-zip <zip>
"""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_BASE = PROJECT / "dataset" / "bdd69gyhv8-1"
FRUITS = ["Apple", "Banana", "Grape", "Guava", "Jujube", "Orange",
          "Pomegranate", "Strawberry"]
FRESHNESS = ["Fresh", "Rotten"]
EXPECTED_FOLDERS = sorted(f + fr for f in FRESHNESS for fr in FRUITS)
PILOT = ["FreshApple", "RottenApple", "FreshBanana", "RottenBanana"]
EXPECTED_PER_FOLDER = 200
# Counts recorded on 13 Dec 2026 from the archive listing (PLAN.md).
EXPECTED_AUG = {"FreshApple": 734, "RottenApple": 738,
                "FreshBanana": 740, "RottenBanana": 736}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_jpgs(folder: Path):
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() == ".jpg")


def peek_augmented(zip_path: Path):
    """Count jpgs per folder and name prefixes inside the zip, no extraction."""
    counts = Counter()
    prefix_mismatch = defaultdict(Counter)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            parts = Path(name).parts
            if len(parts) < 2 or not name.lower().endswith(".jpg"):
                continue
            if "__MACOSX" in parts or Path(name).name.startswith("._"):
                continue
            folder = parts[-2]
            counts[folder] += 1
            m = re.match(r"^(.*) \(\d+\)\.jpg$", Path(name).name, re.I)
            prefix = m.group(1) if m else "<unparsed>"
            if prefix != folder:
                prefix_mismatch[folder][prefix] += 1
    return counts, {k: dict(v) for k, v in prefix_mismatch.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=DEFAULT_BASE / "original" / "Original Image")
    ap.add_argument("--aug-zip", type=Path,
                    default=DEFAULT_BASE / "Augmented Image.zip")
    ap.add_argument("--out", type=Path,
                    default=PROJECT / "outputs" / "inspect_report.json")
    args = ap.parse_args()

    failures = []
    report = {"root": str(args.root)}

    # 1. Folders
    found = sorted(p.name for p in args.root.iterdir() if p.is_dir())
    report["folders_found"] = found
    if found != EXPECTED_FOLDERS:
        failures.append(f"folder set differs: missing="
                        f"{sorted(set(EXPECTED_FOLDERS) - set(found))} extra="
                        f"{sorted(set(found) - set(EXPECTED_FOLDERS))}")
    print(f"[1] folders: {len(found)} found, expected {len(EXPECTED_FOLDERS)}")

    # 2. Counts
    counts = {}
    for name in found:
        counts[name] = len(list_jpgs(args.root / name))
    report["original_counts_all_folders"] = counts
    for name, n in counts.items():
        flag = "" if n == EXPECTED_PER_FOLDER else "  <-- not 200"
        print(f"[2] {name:20s} {n}{flag}")
        if name in PILOT and n != EXPECTED_PER_FOLDER:
            failures.append(f"{name} has {n} images, expected {EXPECTED_PER_FOLDER}")

    # 3. Prefix and numbering
    pat = {c: re.compile(rf"^{re.escape(c)} \((\d+)\)\.jpg$") for c in PILOT}
    bad_names, bad_numbers = [], {}
    for c in PILOT:
        nums = []
        for p in list_jpgs(args.root / c):
            m = pat[c].match(p.name)
            if not m:
                bad_names.append(f"{c}/{p.name}")
            else:
                nums.append(int(m.group(1)))
        expected = list(range(1, EXPECTED_PER_FOLDER + 1))
        if sorted(nums) != expected:
            missing = sorted(set(expected) - set(nums))
            dupes = sorted(k for k, v in Counter(nums).items() if v > 1)
            bad_numbers[c] = {"missing": missing, "duplicated": dupes}
    report["prefix_mismatches"] = bad_names
    report["numbering_problems"] = bad_numbers
    print(f"[3] prefix mismatches: {len(bad_names)}; "
          f"numbering problems: {len(bad_numbers)}")
    if bad_names:
        failures.append(f"{len(bad_names)} file names do not match folder prefix")
    if bad_numbers:
        failures.append(f"numbering problems in {sorted(bad_numbers)}")

    # 4. Open every pilot image; 5. hash for duplicates
    sizes = defaultdict(Counter)
    modes = defaultdict(Counter)
    corrupt = []
    by_hash = defaultdict(list)
    all_files = []
    for c in PILOT:
        for p in list_jpgs(args.root / c):
            rel = f"{c}/{p.name}"
            all_files.append((rel, p.stat().st_size))
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    sizes[c][f"{im.width}x{im.height}"] += 1
                    modes[c][im.mode] += 1
            except Exception as e:  # noqa: BLE001
                corrupt.append({"file": rel, "error": repr(e)})
            by_hash[sha256(p)].append(rel)

    report["corrupt"] = corrupt
    report["image_sizes_per_class"] = {c: dict(sizes[c].most_common())
                                       for c in PILOT}
    report["color_modes_per_class"] = {c: dict(modes[c]) for c in PILOT}
    print(f"[4] corrupt files: {len(corrupt)}")
    for c in PILOT:
        top = sizes[c].most_common(3)
        print(f"    {c:13s} {len(sizes[c])} distinct sizes, top: {top}; "
              f"modes: {dict(modes[c])}")
    if corrupt:
        failures.append(f"{len(corrupt)} images failed to open")

    dupes = [v for v in by_hash.values() if len(v) > 1]
    cross = [g for g in dupes
             if len({x.split('/')[0] for x in g}) > 1]
    report["exact_duplicate_groups"] = dupes
    report["cross_class_duplicate_groups"] = cross
    print(f"[5] exact-duplicate groups: {len(dupes)} "
          f"(cross-class: {len(cross)})")
    for g in dupes[:10]:
        print("    ", g)

    # Hash of sorted (name, size) list, as the final original-image list ID.
    listing = "\n".join(f"{n}\t{s}" for n, s in sorted(all_files))
    report["n_pilot_images"] = len(all_files)
    report["pilot_listing_sha256"] = hashlib.sha256(listing.encode()).hexdigest()
    print(f"    pilot images: {len(all_files)}; listing sha256: "
          f"{report['pilot_listing_sha256']}")

    # 6. Augmented zip peek (informational, not a hard check)
    if args.aug_zip.exists():
        aug_counts, aug_mismatch = peek_augmented(args.aug_zip)
        report["augmented_counts_all_folders"] = dict(sorted(aug_counts.items()))
        report["augmented_prefix_mismatches"] = aug_mismatch
        print("[6] augmented zip (not extracted):")
        for c in PILOT:
            n = aug_counts.get(c, 0)
            ok = "ok" if n == EXPECTED_AUG[c] else f"expected {EXPECTED_AUG[c]}"
            print(f"    {c:13s} {n}  ({ok})")
        print(f"    folders with prefix != folder name: "
              f"{ {k: v for k, v in aug_mismatch.items()} }")
    else:
        print(f"[6] augmented zip not found at {args.aug_zip}; skipped")

    report["failures"] = failures
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"report written: {args.out}")
    if failures:
        print("FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("ALL HARD CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
