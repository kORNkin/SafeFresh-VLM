"""Build the reproducible, group-aware split manifest (Phase 2).

What it does:
  1. Lists the 800 original pilot images (FreshApple, RottenApple,
     FreshBanana, RottenBanana). Labels come from the folder name.
  2. Computes a perceptual hash (pHash, 64 bits) for every image.
  3. Links two images of the SAME class when the Hamming distance between
     their hashes is <= THRESHOLD, and takes connected components as groups
     (near-duplicate clusters). Unlinked images form their own group.
  4. Splits groups (never single images) into train/val/test, about 70/15/15,
     separately inside each fruit x freshness class, with seed 42.
  5. Runs sanity checks and writes splits/manifest.csv plus
     splits/manifest_summary.json.

Two modes:
  --explore   Only look at the hash distances and save side-by-side example
              pairs at several distances to outputs/phash_pairs/, so the
              threshold can be chosen by eye. Writes no manifest.
  (default)   Build the manifest with --threshold (default THRESHOLD).

Usage:
    python scripts/02_build_manifest.py --explore
    python scripts/02_build_manifest.py
"""
import argparse
import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

PROJECT = Path(__file__).resolve().parent.parent
ORIG_ROOT_REL = Path("dataset/bdd69gyhv8-1/original/Original Image")
CLASSES = ["FreshApple", "RottenApple", "FreshBanana", "RottenBanana"]
SEED = 42
# Hamming distance (out of 64 bits) at or below which two same-class images
# are treated as near-duplicates. Chosen by viewing example pairs with
# --explore on 17 Dec 2026; see DATASET.md and GUIDE.md for the reasoning.
THRESHOLD = 10
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLITS = list(SPLIT_FRACTIONS)
NAME_RE = re.compile(r"^(?P<cls>[A-Za-z]+) \((?P<n>\d+)\)\.jpg$")


# ---------------------------------------------------------------- listing
def list_images() -> pd.DataFrame:
    """One row per original pilot image, sorted, with labels from folders."""
    rows = []
    for cls in CLASSES:
        folder = PROJECT / ORIG_ROOT_REL / cls
        for p in sorted(folder.iterdir()):
            if not p.is_file() or p.suffix.lower() != ".jpg":
                continue  # skips .DS_Store and anything else
            m = NAME_RE.match(p.name)
            assert m and m.group("cls") == cls, f"unexpected name {p}"
            freshness = "fresh" if cls.startswith("Fresh") else "rotten"
            rows.append({
                "image_id": f"{cls}_{int(m.group('n')):03d}",
                "path": str(ORIG_ROOT_REL / cls / p.name),
                "class": cls,
                "fruit": cls.replace("Fresh", "").replace("Rotten", "").lower(),
                "freshness": freshness,
                "label": 0 if freshness == "fresh" else 1,
            })
    df = pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)
    assert len(df) == 800, f"expected 800 images, found {len(df)}"
    assert "Augmented" not in "".join(df["path"]), "augmented image listed"
    return df


# ---------------------------------------------------------------- hashing
def open_small(path: Path, size: int = 512) -> Image.Image:
    """Open a JPEG at reduced resolution (fast) and apply EXIF rotation."""
    im = Image.open(path)
    im.draft("RGB", (size, size))  # JPEG decoder skips full-size decoding
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def compute_phashes(df: pd.DataFrame) -> np.ndarray:
    """Return an (N, 64) boolean array of pHash bits, one row per image."""
    bits = []
    for i, rel in enumerate(df["path"]):
        h = imagehash.phash(open_small(PROJECT / rel))
        bits.append(h.hash.flatten())
        if (i + 1) % 100 == 0:
            print(f"    hashed {i + 1}/{len(df)}")
    return np.array(bits, dtype=bool)


def hamming_matrix(bits: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances: number of differing bits for each pair."""
    b = bits.astype(np.int32)
    return (b[:, None, :] != b[None, :, :]).sum(axis=2)


# ---------------------------------------------------------------- grouping
def find_groups(df: pd.DataFrame, dist: np.ndarray, threshold: int) -> list:
    """Union-find over same-class pairs with distance <= threshold."""
    n = len(df)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cls = df["class"].to_numpy()
    for i in range(n):
        for j in range(i + 1, n):
            if cls[i] == cls[j] and dist[i, j] <= threshold:
                ri, rj = root(i), root(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)

    # Name each group after its class and its first member, so IDs are stable.
    roots = [root(i) for i in range(n)]
    ids = {}
    for i, r in enumerate(roots):
        if r not in ids:
            ids[r] = f"{cls[r]}_g{len([k for k in ids if cls[k] == cls[r]]) + 1:03d}"
    return [ids[r] for r in roots]


# ---------------------------------------------------------------- splitting
def assign_splits(df: pd.DataFrame, seed: int) -> dict:
    """Assign whole groups to splits, class by class, about 70/15/15.

    Groups of a class are shuffled with a seeded generator. Each group then
    goes to the split that is furthest below its target, as a fraction of
    that target. Ties go to train, then val, then test.
    """
    rng = np.random.default_rng(seed)
    group_split = {}
    for cls in CLASSES:
        sub = df[df["class"] == cls]
        sizes = sub.groupby("group_id").size().sort_index()
        order = rng.permutation(len(sizes))
        n_cls = len(sub)
        target = {s: SPLIT_FRACTIONS[s] * n_cls for s in SPLITS}
        count = {s: 0 for s in SPLITS}
        for k in order:
            gid, size = sizes.index[k], int(sizes.iloc[k])
            best = max(SPLITS, key=lambda s: (target[s] - count[s]) / target[s])
            group_split[gid] = best
            count[best] += size
    return group_split


def build(df_base: pd.DataFrame, dist: np.ndarray, threshold: int,
          seed: int) -> pd.DataFrame:
    df = df_base.copy()
    df["group_id"] = find_groups(df, dist, threshold)
    group_split = assign_splits(df, seed)
    df["split"] = df["group_id"].map(group_split)
    df["seed"] = seed
    cols = ["image_id", "path", "fruit", "freshness", "label",
            "group_id", "split", "seed"]
    return df[cols].sort_values("image_id").reset_index(drop=True)


def csv_text(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue()


# ---------------------------------------------------------------- checks
def check(man: pd.DataFrame) -> None:
    """Hard checks. Raises AssertionError on any failure."""
    assert man["image_id"].is_unique, "duplicate image_id"
    assert man["path"].is_unique, "duplicate path"
    assert len(man) == 800, f"{len(man)} rows, expected 800"
    assert man["split"].notna().all(), "image without a split"
    per_group = man.groupby("group_id")["split"].nunique()
    leaked = per_group[per_group > 1]
    assert leaked.empty, f"groups in more than one split: {list(leaked.index)}"
    assert not man["path"].str.contains("Augmented").any(), "augmented image"
    assert (man["seed"] == SEED).all()
    cls_from_path = man["path"].str.split("/").str[-2]
    assert ((cls_from_path.str.startswith("Rotten")).astype(int)
            == man["label"]).all(), "label does not match folder"


# ---------------------------------------------------------------- explore
def save_pair_sheets(df, dist, out_dir: Path, bands, per_band=6):
    """Save side-by-side thumbnails of same-class pairs at given distances."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cls = df["class"].to_numpy()
    rng = np.random.default_rng(SEED)
    thumb = 220
    for lo, hi in bands:
        iu = np.triu_indices(len(df), k=1)
        d = dist[iu]
        same = cls[iu[0]] == cls[iu[1]]
        sel = np.where(same & (d >= lo) & (d <= hi))[0]
        if len(sel) == 0:
            continue
        pick = rng.choice(sel, size=min(per_band, len(sel)), replace=False)
        sheet = Image.new("RGB", (2 * thumb + 10, len(pick) * (thumb + 24)),
                          "white")
        draw = ImageDraw.Draw(sheet)
        for row, k in enumerate(sorted(pick)):
            i, j = iu[0][k], iu[1][k]
            y = row * (thumb + 24)
            for col, idx in enumerate((i, j)):
                im = open_small(PROJECT / df["path"][idx], 256)
                im.thumbnail((thumb, thumb))
                sheet.paste(im, (col * (thumb + 10), y + 20))
            draw.text((2, y + 3), f"d={dist[i, j]}  {df['image_id'][i]}  vs  "
                      f"{df['image_id'][j]}", fill="black")
        sheet.save(out_dir / f"pairs_d{lo:02d}-{hi:02d}.jpg", quality=85)


def explore(df, dist):
    n = len(df)
    cls = df["class"].to_numpy()
    iu = np.triu_indices(n, k=1)
    d = dist[iu]
    same = cls[iu[0]] == cls[iu[1]]
    print("\nSame-class pairs with distance <= d (cumulative):")
    for t in [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]:
        print(f"    d<={t:2d}: {int(((d <= t) & same).sum()):5d} pairs")
    print("Cross-class pairs with distance <= d (cumulative):")
    for t in [6, 10, 14, 18]:
        print(f"    d<={t:2d}: {int(((d <= t) & ~same).sum()):5d} pairs")
    masked = dist.astype(float) + np.eye(n) * 999
    masked[cls[:, None] != cls[None, :]] = 999
    nn = masked.min(axis=1).astype(int)
    print("Nearest same-class neighbour distance, histogram:")
    for v, c in sorted(Counter(nn).items()):
        print(f"    {v:2d}: {c}")
    out = PROJECT / "outputs" / "phash_pairs"
    bands = [(0, 4), (5, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
             (19, 20), (21, 24)]
    save_pair_sheets(df, dist, out, bands)
    print(f"\nPair sheets written to {out}")


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--explore", action="store_true")
    ap.add_argument("--threshold", type=int, default=THRESHOLD)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if args.seed != SEED:
        print(f"WARNING: seed {args.seed} differs from the recorded seed {SEED}")

    df = list_images()
    print(f"[1] listed {len(df)} original images")
    print("[2] computing pHash ...")
    bits = compute_phashes(df)
    dist = hamming_matrix(bits)

    if args.explore:
        explore(df, dist)
        return 0

    print(f"[3] grouping with threshold {args.threshold}")
    man = build(df, dist, args.threshold, args.seed)
    check(man)

    # Determinism: building again from scratch must give identical bytes.
    man2 = build(df, dist, args.threshold, args.seed)
    text, text2 = csv_text(man), csv_text(man2)
    assert text == text2, "manifest not deterministic"
    digest = hashlib.sha256(text.encode()).hexdigest()

    group_sizes = man.groupby("group_id").size()
    balance = (man.assign(cls=man["freshness"] + "_" + man["fruit"])
               .pivot_table(index="cls", columns="split", values="image_id",
                            aggfunc="count", fill_value=0)[SPLITS])
    print("[4] checks passed. Images per class and split:")
    print(balance.to_string())
    print(f"    totals: {man['split'].value_counts()[SPLITS].to_dict()}")
    print(f"    groups: {len(group_sizes)}; multi-image groups: "
          f"{int((group_sizes > 1).sum())}; largest: {int(group_sizes.max())}")

    out_dir = PROJECT / "splits"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "manifest.csv").write_text(text)
    multi = group_sizes[group_sizes > 1].sort_values(ascending=False)
    summary = {
        "seed": args.seed,
        "phash": "imagehash.phash, 64 bits, image opened at <=512 px with "
                 "EXIF rotation applied",
        "threshold_hamming": args.threshold,
        "grouping": "same-class pairs with distance <= threshold, connected "
                    "components",
        "split_fractions": SPLIT_FRACTIONS,
        "split_method": "per class, groups shuffled with "
                        "numpy.random.default_rng(seed), each assigned to the "
                        "split furthest below its target",
        "n_images": len(man),
        "n_groups": int(len(group_sizes)),
        "n_multi_image_groups": int((group_sizes > 1).sum()),
        "group_size_counts": {int(k): int(v) for k, v in
                              group_sizes.value_counts().sort_index().items()},
        "multi_image_groups": {g: man.loc[man["group_id"] == g, "image_id"]
                               .tolist() for g in multi.index},
        "per_split_totals": man["split"].value_counts()[SPLITS].to_dict(),
        "per_class_split": balance.to_dict(orient="index"),
        "manifest_sha256": digest,
    }
    (out_dir / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(f"[5] wrote splits/manifest.csv (sha256 {digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
