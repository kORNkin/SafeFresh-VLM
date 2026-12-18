# Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality

Link: [Dataset](https://data.mendeley.com/datasets/bdd69gyhv8/1)

## Provenance

| Field | Value |
|-------|-------|
| Title | Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality |
| Source | Mendeley Data, version 1 |
| DOI | 10.17632/bdd69gyhv8.1 |
| Licence | CC BY 4.0 (re-confirmed on the Mendeley page by the researcher) |
| Companion paper | Sultana et al., Data in Brief, vol. 44, 108552, 2022 |
| Download date | 13 December 2026 |
| Archive file | `bdd69gyhv8-1.zip` (outer archive, about 3.3 GB) |
| Archive SHA-256 | `5799c68c17bdb6241f2e2a594da5a4f9731d4c3229b5a3333d160492d9bcbcd5` |
| Hash computed | 16 December 2026, on the local copy with `shasum -a 256 bdd69gyhv8-1.zip` |

Attribution: CC BY 4.0 requires citing the dataset and Sultana et al. in any report.
Do not redistribute the images in this repository. `dataset/` is git-ignored.

## Dataset structure

The outer archive holds two inner archives:

```
bdd69gyhv8-1.zip
└── bdd69gyhv8-1/
    ├── Original Image.zip     (extracted; used)
    └── Augmented Image.zip    (not extracted; excluded)
```

Local layout after extraction:

```
dataset/
├── bdd69gyhv8-1.zip
└── bdd69gyhv8-1/
    ├── Original Image.zip
    ├── Augmented Image.zip
    └── original/
        └── Original Image/
            └── <Freshness><Fruit>/*.jpg     (16 folders)
```

- There are 16 folders: 8 fruits (Apple, Banana, Grape, Guava, Jujube, Orange, Pomegranate, Strawberry) x 2 freshness values (Fresh, Rotten). Each holds 200 originals, 3,200 in total.
- The pilot uses only `FreshApple`, `RottenApple`, `FreshBanana` and `RottenBanana`. The other 12 folders are ignored.
- Files are `.jpg`, named `<Class> (<n>).jpg`, for example `FreshApple (1).jpg`. The names carry a running number only, with no specimen or session ID.
- `.DS_Store` files may exist and must be skipped.

## Class counts

Originals, used (checked 16 December 2026 on the extracted files):

| Class | Images |
|-------|--------|
| FreshApple | 200 |
| RottenApple | 200 |
| FreshBanana | 200 |
| RottenBanana | 200 |
| **Total** | **800** |

Augmented copies, excluded. These counts were recorded on 13 December 2026 from the archive listing, as noted in `PLAN.md`. `Augmented Image.zip` has not been extracted since then, so they have not been re-checked:

| Class | Images |
|-------|--------|
| FreshApple | 734 |
| RottenApple | 738 |
| FreshBanana | 740 |
| RottenBanana | 736 |
| **Total** | **2,948** |

## Label mapping

| Folder prefix | Label | Code |
|---------------|-------|------|
| `Fresh*` | `fresh` | 0 |
| `Rotten*` | `rotten` | 1 |

- The fruit is parsed from the folder name.
- Labels come from the folder name, never from the file name (see the anomaly below).
- Labels are visual categories assigned by the dataset authors. They are not validated against the proposal's Fresh/Unsafe definitions, so the pilot uses "rotten", not "unsafe".
- Do not derive freshness labels from Fruits-360 fruit-type labels.

## Exclusion of augmented images

All publisher-augmented copies are excluded from every split. They were generated from the 800 originals before any split existed, so a copy can land in a different split from its source and leak information into the test set. Source originals cannot be recovered from the file names. The exclusion is a path rule: only files under `Original Image/` are used.

## Discrepancies and anomalies

- Counts: the 800 originals and 2,948 augmented copies for apples and bananas match the paper's Table 1. No discrepancy.
- Naming anomaly: in `Augmented Image/FreshApple/`, the files are named `FreshOrange (n).jpg`. This does not affect the pilot because augmented images are excluded, but it is the reason labels come from folder names. The inspection script asserts that, for the originals, the file-name prefix equals the folder name.

- Second naming anomaly, found by the zip peek: in `Augmented Image/FreshPomegranate/`, the 797 files are named `FreshPomgranate (n).jpg` (spelling). Also irrelevant to the pilot.

## Image properties (pilot classes, originals)

From `scripts/01_inspect_archive.py`, run on 16 December 2026. Full output: `outputs/inspect_report.json`.

- All 800 images open without error. All are RGB.
- No exact byte-duplicates (SHA-256), within or across classes.
- Image sizes vary a lot, and differ by class:

| Class | Distinct sizes | Most common |
|-------|----------------|-------------|
| FreshApple | 169 | 4160x3120 (22), 3120x4160 (11) |
| RottenApple | 173 | 4160x3120 (18), 3120x4160 (9) |
| FreshBanana | 156 | 1200x1600 (26), 1600x1200 (15) |
| RottenBanana | 192 | 4160x3120 (6), 3120x4160 (4) |

- Shortcut risk: the most common FreshBanana size (1200x1600) is not among the common sizes of RottenBanana. Different cameras or resizing between classes is possible. The classifier could partly learn this. Note it for the error analysis. Do not claim it is a cause without testing.
- Listing ID: SHA-256 of the sorted list of `<class>/<file name>\t<size in bytes>` for the 800 pilot images is `29d43ba98c97cd097a26b62c8bc8d74ea4bff4124369111a6d255c6e28315429`.

## Near-duplicate grouping and splits

Built by `scripts/02_build_manifest.py` on 17 December 2026. Details: `splits/manifest_summary.json`.

- Method: 64-bit perceptual hash (pHash) per image. Two images of the same class are linked when their Hamming distance is at most 10. Linked images form one group, and a group always stays in one split.
- Threshold choice (10): chosen by viewing sample pairs (`--explore`, sheets in `outputs/phash_pairs/`). Pairs at distance 8 or less were the same physical fruit in every sample viewed. At 10 the samples were mixed, roughly half the same fruit. At 12 and above they were mostly different fruit. Merging two different fruit into one group cannot cause leakage, so the looser 10 was preferred. At 12, chained groups of 28 to 36 images appeared, which would distort the 30-image validation and test sets per class.
- Cross-class pairs: 5 cross-class pairs are at distance 10 or less. Grouping links same-class pairs only, so these are not merged.
- Result: 687 groups, 66 with more than one image, largest 14 images.
- Split: 70/15/15 per class, seed 42. Actual counts: 140 / 30 / 30 for each of the four classes, 560 / 120 / 120 in total.
- Manifest SHA-256: `fb526e001fabe6f0a7e0c289c5e9fe53a7a442d1d41c48e92e2c7d48933fa5a3`. Identical across separate runs.

### Known limitation: residual leakage (confirmed)

pHash finds near-identical frames, not the same fruit photographed again. The leakage audit in `scripts/05_error_analysis.py` compared each test image with its most similar train image using ResNet-50 features. It found clear cases of the same physical fruit split across train and test:

- Test FreshBanana_019, 021, 026 and 028 show the same pair of bananas as train FreshBanana_025, 027, 029 and 030 (cosine similarity 0.987 to 0.992).
- Test FreshBanana_022 and train FreshBanana_025 show the same bunch (cosine 0.993).

Images with consecutive numbers are often the same fruit from one photo session. Test results should be read as possibly optimistic. See `RESULTS.md` for a sensitivity check.

## How to reproduce the checks

```
.venv/bin/python scripts/01_inspect_archive.py
```

Defaults point to `dataset/bdd69gyhv8-1/original/Original Image` and `dataset/bdd69gyhv8-1/Augmented Image.zip`. The augmented zip is read in place, not extracted.

## Verification status

- [x] Archive SHA-256 recorded.
- [x] Original counts for the four used classes checked (200 each; all 16 folders have 200).
- [x] File-name prefix equals folder name for all 800 pilot originals, numbers 1 to 200 with no gaps or duplicates.
- [x] All 800 images open; no exact duplicates.
- [x] Augmented counts re-checked by reading the zip listing: 734 / 738 / 740 / 736, matching the earlier record.
- [x] Licence re-confirmed on the Mendeley page.
