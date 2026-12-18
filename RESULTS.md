# SafeFresh-VLM public-data pilot: results

Run date: 17 December 2026. All numbers below are copied from `outputs/metrics.json` and `outputs/error_analysis.json`.

## What was tested

Can a frozen, ImageNet-pretrained ResNet-50 plus a logistic-regression classifier separate fresh from rotten apples and bananas?

This measures **visual spoilage classification only**. It does not measure whether food is safe to eat.

| Item | Value |
|------|-------|
| Data | Fresh and Rotten Fruits dataset (Sultana et al., 2022; Mendeley Data, DOI 10.17632/bdd69gyhv8.1, CC BY 4.0). 800 original images: 200 each of fresh apple, rotten apple, fresh banana and rotten banana. Publisher-augmented copies excluded |
| Task | Binary: fresh (0) vs rotten (1). Fruit kept as metadata |
| Split | 560 train / 120 validation / 120 test, 70/15/15 per class, seed 42. Near-duplicate groups (pHash, Hamming distance 10 or less) kept within one split |
| Features | torchvision ResNet-50, `IMAGENET1K_V2` weights, frozen, 2048-d pooled output, CPU |
| Classifier | StandardScaler + L2 logistic regression, both fitted on train only |
| Chosen on validation | C = 1000 (lowest validation log-loss; C of 10 and above gave nearly the same log-loss). Decision threshold on P(rotten) = 0.42 |
| Threshold rule (fixed before testing) | Among thresholds 0.01 to 0.99 with validation accuracy within 2 points of the accuracy at 0.50, pick the one with the fewest validation rotten-predicted-fresh misses; ties go to the one closest to 0.50 |
| Test runs | One |

## Test results

Test set size: **120 images** (60 fresh, 60 rotten; 30 per fruit and freshness).

Confusion matrix (rows = true label, columns = predicted label):

| | Predicted fresh | Predicted rotten |
|---|---|---|
| **True fresh** | 60 | 0 |
| **True rotten** | 2 | 58 |

**Rotten-labelled images predicted fresh: 2 / 60 = 3.3%** (exact 95% confidence interval 0.4% to 11.5%).

| Metric | Value |
|--------|-------|
| Accuracy | 118 / 120 = 98.3% (bootstrap 95% CI 95.8% to 100%) |
| Rotten: precision / recall / F1 | 1.000 / 0.967 / 0.983 |
| Fresh: precision / recall / F1 | 0.968 / 1.000 / 0.984 |
| Fresh predicted rotten | 0 / 60 |

Per fruit:

| Fruit | n | Accuracy | Rotten predicted fresh |
|-------|---|----------|------------------------|
| Apple | 60 | 60 / 60 | 0 / 30 |
| Banana | 60 | 58 / 60 | 2 / 30 (6.7%) |

For reference only (not the result): validation accuracy was 120 / 120 at the chosen threshold, with 0 / 60 rotten predicted fresh. The threshold was chosen on this set, so this number is optimistic by construction.

The threshold made no difference on the test set. Both misses had P(rotten) below 0.42 and below 0.50, and no test image fell between the two.

## Observed misses

Both test errors are rotten bananas predicted fresh. Images: `outputs/misses/` (not committed; regenerate with `scripts/05_error_analysis.py`).

1. **RottenBanana_115**, P(rotten) = 0.006. A single banana photographed upright on a white background, with a torn, dried stem at the top and a hard shadow. The peel is mostly dark brown to black with a few yellow patches: strong colour change. The model was very confident and wrong. Its most similar train image has a cosine similarity of only 0.69 (the median for test images is 0.91), so the photo looks unlike the training images. The unusual upright framing is a possible factor. Not tested.
2. **RottenBanana_032**, P(rotten) = 0.218. A bunch of about four bananas on a light blue background. The peels are still largely yellow, with large dark patches along the ridges: partial colour change, less severe than most rotten bananas in the set. The neighbouring image RottenBanana_031 has the same background and a similar bunch, and was correctly predicted rotten (P = 0.833). A possible factor is the blue background, which also appears in some fresh-banana photos. Not tested.

Least-confident correct test predictions (for context): RottenApple_080 (P = 0.775) and RottenApple_082 (P = 0.816), both apples with a single sunken brown lesion on an otherwise intact orange-red skin.

## Leakage audit and sensitivity check

The near-duplicate grouping does not catch every repeat photo of the same fruit. Comparing each test image with its most similar train image (cosine similarity of the frozen features) found clear cases of the same fruit in both sets: test FreshBanana_019, 021, 026 and 028 match train FreshBanana_025, 027, 029 and 030 (cosine 0.987 to 0.992).

Sensitivity check, using the same predictions (no retraining): results on test images whose most similar train image is below a similarity cut. The cuts were not tuned; all three are reported.

| Test images kept | n | Removed | Errors | Rotten predicted fresh |
|------------------|---|---------|--------|------------------------|
| Cosine below 0.97 | 104 | 16 | 2 | 2 / 60 |
| Cosine below 0.95 | 86 | 34 | 1 | 1 / 57 |
| Cosine below 0.90 | 51 | 69 | 1 | 1 / 43 |

The removed images were mostly fresh images (all 16 at the 0.97 cut, 31 of 34 at 0.95, 52 of 69 at 0.90). All removed images were predicted correctly except RottenBanana_032, one of the two misses, whose most similar train image has cosine 0.951; it drops out at the 0.95 and 0.90 cuts. The error count did not rise when near-twins were removed. This does not prove the absence of leakage effects, but there is no sign that the headline number depends on them.

## Limitations

- Small test set. With 60 rotten test images, one miss moves the headline rate by 1.7 points, and the confidence interval is wide (0.4% to 11.5%).
- Residual specimen leakage between splits is confirmed for some fresh-banana images. Results may be optimistic.
- Two fruits, one public dataset, photographed on mostly plain backgrounds. Not tested on other fruits, cameras or settings.
- Possible shortcuts (background colour, camera and image size differ between classes, see `DATASET.md`) are untested.
- Labels are the dataset authors' visual categories. They are not validated against the proposal's Fresh/Unsafe definitions.
- Before the test run, the C grid was extended from a top value of 10 to 1000 because the first validation run picked the grid edge. This used validation only.

## How to reproduce

From the project root, with the originals extracted to `dataset/bdd69gyhv8-1/original/` and the ResNet-50 weights cached (works offline):

```
bash scripts/run_all.sh
```

This runs `01_inspect_archive.py`, `02_build_manifest.py`, `03_extract_features.py`, `04_train_eval.py --select`, `04_train_eval.py --test` and `05_error_analysis.py`, then prints output hashes. Two runs from a clean state on 17 December 2026 produced identical files:

| File | SHA-256 |
|------|---------|
| `splits/manifest.csv` | `fb526e001fabe6f0a7e0c289c5e9fe53a7a442d1d41c48e92e2c7d48933fa5a3` |
| `outputs/features/resnet50_features.npy` | `c01e009e35250497f539fada4cf2b56fda0e2db1ba815c60060dc80d9ffa29a3` |
| `outputs/selection.json` | `9c65e591e12429893de9581ba8656b8931904ba3d83baf83cdccae315347ef48` |
| `outputs/predictions.csv` | `da482cb6f20ba5241be55cebfc0448c151b1b6892d2e268353f32594c6ce5b7a` |
| `outputs/metrics.json` | `ac5e49e81aeefd6a8fa818bef24d7b56051c2f5856c9ca221f183a81a0cd4b6a` |
| `outputs/error_analysis.json` | `9d299966b31a1965b08bcfe0acd34454927535cc4c4eda43be8392ecfdfc9a73` |

Environment: Python 3.13.5, torch 2.15.0, torchvision 0.29.2, scikit-learn 1.10.0, macOS arm64, CPU only.
