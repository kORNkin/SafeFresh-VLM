# Beginner's guide to the SafeFresh-VLM pilot

This guide explains, step by step, everything that was built and run on 16 and 17 December 2026: what each step does, why it exists, and what actually came out. It assumes no machine-learning background.

---

## 0. How to read this guide

- Open it in VS Code and press `Cmd+Shift+V` for the preview, so the images show. Everything here works offline.
- Some images it links to (pair sheets, misses, leak audit) live in folders that git ignores, because they are made from dataset photos. They exist on this Mac. If one is missing, rerun the script named next to it.
- Read sections 1 to 7 in order. Each takes 10 to 20 minutes. Section 8 is the results, section 9 lists what you need to check or decide, section 10 is a glossary, and section 11 has answers to the "Check yourself" questions.
- To rerun everything offline, from the project root:

  ```
  bash scripts/run_all.sh
  ```

  It takes about 3 minutes and prints file hashes. They should match the table in [RESULTS.md](RESULTS.md).

---

## 1. The big picture

**The question.** If you take a well-known image network that was trained on everyday photos, and add a very simple classifier on top, can it tell fresh from rotten apples and bananas?

**Why it matters for the project.** The proposal plans "two CNN baselines" later. This pilot is a small, early version of one of them. It also gives the Status Report real results instead of plans.

**The pipeline:**

```
800 original photos (dataset/)
   │  01  inspect: counts, names, corrupt files, duplicates
   ▼
manifest: which photo goes to train / validation / test   (splits/manifest.csv)
   │  02  near-duplicate groups + seeded split
   ▼
800 feature vectors, 2048 numbers each                     (outputs/features/)
   │  03  frozen ResNet-50, run once
   ▼
classifier + decision threshold, chosen on validation      (outputs/selection.json)
   │  04  --select
   ▼
one prediction per test photo + metrics                    (outputs/predictions.csv, metrics.json)
   │  04  --test   (run once)
   ▼
look at the mistakes, check for leakage                    (outputs/error_analysis.json)
      05
```

**What it does not claim.** The labels "fresh" and "rotten" are the dataset authors' visual categories. The pilot measures whether a model sees visible spoilage. It does not measure whether food is safe to eat, so the word "unsafe" is never used for results.

---

## 2. Step 1: Inspecting the dataset

Script: [scripts/01_inspect_archive.py](scripts/01_inspect_archive.py)

**The problem.** Before using any data you need to know it is what you think it is. Are all the files there? Are labels consistent? Are any images broken or copied twice?

**The idea in plain words.** Like counting the stock in a shop before opening. You don't trust the delivery note; you count.

**What the code does.**
1. Checks that all 16 class folders exist (8 fruits × fresh/rotten).
2. Counts the photos in each folder. 200 are expected.
3. For the 4 folders we use, checks that every file name starts with its folder name and that the numbers run 1 to 200 with no gaps. Labels come from folder names, so a mismatch would mean a wrong label.
4. Opens every photo with Pillow to make sure none is corrupt, and records its size.
5. Computes a SHA-256 fingerprint of each file. Two files with the same fingerprint are byte-for-byte copies.
6. Reads the list of files inside `Augmented Image.zip` without extracting it, to re-check the counts of the excluded augmented images.

**How to run it.** `.venv/bin/python scripts/01_inspect_archive.py`

**What actually happened.**
- All 16 folders have exactly 200 photos. All names match. None is corrupt, and there are no exact duplicates.
- The augmented counts matched your earlier note (734 / 738 / 740 / 736).
- A second naming oddity turned up: augmented `FreshPomegranate` files are spelled `FreshPomgranate`. It doesn't matter for us.
- Photo sizes differ between classes. Most fresh-banana photos are 1200×1600, while the other classes are mostly 4160×3120. This hints that different cameras or settings were used. It is a possible "shortcut" (see the glossary) that we keep in mind.

**What could go wrong.** Taking labels from file names instead of folder names. In the augmented `FreshApple` folder the files are called `FreshOrange (n).jpg`, so file names cannot be trusted.

**Check yourself.**
- Q1. Why open every image if we never train on the raw pixels in this step?
- Q2. Why is a size difference between classes a risk?

---

## 3. Step 2: Building the split manifest

Script: [scripts/02_build_manifest.py](scripts/02_build_manifest.py)

### 3.1 The problem

We need three separate sets of photos:

| Set | Size | Job |
|-----|------|-----|
| Train | 560 | The classifier learns from these |
| Validation | 120 | We use these to make choices (settings, threshold) |
| Test | 120 | Used once at the end to measure performance honestly |

The danger is **data leakage**: if two nearly identical photos of the same fruit end up in train and test, the test is partly a memory test. The score looks better than the model really is.

### 3.2 The idea in plain words

Think of an exam. If the exam questions are copies of practice questions, a high score proves nothing. So before splitting, we find photos that are near-copies of each other, tie them together into a **group**, and move whole groups, never single photos.

### 3.3 How near-copies are found: pHash

A **perceptual hash (pHash)** shrinks a photo to a tiny greyscale image and turns its overall light-and-dark pattern into 64 bits (64 ones and zeros). Two photos that look alike get similar bit patterns.

The **Hamming distance** between two hashes is the number of bits that differ, from 0 (identical pattern) to 64.

In the code:
- [`open_small`](scripts/02_build_manifest.py#L79) opens each photo at reduced size (fast) and applies EXIF rotation, so a phone photo stored sideways is turned the right way first.
- [`compute_phashes`](scripts/02_build_manifest.py#L87) computes the 64 bits per photo.
- [`hamming_matrix`](scripts/02_build_manifest.py#L98) computes the distance between every pair (800 × 800).
- [`find_groups`](scripts/02_build_manifest.py#L105) links two photos of the same class when their distance is at most the threshold. Linked photos form one group, and if A links to B and B links to C, all three are one group. This uses a method called union-find.

### 3.4 Choosing the threshold by eye

Which distance counts as "the same fruit"? There is no correct formula, so the plan says look at examples. Running `--explore` saves sheets of random photo pairs at each distance band to `outputs/phash_pairs/`:

- [pairs at distance 0 to 4](outputs/phash_pairs/pairs_d00-04.jpg): clearly the same fruit, slightly different shots.
- [pairs at distance 5 to 8](outputs/phash_pairs/pairs_d05-08.jpg): still the same fruit in every sample.
- [pairs at distance 9 to 10](outputs/phash_pairs/pairs_d09-10.jpg): mixed. About half are the same fruit.
- [pairs at distance 11 to 12](outputs/phash_pairs/pairs_d11-12.jpg) and [13 to 14](outputs/phash_pairs/pairs_d13-14.jpg): mostly different fruit that merely look alike (one dark banana on a white sheet).

**Chosen: 10.** The reasoning:
- Grouping two *different* fruits together does no harm to honesty; it only makes the split slightly less flexible.
- Missing two photos of the *same* fruit does cause leakage.
- So when unsure, group more. But at 12, groups chain together into blobs of 28 to 36 photos, which is too big when each class only has 30 test photos.

Result: 687 groups. 621 photos stand alone, 66 groups have 2 or more photos, and the largest has 14.

### 3.5 Splitting by group

[`assign_splits`](scripts/02_build_manifest.py#L134) works class by class (fresh apple, rotten apple, fresh banana, rotten banana):
1. Shuffle that class's groups with a random generator started from **seed 42**. The same seed always gives the same shuffle, which makes the split reproducible.
2. Go through the groups one by one. Put each in whichever split is furthest below its target (140 / 30 / 30).

Doing it per class is called **stratification**: every split gets the same mix of fruit and freshness.

### 3.6 Checks

[`check`](scripts/02_build_manifest.py#L177) stops the script if any of these fail:
- every photo appears exactly once;
- no group is in two splits;
- no augmented photo is listed;
- each label matches its folder.

Then [`main`](scripts/02_build_manifest.py#L249) builds the manifest a second time from scratch and confirms the two copies are byte-identical.

### 3.7 What actually happened

- The split came out exactly 140 / 30 / 30 for each class.
- Manifest SHA-256: `fb526e00…fa5a3`. It was identical across separate runs.
- Outputs: [splits/manifest.csv](splits/manifest.csv) (one row per photo) and [splits/manifest_summary.json](splits/manifest_summary.json) (settings, group list, counts).

### 3.8 What could go wrong (and did)

pHash compares the overall picture. Two photos of the *same* fruit from a different angle can have very different hashes. Step 5 confirmed this happened for some fresh-banana photos. See section 6.3.

**Check yourself.**
- Q3. Why move whole groups rather than single photos?
- Q4. Why is it safer to pick a threshold that is slightly too loose than slightly too strict?
- Q5. What would happen if you tried seeds 1 to 50 and kept the one with the best test score?

---

## 4. Step 3: Extracting features with a frozen ResNet-50

Script: [scripts/03_extract_features.py](scripts/03_extract_features.py)

### 4.1 The problem

A photo is millions of numbers (pixels). A simple classifier cannot learn "rotten" directly from that with only 560 examples.

### 4.2 The idea in plain words

**ResNet-50** is a 50-layer neural network that was already trained by others on ImageNet, 1.2 million everyday photos in 1,000 categories. Along the way it learned to detect useful visual patterns: edges, colours, textures, shapes.

We cut off its last layer, the one that names the 1,000 categories. What remains turns any photo into a **feature vector** of 2,048 numbers that summarise what the network "sees". Similar-looking photos get similar vectors.

**Frozen** means we never change the network's weights. We only use it as a fixed translator from photo to numbers. That is why it is fast, runs on a laptop CPU, and needs no GPU.

### 4.3 What the code does

- [Line 35](scripts/03_extract_features.py#L35): picks the weights `IMAGENET1K_V2`, the newer torchvision version. They load from the local cache, so no internet is needed.
- [Line 58](scripts/03_extract_features.py#L58): `model.fc = torch.nn.Identity()` replaces the final 1000-category layer with "pass through unchanged", so the output is the 2,048 numbers.
- The weights' own preprocessing does three things: resize the short side to 232 pixels, cut out the central 224×224 square, and normalise the colours the way ImageNet photos were. There is no random augmentation, so the same photo always gives the same numbers.
- `model.eval()` and `torch.no_grad()` switch off all training behaviour.
- The output is saved once to `outputs/features/` (about 6.5 MB) so later steps never rerun the network.

### 4.4 What actually happened

800 photos took 2 minutes 19 seconds on CPU. The output is an array of 800 × 2,048 numbers, with no missing or infinite values. Rerunning gives byte-identical files.

### 4.5 What could go wrong

- No internet and no cached weights: the script would fail. The weights were downloaded on 17 December and are now cached in `~/.cache/torch/hub/checkpoints/`.
- The centre crop cuts off photo edges. A fruit near the edge could be partly cut. That is a possible cause of errors to keep in mind.

**Check yourself.**
- Q6. Why does the frozen approach need far less data than training a network from scratch?
- Q7. Why must there be no random augmentation in this step?

---

## 5. Step 4: Training the classifier and choosing the threshold

Script: [scripts/04_train_eval.py](scripts/04_train_eval.py)

### 5.1 The problem

We now have 2,048 numbers per photo and need a rule that turns them into "fresh" or "rotten". We also need to make two choices without cheating: how strongly to restrain the classifier, and where to draw the line between fresh and rotten.

### 5.2 The idea in plain words

**Logistic regression** gives each of the 2,048 numbers a weight, adds them up, and squashes the total into a probability between 0 and 1. Here that is P(rotten), the model's estimate that the photo is rotten.

**Regularisation (C)** stops the model leaning too hard on a few numbers that happen to fit the training photos. Small C means strong restraint (simpler model); large C means little restraint.

The **threshold** is the cut-off: if P(rotten) is at or above it, the answer is "rotten". The default is 0.5. Lowering it catches more rotten fruit, at the risk of calling some fresh fruit rotten.

**StandardScaler** rescales each of the 2,048 numbers to a comparable range. It learns those ranges from the training photos only. Learning them from validation or test photos would let information leak in.

### 5.3 Two stages, so the test set cannot influence any choice

**Stage 1, `--select`** ([`select`](scripts/04_train_eval.py#L100)). Only train and validation are loaded; the test photos are not even read.

1. For each C in 0.0001 … 1000, train on the train set and score on validation with **log-loss**. Log-loss rewards confident correct answers and punishes confident wrong ones, so it can tell models apart even when their accuracy is the same.
2. Pick the C with the lowest validation log-loss.
3. Choose the threshold with this rule, written into the script before any test prediction existed:
   > Consider thresholds 0.01 to 0.99. Keep those whose validation accuracy is within 2 percentage points of the accuracy at 0.50. Among them, pick the one with the fewest rotten photos predicted fresh. If several tie, pick the one closest to 0.50.
4. Save every choice to `outputs/selection.json`.

**Stage 2, `--test`** ([`test`](scripts/04_train_eval.py#L236)). Reads the frozen choices, retrains on train, then predicts validation and test exactly once.

### 5.4 What actually happened

Stage 1, validation only (C = 0.001 and 0.1 rows omitted; all rows are in `outputs/selection.json`):

| C | Validation log-loss | Accuracy at 0.5 | Rotten predicted fresh at 0.5 |
|---|---------------------|-----------------|-------------------------------|
| 0.0001 | 0.445 | 85.8% | 16 |
| 0.01 | 0.107 | 96.7% | 4 |
| 1 | 0.034 | 98.3% | 2 |
| 10 | 0.028 | 99.2% | 1 |
| 100 | 0.025 | 99.2% | 1 |
| 1000 | 0.024 | 99.2% | 1 |

- The first run only went up to C = 10, and it picked 10, the edge of the grid. When the best value sits on the edge, the true best might lie beyond it, so the grid was extended to 1000. Only validation was used for this. From 10 upward the results barely change, so the grid stopped there.
- **C = 1000 was chosen.** This means almost no restraint. That is reasonable here because fresh and rotten are almost perfectly separable in this feature space.
- **Threshold = 0.42 was chosen.** At 0.50, one rotten validation photo (RottenApple_084, P = 0.429) was called fresh. Lowering to 0.42 catches it with no loss in accuracy. Be aware that this choice rests on a single photo.

Stage 2: see section 8.

### 5.5 What could go wrong

- Looking at test results and then changing C or the threshold. The two-stage design prevents this, and `selection.json` records `test_used: true` once stage 2 has run.
- Fitting the scaler on all 800 photos. Here it is fitted inside the pipeline, which only ever sees train photos.

**Check yourself.**
- Q8. Why use log-loss rather than accuracy to choose C?
- Q9. The threshold was chosen to fix one validation photo. Why is that a weak basis, and why is it still acceptable here?
- Q10. Why must the threshold rule be written down before seeing test results?

---

## 6. Step 5: Metrics and error analysis

Scripts: metrics in [scripts/04_train_eval.py](scripts/04_train_eval.py) (`metrics_for`, line 175), error analysis in [scripts/05_error_analysis.py](scripts/05_error_analysis.py)

### 6.1 Reading the metrics

- **Confusion matrix:** a 2×2 table of true label (rows) against predicted label (columns). The diagonal holds correct answers. Picture: [outputs/confusion_matrix.png](outputs/confusion_matrix.png)
- **Rotten predicted fresh:** the headline number. It counts missed spoilage, the error the project cares about most. Always shown as a fraction such as 2 / 60, not only a percentage.
- **Recall (rotten):** of all truly rotten photos, the share caught. **Precision (rotten):** of all photos called rotten, the share that really were. **F1** combines the two.
- **Confidence intervals:** the test set is small, so the true rate could differ from what we measured.
  - For "rotten predicted fresh" we use the exact Clopper-Pearson interval ([`clopper_pearson`](scripts/04_train_eval.py#L161)), which works even for counts like 0 or 2.
  - For accuracy we use a **bootstrap**: resample the 120 test photos with replacement 2,000 times and see how much accuracy moves.

### 6.2 Looking at the mistakes

[05_error_analysis.py](scripts/05_error_analysis.py) lists every test error, copies the photos to `outputs/misses/`, and makes a sheet: [test errors](outputs/misses/test_errors_sheet.jpg). It also shows the [least-confident correct predictions](outputs/misses/least_confident_correct_sheet.jpg). The descriptions of what is visible are in [RESULTS.md](RESULTS.md#observed-misses).

### 6.3 The leakage audit (an important finding)

For each test photo, the script finds its most similar train photo by comparing feature vectors with **cosine similarity**. It runs from −1 to 1; 1 means the vectors point the same way, so the photos look the same to the network.

The [top pairs](outputs/leak_audit/top_test_train_pairs.jpg) show that test FreshBanana_019, 021, 026 and 028 are the same two bananas as train FreshBanana_025, 027, 029 and 030. pHash missed them because the framing shifted slightly. This is real leakage, as warned in the plan.

**What was done about it.** The test had already run once. Re-splitting and re-testing would mean using the test set twice, so that decision is left to you (section 9). Instead a **sensitivity check** was run, which needs no retraining: recount the results on only those test photos with no near-twin in train, at three similarity cuts (0.97, 0.95, 0.90). The error count did not go up. That suggests the headline result does not rest on the leaked photos, but it is not proof.

**Check yourself.**
- Q11. Why report "2 / 60" and not only "3.3%"?
- Q12. With 0 misses out of 60, can you claim the model never misses rotten fruit?
- Q13. Why was the leakage not fixed by re-splitting straight away?

---

## 7. Step 6: Reproducibility check

Script: [scripts/run_all.sh](scripts/run_all.sh)

**The problem.** A result that cannot be reproduced cannot be trusted or reviewed.

**What was done.** All outputs were deleted and the whole pipeline was rerun from scratch. The SHA-256 fingerprints of all six key output files were identical to the first run. These hashes are listed in [RESULTS.md](RESULTS.md#how-to-reproduce).

**Why it works.**
- The seed is fixed at 42 everywhere randomness appears (split shuffle, bootstrap).
- Everything runs on CPU.
- Files are listed in sorted order.
- There is no random augmentation.

**Check yourself.**
- Q14. Name two things that could make a rerun give different numbers on another computer.

---

## 8. Results summary

The full write-up is in [RESULTS.md](RESULTS.md). The key numbers on the test set (120 photos, one run):

| | Predicted fresh | Predicted rotten |
|---|---|---|
| **True fresh** | 60 | 0 |
| **True rotten** | 2 | 58 |

- Rotten predicted fresh: **2 / 60 = 3.3%** (95% CI 0.4% to 11.5%).
- Accuracy: 118 / 120 = 98.3% (95% CI 95.8% to 100%).
- Apples: 60 / 60 correct. Bananas: 58 / 60. Both misses were rotten bananas.

How to say it in the Status Report, in one sentence:

> On a held-out test set of 120 public images, a frozen ResNet-50 with logistic regression labelled 2 of 60 rotten-labelled images as fresh (3.3%, 95% CI 0.4–11.5%). Some same-fruit photos were split across train and test, so this may be optimistic.

---

## 9. Decisions made for you, and what you need to do

### Decisions taken while you were away

| Decision | Choice | Where to change it |
|----------|--------|--------------------|
| pHash threshold | 10 | `THRESHOLD`, [02_build_manifest.py:46](scripts/02_build_manifest.py#L46) |
| Split method | Per-class greedy assignment of shuffled groups, seed 42 | `assign_splits` |
| ResNet weights | `IMAGENET1K_V2` | [03_extract_features.py:35](scripts/03_extract_features.py#L35) |
| Classifier | Logistic regression only; the optional MLP was skipped | `make_model` |
| C grid | Extended to 1000 after the first run chose the edge (validation only) | [04_train_eval.py:56](scripts/04_train_eval.py#L56) |
| Threshold rule | See section 5.3 | docstring of `04_train_eval.py` |

**One change from what I proposed before you left.** I had proposed: "the highest threshold where validation rotten recall stays at or above 95%". While implementing it I saw a flaw: if recall at 0.5 is already 100%, that rule pushes the threshold *above* 0.5, which can increase missed rotten fruit, the opposite of the plan's intent. I replaced it with the rule in section 5.3, which matches PLAN.md Phase 3 ("reduce rotten-predicted-fresh misses on validation while keeping validation accuracy acceptable"). This was decided before any test prediction existed.

### What you need to do

1. **Look at the pHash pair sheets** (section 3.4) and say whether 10 looks right to you.
2. **Decide about the leakage** (section 6.3). Options:
   - **(a) Keep this run as the result**, with the leakage limitation and the sensitivity check, as written now. This is honest and simple. Recommended for the Status Report.
   - **(b) Also run a stricter grouping** (for example, also link photos whose feature cosine is above a set value) as a clearly labelled second analysis. It would reuse the test set, so it must be reported next to run (a), never instead of it.
3. **Review [RESULTS.md](RESULTS.md)**, especially the descriptions of the two misses. Open the photos yourself and correct my wording if you see something different.
4. **Write the Notion Status Report** (PLAN.md section 8). RESULTS.md has everything for the "Results" and "Limitations" parts.
5. **Commit.** Your "Inspect dataset" commit covers step 1. Nothing from 17 December has been committed. When ready, commit the scripts, the `splits/` files, `outputs/*.json`, `outputs/predictions.csv`, `outputs/confusion_matrix.png`, RESULTS.md, DATASET.md, GUIDE.md, PLAN.md and .gitignore. The dataset and image folders are git-ignored.

---

## 10. Glossary

| Term | Meaning |
|------|---------|
| Augmentation | Making extra training photos by flipping, rotating or recolouring existing ones |
| Bootstrap | Estimating uncertainty by resampling the data many times with replacement |
| C | Logistic-regression setting: small C = strong regularisation, large C = weak |
| Clopper-Pearson interval | An exact confidence interval for a proportion, valid for small counts |
| Confusion matrix | Table of true labels against predicted labels |
| Cosine similarity | How similar two feature vectors are, from −1 to 1 |
| Data leakage | Information from the test set reaching training, making results look better than they are |
| EXIF | Hidden photo metadata, including which way the phone was held |
| Feature vector | A list of numbers that summarises an image (here, 2,048 numbers) |
| Frozen backbone | A pretrained network used as-is, with its weights not updated |
| Hamming distance | Number of positions where two bit strings differ |
| ImageNet | A dataset of 1.2 million labelled photos used to pretrain image networks |
| Log-loss | A score of probability quality that heavily penalises confident mistakes |
| Logistic regression | A simple classifier that outputs a probability from a weighted sum |
| Manifest | A table listing every image, its label and its split |
| pHash | Perceptual hash: a 64-bit fingerprint of an image's overall look |
| Precision / recall | Of predicted rotten, share truly rotten / of truly rotten, share caught |
| Regularisation | A penalty that keeps a model simple to avoid fitting noise |
| Seed | The starting number for a random generator; a fixed seed gives the same "random" results |
| Shortcut | A model learning an accidental cue (background, camera) instead of the real one |
| StandardScaler | Rescales each feature to mean 0 and standard deviation 1, learned from train only |
| Stratification | Keeping the same class mix in every split |
| Threshold | The P(rotten) cut-off above which the answer is "rotten" |
| Train / validation / test | Data to learn from / to make choices with / to measure once at the end |

---

## 11. Answers to "Check yourself"

- **Q1.** A corrupt photo would crash or silently break later steps, and opening also gives sizes, which revealed the possible camera shortcut.
- **Q2.** If fresh and rotten photos come from different cameras, a model could learn the camera instead of the spoilage and still score well on this dataset.
- **Q3.** Near-copies in different splits let the model "recognise" a test photo from training, which inflates the score.
- **Q4.** Too loose only merges some unrelated photos (small cost to split balance). Too strict lets same-fruit photos leak into test (cost to honesty).
- **Q5.** That is tuning on the test set. The chosen score would be lucky, not typical. Fix the seed in advance, and report all seeds if you try several.
- **Q6.** The network already learned general visual patterns from 1.2 million photos. We only fit 2,049 numbers (one weight per feature plus one offset), not 25 million.
- **Q7.** Features are computed once and reused. Random changes would make them differ between runs and break reproducibility.
- **Q8.** Validation accuracy was 99.2% for several C values, a tie. Log-loss still separates them because it also looks at how confident the probabilities are.
- **Q9.** One photo could easily have gone the other way, so 0.42 vs 0.50 is not a robust choice. It is acceptable because the rule was fixed in advance and, on test, both misses had P(rotten) below 0.42 anyway, so the choice changed nothing.
- **Q10.** Otherwise you could, even unintentionally, pick a rule that happens to look good on test. That makes the test score optimistic.
- **Q11.** "3.3%" hides how small the sample is. "2 / 60" shows that one more miss would change the rate by 1.7 points.
- **Q12.** No. By the "rule of three", 0 out of 60 is still compatible with a true miss rate up to about 5%.
- **Q13.** Re-splitting after seeing test results means using the test set a second time, so the decision belongs to the researcher and must be reported openly.
- **Q14.** Different library versions (for example a newer torch), different hardware (floating-point differences on another CPU or a GPU), or a different copy of the dataset (check the zip SHA-256).
