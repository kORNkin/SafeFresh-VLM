"""Error analysis and leakage audit (Phase 5). Uses saved outputs only.

1. Lists every test error, rotten-predicted-fresh first, and the test images
   the model was least sure about (P(rotten) closest to the threshold).
2. Saves a small copy of each test error, plus a contact sheet, to
   outputs/misses/ so a human can look at them.
3. Leakage audit: for every test image, finds its most similar TRAIN image
   by cosine similarity of the frozen ResNet-50 features. Very similar
   pairs may be the same physical fruit that the pHash grouping missed.
   Saves the most similar pairs to outputs/leak_audit/ for viewing.
4. Records the original image size of each error (shortcut check).

Writes outputs/error_analysis.json. Does not retrain or re-predict.

Usage:
    python scripts/05_error_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs"
N_UNCERTAIN = 5
N_AUDIT_PAIRS = 8
SENSITIVITY_CUTS = [0.97, 0.95, 0.90]


def thumb(path: Path, size: int) -> Image.Image:
    im = Image.open(path)
    im.draft("RGB", (size * 2, size * 2))
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((size, size))
    return im


def sheet(pairs, labels, path: Path, size=260):
    """Rows of 1 or 2 images with a caption above each row."""
    cols = max(len(p) for p in pairs)
    img = Image.new("RGB", (cols * (size + 10), len(pairs) * (size + 26)),
                    "white")
    draw = ImageDraw.Draw(img)
    for r, (paths, text) in enumerate(zip(pairs, labels)):
        y = r * (size + 26)
        draw.text((3, y + 4), text, fill="black")
        for c, p in enumerate(paths):
            img.paste(thumb(p, size), (c * (size + 10), y + 22))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=88)


def main() -> int:
    man = pd.read_csv(PROJECT / "splits" / "manifest.csv")
    pred = pd.read_csv(OUT / "predictions.csv")
    test = pred[pred["split"] == "test"].merge(
        man[["image_id", "path"]], on="image_id")
    thr = float(test["threshold"].iloc[0])

    # 1. Errors and least-confident predictions
    err = test[test["true_label"] != test["pred_label"]].copy()
    err["kind"] = np.where(err["true_label"] == "rotten",
                           "rotten_predicted_fresh", "fresh_predicted_rotten")
    err = err.sort_values(["kind", "p_rotten"], ascending=[False, True])
    correct = test[test["true_label"] == test["pred_label"]].copy()
    correct["margin"] = (correct["p_rotten"] - thr).abs()
    uncertain = correct.nsmallest(N_UNCERTAIN, "margin")

    print(f"test errors: {len(err)} (threshold {thr})")
    for _, r in err.iterrows():
        print(f"  {r['kind']:24s} {r['image_id']:18s} "
              f"P(rotten)={r['p_rotten']:.4f}")
    print("least-confident correct test predictions:")
    for _, r in uncertain.iterrows():
        print(f"  {r['image_id']:18s} true={r['true_label']:6s} "
              f"P(rotten)={r['p_rotten']:.4f}")

    # 2. Copies and contact sheet of the errors
    miss_dir = OUT / "misses"
    miss_dir.mkdir(parents=True, exist_ok=True)
    for _, r in err.iterrows():
        thumb(PROJECT / r["path"], 900).save(
            miss_dir / f"{r['image_id']}.jpg", quality=90)
    if len(err):
        sheet([[PROJECT / p] for p in err["path"]],
              [f"{i}  true={t}  pred={p}  P(rotten)={v:.3f}" for i, t, p, v in
               zip(err["image_id"], err["true_label"], err["pred_label"],
                   err["p_rotten"])],
              miss_dir / "test_errors_sheet.jpg", size=420)
    sheet([[PROJECT / p] for p in uncertain["path"]],
          [f"{i}  true={t}  P(rotten)={v:.3f}  (correct)" for i, t, v in
           zip(uncertain["image_id"], uncertain["true_label"],
               uncertain["p_rotten"])],
          miss_dir / "least_confident_correct_sheet.jpg", size=300)

    # 3. Leakage audit with cosine similarity of frozen features
    feats = np.load(OUT / "features" / "resnet50_features.npy")
    unit = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    is_tr = (man["split"] == "train").to_numpy()
    is_te = (man["split"] == "test").to_numpy()
    sim = unit[is_te] @ unit[is_tr].T
    tr_ids = man.loc[is_tr, "image_id"].to_numpy()
    tr_paths = man.loc[is_tr, "path"].to_numpy()
    te = man.loc[is_te].reset_index(drop=True)
    best = sim.argmax(axis=1)
    audit = te[["image_id", "path"]].copy()
    audit["nearest_train"] = tr_ids[best]
    audit["nearest_train_path"] = tr_paths[best]
    audit["cosine"] = sim[np.arange(len(te)), best]
    # Same-class reference: how similar are train images to each other?
    s_tr = unit[is_tr] @ unit[is_tr].T
    np.fill_diagonal(s_tr, -1)
    tr_nn = s_tr.max(axis=1)
    q = [0.5, 0.9, 0.99]
    print("nearest-train cosine for test images: "
          + ", ".join(f"p{int(v * 100)}={np.quantile(audit['cosine'], v):.3f}"
                      for v in q) + f", max={audit['cosine'].max():.3f}")
    top = audit.nlargest(N_AUDIT_PAIRS, "cosine")
    sheet([[PROJECT / a, PROJECT / b] for a, b in
           zip(top["path"], top["nearest_train_path"])],
          [f"test {a}  vs  train {b}   cosine={c:.3f}" for a, b, c in
           zip(top["image_id"], top["nearest_train"], top["cosine"])],
          OUT / "leak_audit" / "top_test_train_pairs.jpg", size=260)
    err_audit = audit[audit["image_id"].isin(err["image_id"])]

    # Sensitivity: does the result hold on test images WITHOUT a very similar
    # train image? Descriptive only; the cuts are not tuned, all are reported.
    audit = audit.merge(test[["image_id", "true_label", "pred_label"]],
                        on="image_id")
    sensitivity = []
    for cut in SENSITIVITY_CUTS:
        sub = audit[audit["cosine"] < cut]
        rot = sub[sub["true_label"] == "rotten"]
        row = {"nearest_train_cosine_below": cut,
               "n": int(len(sub)),
               "n_rotten": int(len(rot)),
               "errors": int((sub["true_label"] != sub["pred_label"]).sum()),
               "rotten_predicted_fresh": int((rot["pred_label"] == "fresh")
                                             .sum()),
               "n_removed": int(len(audit) - len(sub))}
        row["accuracy"] = (1 - row["errors"] / row["n"]) if row["n"] else None
        sensitivity.append(row)
        print(f"  test images with nearest-train cosine < {cut}: n={row['n']} "
              f"(removed {row['n_removed']}), errors={row['errors']}, "
              f"rotten->fresh {row['rotten_predicted_fresh']}/{row['n_rotten']}")

    # 4. Original image sizes of the errors
    sizes = {}
    for _, r in err.iterrows():
        with Image.open(PROJECT / r["path"]) as im:
            sizes[r["image_id"]] = f"{im.width}x{im.height}"

    result = {
        "threshold": thr,
        "test_errors": [
            {"image_id": r["image_id"], "kind": r["kind"],
             "fruit": r["fruit"], "p_rotten": float(r["p_rotten"]),
             "original_size": sizes[r["image_id"]],
             "copy": f"outputs/misses/{r['image_id']}.jpg"}
            for _, r in err.iterrows()],
        "least_confident_correct": [
            {"image_id": r["image_id"], "true_label": r["true_label"],
             "p_rotten": float(r["p_rotten"])}
            for _, r in uncertain.iterrows()],
        "leak_audit": {
            "method": "cosine similarity of frozen ResNet-50 features, each "
                      "test image vs its most similar train image",
            "test_nearest_train_cosine_quantiles":
                {f"p{int(v * 100)}": float(np.quantile(audit["cosine"], v))
                 for v in q},
            "test_nearest_train_cosine_max": float(audit["cosine"].max()),
            "train_nearest_train_cosine_quantiles":
                {f"p{int(v * 100)}": float(np.quantile(tr_nn, v)) for v in q},
            "top_pairs": [
                {"test": a, "train": b, "cosine": float(c)} for a, b, c in
                zip(top["image_id"], top["nearest_train"], top["cosine"])],
            "errors_nearest_train": [
                {"test": a, "train": b, "cosine": float(c)} for a, b, c in
                zip(err_audit["image_id"], err_audit["nearest_train"],
                    err_audit["cosine"])],
            "sheet": "outputs/leak_audit/top_test_train_pairs.jpg",
            "sensitivity_without_near_twins": sensitivity,
        },
    }
    (OUT / "error_analysis.json").write_text(json.dumps(result, indent=2)
                                             + "\n")
    print("wrote outputs/error_analysis.json, outputs/misses/, "
          "outputs/leak_audit/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
