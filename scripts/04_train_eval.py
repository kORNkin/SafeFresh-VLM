"""Train the classifier on frozen features and evaluate it (Phases 3b and 4).

Two stages, run in order, so the test set cannot influence any choice:

  Stage 1  --select
      Uses train and validation only.
      a. Fit StandardScaler + L2 logistic regression on TRAIN for each C in
         C_GRID. Score each on VALIDATION by log-loss (lower is better).
         Pick the best C; ties go to the smaller C (stronger regularisation).
      b. Choose the decision threshold on P(rotten) with THRESHOLD_RULE,
         using VALIDATION only.
      c. Save every choice to outputs/selection.json. The test set is not
         loaded at any point in this stage.

  Stage 2  --test
      Reads outputs/selection.json, refits the frozen pipeline on TRAIN,
      predicts VALIDATION and TEST once, and writes
      outputs/predictions.csv, outputs/metrics.json and
      outputs/confusion_matrix.png.

THRESHOLD_RULE (fixed on 17 Dec 2026, before any test prediction existed):
    Candidates are 0.01, 0.02, ..., 0.99. Keep candidates whose validation
    accuracy is at least (validation accuracy at 0.50) - 0.02. Among those,
    pick the one with the fewest validation rotten-predicted-fresh misses.
    If several tie, pick the one closest to 0.50 (then the lower one).
    So 0.50 is kept unless lowering the threshold removes misses at a
    small accuracy cost.

Usage:
    python scripts/04_train_eval.py --select
    python scripts/04_train_eval.py --test
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from scipy.stats import beta  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (confusion_matrix, log_loss,  # noqa: E402
                             precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs"
SEED = 42
# Extended on 17 Dec 2026 from [1e-4 .. 10] after the first validation run
# picked the edge value 10. Only validation was used for that decision.
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
CANDIDATES = np.round(np.arange(0.01, 1.00, 0.01), 2)
ACC_TOLERANCE = 0.02
N_BOOT = 2000
LABELS = {0: "fresh", 1: "rotten"}


# ---------------------------------------------------------------- data
def load(splits):
    """Features, labels and manifest rows for the requested splits only."""
    man = pd.read_csv(PROJECT / "splits" / "manifest.csv")
    ids = pd.read_csv(OUT / "features" / "image_ids.csv")["image_id"]
    assert (ids.to_numpy() == man["image_id"].to_numpy()).all(), \
        "feature rows are not in manifest order; rerun 03_extract_features.py"
    feats = np.load(OUT / "features" / "resnet50_features.npy")
    data = {}
    for s in splits:
        mask = (man["split"] == s).to_numpy()
        data[s] = (feats[mask], man.loc[mask, "label"].to_numpy(),
                   man.loc[mask].reset_index(drop=True))
    return data


def make_model(C):
    # scikit-learn 1.10 renamed the regularisation knob: alpha = 1 / C gives
    # exactly the old C behaviour. We keep talking about C, as most textbooks
    # do. l1_ratio=0 means a pure L2 penalty.
    return make_pipeline(
        StandardScaler(),  # fitted on whatever .fit() receives: train only
        LogisticRegression(alpha=1.0 / C, l1_ratio=0.0, max_iter=10000,
                           random_state=SEED))


def predict(p_rotten, threshold):
    """Label rotten (1) when P(rotten) >= threshold."""
    return (p_rotten >= threshold).astype(int)


def misses(y, pred):
    """Rotten-labelled images predicted fresh."""
    return int(((y == 1) & (pred == 0)).sum())


# ---------------------------------------------------------------- stage 1
def select():
    data = load(["train", "val"])  # the test split is never loaded here
    Xtr, ytr, _ = data["train"]
    Xva, yva, _ = data["val"]
    print(f"train {len(ytr)} images, validation {len(yva)} images")

    c_scores = []
    for C in C_GRID:
        model = make_model(C).fit(Xtr, ytr)
        p = model.predict_proba(Xva)[:, 1]
        acc = float((predict(p, 0.5) == yva).mean())
        ll = float(log_loss(yva, p, labels=[0, 1]))
        c_scores.append({"C": C, "val_log_loss": ll, "val_acc_at_0.5": acc,
                         "val_misses_at_0.5": misses(yva, predict(p, 0.5))})
        print(f"  C={C:<8g} val log-loss {ll:.4f}  acc@0.5 {acc:.4f}  "
              f"misses@0.5 {c_scores[-1]['val_misses_at_0.5']}")
    best = min(c_scores, key=lambda r: (round(r["val_log_loss"], 6), r["C"]))
    C = best["C"]
    print(f"chosen C = {C}")

    p = make_model(C).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
    acc_ref = float((predict(p, 0.5) == yva).mean())
    table = []
    for t in CANDIDATES:
        pred = predict(p, t)
        table.append({"threshold": float(t),
                      "val_acc": float((pred == yva).mean()),
                      "val_misses": misses(yva, pred)})
    ok = [r for r in table if r["val_acc"] >= acc_ref - ACC_TOLERANCE - 1e-12]
    chosen = min(ok, key=lambda r: (r["val_misses"],
                                    abs(r["threshold"] - 0.5),
                                    r["threshold"]))
    print(f"validation accuracy at 0.50: {acc_ref:.4f}; "
          f"misses at 0.50: {misses(yva, predict(p, 0.5))}")
    print(f"chosen threshold = {chosen['threshold']:.2f} "
          f"(val acc {chosen['val_acc']:.4f}, "
          f"val misses {chosen['val_misses']})")

    selection = {
        "seed": SEED,
        "features": "ResNet-50 IMAGENET1K_V2, frozen, 2048-d",
        "classifier": "StandardScaler + LogisticRegression (L2, lbfgs)",
        "C_grid": C_GRID,
        "C_selection": "lowest validation log-loss; ties to smaller C",
        "C_scores": c_scores,
        "C": C,
        "threshold_rule": (
            "Candidates 0.01..0.99. Keep those with validation accuracy >= "
            "validation accuracy at 0.50 minus 0.02. Pick fewest validation "
            "rotten-predicted-fresh misses; ties: closest to 0.50, then lower."),
        "val_acc_at_0.5": acc_ref,
        "threshold": chosen["threshold"],
        "threshold_val_acc": chosen["val_acc"],
        "threshold_val_misses": chosen["val_misses"],
        "test_used": False,
    }
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print("saved outputs/selection.json (test split untouched)")


# ---------------------------------------------------------------- metrics
def clopper_pearson(k, n, alpha=0.05):
    """Exact 95% interval for a proportion k/n."""
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def bootstrap_acc(y, pred, rng):
    n = len(y)
    accs = [(pred[i] == y[i]).mean()
            for i in (rng.integers(0, n, n) for _ in range(N_BOOT))]
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]


def metrics_for(y, pred, fruit, rng):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    prec, rec, f1, sup = precision_recall_fscore_support(
        y, pred, labels=[0, 1], average=None, zero_division=0)
    n_rot = int((y == 1).sum())
    k = misses(y, pred)
    m = {
        "n": int(len(y)),
        "n_fresh": int((y == 0).sum()),
        "n_rotten": n_rot,
        "confusion_matrix": {"rows_true_cols_pred": ["fresh", "rotten"],
                             "matrix": cm.tolist()},
        "accuracy": float((pred == y).mean()),
        "accuracy_bootstrap_95ci": bootstrap_acc(y, pred, rng),
        "per_class": {LABELS[c]: {"precision": float(prec[c]),
                                  "recall": float(rec[c]),
                                  "f1": float(f1[c]),
                                  "support": int(sup[c])} for c in (0, 1)},
        "rotten_predicted_fresh": {
            "count": k, "of_rotten": n_rot,
            "percent": 100.0 * k / n_rot if n_rot else None,
            "exact_95ci_percent": [100 * v for v in clopper_pearson(k, n_rot)],
        },
        "fresh_predicted_rotten": {
            "count": int(((y == 0) & (pred == 1)).sum()),
            "of_fresh": int((y == 0).sum())},
        "per_fruit": {},
    }
    for f in sorted(set(fruit)):
        sel = fruit == f
        yf, pf = y[sel], pred[sel]
        nr = int((yf == 1).sum())
        kf = misses(yf, pf)
        m["per_fruit"][f] = {
            "n": int(sel.sum()),
            "confusion_matrix": confusion_matrix(yf, pf, labels=[0, 1]).tolist(),
            "accuracy": float((pf == yf).mean()),
            "rotten_predicted_fresh": {"count": kf, "of_rotten": nr,
                                       "percent": 100.0 * kf / nr}}
    return m


def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14)
    ax.set_xticks([0, 1], ["fresh", "rotten"])
    ax.set_yticks([0, 1], ["fresh", "rotten"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- stage 2
def test():
    sel_path = OUT / "selection.json"
    assert sel_path.exists(), "run --select first"
    sel = json.loads(sel_path.read_text())
    C, thr = sel["C"], sel["threshold"]
    print(f"frozen choices: C={C}, threshold={thr}")

    data = load(["train", "val", "test"])
    Xtr, ytr, _ = data["train"]
    model = make_model(C).fit(Xtr, ytr)

    rng = np.random.default_rng(SEED)
    rows, results = [], {}
    for s in ["val", "test"]:
        X, y, meta = data[s]
        p = model.predict_proba(X)[:, 1]
        pred = predict(p, thr)
        results[s] = metrics_for(y, pred, meta["fruit"].to_numpy(), rng)
        rows.append(pd.DataFrame({
            "image_id": meta["image_id"], "fruit": meta["fruit"],
            "true_label": [LABELS[v] for v in y],
            "pred_label": [LABELS[v] for v in pred],
            "p_rotten": np.round(p, 6), "split": s, "threshold": thr}))
        r = results[s]
        mis = r["rotten_predicted_fresh"]
        print(f"[{s}] n={r['n']} acc={r['accuracy']:.4f} "
              f"rotten->fresh {mis['count']}/{mis['of_rotten']} "
              f"({mis['percent']:.1f}%) cm={r['confusion_matrix']['matrix']}")

    pd.concat(rows).to_csv(OUT / "predictions.csv", index=False)
    metrics = {
        "note": "val metrics are for reference only; test is the result",
        "selection": sel,
        "sklearn": sklearn.__version__,
        "bootstrap_resamples": N_BOOT,
        "validation": results["val"],
        "test": results["test"],
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot_cm(np.array(results["test"]["confusion_matrix"]["matrix"]),
            f"Test set (n={results['test']['n']}), threshold {thr}",
            OUT / "confusion_matrix.png")

    sel["test_used"] = True
    sel_path.write_text(json.dumps(sel, indent=2) + "\n")
    print("wrote outputs/predictions.csv, metrics.json, confusion_matrix.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--select", action="store_true")
    g.add_argument("--test", action="store_true")
    args = ap.parse_args()
    select() if args.select else test()
    return 0


if __name__ == "__main__":
    sys.exit(main())
