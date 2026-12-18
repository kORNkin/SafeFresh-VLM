"""Extract frozen ResNet-50 features for every manifest image (Phase 3a).

For each image in splits/manifest.csv:
  open it -> apply EXIF rotation -> the weights' own preprocessing
  (resize shorter side to 232, centre-crop 224, ImageNet normalisation)
  -> ResNet-50 with the final classification layer removed
  -> a 2048-number feature vector.

Nothing is trained here. The network is "frozen": its weights stay exactly
as downloaded. Runs on CPU on purpose, for reproducibility.

Outputs (git-ignored, regenerate with this script):
  outputs/features/resnet50_features.npy   float32 array, shape (800, 2048)
  outputs/features/image_ids.csv            row order of the array
  outputs/features/meta.json                weights, versions, timing

Usage:
    python scripts/03_extract_features.py
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image, ImageOps
from torchvision.models import ResNet50_Weights, resnet50

PROJECT = Path(__file__).resolve().parent.parent
SEED = 42
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2
BATCH = 32


def load_image(path: Path) -> Image.Image:
    im = Image.open(path)
    # Let the JPEG decoder shrink large photos while decoding. The result is
    # still at least 464 px on each side, well above the 232 px resize.
    im.draft("RGB", (464, 464))
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def main() -> int:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cpu")

    man = pd.read_csv(PROJECT / "splits" / "manifest.csv")
    out = PROJECT / "outputs" / "features"
    out.mkdir(parents=True, exist_ok=True)

    model = resnet50(weights=WEIGHTS)  # loads from the local torch cache
    model.fc = torch.nn.Identity()     # drop the 1000-class layer -> 2048-d
    model.eval().to(device)
    preprocess = WEIGHTS.transforms()

    feats = []
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(man), BATCH):
            rows = man.iloc[start:start + BATCH]
            x = torch.stack([preprocess(load_image(PROJECT / p))
                             for p in rows["path"]])
            feats.append(model(x.to(device)).numpy())
            print(f"    {min(start + BATCH, len(man))}/{len(man)} images "
                  f"({time.time() - t0:.0f} s)")
    feats = np.concatenate(feats).astype(np.float32)
    assert feats.shape == (len(man), 2048), feats.shape
    assert np.isfinite(feats).all(), "non-finite feature values"

    np.save(out / "resnet50_features.npy", feats)
    man[["image_id"]].to_csv(out / "image_ids.csv", index=False)
    meta = {
        "weights": "ResNet50_Weights.IMAGENET1K_V2",
        "weights_file": "resnet50-11ad3fa6.pth",
        "feature": "global-average-pooled output before fc, 2048-d",
        "preprocess": str(preprocess),
        "image_loading": "PIL draft to >=464 px, EXIF transpose, RGB",
        "device": str(device),
        "seed": SEED,
        "n_images": int(len(man)),
        "seconds": round(time.time() - t0, 1),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"saved features {feats.shape} to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
