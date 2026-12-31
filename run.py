"""Run TARA on one category of MVTec AD or VisA (MVTec-style folders) and print the metrics.

    python run.py --data /path/to/mvtec_ad --dataset mvtec --category bottle --dinov3 weights.pth
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.measure import label, regionprops
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from tara import TARA


def load_mask(path):
    """448 pixels, center crop 392, nearest neighbour to 256, foreground where > 0."""
    with Image.open(path) as im:
        m = np.asarray(im.convert("L").resize((448, 448), Image.Resampling.BILINEAR))[28:420, 28:420]
    i = np.arange(256) * 392 // 256
    return m[i][:, i] > 0


def f1_max(y, s):
    p, r, _ = precision_recall_curve(y, s)
    return (2 * p * r / (p + r + 1e-7))[:-1].max()


def aupro(masks, maps, steps=200, limit=0.3):
    """Mean overlap per region up to a false positive rate of 0.3. Same thresholds and
    integration as compute_pro in Dinomaly (guojiajeremy/Dinomaly, Apache-2.0)."""
    low, high = maps.min(), maps.max()
    t = np.arange(low, high, (high - low) / steps).astype(np.float32)
    above = lambda v: 1 - np.searchsorted(np.sort(v), t, side="right") / len(v)
    fpr = above(maps[~masks])
    pro = np.mean([above(a[tuple(r.coords.T)]) for m, a in zip(masks, maps)
                   for r in regionprops(label(m))], axis=0)
    fpr, pro = fpr[fpr < limit], pro[fpr < limit]
    return auc(fpr / fpr.max(), pro)


def metrics(labels, scores, masks, maps):
    y, s = masks.ravel(), maps.ravel()
    return {"image AUROC": roc_auc_score(labels, scores), "image AP": average_precision_score(labels, scores),
            "image F1-max": f1_max(labels, scores), "pixel AUROC": roc_auc_score(y, s),
            "pixel AP": average_precision_score(y, s), "pixel F1-max": f1_max(y, s),
            "AUPRO": aupro(masks, maps)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="dataset folder with one folder per category")
    p.add_argument("--dataset", choices=("mvtec", "visa"), required=True)
    p.add_argument("--category", required=True)
    p.add_argument("--dinov3", required=True, help="DINOv3 ViT-B/16 checkpoint (.pth)")
    p.add_argument("--dinov2", help="local clone of facebookresearch/dinov2 (default: torch.hub)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="save files, scores and maps to this .npz")
    a = p.parse_args()

    root = a.data / a.category
    train, test = sorted((root / "train" / "good").iterdir()), sorted((root / "test").glob("*/*"))
    if a.dataset == "mvtec":  # the order used in the paper, it decides where the memory selection starts
        order = np.loadtxt(Path(__file__).with_name("mvtec_order.txt"), int)
        train = [train[i] for i in order if i < len(train)]
    labels = np.array([f.parent.name != "good" for f in test])
    masks = np.stack([load_mask(root / "ground_truth" / f.parent.name / f"{f.stem}_mask.png") if y
                      else np.zeros((256, 256), bool) for f, y in zip(test, labels)])

    model = TARA(a.dataset, a.category, a.dinov3, a.dinov2, a.seed)
    model.fit(train)
    maps, scores = model.score(test)
    if a.out:
        np.savez(a.out, files=[f"{f.parent.name}/{f.name}" for f in test], scores=scores, maps=maps)
    print(a.dataset, a.category, f"{len(train)} training and {len(test)} test images")
    for name, value in metrics(labels, scores, masks, maps).items():
        print(f"{name:13s}{100 * value:7.2f}")
