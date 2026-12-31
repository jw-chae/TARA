# TARA: The Implicit Weights in Products of Anomaly Scores

Anomaly detectors often multiply several scores because no labels are available to fit weights.
A product still has weights: to first order it ranks images by a weighted sum of standardized
scores, and the weight of score *j* is `c_j = SD / median` on clean reference images.

This repository contains

| File | Content |
|---|---|
| `fusion.py` | the weights `c_j`, the predicted AUROC of a product, the sum of z-scores, and optimal weights from a few labelled defects |
| `demo.py`, `scores/` | the prediction checked on image scores of five detectors on MVTec AD and VisA |
| `tara.py`, `run.py` | the detector TARA (Tail-Aware Reference Anchoring), from images to anomaly maps and scores |

## Install

```bash
pip install -r requirements.txt     # numpy and scipy are enough for the demo
```

## Demo (CPU, a few seconds)

```bash
python demo.py
```

```
                          error of the formula           AUROC
benchmark  detectors  products  weights c_j  equal   best one  product    sum
mvtec              2        10         0.10   0.30      98.10    97.87  98.12
visa               2        10         0.15   1.02      95.48    93.87  94.80
mvtec              3        10         0.07   0.26      98.34    98.19  98.41
visa               3        10         0.15   1.10      96.05    94.41  95.40
```

Each row averages all pairs or triples of DINOv2, DINOv3, CLIP, a supervised ViT-B/16 and WideResNet-50.
The error is the absolute difference between the predicted and the measured AUROC of the product
in points, with the weights `c_j` or with equal weights. The last three columns are the image AUROC
(%) of the best detector in each set, of the product, and of the sum of z-scores.

To fuse your own scores, stored as arrays of shape (detectors, images):

```python
from fusion import implicit_weights, sum_of_zscores
print(implicit_weights(ref))           # weight of each detector inside the product
fused = sum_of_zscores(test, ref)      # equal weights, no labels
```

## Detector

TARA needs a CUDA GPU and two frozen backbones. Nothing is trained.

* DINOv2 ViT-B/14 is downloaded by `torch.hub`. For offline use, pass a clone of
  [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) with `--dinov2`.
* DINOv3 ViT-B/16 (`dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`) is available from
  [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) after accepting Meta's
  DINOv3 licence. Pass the file with `--dinov3`.

Data follow the MVTec AD layout. VisA has to be converted to the same layout, with the defect folder
`anomaly`.

```
<root>/<category>/train/good/*.png
<root>/<category>/test/good/*.png
<root>/<category>/test/<defect>/000.png
<root>/<category>/ground_truth/<defect>/000_mask.png
```

```bash
python run.py --data <root> --dataset mvtec --category bottle \
    --dinov3 dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth --out bottle.npz
```

The command prints the seven metrics below. `--out` saves file names, image scores and
256 x 256 anomaly maps.

## Results

Mean over the categories of each benchmark (%), seed 0. AUPRO is integrated up to a false positive rate of 0.3.

| | | Image AUROC | Image AP | Image F1-max | Pixel AUROC | Pixel AP | Pixel F1-max | AUPRO |
|---|---|---|---|---|---|---|---|---|
| MVTec AD | paper | 100.00 | 100.00 | 100.00 | 98.52 | 81.03 | 75.82 | 96.43 |
|  | this code | 100.00 | 100.00 | 100.00 | 98.52 | 81.03 | 75.82 | 96.43 |
| VisA | paper | 99.02 | 99.17 | 96.74 | 99.10 | 66.20 | 64.87 | 96.43 |
|  | this code | 99.02 | 99.17 | 96.79 | 99.10 | 66.20 | 64.87 | 96.43 |

The second rows come from `run.py` on an RTX 4090 with torch 2.5.1 and timm 1.0.24. A category took 1 to
5 minutes on MVTec AD and 6 to 16 minutes on VisA, with at most 7.3 GB of GPU memory and 21 GB of RAM.
DINOv3 runs in half precision, so image scores change slightly with the GPU and the library versions.
`mvtec_order.txt` holds the order of the MVTec AD training images used in the paper, because the selection
of the memory depends on it. The VisA images are read in sorted order.

## License

Apache License 2.0.

The greedy memory selection in `tara.py` is adapted from
[PatchCore](https://github.com/amazon-science/patchcore-inspection), and AUPRO in `run.py` follows
[Dinomaly](https://github.com/guojiajeremy/Dinomaly). Both are also under
the Apache License 2.0.
