<div align="center">

<img src="assets/banner.webp" alt="TARA: Tail-Aware Reference Anchoring" width="100%">

### <ins>T</ins>ail-<ins>A</ins>ware <ins>R</ins>eference <ins>A</ins>nchoring

**Training-free anomaly detection and localization, and a formula for the hidden weights of every score product.**

[Highlights](#-highlights) •
[Quick start](#-quick-start) •
[Results](#-results) •
[Hidden weights](#%EF%B8%8F-the-hidden-weights) •
[How it works](#-how-it-works) •
[Gallery](#-gallery) •
[Citation](#-citation)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Training](https://img.shields.io/badge/Training-none-FF4D8D?style=for-the-badge)](#-how-it-works)
[![Paper](https://img.shields.io/badge/arXiv-2612.49874-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.49874)
[![License](https://img.shields.io/badge/License-Apache_2.0-8A5CF6?style=for-the-badge)](LICENSE)

<br>

<img src="assets/demo.webp" alt="Input images, TARA anomaly maps and predicted defect regions" width="100%">

<sub>Input → anomaly map → predicted region. Real outputs of <code>run.py</code> on MVTec AD and VisA.</sub>

</div>

<br>

## ✨ Highlights

<table>
<tr>
<td width="50%" valign="top">

### 🎯 A detector without training
Two frozen encoders and normal images are enough. TARA ranks **first overall among 12 configurations on both MVTec AD and VisA**, averaged over seven detection and localization metrics.

</td>
<td width="50%" valign="top">

### ⚖️ The weights inside a product
Multiplying scores looks weight-free. It is not: score *j* enters with weight **`c = SD / median`** on normal images. One line of code reads it off.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🔮 Fusion you can predict
From each detector's AUROC, the class correlations and `c`, the formula predicts the AUROC of the product **without a fitted parameter**.

</td>
<td width="50%" valign="top">

### ⚡ Try it in seconds
`demo.py` ships with the image scores of five detectors (ProCon with five encoders) and runs on a CPU. **No images, weights or GPU needed.**

</td>
</tr>
</table>

## 🚀 Quick start

```bash
git clone https://github.com/jw-chae/TARA.git && cd TARA
pip install -r requirements.txt      # numpy and scipy are enough for the demo
python demo.py                       # CPU, a few seconds
```

**Fuse your own detectors**, with scores stored as arrays of shape `(detectors, images)`:

```python
from fusion import implicit_weights, sum_of_zscores

implicit_weights(ref)              # weight of each detector inside the product
fused = sum_of_zscores(test, ref)  # equal weights, no labels
```

**Run the detector** on your images (CUDA GPU, [weights and data](#-weights-and-data)):

```bash
python run.py --data <root> --dataset mvtec --category bottle \
    --dinov3 dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth --out bottle.npz
```

It prints the seven metrics and saves image scores and 256 × 256 anomaly maps.

## 🏆 Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Mean of seven metrics on MVTec AD and VisA for nine methods" width="100%">
</picture>

<br>

**TARA on every metric (%)**

| Benchmark | Image AUROC | Image AP | Image F1 | Pixel AUROC | Pixel AP | Pixel F1 | AUPRO |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **MVTec AD** | 100.00 | 100.00 | 100.00 | 98.52 | 81.03 | 75.82 | 96.43 |
| **VisA** | 99.02 | 99.17 | 96.74 | 99.10 | 66.20 | 64.87 | 96.43 |

<details>
<summary><b>Comparison with other methods</b></summary>
<br>

*Image* is the mean of the three image metrics, *Pixel* of the four pixel metrics and *All* of all seven. All methods use one evaluator and 256 × 256 maps, except for the pixel metrics of PatchCore on VisA, which use its own 224 × 224 maps. The number after an encoder is the side length of its input in pixels.

| Method | Encoder, input | MVTec AD<br>Image | MVTec AD<br>Pixel | MVTec AD<br>All | VisA<br>Image | VisA<br>Pixel | VisA<br>All | Mean of both |
|:--|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Dinomaly | DINOv2 ViT-B/14, 392 | 99.57 | 82.74 | 89.95 | 98.26 | 74.78 | 84.85 | 87.40 |
| INP-Former | DINOv2 ViT-B/14, 392 | 99.63 | 83.53 | 90.43 | 97.76 | 73.24 | 83.75 | 87.09 |
| PatchCore | WideResNet-50, 224 | 99.18 | 80.02 | 88.23 | 94.22 | 71.29 | 81.11 | 84.67 |
| AnomalyDINO | DINOv2 ViT-S/14, 448 | 99.43 | 79.95 | 88.30 | 96.58 | 74.51 | 83.97 | 86.13 |
| SubspaceAD | DINOv2 ViT-L/14, 672 | 98.75 | 82.83 | 89.65 | 96.71 | 76.17 | 84.97 | 87.31 |
| FastRecon | DINOv2 ViT-B/14, 392 | 94.95 | 78.20 | 85.38 | 80.51 | 54.82 | 65.83 | 75.60 |
| MuSc | DINOv2 ViT-B/14, 518 | 97.18 | 82.63 | 88.86 | 89.51 | 70.15 | 78.45 | 83.66 |
| ProCon | DINOv2 ViT-B/14, 392 | 99.60 | 85.18 | 91.36 | 97.75 | 77.07 | 85.93 | 88.64 |
| **TARA** | DINOv2 ViT-B/14, 896<br>DINOv3 ViT-B/16, 512 | **100.00** | **87.95** | **93.11** | **98.31** | **81.65** | **88.79** | **90.95** |

</details>

<details>
<summary><b>Reproduced with this repository</b></summary>
<br>

| Benchmark | | Image AUROC | Image AP | Image F1 | Pixel AUROC | Pixel AP | Pixel F1 | AUPRO |
|:--|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| MVTec AD | paper | 100.00 | 100.00 | 100.00 | 98.52 | 81.03 | 75.82 | 96.43 |
| | `run.py` | 100.00 | 100.00 | 100.00 | 98.52 | 81.03 | 75.82 | 96.43 |
| VisA | paper | 99.02 | 99.17 | 96.74 | 99.10 | 66.20 | 64.87 | 96.43 |
| | `run.py` | 99.02 | 99.17 | 96.79 | 99.10 | 66.20 | 64.87 | 96.43 |

Mean over categories, seed 0, AUPRO up to a false positive rate of 0.3, one RTX 4090, torch 2.5.1, timm 1.0.24. A category takes 1 to 5 minutes on MVTec AD and 6 to 16 minutes on VisA, with at most 7.3 GB of GPU memory and 21 GB of RAM. DINOv3 runs in half precision, so image scores change slightly with the GPU and the library versions. `mvtec_order.txt` holds the order of the MVTec AD training images used in the paper, because the selection of the memory depends on it. VisA images are read in sorted order.

</details>

## ⚖️ The hidden weights

To first order, a product of anomaly scores ranks images by a weighted sum of standardized scores. A detector whose normal scores vary more around their median speaks louder, whether or not it is the better one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/weights-dark.svg">
  <img src="assets/weights-light.svg" alt="Implicit weight of five detectors, and predicted against measured AUROC of their products" width="100%">
</picture>

<br>

`python demo.py` recomputes this from the shipped scores:

| Benchmark | Detectors | Products | Error with `c` | Error with equal weights | Best single | Product | Sum of z-scores |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| MVTec AD | 2 | 10 | **0.10** | 0.30 | 98.10 | 97.87 | **98.12** |
| VisA | 2 | 10 | **0.15** | 1.02 | **95.48** | 93.87 | 94.80 |
| MVTec AD | 3 | 10 | **0.07** | 0.26 | 98.34 | 98.19 | **98.41** |
| VisA | 3 | 10 | **0.15** | 1.10 | **96.05** | 94.41 | 95.40 |

<sub>Each row averages all pairs or triples of five detectors. Each is [ProCon](https://arxiv.org/abs/2607.04894) with one memory for all categories and a different encoder: DINOv2 ViT-B/14, DINOv3 ViT-B/16, CLIP ViT-B/16, a ViT-B/16 supervised on ImageNet, and WideResNet-50. Errors are absolute differences between predicted and measured image AUROC in points. The last three columns are image AUROC (%).</sub>

## 🧠 How it works

<div align="center">
<img src="assets/method.webp" alt="TARA pipeline" width="92%">
</div>

<br>

1. **Match.** Multi-layer DINOv2 patch features are compared with a 1% memory of normal patches, which gives one base map.
2. **Stretch the tail.** The strongest responses of the base map are lifted. The result is the anomaly map.
3. **Anchor to references.** The image score *A* is measured against the normal images, so their baseline no longer dilutes its weight in the product.
4. **Verify.** DINOv3 checks the strongest tokens against the normal images and multiplies in a factor *f*. Absent parts and unusual colors enter as *C*<sub>add</sub>.

| File | Content |
|:--|:--|
| [`fusion.py`](fusion.py) | weights `c`, predicted AUROC of a product, sum of z-scores, optimal weights from a few labelled defects |
| [`demo.py`](demo.py), [`scores/`](scores) | the prediction checked on five detectors |
| [`tara.py`](tara.py), [`run.py`](run.py) | the detector, from images to anomaly maps and metrics |

## 🖼 Gallery

One image per category, **the one with the median defect size**: input, anomaly map, and predicted outline on the ground truth (white).

<div align="center">
<img src="assets/gallery.webp" alt="TARA results on all 27 categories" width="100%">
</div>

## 📦 Weights and data

<details>
<summary><b>Encoder weights</b></summary>
<br>

* **DINOv2 ViT-B/14** is downloaded by `torch.hub`. For offline use, pass a clone of [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) with `--dinov2`.
* **DINOv3 ViT-B/16** (`dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`) is available from [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) after accepting Meta's DINOv3 licence. Pass the file with `--dinov3`.

</details>

<details>
<summary><b>Dataset layout</b></summary>
<br>

Data follow the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) layout. [VisA](https://github.com/amazon-science/spot-diff) has to be converted to the same layout, with the defect folder `anomaly`.

```
<root>/<category>/train/good/*.png
<root>/<category>/test/good/*.png
<root>/<category>/test/<defect>/000.png
<root>/<category>/ground_truth/<defect>/000_mask.png
```

</details>

## 📝 Citation

```bibtex
@article{chae2026tara,
  title   = {{TARA}: The Implicit Weights in Products of Anomaly Scores},
  author  = {Chae, Joongwon and Luo, Lihui and Liu, Yang and Cai, Yiyi and Liu, Roger Guangxuan and
             Li, Wenjie and Qin, Peiwu and Chae, Ilmoon and Wang, Runming},
  journal = {arXiv preprint arXiv:2612.49874},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.49874}
}
```

## 🙏 Acknowledgements and license

Code: [Apache License 2.0](LICENSE). The greedy memory selection in `tara.py` is adapted from [PatchCore](https://github.com/amazon-science/patchcore-inspection), and AUPRO in `run.py` follows [Dinomaly](https://github.com/guojiajeremy/Dinomaly), both under Apache 2.0. The encoders are [DINOv2](https://github.com/facebookresearch/dinov2) and [DINOv3](https://github.com/facebookresearch/dinov3).

The pictures in `assets/` are derived from [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (CC BY-NC-SA 4.0) and [VisA](https://github.com/amazon-science/spot-diff) (CC BY 4.0) and keep the licence of their dataset.
