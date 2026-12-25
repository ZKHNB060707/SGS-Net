# SGS-Net: A Lightweight Maize Leaf Disease Detector with Spatial Rearrangement and Parameter-Free Attention

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue.svg" alt="Python 3.10">
  <img src="https://img.shields.io/badge/Ultralytics-8.4.135-orange.svg" alt="Ultralytics 8.4.135">
  <img src="https://img.shields.io/badge/Base-YOLO11n-red.svg" alt="Base YOLO11n">
  <img src="https://img.shields.io/badge/Classes-7-green.svg" alt="Classes 7">
  <img src="https://img.shields.io/badge/Params-1.82M-brightgreen.svg" alt="Params 1.82M">
  <img src="https://img.shields.io/badge/mAP50-76.67%25-orange.svg" alt="mAP50 76.67%">
  <img src="https://img.shields.io/badge/Weights-3.81_MiB-blueviolet.svg" alt="Weights 3.81_MiB">
  <img src="https://img.shields.io/badge/License-AGPL--3.0-yellow.svg" alt="License AGPL-3.0">
</p>

<p align="center">
  <img src="Figures/architecture.png" width="90%" alt="SGS-Net backbone, neck and detection head">
</p>

> **SGS-Net** detects six maize leaf diseases and healthy leaves. Across three training runs, it achieved **76.67% mAP@50** and **50.71% mAP@50:95** with **1.82M parameters** and **4.84 GFLOPs**.
>
> **[Download dataset and trained weights · Baidu Netdisk](https://pan.baidu.com/s/1m-55hHGkAxeEHPREf2kPKA?pwd=1234)** · Extraction code **`1234`**
> [Training](#section-7) · [Detection examples](#section-9) · [Supplementary tables S1–S2](yolo11-main/Supplementary_Experiments/Supplementary_Materials.docx)

---

## 📋 Table of Contents

1. [Overview](#section-1)
2. [What's New](#section-2)
3. [Architecture](#section-3)
4. [Dataset](#section-4)
5. [Main Results](#section-5)
6. [Quick Start](#section-6)
7. [Training](#section-7)
8. [Inference & Validation](#section-8)
9. [Visualization](#section-9)
10. [Project Structure](#section-10)
11. [Citation](#section-11)
12. [Acknowledgements](#section-12)
13. [License](#section-13)
14. [Contact](#section-14)

---

<a id="section-1"></a>

## 📌 Overview

SGS-Net builds on YOLO11n to distinguish maize leaf diseases across images from Roboflow Universe and Mendeley Data. The dataset contains **9,623 images**. The experiments compare detection accuracy, parameter count and computational cost.

### 🎯 Core Challenges Addressed

| Challenge | Design choice |
|---|---|
| Small spots and narrow streaks can lose detail during downsampling | SPDConv rearranges neighboring pixels into channels before convolution. |
| Repeated textures can make feature extraction expensive | Ghost operations generate additional features with inexpensive transformations. |
| Leaf veins and background textures can compete with disease cues | SimAM adjusts the response at each feature location. |

---

<a id="section-2"></a>

## 🆕 What's New

- **SPDConv** replaces five stride-2 convolutions in the backbone and neck.
- **C3k2_Ghost** reduces the cost of feature extraction and fusion at seven stages.
- **C2PSA_SimAM** adds parameter-free attention to the final backbone stage.
- **Source comparison** evaluates single-source and merged training on the same held-out images from each source.

---

<a id="section-3"></a>

## 🏗️ Architecture

### Module-level Modifications

| Location | YOLO11n | SGS-Net | Layer indices |
|---|---|---|---|
| Downsampling | Conv | SPDConv | 3, 5, 7, 17, 20 |
| Feature extraction and fusion | C3k2 | C3k2_Ghost | 4, 6, 8, 13, 16, 19, 22 |
| Backbone output | C2PSA | C2PSA_SimAM | 10 |
| Detection head | Detect | Detect | 23 |

![SPDConv, Ghost and SimAM modules](Figures/modules.png)

### SPDConv

Each 2 × 2 neighborhood contributes four channel groups. A 1 × 1 convolution combines them at half the input height and width.

### C3k2_Ghost

Ghost blocks generate additional feature maps from a smaller set of maps produced by conventional convolution. The backbone and neck use these blocks at several resolutions.

### SimAM

After C2PSA, SimAM compares each activation with the spatial statistics of its channel and scales the response with a sigmoid gate.

[Network YAML](yolo11-main/configs/sgs-net.yaml) · [Module implementation](yolo11-main/ultralytics/nn/AddModules/improve_blocks.py)

---

<a id="section-4"></a>

## 📊 Dataset

### Overview

The source datasets are [Maize Leaf disease dataset, Roboflow Universe](https://universe.roboflow.com/new-workspace-0w7io/maize-leaf-disease-dataset-zs2kf-ledi8/dataset/1) and [An Open-Source Multi-Format Maize Leaf Image Dataset for Disease Detection and Classification, Mendeley Data v1](https://doi.org/10.17632/sb4wwjs8bz.1). Retain the original attribution and applicable source licences when reusing these data.

### Disease Categories

| ID | Class | 中文名称 | Train | Val | Test | Total |
|---:|---|---|---:|---:|---:|---:|
| 0 | Bacterial leaf streak | 细菌性条斑病 | 657 | 188 | 93 | 938 |
| 1 | Common rust | 普通锈病 | 1,011 | 289 | 145 | 1,445 |
| 2 | Corn leaf blight | 玉米叶枯病 | 1,326 | 379 | 189 | 1,894 |
| 3 | Eyespot | 眼斑病 | 738 | 211 | 105 | 1,054 |
| 4 | Gray leaf spot | 灰斑病 | 886 | 253 | 126 | 1,265 |
| 5 | Healthy | 健康叶片 | 989 | 283 | 141 | 1,413 |
| 6 | Maize streak disease | 玉米条纹病 | 1,130 | 323 | 161 | 1,614 |
| | **Total** | | **6,737** | **1,926** | **960** | **9,623** |

Each image is counted once under the class with the most boxes. Some images use full-frame boxes as class labels. These boxes do not delineate individual lesions.

### Training Data Augmentation

The workflow shows how adding 3,368 augmented images would increase the training set from 6,737 to 10,105 images.

![Proposed workflow for merging, splitting and augmenting maize leaf images](Figures/augmentation_plan.png)

### Data Split

We grouped images by class and shuffled each group using seed 42. We then divided each group into [training](maize_leaf_diseasev1/train/train.txt), [validation](maize_leaf_diseasev1/val/val.txt) and [test](maize_leaf_diseasev1/test/test.txt) sets in an approximate 7:2:1 ratio.

### Offline Augmentation Example

[enhance_example.py](yolo11-main/enhance_example.py) reconstructs the workflow illustration from the dataset notes. It is a standalone demonstration, separate from the training code. Its outputs do not establish the historical training count.

```bash
python yolo11-main/enhance_example.py --data /path/to/maize-leaf-yolo-merged --out augmentation_example --seed 42
```

Use Python with NumPy and OpenCV. Add `--image filename.jpg` to select a training image. The script writes the original and seven independent variants with YOLO labels to a new directory outside the dataset. It records the sampled parameters in `example.json`. The variants cover horizontal and vertical flips, translation, rotation, contrast, Gaussian noise and horizontal motion blur.

### Online Data Augmentation

The data loader applies random transformations to training images as it builds each batch. The split lists remain fixed. Validation and test images undergo no training augmentation.

| Transformation | Training setting |
|---|---|
| Mosaic | Enabled with probability 1.0 and disabled for the final 10 scheduled epochs |
| Horizontal flip | Probability 0.5 |
| Translation | Up to 10% of the image width and height |
| Scaling | Scale factor from 0.5 to 1.5 |
| HSV color adjustment | Hue 0.015, saturation 0.7, value 0.4 |

[Training configuration](yolo11-main/configs/train.yaml) · [Split lists](maize_leaf_diseasev1/) · [Dataset statistics](yolo11-main/Results/Dataset_Statistics.xlsx) · [Download images, labels and weights](https://pan.baidu.com/s/1m-55hHGkAxeEHPREf2kPKA?pwd=1234) (code `1234`)

---

<a id="section-5"></a>

## 📈 Main Results

| Model | Precision (%) | Recall (%) | mAP@50 (%) | mAP@50:95 (%) | Weight size (MiB) | Parameters | GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 77.25 ± 0.18 | 70.13 ± 0.80 | 75.86 ± 0.34 | 49.98 ± 0.19 | 5.22 | 2,583,517 | 6.38 |
| SGS-Net | 77.63 ± 0.67 | 70.74 ± 1.00 | 76.67 ± 0.46 | 50.71 ± 0.16 | 3.81 | 1,815,357 | 4.84 |

Results are means ± sample standard deviations for seeds 0, 26 and 42. Compared with YOLO11n, SGS-Net increased mAP@50 by **0.81 percentage points** and reduced the fused parameter count by **29.73%**.

[19-model comparison](yolo11-main/Results/model_comparison.md) · [Eight ablation configurations](yolo11-main/Results/ablation.md) · [Dataset split and training counts](yolo11-main/Results/dataset_split.md)

### Supplementary experiment · Section 4.1

Merged training increased mean SGS-Net precision by 1.22 percentage points on Roboflow and 0.35 points on Mendeley. Recall and both mAP metrics rose on Roboflow and fell on Mendeley.

[Tables S1–S2](yolo11-main/Supplementary_Experiments/Supplementary_Materials.docx) · [Per-seed results](yolo11-main/Supplementary_Experiments/Per_Seed_Results.csv) · [Scripts and settings](yolo11-main/Supplementary_Experiments/)

---

<a id="section-6"></a>

## 🚀 Quick Start

### Environment Setup

```bash
git clone https://github.com/ZKHNB060707/SGS-Net.git
cd SGS-Net
conda create -n sgsnet python=3.10 -y
conda activate sgsnet
cd yolo11-main
python -m pip install -r requirements.txt
python check_model.py
cd ..
```

### System Requirements

| Component | Configuration |
|---|---|
| Python | 3.10 for local checks |
| PyTorch and torchvision | Install a compatible pair for your device before installing the local fork |
| Ultralytics | Included SGS-Net fork, 8.4.135 |
| Device | CUDA GPU for the reported training setup, CPU supported for inference |

---

<a id="section-7"></a>

## 🏋️ Training

### Dataset Preparation

Download `SGS-Net-dataset-v3.tar.gz` and `SGS-Net-weights.zip` from [Baidu Netdisk](https://pan.baidu.com/s/1m-55hHGkAxeEHPREf2kPKA?pwd=1234) with code `1234`. Extract the dataset and set `path` in [data.yaml](maize_leaf_diseasev1/data.yaml) to the absolute path of the extracted directory.

```text
maize-leaf-yolo-merged/
├── images/    train/  val/  test/
├── labels/    train/  val/  test/
└── splits/    train.txt  val.txt  test.txt
```

### Start Training

Run from the repository root. Use seeds 26 and 42 for the two other runs.

```bash
python yolo11-main/train.py --data maize_leaf_diseasev1/data.yaml --seed 0 --device 0
```

To train the baseline, add `--model yolo11-main/configs/yolo11n.yaml`. The [configs directory](yolo11-main/configs/) also contains the six ablation variants.

### Training Hyperparameters

| Image size | Batch | Max epochs | Patience | Optimizer | Initial LR | Seeds |
|---|---:|---:|---:|---|---:|---|
| 640 × 640 | 16 | 250 | 60 | SGD | 0.01 | 0, 26, 42 |

---

<a id="section-8"></a>

## 🔍 Inference & Validation

Place the three extracted `.pt` files in [weights](yolo11-main/weights/). Replace the example source with a local image, directory or video. Use `--device cpu` for CPU inference.

### Single Image / Folder Inference

```bash
python yolo11-main/detect.py --model yolo11-main/weights/SGS-Net_seed0.pt --source path/to/images --device 0
```

### Video Inference

```bash
python yolo11-main/detect.py --model yolo11-main/weights/SGS-Net_seed0.pt --source path/to/video.mp4 --device 0
```

### Validation and Test

```bash
python yolo11-main/val.py --model yolo11-main/weights/SGS-Net_seed0.pt --data maize_leaf_diseasev1/data.yaml --split val --device 0
python yolo11-main/val.py --model yolo11-main/weights/SGS-Net_seed0.pt --data maize_leaf_diseasev1/data.yaml --split test --device 0
```

---

<a id="section-9"></a>

## 🔥 Visualization

### Detection Results Comparison

![Annotations and predictions on representative training images](Figures/detection_comparison.png)

The first column shows annotations. The other columns compare model predictions on training examples.

### Grad-CAM Heatmap Analysis

![Grad-CAM across configurations from YOLO11n to SGS-Net](Figures/gradcam.png)

The first and last columns show YOLO11n and SGS-Net. Intermediate columns show the ablation variants. [Training curves](Figures/training_curves.png) · [Figure notes](Figures/README.md)

---

<a id="section-10"></a>

## 📁 Project Structure

```text
SGS-Net/
├── Figures/
├── maize_leaf_diseasev1/
│   ├── train/  val/  test/
│   └── data.yaml
├── yolo11-main/
│   ├── configs/
│   ├── ultralytics/
│   ├── Results/
│   ├── Supplementary_Experiments/
│   ├── weights/
│   ├── train.py
│   ├── enhance_example.py
│   ├── detect.py
│   ├── val.py
│   ├── requirements.txt
│   └── run.py
├── .gitignore
├── LICENSE
└── README.md
```

---

<a id="section-11"></a>

## 📝 Citation

To cite the software, use the repository entry below and include the commit you used.

```bibtex
@misc{sgsnet,
  title = {{SGS-Net}: Maize Leaf Disease Detection},
  howpublished = {\url{https://github.com/ZKHNB060707/SGS-Net}}
}
```

---

<a id="section-12"></a>

## 🙏 Acknowledgements

We thank the Ultralytics developers, the authors of SPD-Conv, GhostNet and SimAM, and the contributors of the maize leaf datasets. The [LMD-Net repository](https://github.com/ZhanpengLuo2006/LMD-Net-rice-leaf-disease-detection) inspired the project layout.

---

<a id="section-13"></a>

## 📜 License

The framework and release scripts are distributed under [AGPL-3.0](LICENSE). Dataset source licences and attribution requirements apply separately.

---

<a id="section-14"></a>

## 📧 Contact

Please open a [GitHub issue](https://github.com/ZKHNB060707/SGS-Net/issues) for questions about the dataset, code or results.
