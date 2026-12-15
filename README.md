# SGS-Net for Maize Leaf Disease Detection

SGS-Net is a lightweight object detector based on YOLO11n. It uses SPDConv for selected downsampling layers, C3k2_Ghost for feature extraction, and C2PSA_SimAM for attention. The original detection head is retained. In the three runs reported in the manuscript, SGS-Net achieved **76.67 ± 0.46% mAP@50** and **50.71 ± 0.16% mAP@50:95**, with **1,815,357 parameters** after inference fusion.

- [Architecture](#architecture)
- [Dataset and weights](#dataset-and-weights)
- [Results](#results)
- [Installation and training](#installation-and-training)
- [Evaluation and prediction](#evaluation-and-prediction)
- [Visualizations](#visualizations)
- [Repository contents](#repository-contents)
- [Acknowledgements and licence](#acknowledgements-and-licence)

## Architecture

![SGS-Net architecture from Figure 2 of the final manuscript](Figures/architecture.png)

| Module | Role in SGS-Net |
|---|---|
| SPDConv | Rearranges samples from each 2 × 2 neighborhood into channels and applies a stride-one convolution. |
| C3k2_Ghost | Replaces selected C3k2 blocks in the backbone and neck with Ghost-based feature blocks. |
| C2PSA_SimAM | Applies parameter-free SimAM to the C2PSA output. |

See the [three module diagrams](Figures/modules.png), [model YAML](yolo11-main/configs/sgs-net.yaml), and [module implementation](yolo11-main/ultralytics/nn/AddModules/improve_blocks.py). The YAML and source specify the exact layer arguments and connections.

## Dataset and weights

| File | Contents | Download |
|---|---|---|
| `SGS-Net-dataset-v3.tar.gz` | 9,623 images, corresponding YOLO labels and split lists | [Baidu Netdisk](https://pan.baidu.com/s/1m-55hHGkAxeEHPREf2kPKA?pwd=1234) (code `1234`) |
| `SGS-Net-weights.zip` | Trained SGS-Net weights for seeds 0, 26 and 42 | [Baidu Netdisk](https://pan.baidu.com/s/1m-55hHGkAxeEHPREf2kPKA?pwd=1234) (code `1234`) |

| Split | Images in the v3 archive and manuscript Table 1 |
|---|---:|
| Training | 6,737 |
| Validation | 1,926 |
| Test | 960 |
| **Total** | **9,623** |

The main SGS-Net run log reports **6,737 training images** for each of seeds 0, 26 and 42. These counts match the v3 archive and manuscript Table 1. The training configuration applies online augmentation, which leaves the number of stored files unchanged. The archive also contains previously augmented samples, including samples in the validation and test folders. Its split lists describe the supplied files. They cannot establish independence between all original photos and their derivatives.

The seven classes and counts are listed in [Table 1](Results/dataset_split.md). Some images without matched source annotations have full-image boxes, which convey the image class. The [dataset folder](maize_leaf_diseasev1) contains the exact split lists from the archive, the data configuration, and the original construction notes.

The source datasets are [Maize Leaf disease dataset, Roboflow Universe](https://universe.roboflow.com/new-workspace-0w7io/maize-leaf-disease-dataset-zs2kf-ledi8/dataset/1) and [An Open-Source Multi-Format Maize Leaf Image Dataset for Disease Detection and Classification, Mendeley Data v1](https://doi.org/10.17632/sb4wwjs8bz.1). Retain the original attribution and applicable source licences when reusing these data.

## Results

The following values are from Tables 3 and 4 of the final manuscript. Precision, recall and AP are reported as mean ± standard deviation over seeds 0, 26 and 42. Parameter counts use the fused models.

| Model | Precision (%) | Recall (%) | mAP@50 (%) | mAP@50:95 (%) | Weight size (MiB) | Parameters | GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 77.25 ± 0.18 | 70.13 ± 0.80 | 75.86 ± 0.34 | 49.98 ± 0.19 | 5.22 | 2,583,517 | 6.38 |
| SGS-Net | 77.63 ± 0.67 | 70.74 ± 1.00 | 76.67 ± 0.46 | 50.71 ± 0.16 | 3.81 | 1,815,357 | 4.84 |

See [all eight ablation rows](Results/ablation.md) and the [comparison across 19 models](Results/model_comparison.md). The available code and weights were checked locally as described in [VERIFICATION.md](VERIFICATION.md).

## Installation and training

Install a PyTorch and torchvision pair suitable for your device in a separate Python environment. Run these commands from the repository root:

```bash
python -m pip install -r requirements.txt
python yolo11-main/check_model.py
```

The installation uses the included Ultralytics fork, version 8.4.135 as recorded in both the supplied source and all three checkpoints. Python 3.10 was used for the local checks.

Extract the dataset archive. In `maize_leaf_diseasev1/data.yaml`, set `path` to the absolute path of the extracted `maize-leaf-yolo-merged` folder. For a run using the available archive:

```bash
python yolo11-main/run.py train --data maize_leaf_diseasev1/data.yaml --seed 0 --device 0
```

Use seeds `26` and `42` for the other two runs. [Table 2](Results/training_settings.md) lists the manuscript settings. The [training YAML](yolo11-main/configs/train.yaml) includes the corresponding optimizer and online augmentation settings recorded in the supplied checkpoints. Use `--model yolo11-main/configs/yolo11n.yaml` for the baseline or select an ablation YAML from [configs](yolo11-main/configs).

## Evaluation and prediction

Extract the three `.pt` files from the weight archive into `yolo11-main/weights/`.

```bash
python yolo11-main/run.py val --model yolo11-main/weights/SGS-Net_seed0.pt --data maize_leaf_diseasev1/data.yaml --split test --device 0
python yolo11-main/run.py predict --model yolo11-main/weights/SGS-Net_seed0.pt --source /path/to/images --device 0
```

Replace `/path/to/images` with a local image or directory. Use `--device cpu` for CPU inference. Results go to `runs/sgs-net/` by default.

## Visualizations

- [Figure 1. Manuscript workflow illustration](Figures/dataset_workflow.png) (for training counts, use the verified table above)
- [Figure 2. SGS-Net architecture](Figures/architecture.png)
- [Figure 3. SPDConv, Ghost and SimAM](Figures/modules.png)
- [Figure 4. Convergence and confidence curves](Figures/training_curves.png)
- [Figure 5. Grad-CAM examples across ablation configurations](Figures/gradcam.png)
- [Figure 6. Detection examples from representative training samples](Figures/detection_comparison.png)

The PNG files are the images embedded in the final manuscript. Figures 5 and 6 illustrate individual samples. See [figure notes](Figures/README.md) for the dataset workflow counts and the Grad-CAM column order.

## Supplementary experiment (Section 4.1)

[Supplementary Tables S1 and S2 (Word)](Supplementary_Experiments/Supplementary_Materials.docx)

[Table S2](Supplementary_Experiments/Supplementary_Table_S2.docx) compares precision after single-source and merged training. [Full results, settings, split lists and reproduction instructions](Supplementary_Experiments/README.md) include recall and both mAP metrics. [Dataset statistics](Results/Dataset_Statistics.xlsx) summarize image counts.

## Repository contents

```text
SGS-Net/
├── Supplementary_Experiments/
├── Figures/                # Six figures from the final manuscript
├── Results/                # Four tables from the final manuscript
├── maize_leaf_diseasev1/   # Dataset config, split lists and construction notes
├── yolo11-main/            # Modified framework, configs and execution scripts
├── README.md
├── requirements.txt
├── VERIFICATION.md
└── LICENSE
```

The original experiment scripts are in `yolo11-main/original_experiments/`. They refer to the original server paths and experiment outputs. Use `yolo11-main/run.py` for portable training, validation and prediction. The historical candidate-search script contains test-metric gates. Read its logic when interpreting the original candidate-selection procedure.

## Acknowledgements and licence

We acknowledge Ultralytics, the original SPD-Conv, Ghost and SimAM methods, and the creators of the two source datasets. The repository organization follows the [LMD-Net project](https://github.com/ZhanpengLuo2006/LMD-Net-rice-leaf-disease-detection). Formal citation metadata for the SGS-Net paper will be added when available.

The supplied framework and release helpers use [AGPL-3.0](LICENSE). The images and annotations retain their applicable source licences and attribution.
