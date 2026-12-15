# What was checked

- The six PNG files are the images embedded in the supplied final manuscript. The result pages reproduce Tables 1 to 4, with eight ablation configurations and 19 comparison models.
- The v3 dataset archive passed a complete gzip read. For every split, the archive's image names, label names and split list agree. Image counts by majority class match manuscript Table 1. The 9,623-image release comprises 6,737 training, 1,926 validation and 960 test images.
- The eight model configurations and three supplied checkpoints were built or loaded and exercised on CPU. Fused parameters were 2,583,517 for YOLO11n and 1,815,357 for SGS-Net, matching Tables 3 and 4. The prediction command was also exercised on one actual dataset image.
- The supplied Ultralytics source and each of the three weight files report version 8.4.135. The checkpoints reference the original `maize-leaf-yolo-merged/data.yaml` server path and agree on the core training settings. A stored path does not identify the historical contents at that path.
- The provided terminal excerpt from `/root/autodl-tmp/runs/improve_results/nohup.out` shows a completed training scan of 6,737 images for each of `improve_v1_seed0`, `improve_v1_seed26` and `improve_v1_seed42`. Each scan reports zero background and corrupt images. This verifies the training count for the three main SGS-Net runs. The log lines do not identify individual file contents or verify other comparison runs.

The model checks used Windows, Python 3.10.21 and PyTorch 2.12.0.dev20260408+cu128 in CPU mode. A fresh dependency installation, full training and paper accuracy or speed measurements were outside the packaging checks.
