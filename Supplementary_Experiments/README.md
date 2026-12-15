# SGS-Net | Supplementary experiment · Section 4.1

表 S2 比较同一测试子集上单源训练与合并训练的精确率（P）。每组结果按随机种子 0、26、42 计算均值和样本标准差。提升值使用未舍入的配对差值计算，单位为百分点。

| 测试子集 | 训练 / 验证 / 测试图像数 | YOLO11n 精确率变化 | SGS-Net 精确率变化 |
|---|---:|---:|---:|
| Roboflow (rf) | 2,792 / 805 / 417 | +0.13 | +1.22 |
| Mendeley (md) | 3,945 / 1,121 / 543 | +0.08 | +0.35 |

合并训练使用 6,737 张训练图像和 1,926 张验证图像。960 张测试图像按来源分别评价。Roboflow 覆盖 5 类，Mendeley 覆盖 7 类。Mendeley 子集上两个模型的平均召回率和两项 mAP 均下降，表 S2 仅用于精确率比较。

## Files and verification

- [Supplementary_Table_S2.docx](Supplementary_Table_S2.docx) reports precision as mean ± sample SD.
- [Per_Seed_Results.csv](Per_Seed_Results.csv) includes all 24 evaluations in percent. [paired_summary.json](paired_summary.json) contains unrounded metrics as fractions, per-class AP and paired differences.
- [inherited_settings.json](inherited_settings.json) contains settings for each model and seed. [coverage.csv](coverage.csv) gives split sizes, class counts and full-frame box counts.
- The rf and md folders contain the original server manifests and YAML files. Images and annotations are supplied separately in SGS-Net-dataset-v3.tar.gz.

Run `python verify.py` in this directory with Python 3.8+ to check paired differences, reproduce the precision summary and validate manifest counts. No GPU or checkpoints are needed. To check image and label paths and create local manifests in a new folder, run `python verify.py --data /path/to/maize-leaf-yolo-merged --out local_splits`. Original lists remain unchanged.

## Original training code

The archived entry point is train_thesis_fixed_split.py. Its helper train.py provides evaluation routines. The original script targets CUDA device 0 and the AutoDL directory layout. It trains 12 single-source models and evaluates six merged checkpoints on both test subsets. Use a fresh output directory because existing JSON scores are reused.

To repeat in the original layout, set ROOT to the experiment root, put the merged dataset in maize-leaf-yolo-merged, and run verify.py with --data pointing there and --out pointing to ROOT/maize_thesis_fixed_split. Put the repository's yolo11-main directory at ROOT/ultralytics and copy its configs/sgs-net.yaml to ROOT/improve/yolo11n_improve_v1.yaml. Check that the data.yaml paths and checkpoint training metadata match ORIGINAL_YAML. From this folder run python train_thesis_fixed_split.py.

Expected merged checkpoints for each N in 0, 26, 42:

- ROOT/runs/improve/improve_v1_seedN/weights/best.pt (SGS-Net_seedN.pt from the weights archive)
- ROOT/runs/baseline/YOLOv11n_seedN/weights/best.pt (original baseline checkpoints not included)

To train replacement baselines use yolo11-main/run.py train with --model yolo11-main/configs/yolo11n.yaml, the merged --data path and each --seed. New training runs may differ from archived results. The original metadata check compares absolute paths. To inspect the reported results alone run python verify.py.
