# 玉米叶病害检测数据集构建说明

本文说明最终训练用数据集 `maize-leaf-yolo-merged` 的来源、合并、后处理与划分过程。

最终规模：**9623** 张图 / **7** 类；划分 **train : val : test = 7 : 2 : 1**（seed=42）。

---

## 1. 源数据来自哪里

本数据集由两份公开数据合并而成。

### 1.1 Roboflow：Maize Leaf Disease Dataset

| 项 | 内容 |
|----|------|
| 平台 | [Roboflow Universe](https://universe.roboflow.com/new-workspace-0w7io/maize-leaf-disease-dataset-zs2kf-ledi8/dataset/1) |
| 本地目录 | `Maize-Leaf-disease-dataset-1`（YOLOv11 导出） |
| 许可 | CC BY 4.0 |
| 原始类别（5 类） | Common rust、Gray leaf spot、Healthy、Leaf blight、Maize streak virus |
| 规模 | 4126 张（train 3301 / valid 413 / test 412） |
| 标注格式 | 已是 YOLO 检测框（`class xc yc w h`，归一化） |

下载方式示例：

```python
from roboflow import Roboflow
rf = Roboflow(api_key="...")
project = rf.workspace("new-workspace-0w7io").project("maize-leaf-disease-dataset-zs2kf-ledi8")
version = project.version(1)
dataset = version.download("yolov11")
```

### 1.2 Mendeley：Multi-Format Maize Leaf Image Dataset

| 项 | 内容 |
|----|------|
| 平台 | [Mendeley Data — sb4wwjs8bz/1](https://data.mendeley.com/datasets/sb4wwjs8bz/1) |
| DOI | [10.17632/sb4wwjs8bz.1](https://doi.org/10.17632/sb4wwjs8bz.1) |
| 本地目录 | `sb4wwjs8bz` |
| 许可 | CC BY 4.0 |
| 标题 | *An Open-Source Multi-Format Maize Leaf Image Dataset for Disease Detection and Classification* |
| 原始类别（7 类） | Bacterial Leaf Streak、Common Rust、Corn Leaf Blight、Eyespot、Gray Leaf Spot、Healthy Leaves、Maize Streak Disease |
| 规模 | 约 5789 个文件 / ~3.0 GB（含 original、augmented、labels 等） |
| 标注格式 | 各类别 CSV：`label_name, bbox_x, bbox_y, bbox_width, bbox_height, image_name, image_width, image_height`（绝对像素坐标） |

Mendeley 侧目录按「类别 + original / augmented / labels」组织；部分图片无对应 CSV 框。

---

## 2. 怎么合并的

合并脚本：`/root/autodl-tmp/merge_to_yolo.py`  
输出目录：`/root/autodl-tmp/maize-leaf-yolo-merged`

### 2.1 统一类别映射（7 类）

将两源类别对齐为同一套英文 snake_case 名称：

| id | 统一类名 | Roboflow 原名 | Mendeley 原名 |
|----|----------|---------------|---------------|
| 0 | bacterial_leaf_streak | （无，仅 Mendeley） | Bacterial Leaf Streak |
| 1 | common_rust | Common rust | Common Rust |
| 2 | corn_leaf_blight | Leaf blight | Corn Leaf Blight |
| 3 | eyespot | （无，仅 Mendeley） | Eyespot |
| 4 | gray_leaf_spot | Gray leaf spot | Gray Leaf Spot |
| 5 | healthy | Healthy | Healthy Leaves |
| 6 | maize_streak_disease | Maize streak virus | Maize Streak Disease |

Roboflow 的 5 类通过 ID 重映射并入上述 7 类；`bacterial_leaf_streak` 与 `eyespot` 仅来自 Mendeley。

### 2.2 各源处理规则

**Roboflow**

- 读取原 YOLO 标签，将 class id 映射到统一 id，坐标保持不变。
- 文件名加前缀 `rf_{split}_{stem}`，避免与 Mendeley 重名。

**Mendeley**

- 按文件夹名判定类别；从对应 CSV 读取绝对像素框，并换算为 YOLO 归一化框。
- 若 CSV 中记录的 `image_width/height` 与实际图片尺寸不一致，则按比例缩放框后再归一化。
- 文件名匹配：优先精确匹配 `image_name`；否则用逻辑 stem（如从 `aug_0_IMG_123` 解析出 `IMG_123`）回退匹配。
- **无框图片**：按文件夹类别生成整图框 `class 0.5 0.5 1.0 1.0`。
- 跳过 HEIC；文件名加前缀 `md_{folder}_{stem}`。

### 2.3 去重与落盘

- 按图片内容 **SHA1** 去重，相同内容只保留一份。
- 图片优先硬链接到输出目录以节省空间，失败则复制。
- 合并完成后先得到**扁平**池：`images/` + `labels/`（此时尚未做最终 7:2:1 划分）。

合并去重后（增强前）约 **8627** 张。

---

## 3. 合并后怎么处理的

数据增强


- 随机水平 / 垂直翻转
- 旋转
- 平移（仿射）
- 对比度调整
- 高斯噪声
- 运动模糊

### 3.2 各类规模（按图片主类别）

| id | 类别 | 图片数 |
|----|------|--------|
| 0 | bacterial_leaf_streak | 938 |
| 1 | common_rust | 1445 |
| 2 | corn_leaf_blight | 1894 |
| 3 | eyespot | 1054 |
| 4 | gray_leaf_spot | 1265 |
| 5 | healthy | 1413 |
| 6 | maize_streak_disease | 1614 |
| | **合计** | **9623** |



---

## 4. 怎么划分的

在扁平池上按 **Train : Val : Test = 7 : 2 : 1** 划分，随机种子 **seed=42**。

### 4.1 分层规则

1. 对每张图，取标注框中**出现次数最多的类别**作为该图的主类别。
2. 在每个主类别内部独立打乱，再按 70% / 20% / 10% 切分，保证各类在三个子集中比例接近。


### 4.2 划分结果

| 划分 | 数量 | 比例 |
|------|------|------|
| train | 6737 | 70.0% |
| val | 1926 | 20.0% |
| test | 960 | 10.0% |
| **合计** | **9623** | 100% |

各划分内按主类别的图片数：

| 类别 | train | val | test | 合计 |
|------|------:|----:|-----:|-----:|
| bacterial_leaf_streak | 657 | 188 | 93 | 938 |
| common_rust | 1011 | 289 | 145 | 1445 |
| corn_leaf_blight | 1326 | 379 | 189 | 1894 |
| eyespot | 738 | 211 | 105 | 1054 |
| gray_leaf_spot | 886 | 253 | 126 | 1265 |
| healthy | 989 | 283 | 141 | 1413 |
| maize_streak_disease | 1130 | 323 | 161 | 1614 |

训练集增强1.5倍后大约10106
具体在
| 类别 | train | val | test | 合计 |
|------|------:|----:|-----:|-----:|
| bacterial_leaf_streak | 986 | 188 | 93 | 938 |
| common_rust | 1516 | 289 | 145 | 1445 |
| corn_leaf_blight | 1989 | 379 | 189 | 1894 |
| eyespot | 1107 | 211 | 105 | 1054 |
| gray_leaf_spot | 1326 | 253 | 126 | 1265 |
| healthy |1485 | 283 | 141 | 1413 |
| maize_streak_disease | 1696 | 323 | 161 | 1614 |
