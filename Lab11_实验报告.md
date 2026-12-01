# Lab 11 实验报告：检测数据集的标注与增强

运行方式：VS Code + 课程内核 `Python (DLCV 2026)`（`albumentations 1.4.24`），按 README 从前往后执行 `lab11_labeling_augmentation.ipynb`。执行结果已保存在 `lab11_labeling_augmentation_executed.ipynb`（含全部输出与图像），随机种子固定为 2026。

## 1. 数据源

Penn-Fudan Pedestrian，共 **170 张图像 / 170 张实例掩码**，单类别 `pedestrian`（class id 0）。掩码提供"参考答案"，用于标注质量核查与数据集自动标注。

> 补充说明：最初 `work/source` 里只有 55 张图像（掩码却有 170 张），是上一次解压中断留下的半份数据。`download_pennfudan()` 只要发现 `PNGImages` 与 `PedMasks` 目录存在就会直接复用，不会校验完整性，于是数据集被悄悄按 55 张建了出来。重新下载补全后所有结果都基于完整 170 张。

## 2. 手工标注（3 张练习图）

标注在 `work/manual_labels/` 中，YOLO 格式 `0 x_center y_center width height`（归一化）。画面为 559×536、455×414、479×445 像素，先叠 0.05 归一化网格读坐标，再换算成 YOLO 数值。

| 图像 | 我的框数 | 匹配 | 重复框 | 多余框 | 漏标 | 匹配框 IoU |
| --- | --- | --- | --- | --- | --- | --- |
| FudanPed00001.png | 2 | 2 | 0 | 0 | 0 | 0.957 / 0.913 |
| FudanPed00002.png | 1 | 1 | 0 | 0 | 0 | 0.620 |
| FudanPed00003.png | 1 | 1 | 0 | 0 | 0 | 0.870 |

合计 4 个框、4 个匹配、0 漏标、0 多余，IoU 阈值 0.5。

三点观察：

- **00001 最干净**：两人分开走，框只要贴住轮廓，IoU 都在 0.91 以上。
- **00002 只有 0.62**：画面里其实是"前面粉裙女生 + 后面背包的人"两个人叠在一起。掩码参考只标了前面那一位，而且它的左边界比我看到的身体还往左偏了一截（伸进灌木），所以框再准也拿不到高 IoU。这里我优先保证"一个框只框一个人"，没有把两个人塞进一个框。
- **00003 的 0.87**：人物手臂前伸、又提着包，包和身体之间有空隙，掩码是按可见像素外接，框紧一点就会差几个百分点。

![手工标注与参考标注对比](work/figures/manual_vs_reference.png)

## 3. 完整数据集（验证过的掩码标注）

`work/pennfudan_yolo/`，图像级划分（先划分再增强），`splits_2026.json` 记录固定清单，`data.yaml` 供 Ultralytics 使用。

| 划分 | 图像 | 框 | 占比 |
| --- | --- | --- | --- |
| train | 119 | 291 | 70% |
| val | 26 | 68 | 15% |
| test | 25 | 64 | 15% |
| 合计 | 170 | 423 | — |

自检结果：三个划分之间图像无重叠（overlap = 0）；每张图都有同名标签文件；所有类别 id 为 0；坐标全部落在 [0,1]、宽高为正、外接框不越界（`validate_yolo_dataset` 未报错）。平均每张 2.49 个行人，单张最多 7 个。

![基础数据集样例](work/figures/base_dataset_sample.png)

## 4. 训练集增强

`work/pennfudan_yolo_augmented/`：每张训练图生成 1 份副本，`HorizontalFlip(p=1.0)` + `RandomBrightnessContrast(0.15, 0.15, p=0.5)`，`min_visibility=0.4`。

| 划分 | 增强前 | 增强后 |
| --- | --- | --- |
| train | 119 图 / 291 框 | **238 图 / 582 框** |
| val | 26 图 / 68 框 | 26 图 / 68 框 |
| test | 25 图 / 64 框 | 25 图 / 64 框 |

- 582 = 2 × 291：每张原图恰好 1 份副本，且没有一个框因为可见度过低被丢弃。
- 抽查 5 张图，`x_center_aug == 1 - x_center_orig` 全部成立，宽度不变——翻转后的框确实跟着镜像走了。
- val / test 图像与标签的**字节级哈希完全一致**，符合"只增强训练集"的要求，notebook 中 `assert augmented_summary['val'] == base_summary['val']` 通过。

![原图与增强图对比](work/figures/original_vs_augmented.png)

## 5. Check your understanding

**1. Why are training images augmented after the split, rather than before it?**
Because a flipped or re-lit copy of a training image is still the same scene. If augmentation ran before the split, those near-duplicates could land in validation or test, so the reported score would partly measure memorised copies instead of generalisation. Splitting first keeps val/test as untouched, independent real images, and the fixed seed guarantees later labs reuse exactly the same split.

**2. Why does a horizontal flip require an updated bounding box?**
The pixels move but the label file does not. In normalized YOLO coordinates the flip maps every box to `x_center' = 1 - x_center` while `width` and `height` stay the same. Stale labels would point at the mirrored position, i.e. at background, so the model would be trained on a systematically wrong target.

**3. Why would a vertical flip be a poor default choice for pedestrian images?**
Pedestrians are upright by definition of gravity; an upside-down person does not occur in real street scenes. Such samples inject appearance statistics the model will never meet at test time, waste capacity, and can teach wrong cues (head/sky, feet/ground relationships). It is only acceptable if the deployment data really contains inverted cameras.

**4. What label problem could lead to a pedestrian being missed during training?**
Any case where a real pedestrian has no box in the label file: the label file missing for that image, an occluded or truncated person never annotated, boxes dropped by a conversion step (`min_visibility`), coordinates written in the wrong format/units, or a box that is so small it is filtered out. The unlabelled person then acts as background, and the loss actively teaches the detector to suppress that pattern, so those pedestrians become systematic misses rather than random errors.

## 6. 复现

```powershell
python -m pip install -r requirements.txt
jupyter nbconvert --execute --to notebook lab11_labeling_augmentation.ipynb `
  --output lab11_labeling_augmentation_executed.ipynb
```

注：`work/_old_55img_versions/` 是 55 张半份数据时生成的旧数据集，可删；`work/source_refresh/` 是补全下载时的临时副本，也可删。
