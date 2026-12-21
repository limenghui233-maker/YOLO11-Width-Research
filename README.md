# YOLO11 Neck Width Research

YOLO11n Neck 通道宽度调整、分支对齐权重迁移与蒸馏实验代码。

## 文件

- `run_neck_width_pilot.py` 训练入口，支持 base、neckwidth_transfer、neckwidth_prefix 和 neckwidth_distill。
- `models/` 保存基线与精简网络配置。
- `check_neck_width.py` 检查网络结构。
- `eval_voc_transfer_e50.py` 评估 VOC 权重迁移消融。
- `prepare_coco_subset.py` 生成固定 COCO 子集。
- `论文实验清单.md` 记录实验设置与汇总结果。

## 使用说明

准备 Python、PyTorch、CUDA 和实验所用的 Ultralytics 环境。蒸馏依赖支持 `distill_model` 和 `dis` 的实现。请先核对脚本内的本地数据、预训练权重和教师权重路径。COCO 子集脚本也需要修改数据压缩包路径。

例如在配置好路径和环境后运行

```powershell
python run_neck_width_pilot.py --arm neckwidth_transfer --epochs 50 --seed 42 --data D:/path/to/VOC_custom.yaml
```

使用 `--arm neckwidth_distill` 时还需通过 `--teacher` 指定教师权重。数据集、权重和训练输出未包含在本仓库中。
