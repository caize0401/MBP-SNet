# MBP-SNet: Metric-Based Prototype Ship Network

基于度量学习的船舶类型分类模型，使用类别行为原型表和Avg-Min距离度量策略。

## 项目结构

```
MBP-SNet/
├── data/                    # 数据集相关
│   ├── __init__.py
│   └── base_dataset.py      # AIS轨迹数据集
├── models/                  # 模型定义
│   ├── __init__.py
│   ├── base_model.py       # 模型工厂函数
│   ├── MBP_SNet.py         # MBP-SNet模型（骨干网络+类别原型表）
│   └── loss.py             # 损失函数（Metric Loss + Cover Loss）
├── util/                   # 工具函数
│   ├── __init__.py
│   ├── metrics.py          # 评估指标计算
│   └── prototype_utils.py  # 原型相关工具函数
├── checkpoints/            # 模型检查点保存目录
├── train.py                # 训练脚本
└── README.md               # 项目说明文档
```

## 模型架构

### 骨干网络
- **多尺度时序卷积（Multi-scale TCN）**：并行多个TCN分支，使用不同的卷积核大小（3, 9, 15, 21, 27）
- **轻量轨迹自注意力（Lightweight Trajectory Attention）**：结合局部和全局信息的注意力机制
- **原型头（Prototype Head）**：输出K个行为原型向量

### 类别行为原型表
- 格式：`(num_classes, K, D)`
- `num_classes`：类别数量（默认7）
- `K`：每个类别的行为原型数量（默认4）
- `D`：每个原型的维度（默认128）
- 作为模型的可学习参数：`self.class_prototypes = nn.Parameter(torch.randn(num_classes, K, D))`

## 损失函数

### 总损失
```
L_total = L_metric + λ·L_cover
```

### 1. 度量损失（Metric Loss）
```
L_metric = max(0, d(X, y) - d(X, c) + β)
```
- `d(X, y)`：样本X与其真实类别y的Avg-Min距离
- `d(X, c)`：样本X与异类c（c ≠ y）的Avg-Min距离
- `β`：间隔超参数（默认0.5）

**Avg-Min距离度量策略**：
- 对于样本的每个行为原型P_s_i，找到类别原型中最接近的原型P_c_j
- 允许多对一匹配（多个样本原型可以匹配同一个类别原型）
- 返回所有最小距离的平均值

### 2. 覆盖损失（Cover Loss）
```
L_cover = 1/(K(K-1)) ∑_(p≠q) max(0, cos(p_c^(p), p_c^(q)) - δ)
```
- 鼓励同一类别下的多个类别行为原型保持差异性
- 防止原型退化
- `δ`：相似度阈值（默认0.5）

## 训练

### 基本用法
```bash
python train.py \
    --data_dir F:\Datasets\AIS_data\data_MMSI_match\tb_npz_normalized \
    --trajectory_length 512 \
    --batch_size 32 \
    --epochs 50 \
    --lr 0.001
```

### 主要参数

#### 数据参数
- `--data_dir`：NPZ文件目录
- `--trajectory_length`：轨迹长度（默认512）
- `--batch_size`：批次大小（默认32）

#### 模型参数
- `--num_branches`：TCN并行分支数（默认3，范围1-5）
- `--num_prototypes`：行为原型数量K（默认4）
- `--prototype_dim`：原型维度D（默认128）
- `--num_classes`：类别数量（默认7）

#### 损失函数参数
- `--beta`：度量损失间隔参数β（默认0.5）
- `--lambda_cover`：覆盖损失权重λ（默认0.1）
- `--delta`：覆盖损失相似度阈值δ（默认0.5）

#### 训练参数
- `--epochs`：训练轮数（默认50）
- `--lr`：学习率（默认0.001）
- `--weight_decay`：权重衰减（默认1e-5）

#### 保存参数
- `--save_dir`：检查点保存目录（默认checkpoints）
- `--save_folder`：检查点文件夹名（默认MBP-SNet_model）
- `--save_freq`：每隔N个epoch保存一次（默认5）

## 测试/预测

在测试阶段，模型无需额外分类器结构，而是直接基于样本行为原型与各类别行为原型之间的Avg-Min距离完成样本级预测：

1. 计算样本的K个行为原型
2. 对每个类别c，计算样本原型与类别c原型的Avg-Min距离
3. 预测为距离最小的类别

对于船舶级预测，则对同一MMSI下多个轨迹片段的预测结果进行投票，从而获得船舶的最终类别判定。

## 与TN项目的区别

1. **损失函数**：
   - TN：`L_total = L_triplet + λ·L_inter`（三元组损失+类间正则）
   - MBP-SNet：`L_total = L_metric + λ·L_cover`（度量损失+覆盖损失）

2. **类别原型**：
   - TN：从训练集样本原型聚类得到
   - MBP-SNet：作为模型参数直接学习

3. **距离度量**：
   - TN：最小原型距离（Min distance）
   - MBP-SNet：平均最小距离（Avg-Min distance）

4. **训练方式**：
   - TN：使用三元组采样（Triplet Batch Sampler）
   - MBP-SNet：直接使用普通批次训练

5. **预测方式**：
   - TN：使用原型库（prototype library）
   - MBP-SNet：直接使用类别原型表（class prototypes table）

## 输出文件

训练完成后，会在`checkpoints/MBP-SNet_model/`目录下生成：
- `latest.pth`：最新模型检查点
- `best_by_sample.pth`：样本级最佳模型
- `best_by_ship.pth`：船舶级最佳模型
- `epoch_N.pth`：第N个epoch的检查点（如果设置了save_freq）
- `training_log.txt`：训练日志文件

## 评估指标

模型会计算以下指标：
- **样本级指标**：Accuracy, Precision, Recall, F1
- **船舶级指标**：Accuracy, Precision, Recall, F1（基于投票）

## 注意事项

1. 数据集需要按照MMSI分割训练集和测试集，避免数据泄露
2. 类别原型表会在训练过程中自动更新
3. 建议根据数据集大小调整batch_size和学习率
4. 覆盖损失的权重λ可以根据训练效果调整

