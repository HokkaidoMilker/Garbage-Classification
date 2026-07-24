# 垃圾分类识别系统(ResNet18 迁移学习 + 网页 Demo)

## 项目背景

垃圾分类是国内推行多年的真实场景需求:社区垃圾桶、智能回收设备都需要"拍照识别垃圾类型"这个能力。
本项目做的就是这个:输入一张生活垃圾的照片,自动识别属于 **纸板 / 玻璃 / 金属 / 纸张 / 塑料 / 其他垃圾** 中的哪一类,
并提供一个网页 Demo,可以直接上传图片看预测结果。

和之前 CIFAR-10 项目的区别:
| | CIFAR-10 项目 | 本项目 |
|---|---|---|
| 数据集 | 教学用玩具数据集 | 真实垃圾分类图片(Kaggle) |
| 模型 | 自己从零搭建的3层CNN | 基于 ImageNet 预训练的 ResNet18 微调(迁移学习) |
| 训练细节 | 固定学习率,训练固定轮数 | 数据增强 + 学习率调度 + 早停 + 保存最优模型 |
| 评估 | 只看准确率 | 混淆矩阵 + precision/recall/f1(能看出模型容易混淆哪两类) |
| 产出 | 只有一个 .pth 文件 | 可以直接上传图片使用的网页 Demo |

## 目录结构

```
garbage_classification/
├── dataset.py           # 图像预处理(数据增强)和类别定义
├── model.py              # ResNet18迁移学习模型构建
├── prepare_dataset.py    # 把原始数据集划分成 train/val/test
├── train.py               # 训练脚本
├── evaluate.py             # 在测试集上评估,输出分类报告和混淆矩阵
├── predict.py               # 命令行:对单张图片做预测
├── app.py                    # Gradio网页Demo
├── requirements.txt
└── checkpoints/               # 训练好的模型权重(best_model.pth)会保存在这里
```

## 1. 环境准备

```bash
pip install -r requirements.txt
```

## 2. 下载数据集

用的是 Kaggle 上的 [Garbage Classification](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification) 数据集,
6 个类别(cardboard/glass/metal/paper/plastic/trash),共约 2500 张图片。

下载后按类别整理成这样的目录结构(每个类别一个文件夹):

```
garbage_classification/data/raw/
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/
```

> 数据集解压后的目录层级可能是 `Garbage classification/Garbage classification/<类别>/`,
> 把里面6个类别的文件夹挪到 `data/raw/` 下面对齐上面的结构即可。

## 3. 划分数据集

```bash
python prepare_dataset.py
```

会按 70% / 15% / 15% 把每个类别的图片划分成 `data/train`、`data/val`、`data/test`。

## 4. 训练

```bash
python train.py
```

- 用 TensorBoard 看训练曲线: `tensorboard --logdir=train_log`
- 训练过程中验证集准确率最高的模型会自动保存到 `checkpoints/best_model.pth`
- 连续 5 轮验证集准确率没有提升会自动早停,不用自己盯着手动停

## 5. 评估

```bash
python evaluate.py
```

输出每个类别的 precision/recall/f1,并把混淆矩阵保存成 `confusion_matrix.png`,
能直观看出模型容易把哪两类搞混(比如玻璃和塑料这种半透明材质更容易混淆)。

## 6. 命令行预测单张图片

```bash
python predict.py 图片路径.jpg
```

## 7. 网页 Demo

```bash
python app.py
```

启动后打开终端打印的本地网址,上传一张垃圾照片就能实时看到预测结果和各类别置信度。

## 面试可以讲的点

- **为什么用迁移学习而不是从零训练**:数据量只有2500多张,从零训练容易过拟合;ResNet18 在 ImageNet
  上学到的底层特征(边缘、纹理、形状)是通用的,冻结卷积层只微调最后的全连接层,既能减少过拟合风险,
  又能大幅减少训练时间和算力需求,这也是工业界做小样本图像分类的常规思路。
- **为什么做数据增强**:随机翻转、旋转、颜色抖动能让模型见到更多样的样本,缓解数据量不足的问题。
- **为什么用早停 + 保存最优模型而不是固定训练轮数**:避免训练轮数选多了过拟合、选少了欠拟合,
  用验证集表现自动决定什么时候停,更符合实际工程做法。
- **为什么不只看准确率,还要看混淆矩阵**:准确率是整体指标,掩盖了类别不均衡(比如trash类图片明显更少)
  和类别间混淆的问题,混淆矩阵能定位到具体是哪两类容易分错,方便针对性改进(比如对某一类做更多数据增强)。
- **落地方式**:训练完的模型不只是躺在.pth文件里,而是包了一层 Gradio 做成能实际操作的网页,
  面试时可以直接现场演示上传图片出结果。
