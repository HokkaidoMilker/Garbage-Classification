from torch import nn
from torchvision import models

from dataset import CLASSES


def build_model(pretrained=True, freeze_backbone=True):
    """
    构建用于垃圾分类的ResNet18模型(迁移学习)

    pretrained: 是否加载在ImageNet上预训练的权重
    freeze_backbone: 是否冻结卷积部分,只训练新替换的全连接层
                      (数据量小的时候冻结骨干网络能有效防止过拟合,也训练得更快)
    """

    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # ResNet18原本的fc层是输出1000类(ImageNet),这里替换成输出垃圾分类的类别数
    # 新替换的这一层默认requires_grad=True,所以不管freeze_backbone是不是True,它都会参与训练
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, len(CLASSES))

    return model
