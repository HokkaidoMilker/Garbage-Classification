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


import os

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.datasets import ImageFolder

from dataset import train_transform, val_transform
from model import build_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 准备数据集(用ImageFolder,要求data/train和data/val下每个类别一个子文件夹)
train_data = ImageFolder("data/train", transform=train_transform)
val_data = ImageFolder("data/val", transform=val_transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

print(f"训练集数量: {len(train_data)}  验证集数量: {len(val_data)}")
print(f"类别: {train_data.classes}")

# 创建模型:迁移学习,先冻结卷积层,只训练新替换的全连接层
model = build_model(pretrained=True, freeze_backbone=True).to(device)

loss_fn = nn.CrossEntropyLoss()

# 只优化 requires_grad=True 的参数(也就是新替换的fc层),冻结的卷积层不参与更新
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

# 学习率调度器: 每5轮把学习率乘以0.5,训练后期用更小的学习率精细调整
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

epochs = 20
patience = 5  # 早停: 验证集准确率连续patience轮没提升就提前结束训练
best_val_acc = 0.0
no_improve_count = 0

writer = SummaryWriter("train_log")
os.makedirs("checkpoints", exist_ok=True)

total_train_step = 0

for epoch in range(epochs):
    print(f"----- 第 {epoch + 1} 轮训练开始 -----")

    model.train()
    for imgs, targets in train_loader:
        imgs, targets = imgs.to(device), targets.to(device)

        outputs = model(imgs)
        loss = loss_fn(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if total_train_step % 20 == 0:
            print(f"训练步数: {total_train_step}, loss: {loss.item():.4f}")
            writer.add_scalar("train_loss", loss.item(), total_train_step)
        total_train_step += 1

    # 每轮结束后在验证集上评估
    model.eval()
    total_val_loss = 0.0
    total_correct = 0
    with torch.no_grad():
        for imgs, targets in val_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            outputs = model(imgs)
            loss = loss_fn(outputs, targets)
            total_val_loss += loss.item()
            total_correct += (outputs.argmax(1) == targets).sum().item()

    val_acc = total_correct / len(val_data)
    print(f"第{epoch + 1}轮验证集: loss={total_val_loss:.4f}, 准确率={val_acc:.4f}")
    writer.add_scalar("val_loss", total_val_loss, epoch)
    writer.add_scalar("val_accuracy", val_acc, epoch)
    writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch)

    scheduler.step()

    # 保存验证集表现最好的模型,并做早停判断
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        no_improve_count = 0
        torch.save(model.state_dict(), "checkpoints/best_model.pth")
        print(f"验证集准确率提升,保存最优模型 (acc={best_val_acc:.4f})")
    else:
        no_improve_count += 1
        print(f"验证集准确率未提升 ({no_improve_count}/{patience})")
        if no_improve_count >= patience:
            print("验证集准确率连续多轮未提升,提前停止训练")
            break

writer.close()
print(f"训练结束,最优验证集准确率: {best_val_acc:.4f}")
