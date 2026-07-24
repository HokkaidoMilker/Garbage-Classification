import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from sklearn.metrics import classification_report, confusion_matrix

from dataset import val_transform, CLASSES
from model import build_model

# 让matplotlib能正常显示中文,避免图里的中文变成方框
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_data = ImageFolder("data/test", transform=val_transform)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

# 评估阶段直接加载训练好的权重,不需要预训练权重,也不需要冻结
model = build_model(pretrained=False, freeze_backbone=False).to(device)
model.load_state_dict(torch.load("checkpoints/best_model.pth", map_location=device))
model.eval()

all_preds = []
all_targets = []

with torch.no_grad():
    for imgs, targets in test_loader:
        imgs = imgs.to(device)
        outputs = model(imgs)
        preds = outputs.argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(targets.numpy())

print("分类报告(precision/recall/f1-score):")
print(classification_report(all_targets, all_preds, target_names=CLASSES))

cm = confusion_matrix(all_targets, all_preds)

# 画混淆矩阵,直观看出模型容易把哪两类搞混
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(CLASSES)))
ax.set_yticks(range(len(CLASSES)))
ax.set_xticklabels(CLASSES, rotation=45)
ax.set_yticklabels(CLASSES)
ax.set_xlabel("预测类别")
ax.set_ylabel("真实类别")
ax.set_title("垃圾分类混淆矩阵")

for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")

fig.colorbar(im)
fig.tight_layout()
fig.savefig("confusion_matrix.png")
print("混淆矩阵已保存到 confusion_matrix.png")
