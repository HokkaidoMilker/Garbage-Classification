import sys

import torch
from PIL import Image

from dataset import val_transform, CLASSES
from model import build_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict(image_path):
    model = build_model(pretrained=False, freeze_backbone=False).to(device)
    model.load_state_dict(torch.load("checkpoints/best_model.pth", map_location=device))
    model.eval()

    image = Image.open(image_path).convert("RGB")
    image = val_transform(image).unsqueeze(0).to(device)  # 加一个batch维度: [3,224,224] -> [1,3,224,224]

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)[0]

    pred_idx = probs.argmax().item()
    print(f"预测类别: {CLASSES[pred_idx]}  置信度: {probs[pred_idx].item():.2%}")

    print("各类别概率:")
    for cls, p in sorted(zip(CLASSES, probs.tolist()), key=lambda x: -x[1]):
        print(f"  {cls}: {p:.2%}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("用法: python predict.py <图片路径>")
        sys.exit(1)
    predict(sys.argv[1])
