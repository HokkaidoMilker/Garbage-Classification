import gradio as gr
import torch

from dataset import val_transform, CLASSES
from model import build_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = build_model(pretrained=False, freeze_backbone=False).to(device)
model.load_state_dict(torch.load("checkpoints/best_model.pth", map_location=device))
model.eval()

CLASS_NAME_CN = {
    "cardboard": "纸板",
    "glass": "玻璃",
    "metal": "金属",
    "paper": "纸张",
    "plastic": "塑料",
    "trash": "其他垃圾",
}


def classify(image):
    image_tensor = val_transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image_tensor)
        probs = torch.softmax(output, dim=1)[0]

    # gr.Label需要一个 {类别名: 概率} 的字典,会自动按概率从高到低展示
    return {CLASS_NAME_CN[cls]: float(p) for cls, p in zip(CLASSES, probs)}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="上传一张垃圾图片"),
    outputs=gr.Label(num_top_classes=6, label="预测结果"),
    title="垃圾分类识别系统",
    description="基于 ResNet18 迁移学习训练的垃圾分类模型,支持 纸板/玻璃/金属/纸张/塑料/其他垃圾 六类识别。",
)

if __name__ == "__main__":
    demo.launch()
