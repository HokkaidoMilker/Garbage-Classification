import streamlit as st
import torch
from PIL import Image

from dataset import val_transform, CLASSES
from model import build_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAME_CN = {
    "cardboard": "纸板",
    "glass": "玻璃",
    "metal": "金属",
    "paper": "纸张",
    "plastic": "塑料",
    "trash": "其他垃圾",
}


@st.cache_resource
def load_model():
    model = build_model(pretrained=False, freeze_backbone=False).to(device)
    model.load_state_dict(torch.load("checkpoints/best_model.pth", map_location=device))
    model.eval()
    return model


def classify(model, image):
    image_tensor = val_transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image_tensor)
        probs = torch.softmax(output, dim=1)[0]

    return {CLASS_NAME_CN[cls]: float(p) for cls, p in zip(CLASSES, probs)}


st.set_page_config(page_title="垃圾分类识别系统")
st.title("垃圾分类识别系统")
st.write("基于 ResNet18 迁移学习训练的垃圾分类模型,支持 纸板/玻璃/金属/纸张/塑料/其他垃圾 六类识别。")

model = load_model()

uploaded_file = st.file_uploader("上传一张垃圾图片", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="上传的图片", use_container_width=True)

    result = classify(model, image)
    sorted_result = dict(sorted(result.items(), key=lambda x: -x[1]))

    st.subheader("预测结果")
    top_cls, top_prob = next(iter(sorted_result.items()))
    st.success(f"预测类别: {top_cls}  置信度: {top_prob:.2%}")

    st.bar_chart(sorted_result)