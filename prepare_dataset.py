import os
import random
import shutil

from dataset import CLASSES

# 从Kaggle下载并解压后,原始数据集里每个类别是一个文件夹,比如:
# data/raw/cardboard/xxx.jpg
# data/raw/glass/xxx.jpg
# 具体路径根据你解压后的实际目录结构改一下就行
RAW_DIR = "data/raw"
OUT_DIR = "data"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
# 剩下的 1 - TRAIN_RATIO - VAL_RATIO 作为测试集

random.seed(42)  # 固定随机种子,保证每次划分结果一致,方便复现


def split_dataset():
    for cls in CLASSES:
        src_dir = os.path.join(RAW_DIR, cls)
        if not os.path.isdir(src_dir):
            print(f"[跳过] 找不到目录: {src_dir}")
            continue

        images = os.listdir(src_dir)
        random.shuffle(images)

        n_total = len(images)
        n_train = int(n_total * TRAIN_RATIO)
        n_val = int(n_total * VAL_RATIO)

        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }

        for split_name, file_list in splits.items():
            dst_dir = os.path.join(OUT_DIR, split_name, cls)
            os.makedirs(dst_dir, exist_ok=True)
            for filename in file_list:
                shutil.copy(os.path.join(src_dir, filename), os.path.join(dst_dir, filename))

        print(f"{cls}: 共{n_total}张, 训练{len(splits['train'])} / 验证{len(splits['val'])} / 测试{len(splits['test'])}")


if __name__ == "__main__":
    split_dataset()
    print("数据集划分完成,结果保存在 data/train  data/val  data/test")
